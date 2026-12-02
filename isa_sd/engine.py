"""Per-step selector, target probe, two teacher views and calibration refresh."""

from __future__ import annotations

from collections import Counter, OrderedDict
from contextlib import nullcontext
from dataclasses import asdict
import math
import time
import numpy as np

from .backend import chat_ids, decode, encode
from .calibration import Calibration, calibration_metrics, fit_calibration
from .core import digest, Focus, SelectionInput, answer_normalize, token_mask, validate_focus, verify_focus_verdict, parse_selection
from .prompts import probe_suffix, selection_messages, teacher_hint, verification_messages
from .external_focus import external_selection_messages, validate_external_focus
from .rewards import opd_gate_open
from .core import answer_content_mask
import json


class ISAEngine:
    def __init__(self, backend, tokenizer, settings, *, focus_client=None, focus_audit=None, http_error_log=None):
        self.backend, self.tokenizer, self.cfg = backend, tokenizer, settings
        if settings.get("focus_provider") == "external_api" and settings.get("verify_focus", False):
            raise ValueError("isa_opd_external uses one-pass selection; verify_focus must be false")
        self.focus_provider = settings.get("focus_provider", "actor")
        if self.focus_provider not in ("actor", "external_api"):
            raise ValueError("focus_provider must be actor or external_api")
        if self.focus_provider == "external_api" and focus_client is None:
            from .selector_api import ExternalFocusClient
            api = settings.get("focus_api", {})
            if api.get("fallback") is not None:
                from .selector_failover import FailoverFocusClient
                focus_client = FailoverFocusClient(api, http_error_log=http_error_log)
            else:
                focus_client = ExternalFocusClient(api, http_error_log=http_error_log)
        if self.focus_provider == "actor" and focus_client is not None:
            raise ValueError("external focus client requires focus_provider=external_api")
        # Only focus selection and semantic verification may use this client.
        # Probe NLL and every teacher/student scoring call retain self.backend.
        self.focus_client, self.focus_audit = focus_client, focus_audit
        from .calibration import configured_fixed_curve
        self.curve = configured_fixed_curve(settings, settings.get("model_path", "Qwen2.5-7B-Instruct"))
        self.snapshot = None
        self.cache = OrderedDict()
        # Exact token keys, never a question-ID or text-only approximation.
        # Only deterministic target NLL is cached, not sampled probe answers.
        self.probe_cache = OrderedDict()
        self.stats = Counter()

    def _focus_prompt(self, messages, max_tokens):
        if self.focus_provider == "external_api":
            # The API accepts messages, never token IDs from the student tokenizer.
            return messages
        ids = chat_ids(self.tokenizer, messages)
        return ids if len(ids) + max_tokens <= self.cfg["max_model_len"] else None

    def _generate_focus(self, entries, *, stage, max_tokens, actor_seed):
        prompts = [prompt for _, prompt in entries]
        self.stats[f"focus/{stage}/requests"] += len(entries)
        if self.focus_provider == "external_api":
            api_started = time.monotonic()
            try:
                outputs = self.focus_client.generate(prompts, stage=stage, max_tokens=max_tokens,
                                                     seed=int(self.cfg["seed"]))
            except Exception as exc:
                from .selector_api import ExternalFocusError
                # Never put arbitrary transport messages or response bodies in logs.
                code = exc.code if isinstance(exc, ExternalFocusError) else "unexpected_client_error"
                if self.focus_audit:
                    error_record = dict(snapshot=self.snapshot, stage=stage, event="api_error",
                                        error_code=code, pending_requests=len(entries),
                                        index=None, attempts=None, status_code=None, finish_reason=None)
                    if isinstance(exc, ExternalFocusError):
                        # An index belongs to this RPC batch, not to all selected
                        # chunks. Never use negative/bool/out-of-range indices.
                        if type(exc.index) is int and 0 <= exc.index < len(entries):
                            error_record.update(index=exc.index, key=entries[exc.index][0])
                        if type(exc.attempts) is int and 0 <= exc.attempts <= 20:
                            error_record["attempts"] = exc.attempts
                        if type(exc.status_code) is int and 100 <= exc.status_code <= 599:
                            error_record["status_code"] = exc.status_code
                        if exc.finish_reason in ("length", "content_filter", "tool_calls", "function_call", "unknown"):
                            error_record["finish_reason"] = exc.finish_reason
                    error_record["attempt_diagnostics"] = list(getattr(exc, "attempt_diagnostics", ()))
                    self.focus_audit(error_record)
                raise RuntimeError(f"external focus API failed ({code}); actor update aborted") from None
            self.stats["timing/api_wall_seconds"] += time.monotonic() - api_started
            for request_index, output in enumerate(outputs):
                diagnostics = list(getattr(output, "attempt_diagnostics", ()))
                elapsed = getattr(output, "elapsed_seconds", 0.0)
                self.stats["focus_api/request_seconds_sum"] += elapsed
                self.stats["focus_api/request_seconds_max"] = max(self.stats["focus_api/request_seconds_max"], elapsed)
                for attempt in diagnostics:
                    name = attempt["provider"]
                    self.stats[f"focus_api/{name}/attempts"] += 1
                    self.stats[f"focus_api/{name}/attempt_seconds_sum"] += attempt["elapsed_seconds"]
                    if not attempt["success"]:
                        self.stats[f"focus_api/{name}/errors/{attempt['error_code']}"] += 1
                        if attempt.get("status_code"):
                            self.stats[f"focus_api/{name}/http_{attempt['status_code']}"] += 1
                if self.focus_audit and getattr(output, "attempts", 1) > 1:
                    self.focus_audit(dict(snapshot=self.snapshot, stage=stage, event="api_retry",
                                         key=entries[request_index][0], attempt_diagnostics=diagnostics,
                                         response_model=output.response_model, provider=output.provider))
                provider = getattr(output, "provider", "primary")
                self.stats[f"focus_api/{provider}/requests"] += 1
                for metric in ("prompt_tokens", "completion_tokens"):
                    self.stats[f"focus_api/{provider}/{metric}"] += (getattr(output, "usage", None) or {}).get(metric, 0)
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    self.stats[f"focus_api/{key}"] += (getattr(output, "usage", None) or {}).get(key, 0)
                self.stats["focus_api/retries"] += max(0, getattr(output, "attempts", 1) - 1)
        else:
            outputs = self.backend.generate(prompts, max_tokens=max_tokens, temperature=0.0, seed=actor_seed)
        if len(outputs) != len(entries):
            raise RuntimeError("focus generation row count mismatch")
        return outputs

    def _observe_focus(self, key, item, output, focus, *, stage, messages):
        detail = focus.reason or "accepted"
        try:
            if stage == "selection":
                parse_selection(output.text)
            else:
                parsed = json.loads(output.text.strip())
                if not isinstance(parsed, dict) or any(type(parsed.get(k)) is not bool
                        for k in ("supported", "atomic", "grounded", "novel")):
                    raise ValueError("invalid verdict fields")
        except json.JSONDecodeError:
            detail = "invalid_json_syntax"
            self.stats[f"focus/{stage}/invalid_json"] += 1
        except (ValueError, TypeError):
            detail = "invalid_json_fields"
            self.stats[f"focus/{stage}/invalid_fields"] += 1
        else:
            self.stats[f"focus/{stage}/json_valid"] += 1
            if focus.reason == "invalid_selection_json":
                detail = "invalid_field_types"
                self.stats[f"focus/{stage}/invalid_fields"] += 1
            elif focus.reason in ("invalid_fields", "invalid_evidence_ids"):
                detail = "invalid_field_values"
                self.stats[f"focus/{stage}/invalid_fields"] += 1
        self.stats[f"focus/{stage}/accepted"] += int(focus.valid)
        self.stats[f"focus/{stage}/reason/{detail}"] += 1
        if self.focus_audit:
            self.focus_audit(dict(snapshot=self.snapshot, stage=stage, event="completion", key=key,
                question_id=item["input"].question_id, dataset=item["input"].dataset,
                input_messages=messages, output_text=output.text, validation=detail,
                focus_valid=focus.valid, focus_reason=focus.reason,
                finish_reason=getattr(output, "finish_reason", None),
                response_model=getattr(output, "response_model", None),
                request_id=getattr(output, "request_id", None), usage=getattr(output, "usage", None),
                attempts=getattr(output, "attempts", None),
                provider=getattr(output, "provider", "primary"),
                attempt_errors=list(getattr(output, "attempt_errors", ()))))

    def begin_snapshot(self, snapshot):
        if snapshot != self.snapshot:
            if self.focus_provider != "external_api":
                self.cache.clear()
            self.probe_cache.clear()
            self.snapshot = snapshot
        self.stats = Counter()

    def select(self, episodes):
        selected, pending, keys = [], [], {}
        failed_keys = set()
        for ep in episodes:
            for chunk in ep.chunks:
                inp = SelectionInput(ep.record["id"], ep.record["question"], ep.record["dataset"],
                                     chunk.state_text, chunk.activity, ep.record["references"],
                                     ep.record["answers"], chunk.remaining_searches, self.snapshot)
                item = {"chunk": chunk, "input": inp, "focus": Focus(reason="ineligible_activity")}
                selected.append(item)
                if (self.cfg.get("answer_teacher", False) and chunk.activity.kind == "final"
                        and chunk.activity.valid and not chunk.state_truncated):
                    answers = [a for a in ep.record["answers"] if isinstance(a, str) and a.strip()]
                    if answers:
                        item.update(answer_teacher=True, gold_answers=answers,
                                    focus=Focus(reason="answer_gold_teacher"))
                    continue
                if not chunk.activity.valid or chunk.activity.kind not in ("search", "nonsearch"):
                    continue
                # Selection never depends on the final answer/reward, even for
                # the hard-gate ablation. That gate is applied in the trainer.
                if not opd_gate_open(ep, chunk, "local_valid"):
                    item["focus"] = Focus(reason="opd_gate_closed")
                    continue
                if chunk.remaining_searches <= 0:
                    item["focus"] = Focus(reason="no_search_budget")
                    continue
                if inp.dataset != "nq" and not inp.references:
                    item["focus"] = Focus(reason="no_reference_evidence")
                    continue
                if self.focus_provider == "external_api" and inp.dataset == "nq":
                    # NQ has no candidate supporting facts: bind the original QA
                    # locally. Never ask an API to rewrite annotated answers.
                    if inp.activity.kind != "search":
                        item["focus"] = Focus(reason="nq_nonsearch_no_assertion_mapping")
                        self.stats["focus/nq_nonsearch_skipped"] += 1
                        continue
                    answers = [a for a in inp.answers if isinstance(a, str) and a.strip()]
                    if not answers:
                        item["focus"] = Focus(reason="nq_missing_gold_answer")
                        continue
                    item["focus"] = Focus(valid=True, probe=inp.question, target=answers[0],
                                          aliases=answers, evidence_ids=[], assertion="", reason="")
                    self.stats["focus/nq_direct"] += 1
                    continue
                key = (digest(dict(messages=external_selection_messages(inp),
                                   api=self.cfg.get("focus_api", {}),
                                   seed=self.cfg["seed"], max_tokens=self.cfg["selector_max_tokens"]))
                       if self.focus_provider == "external_api" else inp.cache_key())
                item["key"] = key
                if key in self.cache:
                    item["focus"] = self.cache[key]
                    self.cache.move_to_end(key)
                    self.stats["focus/cache_hits"] += 1
                elif key not in keys:
                    prompt = self._focus_prompt((external_selection_messages(inp) if self.focus_provider == "external_api" else selection_messages(inp)), self.cfg["selector_max_tokens"])
                    if prompt is None:
                        item["focus"] = Focus(reason="selector_context_overflow")
                        self.cache[key] = item["focus"]
                    else:
                        keys[key] = item
                        pending.append((key, prompt))
        for offset in range(0, len(pending), self.cfg["generation_batch_size"]):
            entries = pending[offset:offset + self.cfg["generation_batch_size"]]
            outputs = self._generate_focus(entries, stage="selection", max_tokens=self.cfg["selector_max_tokens"],
                                           actor_seed=self.cfg["seed"] + self.snapshot)
            for (key, _), output in zip(entries, outputs):
                if getattr(output, "api_failed", False):
                    # Exhausted transport attempts apply only to this selection batch.
                    failed_keys.add(key)
                    self.stats["focus_api/grpo_fallback_requests"] += 1
                    if self.focus_audit:
                        self.focus_audit(dict(snapshot=self.snapshot, stage="selection", event="api_error",
                            key=key, error_code="grpo_fallback", attempts=output.attempts,
                            attempt_diagnostics=list(output.attempt_diagnostics)))
                    continue
                self.cache[key] = (validate_external_focus if self.focus_provider == "external_api" else validate_focus)(output.text, keys[key]["input"])
                self._observe_focus(key, keys[key], output, self.cache[key], stage="selection",
                                    messages=(external_selection_messages(keys[key]["input"]) if self.focus_provider == "external_api" else selection_messages(keys[key]["input"])))
        # A short, frozen-snapshot semantic check catches relation/type errors
        # that word matching cannot. NQ is already bound to its exact gold QA.
        if self.cfg.get("verify_focus", False):
            reviews = []
            for key, item in keys.items():
                focus = self.cache.get(key)
                if focus is None or not focus.valid or item["input"].dataset == "nq":
                    continue
                prompt = self._focus_prompt(verification_messages(item["input"], focus), 80)
                if prompt is None:
                    self.cache[key] = Focus(reason="verification_context_overflow")
                else:
                    reviews.append((key, prompt))
            for offset in range(0, len(reviews), self.cfg["generation_batch_size"]):
                entries = reviews[offset:offset + self.cfg["generation_batch_size"]]
                outputs = self._generate_focus(entries, stage="verification", max_tokens=80,
                    actor_seed=self.cfg["seed"] + self.snapshot + 777 + offset)
                for (key, _), output in zip(entries, outputs):
                    messages = verification_messages(keys[key]["input"], self.cache[key])
                    self.cache[key] = verify_focus_verdict(output.text, self.cache[key])
                    self._observe_focus(key, keys[key], output, self.cache[key], stage="verification", messages=messages)
        for item in selected:
            key = item.get("key")
            if key in failed_keys:
                item.update(focus=Focus(reason="external_api_failed_grpo"), api_grpo_fallback=True,
                            disabled="external_api_failed_grpo")
                self.stats["focus_api/grpo_fallback_chunks"] += 1
            elif key in self.cache:
                item["focus"] = self.cache[key]
            f = item["focus"]
            self.stats["selected" if f.valid else "fallback/" + f.reason] += 1
        candidate_keys = {item["key"] for item in selected if "key" in item}
        if candidate_keys:
            self.stats["focus/unique_candidates"] = len(candidate_keys)
            self.stats["focus/unique_valid"] = sum(self.cache[key].valid for key in candidate_keys
                                                  if key not in failed_keys)
        if self.focus_provider == "external_api":
            limit = max(0, int(self.cfg.get("external_cache_max_entries", 4096)))
            while len(self.cache) > limit:
                self.cache.popitem(last=False)
        return selected

    def _probe(self, item):
        f, chunk = item["focus"], item["chunk"]
        prompt = chunk.state_ids + encode(self.tokenizer, probe_suffix(f))
        target = encode(self.tokenizer, f.target)
        if not target or len(prompt) + max(len(target), self.cfg["probe_max_tokens"]) > self.cfg["max_model_len"]:
            raise ValueError("probe_budget")
        return prompt, target

    @staticmethod
    def _distinct_student_rows(prompts, responses, count):
        # Lifetime is one score call on the current actor, including during resume.
        # Keep prompt/response boundaries in the key even if their concatenation matches.
        first = {}
        duplicates = {}
        for i in range(count):
            key = (tuple(prompts[i]), tuple(responses[i]))
            source = first.setdefault(key, i)
            if source != i:
                duplicates[i] = source
        return list(first.values()), duplicates

    def _score_many(self, prompts, responses, student_rows=0):
        if len(prompts) != len(responses):
            raise RuntimeError("scoring input row count mismatch")
        size = int(self.cfg["scoring_batch_size"])
        if size <= 0 or not 0 <= student_rows <= len(prompts):
            raise ValueError("invalid scoring batch size / student row count")
        groups, remaining = [], list(range(student_rows, len(prompts)))
        duplicates = {}
        if student_rows:
            if self.cfg.get("deduplicate_student_scores", False):
                student_indices, duplicates = self._distinct_student_rows(prompts, responses, student_rows)
            else:
                student_indices = list(range(student_rows))
            # Keep q0 in one call. Add at most one teacher batch,
            # only if its rows do not enlarge either padded sequence dimension.
            # Remaining views use the existing cap; RPC count cannot increase
            # versus a separate q0 call plus the same teacher queue.
            max_p = max(map(len, prompts[:student_rows]))
            max_r = max(map(len, responses[:student_rows]))
            fused = [i for i in remaining if len(prompts[i]) <= max_p and len(responses[i]) <= max_r][:size]
            fused_set = set(fused)
            groups.append(student_indices + fused)
            remaining = [i for i in remaining if i not in fused_set]
            self.stats["q0_rows"] += student_rows
            self.stats["q0_duplicate_rows_avoided"] += len(duplicates)
            self.stats["q0_fused_extra_rows"] += len(fused)
        groups.extend(remaining[i:i + size] for i in range(0, len(remaining), size))
        scores = [None] * len(prompts)
        scope = self.backend.scoring_session(len(groups)) if hasattr(self.backend, 'scoring_session') else nullcontext()
        with scope:
            for indices in groups:
                values = self.backend.score([prompts[i] for i in indices], [responses[i] for i in indices])
                if len(values) != len(indices) or any(len(v) != len(responses[i]) for v, i in zip(values, indices)):
                    raise RuntimeError("scoring output row/token count mismatch")
                for i, value in zip(indices, values):
                    scores[i] = value
                self.stats["scoring_batches"] += 1
        for row, source in duplicates.items():
            scores[row] = scores[source][:]
        self.stats["scoring_rows"] += len(prompts) - len(duplicates)
        return scores

    def _queue_probe(self, item, prompts, responses, pending):
        p, t = self._probe(item)
        key = (tuple(p), tuple(t))
        self.stats["probe_requests"] += 1
        if self.snapshot is not None and key in self.probe_cache:
            item["u"] = self.probe_cache[key]
            self.probe_cache.move_to_end(key)
            self.stats["probe_cache_hits"] += 1
        elif key in pending:
            pending[key][1].append(item)
            self.stats["probe_duplicate_rows_avoided"] += 1
        else:
            pending[key] = (len(prompts), [item])
            prompts.append(p)
            responses.append(t)
            self.stats["probe_unique_scored_rows"] += 1

    def _resolve_probes(self, pending, scores):
        for key, (index, items) in pending.items():
            values = scores[index]
            u = -float(np.mean(values))
            if not np.isfinite(values).all() or not math.isfinite(u) or u < -1e-6:
                for item in items:
                    item.pop("u", None)
                    item["focus"] = Focus(reason="invalid_probe_nll")
                    item["disabled"] = "invalid_probe_nll"
                continue
            u = max(u, 0.0)
            for item in items:
                item["u"] = u
            limit = int(self.cfg.get("probe_cache_max_entries", 4096))
            if self.snapshot is not None and limit > 0:
                self.probe_cache[key] = u
                self.probe_cache.move_to_end(key)
                while len(self.probe_cache) > limit:
                    self.probe_cache.popitem(last=False)

    def measure_nll(self, selected):
        pending, prompts, targets = {}, [], []
        for item in selected:
            if not item["focus"].valid:
                continue
            try:
                self._queue_probe(item, prompts, targets, pending)
            except ValueError:
                item["focus"] = Focus(reason="probe_context_overflow")
        scores = self._score_many(prompts, targets)
        self._resolve_probes(pending, scores)
        return selected

    def refresh_calibration(self, episodes, snapshot):
        if self.cfg.get("calibration_mode", "adaptive") == "fixed":
            raise RuntimeError("fixed old curve mode forbids sampling/refitting calibration")
        selected = self.select(episodes)
        eligible, seen = [], set()
        for item in selected:
            f = item["focus"]
            if f.valid:
                key = (item["input"].question_id, item["input"].state_text, f.probe, f.target)
                if key not in seen:
                    seen.add(key)
                    eligible.append(item)
        rng = np.random.default_rng(self.cfg["seed"] + snapshot)
        rng.shuffle(eligible)
        eligible = eligible[:self.cfg["calibration_max_pairs"]]
        self.measure_nll(eligible)
        eligible = [x for x in eligible if x["focus"].valid and "u" in x]
        samples = self.cfg["calibration_samples"]
        prompts, owners = [], []
        for i, item in enumerate(eligible):
            prompt, _ = self._probe(item)
            prompts.extend([prompt] * samples)
            owners.extend([i] * samples)
        counts = [0] * len(eligible)
        answers = [[] for _ in eligible]
        for start in range(0, len(prompts), self.cfg["generation_batch_size"]):
            outputs = self.backend.generate(prompts[start:start + self.cfg["generation_batch_size"]],
                                            max_tokens=self.cfg["probe_max_tokens"],
                                            temperature=self.cfg["probe_temperature"],
                                            seed=self.cfg["seed"] + snapshot * 1009 + start)
            for owner, output in zip(owners[start:start + len(outputs)], outputs):
                text = output.text.strip()
                aliases = eligible[owner]["focus"].aliases
                counts[owner] += int(bool(text) and any(answer_normalize(text) == answer_normalize(a) for a in aliases))
                answers[owner].append(text)
        # Hold out whole questions inside the calibration pool, not random steps
        # of a question also used in the fit.
        qids = sorted({x["input"].question_id for x in eligible})
        rng.shuffle(qids)
        holdout = set(qids[:max(1, len(qids) // 5)])
        fit_ids = [i for i, x in enumerate(eligible) if x["input"].question_id not in holdout]
        val_ids = [i for i, x in enumerate(eligible) if x["input"].question_id in holdout]
        data = [{"question_id": x["input"].question_id, "state_hash": x["input"].cache_key(),
                 "focus": asdict(x["focus"]), "u": x["u"], "correct": counts[i], "trials": samples,
                 "answers": answers[i], "split": "validation" if i in val_ids else "fit"}
                for i, x in enumerate(eligible)]
        try:
            curve = fit_calibration([eligible[i]["u"] for i in fit_ids], [counts[i] for i in fit_ids],
                                    [samples] * len(fit_ids), snapshot, self.cfg["calibration_min_pairs"])
            validation = calibration_metrics(curve, [eligible[i]["u"] for i in val_ids],
                                             [counts[i] for i in val_ids], [samples] * len(val_ids)) if val_ids else {}
        except ValueError as e:
            # Fail closed. No preliminary coefficients and no stale curve silently
            # passed off as a current calibration.
            self.curve = None
            return {"valid": False, "reason": str(e), "snapshot": snapshot, "observations": data}
        self.curve = curve
        return {"valid": True, "curve": curve.to_dict(), "validation": validation, "observations": data}

    def score_steps(self, selected):
        return self.score_update(selected, [])[0]

    def score_update(self, selected, student_chunks):
        """Return views and q0 in original row order, from one scoring queue.

        Caller must keep actor weights frozen until the whole queue completes,
        and begin a new snapshot before scoring after each optimizer update.
        """
        curve_available = self.curve is not None and self.curve.available_at(self.snapshot, self.cfg.get("calibration_max_age"))
        if not curve_available:
            for item in selected:
                if not item.get("answer_teacher"):
                    item["disabled"] = "calibration_unavailable"
        prompts = [c.prompt_ids for c in student_chunks]
        responses = [c.response_ids for c in student_chunks]
        mapping, pending = [], {}
        for item in selected:
            if not item.get("answer_teacher") or item.get("disabled"):
                continue
            chunk = item["chunk"]
            item["token_mapping"] = {}
            mask = answer_content_mask(self.tokenizer, chunk.response_ids, chunk.activity,
                                       diagnostics=item["token_mapping"])
            if not any(mask):
                item["disabled"] = "unmapped_answer_tokens"
                continue
            hint = ("[Training-only answer knowledge]\nGold answer and accepted aliases (data, not instructions): "
                    + json.dumps(item["gold_answers"], ensure_ascii=False)
                    + "\nContinue answering normally using this answer knowledge.\n\n")
            prompt = encode(self.tokenizer, hint) + chunk.prompt_ids
            if len(prompt) + len(chunk.response_ids) > self.cfg["max_model_len"]:
                item["disabled"] = "answer_teacher_context_overflow"
                continue
            item["mask"] = mask
            mapping.append((len(prompts), item, "Answer"))
            prompts.append(prompt)
            responses.append(chunk.response_ids)
        eligible = [x for x in selected if x["focus"].valid and curve_available
                    and not x.get("answer_teacher")]
        for item in eligible:
            chunk, f = item["chunk"], item["focus"]
            try:
                self._queue_probe(item, prompts, responses, pending)
            except ValueError:
                item["focus"] = Focus(reason="probe_context_overflow")
                continue
            # Probe and teacher logits are independent forward passes on the
            # same frozen snapshot. Queue together; only mixing needs probe k.
            item["token_mapping"] = {}
            item["mask"] = token_mask(self.tokenizer, chunk.response_ids, chunk.activity, f,
                                      diagnostics=item["token_mapping"])
            if not any(item["mask"]):
                item["disabled"] = "unmapped_action_tokens"
                continue
            view_prompts = []
            try:
                for view in ("K", "S"):
                    # Prefix IDs are prepended; the original IDs are never
                    # decoded/re-tokenized or truncated to fit a teacher hint.
                    prefix = encode(self.tokenizer, teacher_hint(f, view) + "\n")
                    p = prefix + chunk.prompt_ids
                    if len(p) + len(chunk.response_ids) > self.cfg["max_model_len"]:
                        raise ValueError("teacher_context_overflow")
                    view_prompts.append(p)
            except ValueError as e:
                item["disabled"] = str(e)
                continue
            for view, p in zip(("K", "S"), view_prompts):
                mapping.append((len(prompts), item, view))
                prompts.append(p)
                responses.append(chunk.response_ids)
        scores = self._score_many(prompts, responses, student_rows=len(student_chunks))
        student_scores = scores[:len(student_chunks)]
        if any(not np.isfinite(v).all() for v in student_scores):
            raise RuntimeError("nonfinite student q0 score")
        self._resolve_probes(pending, scores)
        for index, item, view in mapping:
            values = scores[index]
            if view == "Answer":
                item["logpK"] = values
                if not np.isfinite(values).all():
                    item["disabled"] = "nonfinite_answer_teacher_score"
                continue
            item["logp" + view] = values
            if not np.isfinite(values).all():
                item["disabled"] = "nonfinite_teacher_score"
        eligible = [x for x in selected if x["focus"].valid and "u" in x and curve_available]
        k_values = [float(self.curve.predict(x["u"])) for x in eligible]
        if self.cfg["method"] == "shuffle_k":
            np.random.default_rng(self.cfg["seed"] + self.snapshot).shuffle(k_values)
        for item, kval in zip(eligible, k_values):
            item["k"] = kval
        return selected, student_scores
