"""CPU-testable contracts: step parsing, source isolation, and soft credit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import re
import unicodedata

from .token_alignment import mask_from_char_spans


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def answer_normalize(text: str) -> str:
    import string
    # Match EviSD/search_r1_like_qa_em exactly: lower, NOT NFKC/casefold.
    text = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains(text: str, term: str) -> bool:
    text, term = normalize(text), normalize(term)
    if not term:
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@dataclass
class StepActivity:
    kind: str
    reasoning: str = ""
    action: str = ""
    action_span: tuple[int, int] = (0, 0)
    opening_span: tuple[int, int] = (0, 0)
    valid: bool = False
    reason: str = "malformed_step"


def parse_activity(text: str, phase: str = "decision") -> StepActivity:
    """Parse one generation chunk; never expose post-search context to selection.

    Generation stops at </search>, </step>, or </answer>. A search step is
    deliberately split into pre-tool and post-tool chunks for causal training.
    """
    text = text.strip()
    if phase == "post_search":
        match = re.fullmatch(r"<conclusion>([^<]*)</conclusion>\s*</step>", text, re.S)
        ok = bool(match and match.group(1).strip())
        return StepActivity("post_search", valid=ok, reason="" if ok else "malformed_post_search")
    if phase != "decision":
        return StepActivity("invalid", reason="unknown_phase")
    final = re.fullmatch(r"</think>\s*<answer>([^<]*)</answer>", text, re.S)
    if final:
        ok = bool(final.group(1).strip())
        return StepActivity("final", action=final.group(1).strip(), valid=ok,
                            reason="" if ok else "empty_final_answer")
    # Model-generated context is not accepted as retrieved evidence.
    pattern = r"<step>\s*<reasoning>([^<]*)</reasoning>\s*<(search|conclusion)>([^<]*)</\2>(\s*</step>)?\s*"
    match = re.fullmatch(pattern, text, re.S)
    if not match or not match.group(1).strip():
        return StepActivity("invalid")
    kind = "search" if match.group(2) == "search" else "nonsearch"
    if (kind == "search" and match.group(4)) or (kind == "nonsearch" and not match.group(4)):
        return StepActivity("invalid")
    if "<" in match.group(3) or not match.group(3).strip():
        return StepActivity("invalid")
    start, end = match.span(3)
    opening_start = start - len(f"<{match.group(2)}>")
    return StepActivity(kind, match.group(1).strip(), match.group(3).strip(),
                        (start, end), (opening_start, start), True, "")


@dataclass
class SelectionInput:
    question_id: str
    question: str
    dataset: str
    state_text: str
    activity: StepActivity
    references: list[dict]
    answers: list[str]
    remaining_searches: int
    snapshot: int

    def cache_key(self) -> str:
        return digest(asdict(self))


@dataclass
class Focus:
    valid: bool = False
    reason: str = "no_focus"
    probe: str = ""
    target: str = ""
    aliases: list[str] = field(default_factory=list)
    anchor: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    assertion: str = ""


def parse_selection(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```json") and raw.endswith("```"):
        raw = raw[7:-3].strip()
    value = json.loads(raw)
    if not isinstance(value, dict) or not isinstance(value.get("valid"), bool):
        raise ValueError("selection must be a JSON object with a boolean valid")
    return value


def validate_focus(raw: str | dict, inp: SelectionInput) -> Focus:
    """Conservative structural/lexical guard, NOT a proof of entailment.

    Semantic correctness of model-selected probe/target pairs still requires
    sampled audit. In particular a target occurring in a quote is insufficient
    to prove the selected relation; this limitation is reported explicitly.
    """
    def reject(reason):
        return Focus(reason=reason)
    if not inp.activity.valid or inp.activity.kind not in ("search", "nonsearch"):
        return reject("ineligible_activity")
    if inp.remaining_searches <= 0:
        return reject("no_search_budget")
    try:
        value = parse_selection(raw) if isinstance(raw, str) else raw
        if value.get("valid") is not True:
            return reject("selector_no_focus")
        probe, target, anchor = (str(value.get(k, "")).strip() for k in ("probe", "target", "anchor"))
        if not probe or not target or not anchor or max(map(len, (probe, target, anchor))) > 512:
            return reject("invalid_fields")
        if "<" in probe or "<" in target or "\n" in target:
            return reject("invalid_fields")
        if not contains(inp.state_text, anchor):
            return reject("anchor_not_in_prestate")
        if not contains(probe, anchor):
            return reject("probe_without_anchor")
        if not contains(inp.activity.reasoning + " " + inp.activity.action, anchor):
            return reject("anchor_not_in_activity")
        if inp.dataset == "nq":
            # Do not invent subanswers from the final NQ answer alone.
            if normalize(probe).rstrip("?. ") != normalize(inp.question).rstrip("?. "):
                return reject("nq_requires_original_question")
            if target not in inp.answers:
                return reject("target_not_gold_answer")
            aliases, ids = list(inp.answers), []
        else:
            ids = value.get("evidence_ids", [])
            if not isinstance(ids, list) or not 1 <= len(ids) <= 2:
                return reject("invalid_evidence_ids")
            refs = {r["id"]: r for r in inp.references}
            if any(i not in refs for i in ids):
                return reject("unknown_evidence")
            cited = [refs[i] for i in ids]
            if any(normalize(target).rstrip(". ") == normalize(r["sentence"]).rstrip(". ")
                   and len(target.split()) > 6 for r in cited):
                return reject("target_is_full_support_sentence")
            if not any(contains(r["sentence"], target) for r in cited):
                return reject("target_not_in_cited_sentence")
            if not any(contains(r["title"] + " " + r["sentence"], anchor) for r in cited):
                return reject("anchor_not_in_cited_evidence")
            # Only accept aliases explicitly grounded in reference text; do not
            # trust freely invented aliases returned by the selector.
            aliases = [target]
            for alias in value.get("target_aliases", []):
                if isinstance(alias, str) and alias.strip() and any(contains(r["sentence"], alias) for r in cited):
                    aliases.append(alias.strip())
        aliases = list(dict.fromkeys(aliases))
        if any(contains(probe, a) for a in aliases):
            return reject("target_leaks_into_probe")
        if probe.count("?") > 1:
            return reject("multiple_probe_questions")
        if any(contains(inp.question, a) for a in aliases):
            return reject("target_already_in_question")
        if inp.dataset != "nq" and re.match(r"^(?:is|are|was|were|do|does|did|has|have|had|can|could|will|would)\b", normalize(probe)):
            if answer_normalize(target) not in ("yes", "no"):
                return reject("boolean_probe_target_mismatch")
        # Only actual, complete tool blocks in the *visible prestate* are used.
        visible_docs = re.findall(r"<context>(.*?)</context>", inp.state_text, re.S)
        for doc in visible_docs:
            import html
            doc = html.unescape(doc)
            if contains(doc, anchor) and any(contains(doc, a) for a in aliases):
                return reject("possibly_already_supported")
        assertion = str(value.get("assertion", "")).strip()
        if inp.activity.kind == "nonsearch":
            if not assertion or inp.activity.action.count(assertion) != 1:
                return reject("assertion_not_unique_span")
        return Focus(True, "", probe, target, aliases, anchor, ids, assertion)
    except (ValueError, TypeError, KeyError, AttributeError):
        return reject("invalid_selection_json")


def verify_focus_verdict(raw: str, focus: Focus) -> Focus:
    """Malformed/uncertain semantic review disables only local supervision."""
    try:
        verdict = json.loads(raw.strip())
        if not isinstance(verdict, dict):
            raise ValueError("not a verdict object")
        for criterion in ("supported", "atomic", "grounded", "novel"):
            if type(verdict.get(criterion)) is not bool:
                raise ValueError("incomplete or non-boolean verdict")
            if not verdict[criterion]:
                return Focus(reason="verification_" + criterion)
        return focus
    except (ValueError, TypeError):
        return Focus(reason="invalid_verification_json")


def answer_content_mask(tokenizer, ids, activity, *, diagnostics=None):
    """Final answer content only, aligned to the original sampled token IDs."""
    zeros = [0.0] * len(ids)
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(status="ineligible_answer", masked_tokens=0)
    if not activity.valid or activity.kind != "final":
        return zeros
    text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    matches = list(re.finditer(r"<answer>(.*?)</answer>", text, re.DOTALL))
    if len(matches) != 1 or text.count("<answer>") != 1 or text.count("</answer>") != 1:
        if diagnostics is not None:
            diagnostics["status"] = "ambiguous_answer_span"
        return zeros
    return mask_from_char_spans(tokenizer, ids, text, [matches[0].span(1)], diagnostics)


def token_mask(tokenizer, ids: list[int], activity: StepActivity, focus: Focus, *, diagnostics=None) -> list[float]:
    """Map action spans to original IDs; exclude tokens crossing allowed edges."""
    zeros = [0.0] * len(ids)
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(status="ineligible_focus", masked_tokens=0)
    if not focus.valid or not activity.valid:
        return zeros
    original_text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    stripped = original_text.strip()
    shift = len(original_text) - len(original_text.lstrip())
    spans = [activity.opening_span]
    if activity.kind == "search":
        spans.append(activity.action_span)
    elif activity.kind == "nonsearch":
        start, end = activity.action_span
        body = stripped[start:end]
        if not focus.assertion or body.count(focus.assertion) != 1:
            if diagnostics is not None:
                diagnostics["status"] = "assertion_not_unique"
            return zeros
        pos = start + body.index(focus.assertion)
        spans.append((pos, pos + len(focus.assertion)))
    else:
        return zeros
    return mask_from_char_spans(tokenizer, ids, original_text,
                                [(a + shift, b + shift) for a, b in spans], diagnostics)


def modulate(advantages, logp0, logpK, logpS, k, mask, response_mask,
             lam=0.2, tau=1.0, mode="full", fixed_weight=0.5):
    import torch
    if not 0 <= lam < 1 or tau <= 0 or not math.isfinite(tau):
        raise ValueError("require 0 <= lambda < 1 and finite tau > 0")
    if mode not in {"full", "k_only", "s_only", "fixed", "shuffle_k", "unknown_s", "grpo"}:
        raise ValueError(f"unknown ISA ablation: {mode}")
    with torch.no_grad():
        a, p0, pk, ps = (x.detach() for x in (advantages, logp0, logpK, logpS))
        kval = k.detach()
        if kval.ndim == 1:
            kval = kval[:, None]
        finite = torch.isfinite(p0) & torch.isfinite(pk) & torch.isfinite(ps) & torch.isfinite(kval)
        finite &= (kval >= 0) & (kval <= 1)
        zk = torch.tanh(tau * torch.nan_to_num(pk - p0))
        zs = torch.tanh(tau * torch.nan_to_num(ps - p0))
        weight = torch.nan_to_num(kval).clamp(0, 1)
        if mode == "k_only":
            corr = zk
        elif mode == "s_only":
            corr = zs
        elif mode == "fixed":
            if not 0 <= fixed_weight <= 1:
                raise ValueError("fixed_weight out of bounds")
            corr = fixed_weight * zk + (1 - fixed_weight) * zs
        elif mode == "unknown_s":
            corr = (1 - weight) * zs
        elif mode == "grpo":
            corr = torch.zeros_like(zk)
        else:
            corr = weight * zk + (1 - weight) * zs
        effective = mask * response_mask * finite.to(mask.dtype)
        corr = corr * effective
        if not torch.isfinite(a).all():
            raise ValueError("nonfinite GRPO advantage")
        adjusted = (a + lam * a.abs() * corr) * response_mask
        return adjusted.detach(), {"corr": corr, "zK": zk, "zS": zs, "effective_mask": effective}


def group_advantages(trajectories: list[dict]) -> dict[str, float]:
    """Normalize once per unique rollout, never once per step or padded row."""
    groups = {}
    for t in trajectories:
        if t["id"] in groups.setdefault(t["group_id"], {}):
            raise ValueError("duplicate trajectory id")
        groups[t["group_id"]][t["id"]] = float(t["reward"])
    out = {}
    for members in groups.values():
        # Equal rewards have exactly zero advantage; avoid floating-point
        # mean residuals (e.g. eight rewards of 0.2) creating phantom signal.
        if len(set(members.values())) == 1:
            out.update({key: 0.0 for key in members})
            continue
        n = len(members)
        mean = sum(members.values()) / n
        std = math.sqrt(sum((v - mean) ** 2 for v in members.values()) / (n - 1)) if n > 1 else 0.0
        out.update({key: (value - mean) / (std + 1e-6) for key, value in members.items()})
    return out
