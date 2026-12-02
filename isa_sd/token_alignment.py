"""Map allowed text spans onto sampled IDs without replacing their tokenization."""

import json


def _byte_alphabet():
    # Inverse of the reversible byte alphabet used by ByteLevel decoders.
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codepoints = visible[:]
    missing = [b for b in range(256) if b not in visible]
    return {chr(c): b for b, c in zip(visible + missing,
                                    codepoints + list(range(256, 256 + len(missing))))}


_BYTE_VALUES = _byte_alphabet()


def _is_byte_level(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend, "decoder", None)
    if decoder is None:
        return False
    try:
        return json.loads(decoder.__getstate__()).get("type") == "ByteLevel"
    except (AttributeError, TypeError, ValueError):
        return False


def mask_from_char_spans(tokenizer, ids, text, spans, diagnostics=None):
    """Return a mask in ORIGINAL ID order; only fully contained tokens qualify.

    Qwen's ByteLevel decoder exposes each sampled token's raw bytes, including
    incomplete UTF-8 fragments. Verify the entire byte stream against the full
    decode, then compare byte ranges. Never decode individual tokens to Unicode.
    Other decoders retain the exact-ID/offset fallback, without guessing offsets.
    """
    info = diagnostics if diagnostics is not None else {}
    info.clear()
    zeros = [0.0] * len(ids)

    def reject(reason):
        info.update(status=reason, masked_tokens=0)
        return zeros

    merged = []
    for a, b in sorted(spans):
        if not 0 <= a <= b <= len(text):
            return reject("invalid_text_span")
        if a == b:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    if not merged:
        return reject("empty_text_spans")

    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())
    if _is_byte_level(tokenizer):
        info["method"] = "original_token_bytes"
        try:
            pieces = tokenizer.convert_ids_to_tokens(list(ids), skip_special_tokens=False)
            if len(pieces) != len(ids):
                return reject("token_piece_count_mismatch")
            added_ids = set(tokenizer.get_added_vocab().values())
            chunks = [piece.encode("utf-8") if int(i) in added_ids else
                      bytes(_BYTE_VALUES[c] for c in piece)
                      for i, piece in zip(ids, pieces)]
            # This also rejects malformed UTF-8 that decode() would replace by U+FFFD.
            if b"".join(chunks) != text.encode("utf-8"):
                return reject("decoded_bytes_mismatch")
            offsets, position = [], 0
            for chunk in chunks:
                offsets.append((position, position + len(chunk)))
                position += len(chunk)
            char_bytes = [0]
            for char in text:
                char_bytes.append(char_bytes[-1] + len(char.encode("utf-8")))
            allowed = [(char_bytes[a], char_bytes[b]) for a, b in merged]
        except (AttributeError, KeyError, TypeError, ValueError, UnicodeError):
            return reject("unavailable_token_bytes")
    else:
        info["method"] = "exact_retokenization"
        try:
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            if list(encoded["input_ids"]) != list(ids):
                return reject("retokenization_mismatch")
            offsets = encoded["offset_mapping"]
            if len(offsets) != len(ids) or any(not 0 <= a <= b <= len(text) for a, b in offsets):
                return reject("invalid_token_offsets")
            allowed = merged
        except (KeyError, TypeError, ValueError, NotImplementedError):
            return reject("unavailable_token_offsets")

    mask = [float(int(i) not in special_ids and end > start and
                  any(a <= start and end <= b for a, b in allowed))
            for i, (start, end) in zip(ids, offsets)]
    crossing = sum(end > start and any(start < b and a < end for a, b in allowed)
                   and not any(a <= start and end <= b for a, b in allowed)
                   for start, end in offsets)
    info.update(status="mapped" if any(mask) else "no_contained_tokens",
                masked_tokens=int(sum(mask)), boundary_tokens_excluded=crossing)
    return mask
