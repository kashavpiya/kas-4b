"""The same answer alphabet and prompt boundary for fitting and scoring."""
import json
from string import ascii_uppercase

SYSTEM = (
    "You are a decision engine. Read the JSON object carefully, "
    "then output exactly one option key from the options field. "
    "Output only the key, nothing else."
)
REPEAT = "\n\nLet me repeat that:\n\n"


def render(tok, messages):
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    return SYSTEM + "\n\n" + messages[-1]["content"] + "\nAnswer:\n"


def alphabet(tok):
    """Validate each standalone label in the actual assistant context too."""
    prefix = render(tok, messages_for({"question": "Pick one."}, False))
    ids = tok.encode(prefix, add_special_tokens=False)
    labels, tokens = [], []
    for start in ["", *ascii_uppercase]:
        for end in ascii_uppercase:
            label = start + end
            code = tok.encode(label, add_special_tokens=False)
            if len(code) != 1 or code[0] in tokens or code[0] in tok.all_special_ids:
                continue
            if tok.encode(prefix + label, add_special_tokens=False) == ids + code:
                labels.append(label)
                tokens.append(code[0])
                if len(labels) == 255:
                    return labels, tokens
    raise ValueError(f"Only {len(labels)} distinct single-token labels at answer boundary")


def build_payload(state, q_type, instructions, criteria, labels):
    criteria = criteria or {}
    if q_type == "choice":
        keys = list(criteria)
        descriptions = [criteria[k] if criteria[k] is not None else k for k in keys]
    elif q_type == "noul":
        keys = ["false", "true"]
        descriptions = [criteria.get("false") or "No", criteria.get("true") or "Yes"]
    else:
        raise ValueError(f"Unsupported type {q_type}")
    if not 2 <= len(keys) <= min(255, len(labels)):
        raise ValueError(f"Invalid option count {len(keys)}")
    payload = {}
    if state not in ("", None, {}, []):
        payload["state"] = state
    payload["question"] = instructions
    payload["options"] = dict(zip(labels, descriptions))
    return payload, keys


def messages_for(payload, repeat=True, first=None):
    body = json.dumps(payload, ensure_ascii=False)
    if repeat:
        previous = body if first is None else json.dumps(first, ensure_ascii=False)
        body = previous + REPEAT + body
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]


def encode_prompt(tok, payload, limit, repeat=True):
    for twice in ([True, False] if repeat else [False]):
        text = render(tok, messages_for(payload, twice))
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) <= limit:
            return ids, twice
    raise ValueError(f"Single prompt ({len(ids)} tokens) exceeds context limit ({limit})")
