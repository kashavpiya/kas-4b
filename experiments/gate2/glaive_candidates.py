"""Offline audit only. No execution, training, or assumption of human labels."""
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

REV = "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac"
SHA = "e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad"
CALL = re.compile(r"""\{"name":\s*"([a-zA-Z0-9_]+)",\s*"arguments":\s*'(\{.*\})'\}""")
TYPES = {"string": (str,), "integer": (int,), "boolean": (bool,), "number": (int, float)}


def parse(row):
    system = row["system"]
    if system.count("\n{") != 2:
        raise ValueError("not_two_tools")
    user, _, assistant = row["chat"].partition("ASSISTANT:")
    first = assistant.partition("<|endoftext|>")[0].strip()
    if not first.startswith("<functioncall>") or not user.startswith("USER:"):
        raise ValueError("no_immediate_call")
    query = user[5:].strip()
    if not query or "USER:" in query:
        raise ValueError("bad_query")
    match = CALL.fullmatch(first.removeprefix("<functioncall>").strip())
    if not match:
        raise ValueError("unsupported_call_format")
    name, raw = match.groups()
    args = json.loads(raw)
    text = system[system.index("{"):]
    tool1, end = json.JSONDecoder().raw_decode(text)
    tool2 = json.loads(text[end:])
    tools = {t["name"]: t for t in (tool1, tool2)}
    if len(tools) != 2 or name not in tools or len({t["description"].strip().lower() for t in tools.values()}) != 2:
        raise ValueError("ambiguous_or_missing_tool")
    schema = tools[name]["parameters"]
    props = schema["properties"]
    if schema["type"] != "object" or not set(schema.get("required", [])) <= args.keys() <= props.keys():
        raise ValueError("argument_keys")
    for k, v in args.items():
        spec = props[k]
        if type(v) not in TYPES.get(spec["type"], ()) or ("enum" in spec and v not in spec["enum"]):
            raise ValueError("argument_type_or_enum")
    return query, tools, name


def main():
    path = Path("work/external/glaive.json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected Glaive file")
    counts, seen, positions = Counter(), set(), Counter()
    data = json.loads(path.read_bytes())
    with path.with_suffix(".candidates.jsonl").open("w") as out:
        for row in data:
            try:
                query, tools, name = parse(row)
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                counts["malformed"] += 1
                continue
            except ValueError as exc:
                counts[str(exc)] += 1
                continue
            key = hashlib.sha256(" ".join(query.casefold().split()).encode()).hexdigest()
            if key in seen:
                counts["duplicate_query"] += 1
                continue
            seen.add(key)
            names = sorted(tools)
            random.Random(key).shuffle(names)
            positions[names.index(name)] += 1
            counts["candidates"] += 1
            item = dict(id="gl-"+key, group_id=name, source="glaiveai/glaive-function-calling-v2",
                        revision=REV, split="quarantine", domain="tool_selection", skill="tool_selection",
                        label_origin="source_first_call", upstream_rights="Apache-2.0 card, provenance pending",
                        q_type="choice", option_count=2, state={"request": query},
                        questions={"tool": dict(type="choice", instructions="Which tool fits the request?",
                                               criteria={k: k+" - "+tools[k]["description"] for k in names})},
                        expected={"tool": name})
            print(json.dumps(item), file=out)
    report = dict(revision=REV, sha256=SHA, rows=len(data), counts=counts, positions=positions,
                  status="Quarantine only. Requires provenance, semantic review and decontamination.")
    Path("experiments/glaive_audit.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    main()
