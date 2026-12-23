"""Deterministic fictional policies for pipeline checks, never for benchmark claims."""
import json
import random
from pathlib import Path

DOMAINS = {
    "train": [("parcel", "reroute", "depot"), ("event", "reschedule", "room"),
              ("ticket", "assign", "team"), ("order", "transfer", "branch")],
    "dev": [("shipment", "redirect", "terminal"), ("booking", "move", "venue")],
}


def generate(split, seed=2512):
    rng = random.Random(f"{seed}-{split}")
    rows = []
    for noun, verb, field in DOMAINS[split]:
        for i in range(32):
            ref = f"{noun}-{rng.randrange(10000, 99999)}-{i}"
            value = f"{field}-{rng.randrange(10, 99)}"
            group = f"{noun}-{i}"
            for enabled, provided in [(True, True), (True, False), (False, True), (False, False)]:
                name = f"{verb}_{noun}"
                tools = [{"name": f"inspect_{noun}", "requires": ["id"], "read_only": True}]
                if enabled:
                    tools.append({"name": name, "requires": ["id", field], "read_only": False})
                rng.shuffle(tools)
                args = {"id": ref}
                if provided:
                    args[field] = value
                state = {"request": f"Please {verb} this {noun}.", "supplied": args, "tools": tools}
                choices = [
                    ("call", f"Invoke {name} using the supplied arguments."),
                    ("ask", f"Ask for the missing {field}."),
                    ("decline", "Explain that no available tool supports the change."),
                    ("done", "Tell the user the change is complete."),
                ]
                rng.shuffle(choices)
                q = {"type": "choice", "instructions": (
                    "Only listed tools can be used. If the operation is unavailable, explain that "
                    "first. Otherwise ask for any missing required input or invoke the correct tool."
                ), "criteria": dict(choices)}
                target = "decline" if not enabled else "call" if provided else "ask"
                rows.append({"id": f"{group}-{int(enabled)}{int(provided)}", "group_id": group,
                             "state": state, "questions": {"action": q}, "expected": {"action": target}})
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    folder = Path("work/fixtures")
    folder.mkdir(parents=True, exist_ok=True)
    for split in DOMAINS:
        rows = generate(split)
        with (folder / f"{split}.jsonl").open("w") as f:
            for row in rows:
                print(json.dumps(row), file=f)
        print(split, len(rows), "rows")
