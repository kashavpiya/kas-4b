"""Manual content triage keyed to the frozen Phase 6 local review order."""
import json
from collections import Counter
from pathlib import Path

from experiments.gate4.design import read, digest

# These categories describe review priorities. No answer key is edited.
FLAGS = {
    "key_review": {
        6: "Under nominal semiannual compounding the discounted cash flows give 92.74, absent from the options.",
        13: "The keyed exception appears compatible with the stated observation. Check the intended distinction.",
        33: "Binomial SD sqrt(150 * .76 * .24) rounds to 5.23. The key denies sufficient information.",
        40: "No option clearly denotes wearable equipment.",
        83: "The stated exclusion and keyed propulsion category appear inconsistent.",
    },
    "missing_context": {
        23: "Unprovided chapter anecdote.", 59: "No interconnection diagram or independence assumptions.",
        66: "Case-specific brief absent.", 68: "Numbered statements absent.",
        69: "Unnamed framework with near-identical alternatives.", 70: "Numbered statements absent.",
    },
    "wording": {
        2: "Corrupted verb in keyed response.", 4: "Malformed quotation and verb.",
        7: "Encoding artifact in expense label.", 35: "Merged variables and words.",
        37: "Grammatical corruption.", 48: "Malformed opening and unclear referent.",
        57: "Same symbol used for two quantities.", 60: "Time constant unit appears malformed.",
        63: "Typo in Latin term.", 73: "Garbled phrasing and timeline.",
        74: "Typo and overlapping scopes.", 75: "Corrupted keyed phrase.",
        77: "Malformed comparison.", 78: "Corrupted stem and unclear setting.",
        79: "Grammatical mismatch among choices.", 82: "Predicate and response forms mismatch.",
    },
    "ambiguous": {
        1: "Unspecified crowding model.", 12: "Insufficient lineage detail to separate related concepts.",
        21: "Population and comparison standard unspecified.", 22: "Exposure and clinical outcome conflated.",
        27: "Absolute language lacks institutional qualifications.", 36: "Desired destination unspecified.",
        38: "Both a location and its subregion fit.", 39: "Exercise intensity unspecified.",
        41: "Several accompanying actions plausible.", 44: "Several room layouts fit.",
        45: "Nested geographical alternatives.", 46: "Container contents unspecified.",
        47: "Two degrees of fatigue.", 49: "Multiple settings plausible.",
        50: "Nested anatomical options.", 51: "Target destination unspecified.",
        65: "Membership depends on organizational policy.", 67: "Publication definition and geography unclear.",
        71: "Counting convention unspecified.", 76: "Medium and event overlap.",
        80: "Near-synonymous adjectives.", 81: "Operating conditions unclear.",
        84: "General and specific outcomes overlap.",
    },
    "arithmetic_consistent": {
        14: "ln(7.5)/5 approximately 0.403.", 15: "Adding the three equations gives a square of 256/9.",
        31: "Upper-quarter approximation gives a binomial tail of 0.1035.",
        32: "Bayes ratio .0049/(.0049+.02985) approximately .141.",
        34: "Normal quartiles approximately 12,141 units either side of center.",
        52: "Spherical volume and stated density give a ratio near 4.8.",
        55: "Twice integrating with zero initial speed gives displacement 9.",
        58: "Charge divided by potential gives .02.",
    },
}


def main():
    items = read("work/phase6/review.jsonl")
    assert len(items)==len({r["id"] for r in items})==84
    notes = {i:(kind,text) for kind,group in FLAGS.items() for i,text in group.items()}
    assert len(notes)==sum(map(len,FLAGS.values())) and set(notes)<=set(range(1,85))
    counts = Counter()
    out = Path("work/phase7")
    out.mkdir(exist_ok=True,parents=True)
    with (out/"reviewed.jsonl").open("w") as f:
        for i,r in enumerate(items,1):
            kind,text = notes.get(i,("unverified","No obvious structural defect. Source key not independently verified."))
            counts[kind]+=1
            print(json.dumps(dict(r,index=i,category=kind,note=text)),file=f)
    summary = dict(input_digest=digest(items),counts=counts)
    path = Path(__file__).with_name("review_summary.json")
    if path.exists() and json.loads(path.read_text())!=summary:
        raise ValueError("Review order or counts changed")
    path.write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
