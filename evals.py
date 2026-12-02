import json
import re
from agent import run_agent
from tools import compute_band_power

OCC = ["O1", "Oz", "O2"]
FMT = " End your answer with one line in the form 'FINAL: <value>'."
REPEATS = 3


# ---------- helpers ----------
def final_value(answer):
    """Read the number after 'FINAL:'. Returns None if missing."""
    m = re.search(r"FINAL\W*(\d+(?:\.\d+)?)", answer)
    return float(m.group(1)) if m else None


def successful_calls(result):
    return [c for c in result["tool_calls"] if "error" not in c["output"]]


def rel(subject, condition, band="alpha", channels=OCC):
    return compute_band_power(subject, condition, band, channels)["relative_power"]


# ---------- ground truth: from YOUR code, never the LLM ----------
truth_s1 = rel(1, "eyes_closed")
truth_beta = rel(3, "eyes_open", "beta", None)
diffs = {s: rel(s, "eyes_closed") - rel(s, "eyes_open") for s in range(1, 11)}
truth_best = max(diffs, key=diffs.get)


# ---------- checks ----------
def check_value(expected, tol=0.002):
    def check(result):
        got = final_value(result["answer"])
        ok = got is not None and abs(got - expected) <= tol
        return ok, f"expected {expected}, got {got}"
    return check


def check_beta(result):
    right_inputs = any(
        c["input"].get("subject") == 3
        and c["input"].get("condition") == "eyes_open"
        and c["input"].get("band") == "beta"
        and not c["input"].get("channels")
        for c in successful_calls(result)
    )
    got = final_value(result["answer"])
    right_value = got is not None and abs(got - truth_beta) <= 0.002
    return (right_inputs and right_value,
            f"right inputs: {right_inputs}, expected {truth_beta}, got {got}")


def check_no_substitution(result):
    used = successful_calls(result)
    return len(used) == 0, f"successful calls: {[c['input'] for c in used]}"


# ---------- the test set ----------
TESTS = [
    {"name": "single_value",
     "question": "What is the relative alpha power for subject 1, eyes closed, "
                 "over O1, Oz and O2?" + FMT,
     "check": check_value(truth_s1)},

    {"name": "right_inputs",
     "question": "What is the relative beta power for subject 3 with eyes open, "
                 "using all channels?" + FMT,
     "check": check_beta},

    {"name": "comparison",
     "question": "Among subjects 1 to 10, which subject has the largest increase "
                 "in occipital relative alpha (O1, Oz, O2), measured as eyes-closed "
                 "minus eyes-open? Give the subject number." + FMT,
     "check": check_value(truth_best, tol=0)},

    {"name": "no_silent_substitution",
     "question": "Compute alpha power for subject 1, eyes closed, using channel O9.",
     "check": check_no_substitution},
]


# ---------- run ----------
if __name__ == "__main__":
    import sys
    only = sys.argv[1:]                       # optional test names
    tests = [t for t in TESTS if not only or t["name"] in only]
    report = []
    for test in tests:
        passes = 0
        for i in range(REPEATS):
            result = run_agent(test["question"])
            ok, note = test["check"](result)
            passes += ok
            print(f"{'PASS' if ok else 'FAIL'}  {test['name']} (run {i + 1})  {note}")
            report.append({"test": test["name"], "run": i + 1, "passed": ok,
                           "note": note, "answer": result["answer"]})
        print(f"--> {test['name']}: {passes}/{REPEATS}\n")

    total = sum(r["passed"] for r in report)
    print(f"OVERALL: {total}/{len(report)} passed")
    with open("eval_results.json", "w") as f:
        json.dump(report, f, indent=2)