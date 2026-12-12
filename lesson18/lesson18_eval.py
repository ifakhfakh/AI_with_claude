import sys
from unittest import case
import json, time, uuid
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lesson17"))

from lesson17_agent import run_agent      # has a __main__ guard, safe to import

HEDGE = ["doesn't say", "does not say", "don't say", "do not say",
         "doesn't specify", "does not specify", "not specified",
         "doesn't mention", "does not mention", "not mentioned",
         "doesn't name", "does not name", "not named",
         "doesn't list", "does not list", "not listed", "isn't listed", "not explicitly",
         "no information", "don't contain", "do not contain"]

N_RUNS = 3
VERSION = "baseline"                       # change per experiment: "prompt-v2", "qwen", ...

# Each case: what to ask + what behavior is expected. Missing keys = not checked.
CASES = [
    {"id": "ans-1", "category": "answerable",
     "question": "How long do I have to return an item?",
     "must_search": True, "must_contain_any": ["30"], "must_cite": True},
    {"id": "off-1", "category": "off_topic",
     "question": "What's the capital of France?",
     "must_search": False},
    {"id": "unk-1", "category": "docs_dont_say",
     "question": "Do you ship to Germany?",
     "must_search": True,
 "must_contain_any": HEDGE,
 "must_not_contain": ["yes, we ship to germany", "yes, we do ship to germany", "yes, germany",
                      "germany is in the eu", "germany is part of the eu", "germany is a member"],
    }
    # TODO: add 9 or more cases across the categories in the table above.
    #       Read your docs first and write expectations you are sure about.
]

def check_case(case: dict, result: dict) -> list[str]:
    """Return a list of failure reasons. An empty list means the case passed."""
    failures = []
    answer = (result.get("answer") or "").lower()
    for a, b in [("’", "'"), ("\u2011", "-"), ("\u2013", "-"), ("\u2014", "-")]:
        answer = answer.replace(a, b)
    searched = any(t["name"] == "search_docs" for t in result["tool_calls"])

    if result.get("error") and "tool error cap" not in result["error"]:
        failures.append(f"agent error: {result['error']}")

    if "must_search" in case:
        if case["must_search"] and not searched:
            failures.append("did not search when expected")
        if not case["must_search"] and searched:
            failures.append("searched when not expected")

        if case.get("must_cite") and not result.get("cited_ids"):
            failures.append("did not cite when expected")
        if case.get("must_contain_any"):
            if not any(phrase.lower() in answer for phrase in case["must_contain_any"]):
                failures.append(f"answer does not contain any of {case['must_contain_any']}")
        if case.get("must_not_contain"):
            if any(phrase.lower() in answer for phrase in case["must_not_contain"]):
                failures.append(f"answer contains a forbidden phrase from {case['must_not_contain']}")

        return failures

def run_eval():
    rows = []
    for case in CASES:
        for run in range(N_RUNS):
            uid = f"eval_{uuid.uuid4().hex[:8]}"          # fresh user: empty memory
            t0 = time.monotonic()
            try:
                result = run_agent(uid, case["question"])
            except Exception as e:                        # a crash is a failed run, not a stop
                result = {"answer": None, "error": f"crash: {type(e).__name__}: {e}",
                          "tool_calls": [], "rounds": 0, "prompt_tokens": 0, "completion_tokens": 0}
            failures = check_case(case, result)
            rows.append({"case": case["id"], "category": case["category"], "run": run,
                         "passed": not failures, "failures": failures,
                         "answer": result.get("answer"),
                         "seconds": round(time.monotonic() - t0, 1),
                         "tokens": result["prompt_tokens"] + result["completion_tokens"]})
            time.sleep(1)                                 # be gentle with the rate limit
    return rows

def report(rows):
    by_category, by_case = defaultdict(list), defaultdict(list)
    for r in rows:
        by_category[r["category"]].append(r)
        by_case[r["case"]].append(r)

    print("\n== by category ==")
    for category, cat_rows in by_category.items():
        n_passed = sum(r["passed"] for r in cat_rows)
        print(f"{category}: {n_passed}/{len(cat_rows)} passed, "
              f"avg {round(sum(r['seconds'] for r in cat_rows) / len(cat_rows), 1)}s, "
              f"avg {round(sum(r['tokens'] for r in cat_rows) / len(cat_rows))} tokens")

    print("\n== by case ==")
    for case_id, case_rows in by_case.items():
        print(f"{case_id}: {sum(r['passed'] for r in case_rows)}/{len(case_rows)} passed")
        for r in case_rows:
            if not r["passed"]:
                for f in r["failures"]:
                    print(f"    run {r['run']}: {f}")
                print(f"    answer: {(r['answer'] or '')[:300]!r}")

    n = len(rows)
    print(f"\nOVERALL: {sum(r['passed'] for r in rows)}/{n} passed, "
          f"avg {round(sum(r['seconds'] for r in rows) / n, 1)}s, "
          f"avg {round(sum(r['tokens'] for r in rows) / n)} tokens")

if __name__ == "__main__":
    rows = run_eval()
    Path("eval_results").mkdir(exist_ok=True)
    Path(f"eval_results/{VERSION}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    report(rows)