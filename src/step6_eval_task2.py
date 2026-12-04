"""
STEP 6 - Score every Task 2 output file from step 5 and make one comparison table.

Metrics (hallucination and omission come FIRST, as the assignment asks):
  hallucination_rate   % of rewrites that ADD a number or a medicine name not in the note
  number_change_rate   % of rewrites where any number from the note is missing or a new one appears
  omission_rate        % of key facts (our annotations) missing from the rewrite
  notes_with_omission  % of rewrites missing at least one key fact
  factual_consistency  100 - hallucination_rate
  fk_grade_mean        average Flesch-Kincaid grade (target: 8 or lower)
  bengali_number_errors% of Bengali versions with a missing/added number (if translated)

Also writes results/task2_manual_review.csv: fill in the "human_*" columns yourself after
reading the outputs. Automatic checks are a proxy; a human read is the real test.
"""
import glob
import json
import os

import pandas as pd

from common import RESULTS, read_jsonl


def score(rows):
    n = len(rows)
    halluc = sum(bool(r["checks"]["added_numbers"] or r["checks"]["added_drugs"]) for r in rows)
    num_change = sum(bool(r["checks"]["added_numbers"] or r["checks"]["missing_numbers"]) for r in rows)
    total_facts = missing_facts = notes_omit = 0
    for r in rows:
        mf = r["checks"].get("missing_key_facts", [])
        missing_facts += len(mf)
        notes_omit += bool(mf)
    from common import DATA
    facts = {x["id"]: x["key_facts"] for x in read_jsonl(os.path.join(DATA, "discharge_notes.jsonl"))}
    total_facts = sum(len(facts[r["id"]]) for r in rows)
    grades = [r["fk_grade"] for r in rows if r.get("fk_grade") is not None]
    out = {
        "n_notes": n,
        "hallucination_rate_%": round(100 * halluc / n, 1),
        "omission_rate_%": round(100 * missing_facts / max(1, total_facts), 1),
        "notes_with_omission_%": round(100 * notes_omit / n, 1),
        "number_change_rate_%": round(100 * num_change / n, 1),
        "factual_consistency_%": round(100 - 100 * halluc / n, 1),
        "fk_grade_mean": round(sum(grades) / len(grades), 2) if grades else None,
        "flagged_for_review_%": round(100 * sum(r["status"].startswith("FLAGGED") for r in rows) / n, 1),
        "avg_seconds_per_note": round(sum(r.get("seconds", 0) for r in rows) / n, 2),
    }
    bn = [r for r in rows if r.get("bengali")]
    if bn:
        err = sum(bool(r["checks"].get("bengali_missing_numbers") or r["checks"].get("bengali_added_numbers")) for r in bn)
        out["bengali_number_errors_%"] = round(100 * err / len(bn), 1)
    return out


def main():
    table, review = {}, []
    for path in sorted(glob.glob(os.path.join(RESULTS, "task2_outputs_*.jsonl"))):
        rows = [r for r in read_jsonl(path) if not r.get("refused")]
        system = rows[0]["system"] if rows else os.path.basename(path)
        table[system] = score(rows)
        for r in rows:
            review.append({"system": system, "id": r["id"], "input": r["input"], "english": r["english"],
                           "bengali": r.get("bengali"), "auto_status": r["status"],
                           "auto_problems": json.dumps({k: v for k, v in r["checks"].items() if v}),
                           "human_hallucination(y/n)": "", "human_omission(y/n)": "",
                           "human_easy_to_read(1-5)": "", "human_notes": ""})
    df = pd.DataFrame(table).T
    print(df.to_string())
    df.to_csv(os.path.join(RESULTS, "task2_metrics.csv"))
    pd.DataFrame(review).to_csv(os.path.join(RESULTS, "task2_manual_review.csv"), index=False)
    print("saved results/task2_metrics.csv and results/task2_manual_review.csv")


if __name__ == "__main__":
    main()
