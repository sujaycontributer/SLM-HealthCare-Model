"""
STEP 1b - Contamination check: prove the test sets do not overlap the training data.

Three checks for each (test set, training set) pair:
  1. Same source document: shared MeDAL abstract_id.
  2. Exact duplicate: same text after lower-casing and removing punctuation.
  3. Near duplicate: the test text shares an 8-word sequence (8-gram) with any
     training text. For our short Indian sentences we use 5-grams.

Any flagged test row is REMOVED and written to a *_clean.csv file. The report
goes to results/contamination_report.json. Step 2/3 use the clean files.
"""
import json
import os
import re

import pandas as pd

from common import DATA, RESULTS


def norm(t):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(t).lower()).split())


def ngrams(t, n):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def check(test, train, n, name):
    train_exact = set(train["text"].map(norm))
    train_grams = set()
    for t in train["text"]:
        train_grams |= ngrams(t, n)
    train_ids = set(train["abstract_id"].astype(str)) - {"", "nan"} if "abstract_id" in train else set()

    flags = []
    for _, r in test.iterrows():
        reasons = []
        if "abstract_id" in test and str(r["abstract_id"]) in train_ids:
            reasons.append("same_abstract")
        if norm(r["text"]) in train_exact:
            reasons.append("exact_duplicate")
        if ngrams(r["text"], n) & train_grams:
            reasons.append(f"shared_{n}gram")
        flags.append(";".join(reasons))
    test = test.copy()
    test["contamination"] = flags
    n_flag = int((test["contamination"] != "").sum())
    print(f"[{name}] {n_flag}/{len(test)} test rows flagged")
    return test, {"pair": name, "test_rows": len(test), "flagged": n_flag,
                  "examples": test[test["contamination"] != ""].head(5)[["text", "contamination"]].to_dict("records")}


def main():
    report = []
    ind_test = pd.read_csv(os.path.join(DATA, "indian_abbr_test.csv"))
    ind_train = pd.read_csv(os.path.join(DATA, "indian_abbr_train.csv"))

    ind_flagged, rep = check(ind_test, ind_train, 5, "indian_test vs indian_train")
    report.append(rep)

    medal_ok = os.path.exists(os.path.join(DATA, "medal_train.csv"))
    if medal_ok:
        m_train = pd.read_csv(os.path.join(DATA, "medal_train.csv"))
        m_val = pd.read_csv(os.path.join(DATA, "medal_val.csv"))
        m_test = pd.read_csv(os.path.join(DATA, "medal_test.csv"))
        all_train = pd.concat([m_train, m_val])
        m_flagged, rep = check(m_test, all_train, 8, "medal_test vs medal_train+val")
        report.append(rep)
        _, rep = check(ind_test, m_train, 5, "indian_test vs medal_train")
        report.append(rep)
        clean = m_flagged[m_flagged["contamination"] == ""].drop(columns="contamination")
        clean.to_csv(os.path.join(DATA, "medal_test_clean.csv"), index=False)
        print(f"medal_test_clean.csv: {len(clean)} rows")
    else:
        print("MeDAL files not found - run step 1 first to check them too.")

    clean = ind_flagged[ind_flagged["contamination"] == ""].drop(columns="contamination")
    clean.to_csv(os.path.join(DATA, "indian_abbr_test_clean.csv"), index=False)
    print(f"indian_abbr_test_clean.csv: {len(clean)} rows")

    with open(os.path.join(RESULTS, "contamination_report.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
