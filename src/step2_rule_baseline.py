"""
STEP 2 - Baselines that use NO language model (Task 1).

  1. majority  : always pick the most common meaning of the abbreviation in training data.
                 (For the Indian set: the first meaning in our sense list.)
  2. keywords  : (Indian set) count how many of each meaning's keywords appear in the
                 sentence; pick the meaning with most hits, else fall back to majority.
  3. tfidf     : retrieval. For each meaning, average the TF-IDF vectors of its training
                 sentences. Pick the meaning whose average is most similar to the test sentence.

The assignment says: if a simple baseline wins, say so. These numbers go in the report.
Writes results/task1_<set>_<method>.csv and results/task1_metrics.json (adds rows).
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from common import DATA, RESULTS, load_senses


def add_metrics(name, test_set, df):
    path = os.path.join(RESULTS, "task1_metrics.json")
    allm = json.load(open(path)) if os.path.exists(path) else {}
    acc = float((df["pred"] == df["label"]).mean())
    entry = {"accuracy": round(acc, 4), "n": len(df)}
    if "category" in df:
        entry["by_category"] = {c: round(float((g["pred"] == g["label"]).mean()), 4)
                                for c, g in df.groupby("category")}
    allm.setdefault(test_set, {})[name] = entry
    json.dump(allm, open(path, "w"), indent=1)
    df.to_csv(os.path.join(RESULTS, f"task1_{test_set}_{name}.csv"), index=False)
    print(f"{test_set:8s} {name:22s} accuracy = {acc:.3f}  (n={len(df)})")


def tfidf_predict(train, test):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    vec.fit(pd.concat([train["text"], test["text"]]))  # vocabulary only, no labels used
    centroids = {}
    for (abbr, label), g in train.groupby(["abbr", "label"]):
        centroids[(abbr, label)] = np.asarray(vec.transform(g["text"]).mean(axis=0)).ravel()
    majority = train.groupby("abbr")["label"].agg(lambda s: s.value_counts().index[0]).to_dict()
    preds = []
    for _, r in test.iterrows():
        v = vec.transform([r["text"]]).toarray().ravel()
        best, best_sim = majority.get(r["abbr"], r["candidates"].split("|")[0]), -1
        for cand in r["candidates"].split("|"):
            c = centroids.get((r["abbr"], cand))
            if c is None:
                continue
            sim = float(v @ c / (np.linalg.norm(v) * np.linalg.norm(c) + 1e-9))
            if sim > best_sim:
                best, best_sim = cand, sim
        preds.append(best)
    return preds


def main():
    senses = load_senses()

    # ---------------- Indian set
    ind_train = pd.read_csv(os.path.join(DATA, "indian_abbr_train.csv"))
    ind_test = pd.read_csv(os.path.join(DATA, "indian_abbr_test_clean.csv"))

    t = ind_test.copy()
    t["pred"] = t["abbr"].map(lambda a: senses[a][0]["expansion"])
    add_metrics("rule_majority", "indian", t)

    def keyword_pick(row):
        text = row["text"].lower()
        def has(k):
            return re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", text) is not None
        hits = [(sum(has(k) for k in s["keywords"]), -i, s["expansion"]) for i, s in enumerate(senses[row["abbr"]])]
        best = max(hits)
        return best[2] if best[0] > 0 else senses[row["abbr"]][0]["expansion"]
    t = ind_test.copy()
    t["pred"] = t.apply(keyword_pick, axis=1)
    add_metrics("rule_keywords", "indian", t)

    t = ind_test.copy()
    t["pred"] = tfidf_predict(ind_train, ind_test)
    add_metrics("retrieval_tfidf", "indian", t)

    # ---------------- MeDAL
    if not os.path.exists(os.path.join(DATA, "medal_test_clean.csv")):
        print("MeDAL files not found - run step 1 and 1b first.")
        return
    m_train = pd.read_csv(os.path.join(DATA, "medal_train.csv"))
    m_test = pd.read_csv(os.path.join(DATA, "medal_test_clean.csv"))

    majority = m_train.groupby("abbr")["label"].agg(lambda s: s.value_counts().index[0]).to_dict()
    t = m_test.copy()
    t["pred"] = t["abbr"].map(majority)
    add_metrics("rule_majority", "medal", t)

    t = m_test.copy()
    t["pred"] = tfidf_predict(m_train, m_test)
    add_metrics("retrieval_tfidf", "medal", t)


if __name__ == "__main__":
    main()
