"""
STEP 1 - Download a small part of MeDAL and turn it into train / validation / test files.

MeDAL (Wen et al., 2020) is built from PubMed abstracts. In each row, one
abbreviation is at word position LOCATION and LABEL is its correct full form.

What this script does:
  1. Reads N rows from the MeDAL train split, and N rows from the test split.
  2. Cuts a window of 25 words on each side of the abbreviation (the full abstract is too long).
  3. Builds a candidate list for every abbreviation = the meanings seen in our train rows
     (top 8 most common). Only abbreviations with 2+ meanings are kept (= ambiguous).
  4. Writes data/medal_train.csv, data/medal_val.csv, data/medal_test.csv, data/medal_candidates.json

Two ways to get the data:
  A) Hugging Face (default):  python src/step1_prepare_medal.py
  B) Local CSV files (if the Hugging Face loader fails): download train.csv and test.csv
     from Kaggle ("medal-emnlp") or Zenodo, put them in a folder, then
     python src/step1_prepare_medal.py --csv_dir /path/to/folder
"""
import argparse
import collections
import csv
import json
import os
import random

from common import DATA, context_window

random.seed(42)


def norm_label(s):
    return " ".join(str(s).replace("_", " ").lower().split())


def rows_from_hf(split, n):
    from datasets import load_dataset
    ds = load_dataset("McGill-NLP/medal", split=split, streaming=True, trust_remote_code=True)
    ds = ds.shuffle(seed=42, buffer_size=20_000)
    for k, r in enumerate(ds):
        if k >= n:
            break
        loc = r["location"][0] if isinstance(r["location"], list) else r["location"]
        lab = r["label"][0] if isinstance(r["label"], list) else r["label"]
        yield {"abstract_id": str(r.get("abstract_id", "")), "text": r["text"], "location": int(loc), "label": lab}


def rows_from_csv(path, n):
    import pandas as pd
    df = pd.read_csv(path, nrows=n * 3)
    df.columns = [c.lower() for c in df.columns]
    df = df.sample(n=min(n, len(df)), random_state=42)
    for _, r in df.iterrows():
        loc = str(r["location"]).strip("[]").split(",")[0]
        yield {"abstract_id": str(r.get("abstract_id", "")), "text": r["text"], "location": int(loc), "label": r["label"]}


def to_item(r):
    words = str(r["text"]).split()
    if r["location"] >= len(words):
        return None
    abbr = words[r["location"]]
    return {"abstract_id": r["abstract_id"], "abbr": abbr,
            "text": context_window(" ".join(words), abbr), "label": norm_label(r["label"])}


def save(rows, name, cands):
    path = os.path.join(DATA, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["abstract_id", "text", "abbr", "label", "candidates"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "candidates": "|".join(cands[r["abbr"]])})
    print(f"saved {len(rows)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train_pool", type=int, default=60_000, help="rows read from the train split")
    ap.add_argument("--n_test_pool", type=int, default=6_000, help="rows read from the test split")
    ap.add_argument("--n_test", type=int, default=1_000)
    ap.add_argument("--n_val", type=int, default=300)
    ap.add_argument("--csv_dir", default=None)
    args = ap.parse_args()

    if args.csv_dir:
        train_raw = rows_from_csv(os.path.join(args.csv_dir, "train.csv"), args.n_train_pool)
        test_raw = rows_from_csv(os.path.join(args.csv_dir, "test.csv"), args.n_test_pool)
    else:
        train_raw = rows_from_hf("train", args.n_train_pool)
        test_raw = rows_from_hf("test", args.n_test_pool)

    train = [x for x in map(to_item, train_raw) if x]
    test = [x for x in map(to_item, test_raw) if x]
    print(f"read {len(train)} train rows and {len(test)} test rows")

    # candidate meanings per abbreviation, from TRAIN rows only (never look at test labels)
    counts = collections.defaultdict(collections.Counter)
    for r in train:
        counts[r["abbr"]][r["label"]] += 1
    cands = {a: [m for m, _ in c.most_common(8)] for a, c in counts.items() if len(c) >= 2}
    print(f"ambiguous abbreviations kept: {len(cands)}")

    train = [r for r in train if r["abbr"] in cands and r["label"] in cands[r["abbr"]]]
    random.shuffle(train)
    val, train = train[:args.n_val], train[args.n_val:]

    # test: keep rows whose abbreviation we know. If the true meaning is NOT in the
    # candidate list we still keep the row - it will count as wrong (honest scoring).
    test = [r for r in test if r["abbr"] in cands]
    random.shuffle(test)
    test = test[:args.n_test]
    missing = sum(r["label"] not in cands[r["abbr"]] for r in test)
    print(f"test rows whose true meaning is missing from the candidate list: {missing}/{len(test)}")

    save(train, "medal_train.csv", cands)
    save(val, "medal_val.csv", cands)
    save(test, "medal_test.csv", cands)
    with open(os.path.join(DATA, "medal_candidates.json"), "w") as f:
        json.dump(cands, f)


if __name__ == "__main__":
    main()
