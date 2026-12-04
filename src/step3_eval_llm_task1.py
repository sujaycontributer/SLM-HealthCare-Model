"""
STEP 3 - Evaluate a language model on Task 1 (both test sets).

Use it three times:
  a) base small model, no training:
       python src/step3_eval_llm_task1.py --model Qwen/Qwen2.5-1.5B-Instruct --tag base_1.5b
  b) big open model, no training (4-bit so it fits on a free T4):
       python src/step3_eval_llm_task1.py --model Qwen/Qwen2.5-7B-Instruct --quant 4bit --tag base_7b_4bit
  c) our fine-tuned model (after step 4):
       python src/step3_eval_llm_task1.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter models/lora-task1 --tag finetuned_1.5b

How it decides: for each candidate meaning, the model gives the probability of
writing exactly that meaning. We pick the most likely one (see common.score_candidates).
We also save a confidence score and a precision-vs-coverage table: if we only answer
when confident and send the rest to a human, how accurate are the answers we give?
"""
import argparse
import json
import os
import time

import pandas as pd

from common import DATA, DEFAULT_MODEL, RESULTS, load_model, precision_coverage, score_candidates
from step2_rule_baseline import add_metrics


def run(model, tok, df, name, tag, batch_size, length_norm=False):
    items = [{"text": r["text"], "abbr": r["abbr"], "candidates": r["candidates"].split("|")} for _, r in df.iterrows()]
    t0 = time.time()
    res = score_candidates(model, tok, items, batch_size=batch_size, length_norm=length_norm)
    secs = time.time() - t0
    df = df.copy()
    df["pred"] = [r["pred"] for r in res]
    df["confidence"] = [round(r["confidence"], 4) for r in res]
    add_metrics(tag, name, df)
    correct = (df["pred"] == df["label"]).tolist()
    curve = precision_coverage(correct, df["confidence"].tolist())
    pd.DataFrame(curve).to_csv(os.path.join(RESULTS, f"precision_coverage_{name}_{tag}.csv"), index=False)
    print(f"  {len(df)} items in {secs:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--quant", default="none", choices=["none", "8bit", "4bit"])
    ap.add_argument("--tag", required=True, help="a short name for this run, e.g. base_1.5b")
    ap.add_argument("--limit", type=int, default=None, help="only use the first N test rows (faster)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--length_norm", action="store_true", help="average instead of sum of token log-probs")
    args = ap.parse_args()

    model, tok = load_model(args.model, adapter=args.adapter, quant=args.quant)

    ind = pd.read_csv(os.path.join(DATA, "indian_abbr_test_clean.csv"))
    run(model, tok, ind, "indian", args.tag, args.batch_size, args.length_norm)

    medal_path = os.path.join(DATA, "medal_test_clean.csv")
    if os.path.exists(medal_path):
        medal = pd.read_csv(medal_path)
        if args.limit:
            medal = medal.head(args.limit)
        run(model, tok, medal, "medal", args.tag, args.batch_size, args.length_norm)

    print(json.dumps(json.load(open(os.path.join(RESULTS, "task1_metrics.json"))), indent=1))


if __name__ == "__main__":
    main()
