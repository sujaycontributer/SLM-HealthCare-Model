"""
STEP 8 - Measure size, memory and speed, and what quantisation costs in accuracy.

For the merged fine-tuned model (models/merged-task1) at fp16, 8-bit and 4-bit:
  - peak GPU memory while running Task 1 on the test sets   (must be <= 8 GB)
  - Task 1 accuracy (to see the quality cost of quantisation)
  - generation speed on GPU (tokens per second)
Then on CPU (float32): generation speed in tokens per second + the CPU name.

  python src/step8_efficiency.py
  python src/step8_efficiency.py --skip_gpu      (CPU numbers only)
Writes results/efficiency.json
"""
import argparse
import json
import os
import platform
import time

import pandas as pd
import torch

from common import DATA, MODELS, RESULTS, load_model, score_candidates

PROMPT = "Rewrite in simple English: Tab. Metformin 500 mg BD after food. r/v 2 wks with FBS."


def gen_speed(model, tok, n_tokens=64):
    ids = tok(PROMPT, return_tensors="pt").to(next(model.parameters()).device)
    model.generate(**ids, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)  # warm-up
    t0 = time.time()
    out = model.generate(**ids, max_new_tokens=n_tokens, min_new_tokens=n_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    made = out.shape[1] - ids["input_ids"].shape[1]
    return round(made / (time.time() - t0), 2)


def accuracy(model, tok, df):
    items = [{"text": r["text"], "abbr": r["abbr"], "candidates": r["candidates"].split("|")} for _, r in df.iterrows()]
    res = score_candidates(model, tok, items, batch_size=8, show_progress=False)
    return round(sum(p["pred"] == l for p, l in zip(res, df["label"])) / len(df), 4)


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(MODELS, "merged-task1"))
    ap.add_argument("--n_medal", type=int, default=300)
    ap.add_argument("--skip_gpu", action="store_true")
    args = ap.parse_args()

    ind = pd.read_csv(os.path.join(DATA, "indian_abbr_test_clean.csv"))
    mpath = os.path.join(DATA, "medal_test_clean.csv")
    medal = pd.read_csv(mpath).head(args.n_medal) if os.path.exists(mpath) else None

    report = {"model": args.model, "runs": []}
    if torch.cuda.is_available() and not args.skip_gpu:
        report["gpu"] = torch.cuda.get_device_name(0)
        for quant in ["none", "8bit", "4bit"]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model, tok = load_model(args.model, quant=quant)
            row = {"precision": "fp16" if quant == "none" else quant,
                   "parameters_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
                   "acc_indian": accuracy(model, tok, ind)}
            if medal is not None:
                row["acc_medal_first_%d" % len(medal)] = accuracy(model, tok, medal)
            row["gpu_tokens_per_sec"] = gen_speed(model, tok)
            row["peak_gpu_memory_GB"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)
            row["fits_8GB"] = row["peak_gpu_memory_GB"] <= 8
            print(row)
            report["runs"].append(row)
            del model
    # CPU speed
    model, tok = load_model(args.model, device="cpu")
    report["cpu"] = {"cpu_name": cpu_name(), "cores": os.cpu_count(), "precision": "fp32",
                     "cpu_tokens_per_sec": gen_speed(model, tok, n_tokens=32)}
    print(report["cpu"])
    json.dump(report, open(os.path.join(RESULTS, "efficiency.json"), "w"), indent=1)
    print("saved results/efficiency.json")


if __name__ == "__main__":
    main()
