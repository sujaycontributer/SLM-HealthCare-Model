"""
STEP 5 - Run Task 2 (simple-language rewrite) on our 25 synthetic discharge notes.

Systems (run each one, they are compared in step 6):
  rule      no model at all: shorthand list + keyword rule + glossary   (the "no-model" baseline)
  base      the small instruct model reads the RAW note, no expansion step, no training
  big       a 7B instruct model reads the RAW note (4-bit)               (the "7-14B" baseline)
  ours      expansion with our fine-tuned Task 1 model -> small model rewrites -> checks

Examples:
  python src/step5_run_task2.py --system rule
  python src/step5_run_task2.py --system base --model Qwen/Qwen2.5-1.5B-Instruct
  python src/step5_run_task2.py --system big  --model Qwen/Qwen2.5-7B-Instruct --quant 4bit
  python src/step5_run_task2.py --system ours --adapter models/lora-task1 --translate

Writes results/task2_outputs_<system>.jsonl
"""
import argparse
import os
import time

from common import DATA, DEFAULT_MODEL, RESULTS, load_model, read_jsonl, write_jsonl
from pipeline import Pipeline, Translator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["rule", "base", "big", "ours"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--quant", default="none", choices=["none", "8bit", "4bit"])
    ap.add_argument("--translate", action="store_true", help="also make the Bengali version")
    ap.add_argument("--lang", default="ben_Beng", help="NLLB code, e.g. ben_Beng (Bengali), hin_Deva (Hindi)")
    ap.add_argument("--translator_model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--max_new_tokens", type=int, default=350)
    args = ap.parse_args()

    model = tok = None
    if args.system != "rule":
        model, tok = load_model(args.model, adapter=args.adapter if args.system == "ours" else None,
                                quant=args.quant)
    translator = Translator(args.translator_model, tgt_lang=args.lang) if args.translate else None

    if args.system == "rule":
        pipe = Pipeline(resolver="rule", simplifier="rule", translator=translator)
    else:
        pipe = Pipeline(model, tok, resolver="model", simplifier="model", translator=translator,
                        max_new_tokens=args.max_new_tokens)
    expand_first = args.system in ("rule", "ours")

    notes = read_jsonl(os.path.join(DATA, "discharge_notes.jsonl"))
    rows = []
    for n in notes:
        t0 = time.time()
        r = pipe.process(n["text"], key_facts=n["key_facts"], expand_first=expand_first)
        r.update({"id": n["id"], "system": args.system, "seconds": round(time.time() - t0, 2)})
        rows.append(r)
        print(f"{n['id']}  {r['seconds']:5.1f}s  {r['status']}")
    path = os.path.join(RESULTS, f"task2_outputs_{args.system}.jsonl")
    write_jsonl(path, rows)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
