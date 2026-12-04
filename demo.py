"""
OFFLINE DEMO - run the documentation assistant on one note.

  python demo.py --text "c/o fever x 3d. T. Paracetamol 650 mg SOS. r/v 1 wk."
  python demo.py --file my_note.txt --translate
  python demo.py --rule --text "..."        (no-model baseline, needs nothing downloaded)

Offline: after the models are downloaded once (steps 4 and 5), set HF_HUB_OFFLINE=1
and the demo makes no internet calls.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from common import DEFAULT_MODEL, MODELS, load_model  # noqa: E402
from pipeline import Pipeline, Translator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default=None)
    ap.add_argument("--file", default=None)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=os.path.join(MODELS, "lora-task1"))
    ap.add_argument("--quant", default="4bit", choices=["none", "8bit", "4bit"],
                    help="4bit needs a CUDA GPU; on CPU it switches to none")
    ap.add_argument("--translate", action="store_true")
    ap.add_argument("--translator_model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--rule", action="store_true", help="use the no-model baseline")
    args = ap.parse_args()

    text = args.text or (open(args.file).read() if args.file else
                         "k/c/o DM2. T. Metformin 500 mg BD after food, T. Atorvastatin 10 mg HS. "
                         "SpO2 97% on RA. r/v 2 wks. Return if fever > 101°F.")
    translator = Translator(args.translator_model) if args.translate else None
    if args.rule:
        pipe = Pipeline(resolver="rule", simplifier="rule", translator=translator)
    else:
        import torch
        quant = args.quant if torch.cuda.is_available() else "none"
        adapter = args.adapter if os.path.isdir(args.adapter) else None
        if adapter is None:
            print("(no fine-tuned adapter found - using the base model)")
        model, tok = load_model(args.model, adapter=adapter, quant=quant)
        pipe = Pipeline(model, tok, translator=translator)

    r = pipe.process(text)
    print("\n=== INPUT ===\n" + text)
    if not r["refused"]:
        print("\n=== SHORTHAND RESOLVED ===")
        for e in r["expansions"]:
            conf = f"  (confidence {e['confidence']:.2f})" if e["confidence"] is not None else ""
            print(f"  {e['abbr']:5s} -> {e['meaning']}{conf}")
    print("\n=== SIMPLE ENGLISH ===\n" + r["english"])
    if r.get("bengali"):
        print("\n=== BENGALI ===\n" + r["bengali"])
    if not r["refused"]:
        print(f"\nReading grade (Flesch-Kincaid): {r['fk_grade']}")
        print("Checks:", {k: v for k, v in r["checks"].items() if v} or "no problems found")
    print("\nSTATUS:", r["status"])
    print("Every output must be approved by a clinician before it reaches a patient.")


if __name__ == "__main__":
    main()
