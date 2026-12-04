"""
STEP 4 - Fine-tune the small model on Task 1 with LoRA.

LoRA in one line: we freeze the original model and train small extra
matrices (an "adapter", ~1% of the size). Fast, cheap, fits on a free GPU.

Training data:  MeDAL train rows (default 8,000) + our Indian template rows (~1,900).
Validation:     MeDAL validation rows (300) - only used to draw the loss curve.
Each example:   prompt  ->  correct full form + end token.
                We only compute the loss on the answer part (prompt tokens are masked with -100).

Outputs:
  models/lora-task1/              the adapter (small, upload this to Hugging Face)
  models/merged-task1/            base + adapter merged into one model (for quantisation tests)
  results/train_log.csv           loss numbers
  results/loss_curve.png          the loss curve for the report

Run:  python src/step4_finetune_lora.py                (about 15-25 min on a free T4 for 1.5B)
      python src/step4_finetune_lora.py --n_medal 2000 (quick test)
"""
import argparse
import os
import random

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from common import DATA, DEFAULT_MODEL, MODELS, RESULTS, load_model, task1_prompt

random.seed(42)


class Task1Dataset(torch.utils.data.Dataset):
    def __init__(self, df, tok, max_len=256):
        self.rows = []
        for _, r in df.iterrows():
            p = tok(task1_prompt(tok, r["text"], r["abbr"]), add_special_tokens=False)["input_ids"]
            a = tok(r["label"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            p = p[-(max_len - len(a)):]  # if too long, cut the start of the prompt
            self.rows.append({"input_ids": p + a, "attention_mask": [1] * (len(p) + len(a)),
                              "labels": [-100] * len(p) + a})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def plot_loss(log_csv, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    log = pd.read_csv(log_csv)
    plt.figure(figsize=(6, 4))
    tr = log.dropna(subset=["loss"]) if "loss" in log else log.iloc[0:0]
    ev = log.dropna(subset=["eval_loss"]) if "eval_loss" in log else log.iloc[0:0]
    plt.plot(tr["step"], tr["loss"], label="train loss")
    if len(ev):
        plt.plot(ev["step"], ev["eval_loss"], "o-", label="validation loss")
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.title("LoRA fine-tuning (Task 1)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=120)
    print(f"saved {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n_medal", type=int, default=8000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--no_indian", action="store_true", help="train on MeDAL only (ablation)")
    ap.add_argument("--out", default=os.path.join(MODELS, "lora-task1"))
    args = ap.parse_args()

    # ---- data
    parts = []
    medal_path = os.path.join(DATA, "medal_train.csv")
    if os.path.exists(medal_path):
        m = pd.read_csv(medal_path)
        parts.append(m.sample(n=min(args.n_medal, len(m)), random_state=42)[["text", "abbr", "label"]])
    else:
        print("WARNING: no MeDAL training file - training on the Indian template data only.")
    if not args.no_indian:
        parts.append(pd.read_csv(os.path.join(DATA, "indian_abbr_train.csv"))[["text", "abbr", "label"]])
    train_df = pd.concat(parts).sample(frac=1, random_state=42)
    val_path = os.path.join(DATA, "medal_val.csv")
    val_df = pd.read_csv(val_path) if os.path.exists(val_path) else train_df.head(100)
    print(f"training examples: {len(train_df)} | validation examples: {len(val_df)}")

    # ---- model + LoRA
    model, tok = load_model(args.model, for_training=True)
    model.train()
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_ds, val_ds = Task1Dataset(train_df, tok), Task1Dataset(val_df, tok)
    use_cuda = torch.cuda.is_available()
    steps_per_epoch = max(1, len(train_ds) // (args.batch_size * args.grad_accum))
    targs = TrainingArguments(
        output_dir=os.path.join(MODELS, "_checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, int(0.03 * steps_per_epoch * args.epochs)),  # 3% warm-up
        logging_steps=max(1, steps_per_epoch // 40),
        eval_strategy="steps",
        eval_steps=max(1, steps_per_epoch // 6),
        save_strategy="no",
        fp16=use_cuda,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()

    # ---- save adapter, logs, loss curve
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    log_csv = os.path.join(RESULTS, "train_log.csv")
    pd.DataFrame(trainer.state.log_history).to_csv(log_csv, index=False)
    plot_loss(log_csv, os.path.join(RESULTS, "loss_curve.png"))
    print(f"adapter saved to {args.out}")

    # ---- merge adapter into the base model (used by step 8 for 8-bit / 4-bit tests)
    merged = model.merge_and_unload()
    merged = merged.to(torch.float16)
    merged_dir = os.path.join(MODELS, "merged-task1")
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    print(f"merged model saved to {merged_dir}")


if __name__ == "__main__":
    main()
