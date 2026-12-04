"""
Shared helpers used by many steps:
  - loading data files
  - finding an abbreviation in text
  - building the Task 1 prompt
  - loading a model (normal / 8-bit / 4-bit, with or without a LoRA adapter)
  - scoring candidate meanings with a language model (Task 1)
"""
import json
import math
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
for d in (RESULTS, MODELS):
    os.makedirs(d, exist_ok=True)

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

SYSTEM_TASK1 = "You are a careful clinical documentation assistant. You expand medical abbreviations."


# ---------------------------------------------------------------- data helpers
def load_senses():
    with open(os.path.join(DATA, "abbr_senses.json")) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def abbr_regex(abbr):
    """Match the abbreviation as a whole token (not inside another word)."""
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(abbr) + r"(?![A-Za-z0-9])")


def context_window(text, abbr, n_words=25):
    """MeDAL texts are long abstracts. Keep only ~25 words on each side of the abbreviation."""
    m = abbr_regex(abbr).search(text)
    if not m:
        return " ".join(text.split()[: 2 * n_words])
    left = text[: m.start()].split()[-n_words:]
    right = text[m.end():].split()[:n_words]
    return " ".join(left + [abbr] + right)


# ---------------------------------------------------------------- prompt
def task1_prompt(tokenizer, text, abbr):
    """The prompt string, ready for the answer to be written right after it."""
    user = (f"Sentence: {text}\n"
            f"What does the abbreviation \"{abbr}\" mean in this sentence? Reply with the full form only.")
    if getattr(tokenizer, "chat_template", None):
        msgs = [{"role": "system", "content": SYSTEM_TASK1}, {"role": "user", "content": user}]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{SYSTEM_TASK1}\n\n{user}\nAnswer: "


def end_token_id(tokenizer):
    return tokenizer.eos_token_id


# ---------------------------------------------------------------- model loading
def load_model(name_or_path=DEFAULT_MODEL, adapter=None, quant="none", device=None, for_training=False):
    """
    quant: "none" | "8bit" | "4bit".  8/4-bit need a CUDA GPU (bitsandbytes).
    adapter: path to a LoRA adapter folder (from step 4), or None.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {}
    if quant in ("8bit", "4bit"):
        from transformers import BitsAndBytesConfig
        if quant == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        kwargs["device_map"] = {"": 0}
    else:
        # Training: float32 weights + fp16 mixed precision is the safest choice on a free T4 GPU.
        # Inference on GPU: float16 is faster and half the memory. CPU: float32.
        kwargs["dtype"] = torch.float32 if (for_training or device == "cpu") else torch.float16

    model = AutoModelForCausalLM.from_pretrained(name_or_path, **kwargs)
    if quant == "none":
        model.to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tok


# ---------------------------------------------------------------- Task 1 scoring
def score_candidates(model, tok, items, batch_size=16, show_progress=True, length_norm=False):
    """
    items: list of dicts with "text", "abbr", "candidates" (list of strings).
    For every candidate we compute log P(candidate + end-of-answer | prompt).
    The highest one is the prediction. A softmax over the candidates gives a
    confidence between 0 and 1 (used for the precision-vs-coverage curve).
    length_norm=True divides each score by the number of answer tokens. Plain sums
    favour short answers (fewer tokens = fewer chances to lose probability);
    try both and report which works better.
    Returns: list of dicts {"pred", "confidence", "scores"}.
    """
    import torch

    device = next(model.parameters()).device
    eos = end_token_id(tok)
    pairs = []  # (item_index, candidate_index, input_ids, answer_start)
    for i, it in enumerate(items):
        p_ids = tok(task1_prompt(tok, it["text"], it["abbr"]), add_special_tokens=False)["input_ids"]
        for j, cand in enumerate(it["candidates"]):
            a_ids = tok(cand, add_special_tokens=False)["input_ids"] + [eos]
            pairs.append((i, j, p_ids + a_ids, len(p_ids)))

    pairs.sort(key=lambda p: len(p[2]))  # similar lengths together = less padding
    scores = [[None] * len(it["candidates"]) for it in items]
    n_batches = math.ceil(len(pairs) / batch_size)
    for b in range(n_batches):
        batch = pairs[b * batch_size:(b + 1) * batch_size]
        max_len = max(len(p[2]) for p in batch)
        ids = torch.full((len(batch), max_len), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(batch), max_len), dtype=torch.long)
        for k, (_, _, seq, _) in enumerate(batch):
            ids[k, :len(seq)] = torch.tensor(seq)
            att[k, :len(seq)] = 1
        ids, att = ids.to(device), att.to(device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=att).logits.float()
        logprobs = torch.log_softmax(logits[:, :-1], dim=-1)   # position t predicts token t+1
        targets = ids[:, 1:]
        tok_lp = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        for k, (i, j, seq, start) in enumerate(batch):
            # answer tokens are seq[start:], predicted at positions start-1 .. len-2
            s = tok_lp[k, start - 1:len(seq) - 1].sum().item()
            scores[i][j] = s / (len(seq) - start) if length_norm else s
        if show_progress and (b % 20 == 0 or b == n_batches - 1):
            print(f"  scored batch {b + 1}/{n_batches}", flush=True)

    out = []
    for it, sc in zip(items, scores):
        m = max(sc)
        exps = [math.exp(s - m) for s in sc]
        probs = [e / sum(exps) for e in exps]
        best = max(range(len(sc)), key=lambda j: sc[j])
        out.append({"pred": it["candidates"][best], "confidence": probs[best], "scores": sc})
    return out


def precision_coverage(correct, confidence):
    """Sort by confidence. For each coverage level, how accurate are the answers we keep?"""
    order = sorted(range(len(correct)), key=lambda i: -confidence[i])
    rows = []
    for pct in range(10, 101, 10):
        k = max(1, round(len(order) * pct / 100))
        kept = order[:k]
        rows.append({"coverage_pct": pct, "precision": sum(correct[i] for i in kept) / k,
                     "confidence_threshold": confidence[kept[-1]]})
    return rows
