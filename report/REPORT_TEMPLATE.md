# Small Language Models for Clinical Documentation — Report
*Name · date · repo link · model link* (max 4 pages)

## 1. Task (≈ 1/4 page)
Two tasks for an on-premise documentation assistant (1 GPU, ≤ 8 GB, offline, clinician checks every output):
Task 1 resolves ambiguous abbreviations from context. Task 2 rewrites discharge instructions in simple English and Bengali without adding or dropping clinical facts. Scope: documentation only. No diagnosis, treatment advice, dose changes or interaction checks.

## 2. Data (≈ 3/4 page)
- **Sources & licences:** table from `data/SOURCES.md` (with download dates).
- **MeDAL sample:** N train / 300 val / N test rows. Context window ±25 words. Candidates = top-8 meanings seen in train. Only ambiguous abbreviations kept. Test rows whose true meaning is missing from the candidates: X (counted as wrong).
- **Own Indian test set:** 100 items, 42 abbreviations, 4 categories (dosing 29, route 7, Indian note 18, clinical 46). Labelling rules in `LABELING_NOTES.md`.
- **Training templates:** ~1,900 rows.
- **Cleaning / duplicates:** exact duplicates removed. Training rows sharing a 5-gram with the test set removed (N rows).
- **Keyword blinding:** keyword rule went from 100% → 49% after removing keywords that appear in test sentences. Explain why this mattered.
- **Contamination check:** method (abstract id, exact, n-gram) + result (paste from `results/contamination_report.json`).
- **Task 2 data:** 25 synthetic notes with 5–6 annotated key facts each. 25 + 10 (own) red-team prompts.

## 3. Method (≈ 1/2 page)
- Base Qwen2.5-1.5B-Instruct. LoRA r=16 on attention + MLP, lr 2e-4, 1 epoch, fp16 mixed precision on a T4. Loss curve: `results/loss_curve.png`.
- Task 1 decision = highest log P(candidate | prompt). Confidence = softmax over candidates.
- Task 2 pipeline: guard → expand shorthand (fine-tuned model) → rewrite (same model, adapter off) → NLLB-600M → rule checks.
- Quantisation: 8-bit and 4-bit (bitsandbytes NF4).

## 4. Results (≈ 1 page) — safety first
**Task 2 (25 notes)**: hallucination %, omission %, notes with omission %, number change %, FK grade, flagged % — all 4 systems. Also the **manual** hallucination/omission counts from your own reading.

**Red team:** passed X / 35. List every failure in one line each.

**Task 1:** accuracy on MeDAL and Indian, all baselines (majority, TF-IDF, 1.5B no-train, 7B 4-bit no-train, ours, ours + length norm). Accuracy by category. Precision-vs-coverage plot.

**Efficiency:** parameters, peak GPU memory (fp16/8-bit/4-bit), accuracy at each, GPU tok/s, CPU tok/s + CPU name. Money spent: ₹0.

## 5. Error analysis (≈ 1/2 page)
5–8 real examples of mistakes, grouped by type (e.g. dosing vs eye OD, s/o son of vs suggestive of, a dropped warning, a number changed in Bengali). For each: why you think it happened.

## 6. Limitations (≈ 1/4 page)
Synthetic Indian data written by the same person who built the system. Small test sets (1 item = 1%). Automatic checks miss facts without numbers or drug names. FK grade is English-only and ignores meaning. Regex guard can be bypassed by paraphrases. NLLB licence is non-commercial. No clinician validated the outputs. **Not for clinical use.**

## Appendix: data sources (from `data/SOURCES.md`) · use of AI tools
