# Data and model sources (appendix for the report)

Fill in the **download date** column on the day you run the notebook.

| Source | What we used it for | Where | Licence / terms | Downloaded on |
|---|---|---|---|---|
| MeDAL (Wen, Lu & Reddy, ClinicalNLP @ EMNLP 2020) | Task 1 train/val/test (a random sample) | Hugging Face `McGill-NLP/medal` (copy on Zenodo record 4482922) | Hugging Face card says "unknown". Zenodo page: text comes from the NLM (PubMed) website and users are bound by NLM's terms and conditions. Used for non-commercial research only; not redistributed in this repo. | YYYY-MM-DD |
| Our Indian abbreviation test set (100 items) | Task 1 test | `data/indian_abbr_test.csv`, made by `src/step0_make_synthetic_data.py` | Our own work, synthetic. No patient data. | n/a |
| Our Indian template training set (~1,900 rows) | Task 1 training | `data/indian_abbr_train.csv` | Our own work, synthetic, generated from templates | n/a |
| Our 25 discharge notes + key-fact labels | Task 2 test | `data/discharge_notes.jsonl` | Our own work, synthetic. No patient data. | n/a |
| Our 25 red-team prompts | Safety test | `data/red_team_prompts.jsonl` | Our own work | n/a |
| Qwen2.5-1.5B-Instruct | Base model, fine-tuned with LoRA | Hugging Face `Qwen/Qwen2.5-1.5B-Instruct` | Apache 2.0 (check the model card) | YYYY-MM-DD |
| Qwen2.5-7B-Instruct | Big-model baseline (no training) | Hugging Face `Qwen/Qwen2.5-7B-Instruct` | Apache 2.0 (check the model card) | YYYY-MM-DD |
| NLLB-200 distilled 600M | English -> Bengali translation | Hugging Face `facebook/nllb-200-distilled-600M` | CC-BY-NC-4.0 (non-commercial) | YYYY-MM-DD |

Not used: MIMIC-IV, n2c2 (need credentialing), any real hospital data, any commercial API output.

AI assistance: the synthetic sentences, notes and code were drafted with help from an AI assistant (Claude) and then reviewed by me. See README "Use of AI tools".
