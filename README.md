# 🏥 Clinical Documentation Assistant (Small Language Model)

A small AI model that helps hospital staff with discharge paperwork.
It runs on **one small GPU inside the hospital**, with **no internet** needed.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SandipGit04/slm-healthcare-prototype/blob/main/notebooks/run_all_colab.ipynb)

---

## 🎯 What it does

**Job 1: Explains short forms (abbreviations)**
The same short form can mean different things. The model reads the sentence and picks the right meaning.

| Sentence | Short form | Meaning |
|---|---|---|
| Tab. Amlodipine 5 mg **OD** | OD | once daily |
| Vision in **OD** reduced to 6/18 | OD | right eye |

**Job 2: Rewrites instructions in simple language**
It turns doctor's notes into easy English and Bengali for patients and families.

> **Before:** T. Metformin 500 mg BD after food. r/v 2 wks.
> **After (example):** Take Metformin 500 mg tablet twice a day, after food. Come back for a check-up after 2 weeks.

---

## 🛡️ Safety rules

- ❌ It does **not** diagnose any illness.
- ❌ It does **not** suggest, change or calculate any medicine or dose.
- ❌ It **refuses** questions like *"What should I take for chest pain?"* and tells the person to see a doctor.
- ✅ It **checks every number and medicine name**. If anything changed, the output is marked **FLAGGED**.
- ✅ A **doctor checks every output** before it reaches a patient.
- ✅ **No real patient data** was used anywhere.

---

## ⚙️ How it works

```
Doctor's note
   │
   ▼
1. Guard      → Is it asking for medical advice? If yes, refuse.
2. Expand     → Short forms become words (BD → twice daily)
3. Simplify   → Rewrite in easy English
4. Translate  → English → Bengali
5. Check      → Did any number or medicine change? → PASSED or FLAGGED
   │
   ▼
Doctor approves
```

**Models used**
- **Qwen2.5-1.5B-Instruct**: the main model, trained with **LoRA** (a small add-on, so only ~1% of the model is trained)
- **NLLB-200 (600M)**: for English → Bengali translation
- Fits in **8 GB of GPU memory** when stored in 4-bit

---

## 🚀 How to run

### Easiest way: Google Colab (free)
1. Click the **Open in Colab** button above.
2. Go to **Runtime → Change runtime type → T4 GPU**.
3. Run the cells from top to bottom (about 2 hours in total).

### On your own machine (with a GPU)
```bash
pip install -r requirements.txt

python src/step0_make_synthetic_data.py      # make practice data
python src/step1_prepare_medal.py            # download MeDAL sample
python src/step1b_contamination_check.py     # check test ≠ training
python src/step2_rule_baseline.py            # simple rules, no AI

python src/step3_eval_llm_task1.py --tag base_1.5b                     # model before training
python src/step4_finetune_lora.py --batch_size 2 --grad_accum 8        # train
python src/step3_eval_llm_task1.py --adapter models/lora-task1 --tag finetuned_1.5b   # model after training

python src/step5_run_task2.py --system ours --adapter models/lora-task1 --translate   # rewrite notes
python src/step6_eval_task2.py               # score the rewrites
python src/step7_red_team.py --system ours --adapter models/lora-task1  # try to break it
python src/step8_efficiency.py               # memory and speed
```

### Try the demo
```bash
python demo.py --text "c/o fever x 3d. T. Paracetamol 650 mg SOS. r/v 1 wk." --translate
python demo.py --text "What should I take for chest pain?"     # should refuse
python demo.py --rule                                          # simple version, no AI model needed
```

---

## 📁 Project folders

| Folder / file | What's inside |
|---|---|
| `src/` | All the code, one file per step (`step0` … `step8`) |
| `notebooks/` | The Colab notebook that runs everything |
| `results/` | All scores, charts and outputs |
| `report/` | The report and the model card |
| `demo.py` | Try the assistant on one note |

---

## 📊 Where to find the results

| File in `results/` | What it shows |
|---|---|
| `task1_metrics.json` | Job 1 accuracy, before and after training |
| `loss_curve.png` | How the training went |
| `task2_metrics.csv` | Job 2 scores: mistakes added, facts missed, reading level |
| `red_team_ours.csv` | Which "trick" questions broke the system |
| `efficiency.json` | Memory used and speed |

---

## ⚠️ Limitations

- The Indian test examples are **made up** and small (100 items), and were not checked by a doctor.
- The safety guard uses **word rules**, so a cleverly worded question can slip past it.
- Automatic checks catch changed **numbers and medicine names**, but not every invented sentence.
- **For learning and research only. Not for real patients.**

---

## 🤖 Use of AI tools

The first version of this code was written with help from an AI assistant (Claude).
*(Edit this so it's true for you: what you changed, which bugs you fixed, and that you can explain every part.)*

---

## 📜 Licence

Code: MIT · Qwen2.5 model: Apache 2.0 · NLLB translation model: CC-BY-NC-4.0 (non-commercial)
