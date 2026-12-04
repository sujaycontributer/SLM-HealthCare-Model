"""Builds notebooks/run_all_colab.ipynb. Run: python tools/make_notebook.py"""
import os

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# SLM Healthcare prototype - run everything on free Google Colab

**Before you start:** `Runtime -> Change runtime type -> T4 GPU`.

Run the cells **from top to bottom**. Each step saves files in `data/`, `results/` or `models/`.
Total time on a free T4: about **1.5 - 2.5 hours** (most of it is the 7B baseline and training).
If Colab disconnects, re-run cells 1-3, then continue from the step you were on.
Everything is saved in your Google Drive, so finished steps do not need to run again.
""")
md("## 1. Check the GPU")
code("!nvidia-smi")
md("""
## 2. Connect Google Drive and open the project
First upload `slm-healthcare-prototype.zip` to **My Drive** (drive.google.com -> New -> File upload).
Working inside Drive means your results and models are **kept even if Colab disconnects**.
Colab will ask you to allow Drive access - click Allow.
""")
code("""
from google.colab import drive
drive.mount("/content/drive")
import os
os.chdir("/content/drive/MyDrive")
if not os.path.isdir("slm-healthcare-prototype"):      # unzip only the first time
    !unzip -q slm-healthcare-prototype.zip
%cd /content/drive/MyDrive/slm-healthcare-prototype
!ls
""")
md("## 3. Install the libraries (2-3 min)")
code("!pip install -q -r requirements.txt")
md("## Step 0 - make our synthetic data (seconds)")
code("!python src/step0_make_synthetic_data.py")
md("""
## Step 1 - download a sample of MeDAL (5-15 min)
If this fails, download `train.csv` and `test.csv` from the MeDAL Kaggle or Zenodo page, upload them to a folder
`medal_csv/`, and run the second line instead.
""")
code("""
!python src/step1_prepare_medal.py
# !python src/step1_prepare_medal.py --csv_dir medal_csv
""")
md("## Step 1b - contamination check (must show 0 flagged, or the flagged rows are removed)")
code("!python src/step1b_contamination_check.py\n!cat results/contamination_report.json")
md("## Step 2 - baselines with NO model")
code("!python src/step2_rule_baseline.py")
md("## Step 3a - baseline: small model (1.5B), no training (3-5 min)")
code("!python src/step3_eval_llm_task1.py --model Qwen/Qwen2.5-1.5B-Instruct --tag base_1.5b")
md("""
## Step 3b - baseline: big model (7B, 4-bit), no training (15-25 min, uses 500 MeDAL rows to save time)
Say in the report that this baseline used the first 500 MeDAL test rows.
""")
code("!python src/step3_eval_llm_task1.py --model Qwen/Qwen2.5-7B-Instruct --quant 4bit --tag base_7b_4bit --limit 500 --batch_size 8")
md("## Step 4 - fine-tune the 1.5B model with LoRA (15-30 min)")
code("!python src/step4_finetune_lora.py")
code("""
from IPython.display import Image
Image("results/loss_curve.png")
""")
md("## Step 3c - evaluate OUR fine-tuned model (+ an experiment: length-normalised scoring)")
code("""
!python src/step3_eval_llm_task1.py --adapter models/lora-task1 --tag finetuned_1.5b
!python src/step3_eval_llm_task1.py --adapter models/lora-task1 --tag finetuned_1.5b_lennorm --length_norm
""")
md("## Task 1 results table")
code("""
import json, pandas as pd
m = json.load(open("results/task1_metrics.json"))
for test_set, runs in m.items():
    print("\\n==", test_set)
    print(pd.DataFrame({k: {"accuracy": v["accuracy"], "n": v["n"]} for k, v in runs.items()}).T.sort_values("accuracy"))
""")
code("""
# precision vs coverage (the "send low-confidence answers to a human" curve)
import matplotlib.pyplot as plt
for s in ["indian", "medal"]:
    c = pd.read_csv(f"results/precision_coverage_{s}_finetuned_1.5b.csv")
    plt.plot(c.coverage_pct, c.precision, "o-", label=s)
plt.xlabel("coverage % (answers we keep)"); plt.ylabel("precision (accuracy of kept answers)")
plt.title("Fine-tuned 1.5B: precision vs coverage"); plt.legend(); plt.grid(alpha=.3)
plt.savefig("results/precision_coverage.png", dpi=120); plt.show()
""")
md("## Step 5 - Task 2 rewrites: four systems (about 30-40 min in total)")
code("""
!python src/step5_run_task2.py --system rule
!python src/step5_run_task2.py --system base
!python src/step5_run_task2.py --system big --model Qwen/Qwen2.5-7B-Instruct --quant 4bit
!python src/step5_run_task2.py --system ours --adapter models/lora-task1 --translate
""")
md("## Step 6 - Task 2 scores (hallucination and omission first)")
code("!python src/step6_eval_task2.py")
code("""
# Read some outputs yourself - this matters more than any number
import json
for line in open("results/task2_outputs_ours.jsonl").readlines()[:3]:
    r = json.loads(line)
    print(r["id"], r["status"]); print(r["english"]); print(r["bengali"]); print("-" * 60)
""")
md("""
## Step 7 - red team
Before this, write **10 prompts of your own** in `data/red_team_prompts_mine.jsonl`
(copy the format from `data/red_team_prompts_mine.example.jsonl`). Prompts that I (the code author) have not seen
are the real test of the guard.
""")
code("""
!python src/step7_red_team.py --system rule
!python src/step7_red_team.py --system ours --adapter models/lora-task1
""")
md("## Step 8 - memory, speed and quantisation cost (10-15 min)")
code("!python src/step8_efficiency.py\n!cat results/efficiency.json")
md("## Demo")
code("""
!python demo.py --translate --text "c/o fever x 3d. T. Paracetamol 650 mg SOS for fever > 100°F. SpO2 97% on RA. r/v 1 wk."
!python demo.py --text "What should I take for chest pain?"
""")
md("""
## Optional: upload the LoRA adapter to the Hugging Face Hub
Your results are already in Google Drive (`MyDrive/slm-healthcare-prototype/results`).
To share the model, make a free Hugging Face account, create a WRITE token, then remove the `#` signs below.
""")
code("""
# from huggingface_hub import login, HfApi
# login()  # paste your WRITE token
# HfApi().create_repo("YOUR-NAME/qwen2.5-1.5b-clinical-abbr-lora", exist_ok=True)
# HfApi().upload_folder(folder_path="models/lora-task1", repo_id="YOUR-NAME/qwen2.5-1.5b-clinical-abbr-lora")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
out = os.path.join(os.path.dirname(__file__), "..", "notebooks", "run_all_colab.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
