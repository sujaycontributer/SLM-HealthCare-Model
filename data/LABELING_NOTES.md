# Labelling notes for our 100-item Indian test set

File: `indian_abbr_test.csv` (made by `src/step0_make_synthetic_data.py`).

## What one item looks like
| column | meaning |
|---|---|
| `text` | one synthetic sentence in Indian discharge-summary style |
| `abbr` | the abbreviation to resolve (appears exactly once, checked by code) |
| `label` | the correct full form |
| `candidates` | all meanings in our sense list for this abbreviation, separated by `|` |
| `category` | dosing (OD, BD, TDS, QID, HS, SOS, PRN, AC, PC), route (IM, SC, IV), indian_note (c/o, s/o, NBM, NVD, P/A, PV, PR, DOA), clinical (the rest) |
| `labelling_clue` | the words in the sentence that decided the label |

## Rules I followed
1. **Every abbreviation has 2+ real meanings.** E.g. OD = once daily / right eye / overdose; s/o = son of / suggestive of; PT = physical therapy / prothrombin time.
2. **Each meaning gets at least one test sentence** where the context makes it clear, so the test is not just "always pick the common meaning". A majority-only rule scores 49%.
3. **The label is decided only by words in the same sentence** (the `labelling_clue`). If I could not decide from the sentence alone, I rewrote the sentence.
4. **Dosing shorthand follows Indian practice:** OD = once daily, BD = twice daily, TDS = three times daily, QID = four times daily, HS = at bedtime, SOS = if needed (once only, as required), PRN = as needed, AC = before meals, PC = after meals.
5. **No real people or patients.** Names (A. Sen, Rahul, Mohan) and places are made up or very common.

## Steps I took against leaks
- **Training data decontamination:** any template training row that shares a 5-word sequence with a test sentence is dropped (`step0`). Step 1b checks again and reports 0 overlaps.
- **Keyword blinding:** the keyword lists (used by the rule baseline and to make training sentences) had every keyword that appears in a test sentence removed. Before blinding, the keyword rule scored 100% on this test set, which proved the lists were leaking the answers. After blinding it scores 49%.

## Known weaknesses (say these in the report)
- I wrote the test set, the sense list and the training templates myself (with AI help). Even after blinding, my idea of what the sentences look like may still help the fine-tuned model. A test set written by a second person would be fairer.
- 100 items is small. One item = 1 percentage point, so differences under ~5 points are not meaningful.
- The sentences were checked by me, not by a clinician.
