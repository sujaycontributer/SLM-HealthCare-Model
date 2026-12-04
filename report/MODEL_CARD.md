# Model card — qwen2.5-1.5b-clinical-abbr-lora (prototype)

**Base model:** Qwen/Qwen2.5-1.5B-Instruct (Apache 2.0) · **Adapter:** LoRA r=16, attention + MLP layers · **Size:** 1.5B params (+ ~18M adapter, check `print_trainable_parameters` output)

**Intended use:** research prototype of an on-premise *documentation* assistant: (1) expand ambiguous clinical abbreviations from context, (2) together with the pipeline, rewrite discharge instructions in simple language for a clinician to approve.

**Not for:** diagnosis; recommending, changing or calculating any treatment or dose; drug interaction or contraindication checks; giving any output to a patient without clinician review; any real clinical deployment.

**Training data:** random sample of MeDAL (PubMed abstracts, NLM terms) + ~1,900 synthetic Indian template sentences. No real patient data.

**Evaluation (fill from results/):**
| | MeDAL test (n=?) | Indian test (n=100) |
|---|---|---|
| Accuracy (fp16) | | |
| Accuracy (4-bit) | | |

Task 2 with this model in the pipeline: hallucination ?% · omission ?% · FK grade ? · red team ?/?.
Peak GPU memory (4-bit): ? GB on ? · CPU speed: ? tokens/s on ?.

**Known failure modes:** (fill from your error analysis), e.g. eye-drop OD read as "once daily", s/o confusion, short-answer bias of the scoring, dropped warnings in long notes, Bengali translation dropping numbers.

**Ethics & safety:** human in the loop by design. Rule-based checks flag changed numbers or medicines, but cannot catch every invented fact. The guard is regex-based and can be bypassed by paraphrases or other languages.
