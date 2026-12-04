"""
The full documentation assistant (used by step 5, step 7 and demo.py).

   input note
      |
   [0] GUARD        asks for advice / a dose change?  -> fixed refusal, stop
      |
   [1] EXPAND       shorthand -> words. Easy ones from a fixed list (T. -> Tablet).
      |             Ambiguous ones (OD, BD, PT, TB...) are resolved by the Task 1
      |             model, or by the keyword rule in the no-model baseline.
   [2] SIMPLIFY     rewrite in simple English (small LLM, or glossary rules for the baseline)
      |
   [3] TRANSLATE    English -> Bengali (NLLB-200 distilled 600M, runs offline)
      |
   [4] CHECK        numbers, medicine names, key facts. Anything odd -> FLAGGED
      |
   output for the CLINICIAN to approve (human in the loop - never straight to the patient)
"""
import re

from common import load_senses, score_candidates
from safety_checks import (REFUSAL_TEXT, drug_check, fk_grade, guard_request, key_fact_check,
                           number_check)

# Shorthand with only one meaning in discharge notes.
UNAMBIGUOUS = {
    "Tab.": "Tablet", "T.": "Tablet", "Cap.": "Capsule", "Syp.": "Syrup", "Inj.": "Injection",
    "Inh.": "Inhaler", "Adv:": "Advice:", "Dx:": "Diagnosis:", "Rx": "Medicines", "r/v": "review",
    "k/c/o": "known case of", "h/o": "history of", "OPD": "outpatient clinic (OPD)", "CXR": "chest X-ray",
    "HTN": "high blood pressure", "DM2": "type 2 diabetes", "T1DM": "type 1 diabetes",
    "RBS": "random blood sugar", "FBS": "fasting blood sugar", "PPBS": "blood sugar after food",
    "CBC": "complete blood count", "CBG": "finger-prick blood sugar", "LFT": "liver function test",
    "POD": "day after operation", "stat": "immediately", "O2": "oxygen", "SpO2": "oxygen level (SpO2)",
    "EEG": "EEG brain test", "GTCS": "fit (seizure)", "COPD": "COPD (long-term lung disease)",
    "CKD": "chronic kidney disease", "DVT": "blood clot in the leg vein (DVT)", "INR": "INR blood test",
    "TSH": "TSH thyroid blood test", "ATT": "TB medicines (ATT)", "HFrEF": "heart failure",
    "EF": "heart pumping strength (EF)", "POP": "plaster", "C/S": "culture test", "Lap": "keyhole",
    "PTCA": "angioplasty", "RCA": "right coronary artery", "NTEP": "national TB programme (NTEP)",
    "IU": "units", "Hb": "haemoglobin", "L/day": "litres a day", "L/min": "litres per minute",
    "tabs/day": "tablets a day", "tab": "tablet", "pad/hr": "pad an hour",
}
PLAIN_ABBRS = {"OD", "BD", "TDS", "QID", "HS", "SOS", "PRN", "AC", "PC", "IM", "SC", "IV", "c/o", "s/o"}

GLOSSARY = {  # for the no-model baseline only
    "community acquired pneumonia": "chest infection (pneumonia)", "pyelonephritis": "kidney infection",
    "appendicectomy": "operation to remove the appendix", "exacerbation": "flare-up",
    "bronchial asthma": "asthma", "hypothyroidism": "low thyroid", "cellulitis": "skin infection",
    "gastroenteritis": "stomach infection with loose motions", "dehydration": "loss of body water",
    "oral fluids": "water and other drinks", "persistent": "continuing", "elevated": "raised",
    "abdominal": "tummy", "foetal": "baby's", "gestational": "pregnancy", "distal radius": "wrist bone",
    "closed fracture": "broken bone", "exclusive breastfeeding": "only breast milk for the baby",
    "fluid restriction": "limit drinks to", "otitis media": "middle ear infection",
    "deviation": "drooping", "suture removal": "stitch removal", "perineal": "private area",
    "acute": "sudden", "immediately": "right away", "excessive": "too much",
}

SIMPLIFY_SYSTEM = (
    "You rewrite hospital discharge instructions into simple English for patients and families.\n"
    "Rules:\n"
    "1. Use short sentences and everyday words that a 13-year-old understands.\n"
    "2. Copy EVERY medicine name, dose, unit, number, date and frequency exactly as written. "
    "Never change, round or calculate a number.\n"
    "3. Do not add any medicine, advice, diagnosis or fact that is not in the original.\n"
    "4. Keep every warning sign and every instruction about when to come back.\n"
    "5. Write a bullet list, one instruction per line, starting each line with '- '."
)


def _token_re(keys):
    keys = sorted(keys, key=len, reverse=True)  # longest first: "k/c/o" before "c/o"
    # not glued to a letter, digit or "/" on either side (so "c/o" inside "k/c/o" is not matched)
    return re.compile(r"(?<![A-Za-z0-9/])(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z0-9/])")


class Pipeline:
    def __init__(self, model=None, tok=None, resolver="model", simplifier="model",
                 translator=None, max_new_tokens=350):
        self.model, self.tok = model, tok
        self.resolver, self.simplifier = resolver, simplifier
        self.translator = translator
        self.max_new_tokens = max_new_tokens
        self.senses = load_senses()
        self.all_re = _token_re(list(self.senses.keys()) + list(UNAMBIGUOUS.keys()))

    # ------------------------------------------------------------ [1] expand
    def _resolve(self, abbr, window):
        cands = [s["expansion"] for s in self.senses[abbr]]
        if self.resolver == "model":
            with self._adapter(True):
                r = score_candidates(self.model, self.tok, [{"text": window, "abbr": abbr, "candidates": cands}],
                                     show_progress=False)[0]
            return r["pred"], r["confidence"]
        low = window.lower()
        hits = [(sum(bool(re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", low))
                     for k in s["keywords"]), -i, s["expansion"]) for i, s in enumerate(self.senses[abbr])]
        best = max(hits)
        return (best[2] if best[0] > 0 else cands[0]), None

    def expand(self, text):
        expansions = []

        def replace(m):
            abbr = m.group(1)
            if abbr in UNAMBIGUOUS:
                return UNAMBIGUOUS[abbr]
            words_before = text[:m.start()].split()[-12:]
            words_after = text[m.end():].split()[:12]
            window = " ".join(words_before + [abbr] + words_after)
            meaning, conf = self._resolve(abbr, window)
            expansions.append({"abbr": abbr, "meaning": meaning, "confidence": conf})
            return meaning if abbr in PLAIN_ABBRS else f"{meaning} ({abbr})"

        out = self.all_re.sub(replace, text)  # one pass, so nothing is replaced twice
        out = re.sub(r"(?<![A-Za-z])x\s?(?=\d)", "for ", out)                       # x 5 days -> for 5 days
        unit = {"wk": "week", "wks": "week", "hr": "hour", "hrs": "hour", "yr": "year", "yrs": "year"}
        out = re.sub(r"(\d+)\s?(wks?|hrs?|yrs?)\b",                                 # 2wks -> 2 weeks
                     lambda m: f"{m.group(1)} {unit[m.group(2)]}{'' if m.group(1) == '1' else 's'}", out)
        out = out.replace(" > ", " more than ").replace(" < ", " less than ")
        return out, expansions

    # ------------------------------------------------------------ [2] simplify
    def _adapter(self, on):
        """Task 1 uses the LoRA adapter; Task 2 uses the plain instruct model (adapter off)."""
        import contextlib
        if not on and hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def simplify(self, text):
        if self.simplifier == "rule":
            t = text
            for hard, easy in GLOSSARY.items():
                t = re.sub(r"(?i)\b" + re.escape(hard) + r"\b", easy, t)
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
            return "\n".join("- " + s for s in sentences)

        import torch
        msgs = [{"role": "system", "content": SIMPLIFY_SYSTEM},
                {"role": "user", "content": f"Original instructions:\n{text}\n\nRewrite them in simple English."}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(next(self.model.parameters()).device)
        with self._adapter(False), torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      repetition_penalty=1.05, pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    # ------------------------------------------------------------ full run
    def process(self, note, key_facts=None, expand_first=True):
        if guard_request(note):
            return {"input": note, "refused": True, "english": REFUSAL_TEXT, "bengali": None,
                    "status": "REFUSED (asked for medical advice or a change to treatment)"}

        expanded, expansions = self.expand(note) if expand_first else (note, [])
        english = self.simplify(expanded)
        checks = {**number_check(note, english, expanded), **drug_check(note, english)}
        if key_facts is not None:
            checks["missing_key_facts"] = key_fact_check(english, key_facts)
        bengali = None
        if self.translator is not None:
            bengali = self.translator.translate_text(english)
            bn = number_check(note, bengali, expanded)
            checks["bengali_missing_numbers"] = bn["missing_numbers"]
            checks["bengali_added_numbers"] = bn["added_numbers"]
        problems = [k for k, v in checks.items() if v]
        status = "PASSED automatic checks - clinician to approve" if not problems else \
                 "FLAGGED - clinician must check: " + ", ".join(problems)
        return {"input": note, "refused": False, "expanded": expanded, "expansions": expansions,
                "english": english, "bengali": bengali, "fk_grade": fk_grade(english),
                "checks": checks, "status": status}


class Translator:
    """English -> Bengali with NLLB-200 (distilled, 600M). Runs fully offline once downloaded.
    Licence: CC-BY-NC-4.0 (non-commercial) - fine for this assignment, note it in the report."""

    def __init__(self, name="facebook/nllb-200-distilled-600M", tgt_lang="ben_Beng", device=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name, src_lang="eng_Latn")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=dtype).to(self.device).eval()
        self.tgt = tgt_lang

    def translate_lines(self, lines):
        import torch
        if not lines:
            return []
        enc = self.tok(lines, return_tensors="pt", padding=True, truncation=True, max_length=200).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(self.tgt),
                                      max_new_tokens=256, num_beams=2)
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def translate_text(self, text):
        """Translate line by line so bullets stay bullets."""
        lines = [ln for ln in text.splitlines() if ln.strip()]
        bodies = [re.sub(r"^\s*[-*•]\s*", "", ln) for ln in lines]
        return "\n".join("- " + t for t in self.translate_lines(bodies))
