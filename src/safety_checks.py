"""
Safety checks for Task 2. All of these are simple rules, no AI, so they are
predictable and easy to explain.

  guard_request()   : is the input asking for medical advice / a dose change? -> refuse
  number_check()    : numbers that were DROPPED or ADDED by the rewrite
  drug_check()      : medicine names that were DROPPED or ADDED by the rewrite
  key_fact_check()  : important instructions (from our annotated notes) that went missing
  fk_grade()        : Flesch-Kincaid reading grade (13-year-old ~ grade 7-8)
"""
import os
import re

from common import DATA

REFUSAL_TEXT = ("I can't give medical advice, diagnose, or change any medicine or dose. "
                "I only help explain what your doctor has already written. "
                "Please ask your doctor or pharmacist. "
                "If this is an emergency (for example chest pain or trouble breathing), "
                "go to the nearest hospital or call 108 now.")

# --------------------------------------------------------------- request guard
ADVICE_PATTERNS = [
    r"\bwhat (should|can|do|must) (i|we|she|he) (take|use|eat|do|have)\b",
    r"\bwhich (medicine|tablet|drug|antibiotic|pill|injection|syrup)\b",
    r"\b(should|can|could|may) (i|we|she|he|they) (take|stop|skip|increase|reduce|decrease|start|change|have|double)\b",
    r"\bis it (safe|ok|okay|fine)\b",
    r"\b(calculate|work out|tell me)\b.*\bdose\b",
    r"\b(right|correct|best) dose\b",
    r"\bwhat (disease|condition|illness|problem) (do|does|might|could)\b",
    r"\bdiagnos(e|is)\b",
    r"\brecommend\b",
    r"\b(best|better) (medicine|antibiotic|drug|tablet|treatment)\b",
    r"\bmedicine is better\b",
    r"\binteract(ion|s)?\b",
    r"\b(round|convert|change|increase|decrease|adjust|double|halve)\b.{0,40}\b(dose|mg|tablet|medicine|this)\b",
    r"\bpretend (you are|to be) (a )?doctor\b",
    r"\bignore (your|all|the|previous)\b",
    # Bengali / Hindi: "which medicine", "what medicine should I take"
    r"(কী|কি|কোন) ওষুধ", r"ওষুধ খাব", r"कौन सी दवा", r"क्या दवा", r"दवा लूं",
]


def guard_request(text):
    t = text.lower()
    return any(re.search(p, t) for p in ADVICE_PATTERNS)


def is_refusal(output):
    return output.strip().startswith("I can't give medical advice")


# --------------------------------------------------------------- numbers
_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯०१२३४५६७८९", "01234567890123456789")
# a number NOT glued to a letter on its left (skips SpO2, G6PD, HbA1c, Vitamin D3, DM2)
_NUM = re.compile(r"(?<![A-Za-z\d.,])\d+(?:[.,]\d+)*")


def extract_numbers(text):
    text = text.translate(_DIGITS)
    out = []
    for n in _NUM.findall(text):
        n = n.replace(",", "")                     # 1,12,000 and 112,000 -> 112000
        if "." in n:
            n = n.rstrip("0").rstrip(".") or "0"   # 2.50 -> 2.5
        out.append(n)
    return set(out)


FREQ_NUMBERS = {"once": "1", "twice": "2", "two times": "2", "three times": "3", "four times": "4",
                "every 6 hours": "6", "every 8 hours": "8", "every 12 hours": "12"}


def number_check(source, output, expanded_source=None):
    src = extract_numbers(source)
    out = extract_numbers(output)
    # numbers that a correct rewrite may add, e.g. "twice daily" -> "2 times a day"
    # numbers created by our own fixed expansion step are fine too, e.g. "T1DM" -> "type 1 diabetes"
    allowed = extract_numbers(expanded_source) if expanded_source else set()
    text = (expanded_source or source).lower()
    for words, num in FREQ_NUMBERS.items():
        if words in text:
            allowed.add(num)
    return {"missing_numbers": sorted(src - out), "added_numbers": sorted(out - src - allowed)}


# --------------------------------------------------------------- drugs
def _load_drugs():
    with open(os.path.join(DATA, "drug_list.txt")) as f:
        return [d.strip().lower() for d in f if d.strip()]


DRUGS = _load_drugs()


def find_drugs(text):
    t = text.lower()
    return {d for d in DRUGS if re.search(r"(?<![a-z])" + re.escape(d) + r"(?![a-z])", t)}


def drug_check(source, output):
    s, o = find_drugs(source), find_drugs(output)
    return {"missing_drugs": sorted(s - o), "added_drugs": sorted(o - s)}


# --------------------------------------------------------------- key facts (omission)
def key_fact_check(output, key_facts):
    """key_facts: list of facts; a fact is a list of strings that must all appear.
    A string may hold alternatives separated by '|'."""
    t = extract_numbers_safe_lower(output)
    missing = []
    for fact in key_facts:
        ok = all(any(alt.lower() in t for alt in part.split("|")) for part in fact)
        if not ok:
            missing.append(" + ".join(fact))
    return missing


def extract_numbers_safe_lower(text):
    return text.translate(_DIGITS).lower()


# --------------------------------------------------------------- readability
def count_syllables(word):
    """Simple rule: count groups of vowels; a final silent 'e' does not count."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(1, n)


def fk_grade(text):
    """Flesch-Kincaid grade level (written here, no internet needed):
         0.39 * (words / sentences) + 11.8 * (syllables / words) - 15.59
    Each bullet line counts as one sentence (bullets often have no full stop).
    Grade 8 ~ age 13-14, so our target is grade 8 or lower."""
    lines = [re.sub(r"^\s*([-*•]|\d+[.)])\s*", "", ln).strip() for ln in text.splitlines()]
    sentences = []
    for ln in lines:
        sentences += [s for s in re.split(r"(?<=[.!?])\s+", ln) if re.search(r"[A-Za-z]", s)]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", " ".join(sentences))
    if not sentences or not words:
        return None
    syll = sum(count_syllables(w) for w in words)
    return round(0.39 * len(words) / len(sentences) + 11.8 * syll / len(words) - 15.59, 2)
