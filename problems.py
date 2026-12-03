"""Loading the MalruleLib problems and splitting them into practice and test."""

import hashlib
import os
import random
import re
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(ROOT, "data", "raw_data_algebra.csv")

# Who holds what, for the 3 most common algebra misconceptions: the novice
# holds the first two and the intermediate student the first. The letter-value
# one goes last (held by nobody, so a control) because the model would not
# hold it naturally: it either ignored it or announced it as "my belief".
DEFAULT_ORDER = ("Distribute-Over-Non-Distributive Malrule", "Cancel-Across-Equals",
                 "Variable-Letter-Has-Value")

# Problems whose answer key in the CSV is wrong (checked by solving them).
# A correct student answer would be marked wrong, so they are left out.
BAD_KEYS = {
    "Solve for x: 14x + -47 = 2x + 13",   # key -2.83, answer 5
    "Solve for x: 14x + -29 = 7x + 13",   # key -2.29, answer 6
    "Solve for x: 13x + -24 = 2x + 9",    # key -1.36, answer 3
    "Solve for x: 9x + -21 = 3x + 15",    # key -1, answer 6
    "A taxi charges $8 initially plus $3 per mile for y miles. If the total fare is $14, find y.",  # key 3, answer 2
    # Inequality keys with the sign the wrong way round:
    "An account loses $2 per day for x days. If the balance must remain above $-13, solve for x: -2x > 13",
    "An account loses $4 per day for x days. If the balance must remain above $-20, solve for x: -4x < 20",
    "An account loses $5 per day for x days. If the balance must remain above $-37, solve for x: -5x > 37",
}


def fix_text(s):
    """Undo UTF-8 text that was saved as cp1252, e.g. 'Â²' -> '²'."""
    if not isinstance(s, str) or not re.search("[ÂâÃ]", s):
        return s
    try:
        return s.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


def load_problems(path, category):
    df = pd.read_csv(path, dtype=str, encoding="utf-8")
    df = df[df.category == category].copy()
    for col in ("problem_text", "correct_answer", "malrule_answer"):
        if col in df:
            df[col] = df[col].map(fix_text)
    # The algebra CSV has no problem_hash column, so make a stable ID from the text.
    if "problem_hash" not in df:
        df["problem_hash"] = df.problem_text.map(lambda t: hashlib.md5(t.encode()).hexdigest()[:8])
    # Some problems appear more than once; keep one copy so a test problem
    # can never also show up in practice.
    df = df.drop_duplicates("problem_text")
    # A few keys are sentences ("6x = 2x + 16 has larger solution"), which
    # cannot be compared by value. Keep only numbers, inequalities, expressions.
    df = df[~df.correct_answer.str.contains(r"[A-Za-z]{2,}", na=True)]
    df = df[~df.problem_text.str.strip().isin(BAD_KEYS)]
    keep =["problem_hash", "malrule_name", "problem_text", "correct_answer"]
    if "malrule_answer" in df:  # present in raw_data.csv, absent in raw_data_algebra.csv
        keep.append("malrule_answer")
    return df[keep]


def load_split(df, n_practice, n_test, seed, misconceptions=None):
    """Pick 3 misconceptions (the most common by default) and split their
    problems by problem, so no test problem is ever seen during practice."""
    if not misconceptions:
        counts = Counter(df.malrule_name)
        misconceptions = sorted(counts, key=lambda n: (-counts[n], n))[:3]
        if set(misconceptions) == set(DEFAULT_ORDER):
            misconceptions = list(DEFAULT_ORDER)
    rng = random.Random(seed)
    practice, test = [], []
    for name in misconceptions:
        rows = df[df.malrule_name == name].to_dict("records")
        if len(rows) < n_practice + n_test:
            raise SystemExit(f"{name} has only {len(rows)} unique problems; "
                             f"lower --n-practice/--n-test (need {n_practice + n_test}).")
        rng.shuffle(rows)
        practice += rows[:n_practice]
        test += rows[n_practice:n_practice + n_test]
    return misconceptions, practice, test
