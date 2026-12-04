"""
Struggling-student simulator on the MalruleLib algebra problems.

One model (gpt-oss-20b) plays five agents: a tutor, three students
(novice, intermediate, advanced) and a critic. Each agent is a separate
call with its own system prompt and only the information it is allowed to see.

Run from the project root:
    python simulator.py --rounds 0            # baseline: tutor explains once
    python simulator.py --rounds 2            # full loop, 2 feedback rounds
    python simulator.py --rounds 2 --no-critic
    python simulator.py --rounds 2 --per-level
Test the plumbing without a GPU:
    python simulator.py --mock --rounds 1 --n-test 3
"""

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter

import pandas as pd
import sympy
from tqdm import tqdm
from sympy.parsing.sympy_parser import (implicit_multiplication_application,
                                        parse_expr, standard_transformations)

MODEL_ID = "openai/gpt-oss-20b"
ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(ROOT, "data", "raw_data_algebra.csv")
OUT_DIR = os.path.join(ROOT, "runs")

# The algebra CSV has no malrules/ folder next to it, so the plain-English
# description of each misconception lives here. Each one is written from the
# misconception's step traces in MalruleLib.
DESCRIPTIONS = {
    "Cancel-Across-Equals":
        "When the same kind of term (like x) appears on both sides of an equation, "
        "you cross out the smaller one, as if cancelling a fraction. For 3x = 2x + 3 "
        "you cross out 2x, leaving 3x = 3, so x = 1.",
    "Distribute-Over-Non-Distributive Malrule":
        "A square distributes over addition: (a + b)² = a² + b². For (x + 9)² you "
        "write x² + 81.",
    "Variable-Letter-Has-Value":
        "A letter stands for its place in the alphabet: a = 1, b = 2, c = 3, and so "
        "on. To solve for a letter, you give it that value, even if the equation "
        "does not check.",
    "Change-Side-Change-Sign":
        "When a term moves across the equals sign, you move it without changing "
        "its sign, or you change the sign of the wrong term. For 3x + 9 = 117 you "
        "write 3x = 117 + 9.",
    "Divide-One-Term-Only":
        "To get x alone, you divide only the x term and the right-hand side by the "
        "coefficient, leaving the other terms unchanged. For 4x + 18 = 58 you write "
        "x + 18 = 14.5.",
    "Forget-Negative-Division":
        "When you divide both sides of an inequality by a negative number, the "
        "inequality sign stays the same, just like in an equation. For -3x < -17 "
        "you write x < 5.67.",
}


# ---------------------------------------------------------------- model

class LLM:
    """One shared model for every agent. Caches replies on disk so a rerun
    with the same prompts costs nothing."""

    def __init__(self, cache_path, mock=False):
        self.mock = mock
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self.cache[row["key"]] = row["reply"]
        if not self.mock:
            from transformers import pipeline
            self.pipe = pipeline("text-generation", model=MODEL_ID,
                                 torch_dtype="auto", device_map="auto")

    def chat(self, system, user, max_new_tokens=768, temperature=0.7, tag=""):
        # gpt-oss reads its reasoning effort from the system prompt;
        # "low" keeps replies fast and leaves tokens for the answer.
        system = "Reasoning: low\n\n" + system
        key = hashlib.sha256(json.dumps([system, user, temperature, tag]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self.mock:
            reply = mock_reply(system, user)
        else:
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": user}]
            gen = {"max_new_tokens": max_new_tokens}
            if temperature > 0:
                gen.update(do_sample=True, temperature=temperature)
            else:
                gen.update(do_sample=False)
            out = self.pipe(messages, **gen)
            reply = out[0]["generated_text"][-1]["content"]
            # Keep only the final answer if the reasoning text comes back too.
            if "assistantfinal" in reply:
                reply = reply.split("assistantfinal")[-1]
            reply = reply.strip()
        self.cache[key] = reply
        with open(self.cache_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply}) + "\n")
        return reply


def mock_reply(system, user):
    if "You are the critic" in system:
        return json.dumps({"diagnoses": [], "advice": {"novice": "Contrast the rule with a worked example.",
                                                       "intermediate": "Check edge cases.",
                                                       "advanced": "Go deeper."}})
    if "You are a math tutor" in system:
        return "Explanation: work each step carefully. Worked example included."
    if "Ask the tutor" in user:
        return json.dumps({"question": "Why does that step work?"})
    return json.dumps({"work": "mock work", "answer": "x = 3"})


def parse_json(text):
    """Return the last {...} object in a reply, or {} if there is none."""
    for match in reversed(re.findall(r"\{.*?\}(?=[^{}]*$)|\{.*\}", text, flags=re.S)):
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    return {}


# ---------------------------------------------------------------- data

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
    keep = ["problem_hash", "malrule_name", "problem_text", "correct_answer"]
    if "malrule_answer" in df:  # present in raw_data.csv, absent in raw_data_algebra.csv
        keep.append("malrule_answer")
    return df[keep]


def load_split(df, n_practice, n_test, seed, misconceptions=None):
    """Pick 3 misconceptions (the most common by default) and split their
    problems by problem, so no test problem is ever seen during practice."""
    if not misconceptions:
        counts = Counter(df.malrule_name)
        misconceptions = sorted(counts, key=lambda n: (-counts[n], n))[:3]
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


# ---------------------------------------------------------------- answers

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_INEQ = re.compile(r"(<=|>=|<|>)")
_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}


def _clean(ans):
    s = str(ans).strip().strip("$").strip().rstrip(".")
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    for a, b in {"²": "**2", "³": "**3", "^": "**", "−": "-", "≤": "<=", "≥": ">=",
                 "·": "*", "×": "*", "\\leq": "<=", "\\geq": ">=", "\\le": "<=", "\\ge": ">=",
                 "\\cdot": "*"}.items():
        s = s.replace(a, b)
    return s


def _expr(s):
    return parse_expr(s.strip(), transformations=_TRANSFORMS)


def parse_answer(ans):
    """Turn an answer into ('ineq', op, value), ('expr', sympy_expr) or ('str', text)."""
    s = _clean(ans)
    try:
        parts = _INEQ.split(s)
        if len(parts) == 3:  # x > 5.67  or  5.67 < x
            lhs, op, rhs = parts
            if re.fullmatch(r"\s*[a-zA-Z]\s*", rhs):
                lhs, op, rhs = rhs, _FLIP[op], lhs
            return ("ineq", op, _expr(rhs))
        if "=" in s:  # "x = 3" -> "3"
            s = s.split("=")[-1]
        return ("expr", _expr(s))
    except Exception:
        return ("str", s.lower().replace(" ", ""))


def _equal_expr(a, b):
    diff = sympy.expand(a - b)
    if diff == 0:
        return True
    # Rounded decimals: 17/3 should match 5.67.
    return diff.is_number and abs(float(diff)) < 0.01


def same(a, b):
    """True if two answers mean the same thing: '3/1' == '3', 'x = 3' == '3',
    'x > 17/3' == 'x > 5.67', '81 + 18x + x²' == 'x² + 18x + 81'."""
    if a is None or b is None or (isinstance(b, float) and pd.isna(b)):
        return False
    pa, pb = parse_answer(a), parse_answer(b)
    if pa[0] != pb[0]:
        return False
    try:
        if pa[0] == "ineq":
            return pa[1] == pb[1] and _equal_expr(pa[2], pb[2])
        if pa[0] == "expr":
            return _equal_expr(pa[1], pb[1])
    except Exception:
        pass
    return pa[-1] == pb[-1]


# ---------------------------------------------------------------- agents

STUDENT_SYSTEM = """You are {label}, a grade {grade} student learning {topic}.
{beliefs}
You do not know which of your beliefs are wrong. Solve problems the way you
actually think, and do not look for tricks.
If the tutor's explanation clearly shows that one of your beliefs is wrong,
you may change it. Otherwise keep using it.
Reply only with JSON: {{"work": "<your short working>", "answer": "<final answer only>"}}
Write the answer as a number (e.g. 4), an inequality (e.g. x > 2.5) or an
expression (e.g. x^2 + 6x + 9)."""

TUTOR_SYSTEM = """You are a math tutor teaching {topic}. Your students make
common errors, and your goal is for them to solve new problems correctly.
Write a short explanation (under 250 words) with one worked example.
Name common wrong methods and show why they fail. Never just give answers
to specific practice problems."""

CRITIC_SYSTEM = """You are the critic. You review students' practice work and
tell the tutor what to fix. For each wrong answer, decide which known
misconception (from the list) best explains the student's work, or "none".
Then give the tutor one or two concrete changes per student.
Reply only with JSON:
{{"diagnoses": [{{"student": "<label>", "problem_id": "<id>", "misconception": "<name or none>"}}],
  "advice": {{"novice": "...", "intermediate": "...", "advanced": "..."}}}}"""


def make_students(misconceptions):
    a, b, _ = misconceptions
    def beliefs(names):
        if not names:
            return "You understand this topic well."
        lines = [f"- {DESCRIPTIONS.get(n, n)}" for n in names]
        return "You hold these beliefs, which you apply consistently:\n" + "\n".join(lines)
    return {
        "novice": {"label": "novice", "grade": 7, "holds": [a, b], "beliefs": beliefs([a, b])},
        "intermediate": {"label": "intermediate", "grade": 8, "holds": [a], "beliefs": beliefs([a])},
        "advanced": {"label": "advanced", "grade": 10, "holds": [], "beliefs": beliefs([])},
    }


def student_system(student, topic):
    return STUDENT_SYSTEM.format(topic=topic, label=student["label"],
                                 grade=student["grade"], beliefs=student["beliefs"])


def student_answer(llm, student, topic, problem, explanation=None):
    user = (f"Your tutor explained:\n{explanation}\n\n" if explanation else "") + \
           f"Problem: {problem['problem_text']}"
    reply = parse_json(llm.chat(student_system(student, topic), user,
                                max_new_tokens=512, tag=student["label"]))
    return {"work": str(reply.get("work", "")), "answer": str(reply.get("answer", ""))}


def student_question(llm, student, topic, explanation, record):
    system = student_system(student, topic).split("Reply only")[0] + \
        'Reply only with JSON: {"question": "<one question>"}'
    user = (f"Your tutor explained:\n{explanation}\n\nYou answered "
            f"'{record['problem_text']}' with {record['answer']}. "
            "Ask the tutor the one question you are most confused about.")
    return parse_json(llm.chat(system, user, max_new_tokens=256, tag="q")).get("question", "")


def tutor_explain(llm, topic, practice, level=None, previous=None, feedback=None, questions=None):
    # Show reference problems from every misconception, not just the first one.
    by_rule = {}
    for p in practice:
        by_rule.setdefault(p["malrule_name"], []).append(p)
    sample = [p for ps in by_rule.values() for p in ps[:2]]
    reference = "\n".join(f"- {p['problem_text']} -> {p['correct_answer']}" for p in sample)
    user = f"Topic: {topic}\nExample problems with correct answers (for your reference):\n{reference}\n"
    if level:
        user += f"\nWrite this explanation for the {level} student.\n"
    if previous:
        user += f"\nYour previous explanation:\n{previous}\n"
    if questions:
        user += "\nStudent questions:\n" + "\n".join(f"- {q}" for q in questions) + "\n"
    if feedback:
        user += f"\nCritic feedback:\n{feedback}\n\nRewrite your explanation to fix these problems."
    return llm.chat(TUTOR_SYSTEM.format(topic=topic), user, max_new_tokens=1024, tag=level or "all")


def critic_review(llm, topic, records, misconceptions):
    catalog = "\n".join(f"- {n}: {DESCRIPTIONS.get(n, '')}" for n in misconceptions)
    wrong = [r for r in records if not r["correct"]]
    work = "\n".join(
        f"[{r['student']} | id {r['problem_hash']}] {r['problem_text']} | correct: {r['correct_answer']}"
        f" | student work: {r['work']} | student answer: {r['answer']}" for r in wrong)
    user = (f"Topic: {topic}\nKnown misconceptions:\n{catalog}\n\n"
            f"Wrong practice answers:\n{work or '(none)'}")
    return parse_json(llm.chat(CRITIC_SYSTEM, user, max_new_tokens=1024, temperature=0, tag="critic"))


def true_misconception(record, students):
    """The misconception behind a wrong answer, when we know it.
    With malrule_answer (raw_data.csv): the answer must match it.
    Without it (raw_data_algebra.csv): the student must hold the misconception
    the problem targets, since we gave it to them."""
    if record["correct"]:
        return None
    if "malrule_answer" in record:
        return record["malrule_name"] if same(record["answer"], record["malrule_answer"]) else None
    return record["malrule_name"] if record["malrule_name"] in students[record["student"]]["holds"] else None


# ---------------------------------------------------------------- session

def take_test(llm, students, topic, test, explanations=None, label="test"):
    out = []
    for name, student in students.items():
        expl = None if explanations is None else explanations.get(name, explanations.get("all"))
        for p in tqdm(test, desc=f"{label:<9} {name:<12}", unit="q", dynamic_ncols=True):
            a = student_answer(llm, student, topic, p, expl)
            row = {"student": name, "problem_hash": p["problem_hash"],
                   "malrule_name": p["malrule_name"], "problem_text": p["problem_text"],
                   "correct_answer": p["correct_answer"], **a,
                   "correct": same(a["answer"], p["correct_answer"]),
                   "held_misconception": p["malrule_name"] in student["holds"]}
            if "malrule_answer" in p:
                row["followed_misconception"] = same(a["answer"], p["malrule_answer"])
            out.append(row)
    return out


def summarize(records):
    df = pd.DataFrame(records)
    out = {}
    for name, g in df.groupby("student"):
        held = g[g.held_misconception]
        s = {"accuracy": g.correct.mean(),
             # Accuracy on problems that target a misconception this student holds.
             "held_accuracy": held.correct.mean() if len(held) else None,
             "by_misconception": g.groupby("malrule_name").correct.mean().to_dict()}
        if "followed_misconception" in g:
            s["misconception_rate"] = g.followed_misconception.mean()
        out[name] = s
    return out


def run(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    # Mock replies get their own cache so they never leak into a real run.
    cache = f"cache_seed{args.seed}{'_mock' if args.mock else ''}.jsonl"
    llm = LLM(cache_path=os.path.join(OUT_DIR, cache), mock=args.mock)
    df = load_problems(args.data, args.category)
    misconceptions, practice, test = load_split(df, args.n_practice, args.n_test, args.seed,
                                                args.misconceptions)
    topic = args.category.replace("_", " ")
    students = make_students(misconceptions)
    log = {"config": vars(args), "misconceptions": misconceptions,
           "students": {n: s["holds"] for n, s in students.items()}, "rounds": []}
    print("Misconceptions:", misconceptions, flush=True)

    # 1. Pretest: no explanation at all.
    pre = take_test(llm, students, topic, test, label="pretest")

    # 2. Teach.
    levels = list(students) if args.per_level else ["all"]
    expl = {lv: tutor_explain(llm, topic, practice, level=None if lv == "all" else lv) for lv in levels}

    # 3-5. Practice, questions, critique, revise.
    for r in range(args.rounds):
        records = []
        print(f"Round {r + 1}/{args.rounds}: practice, questions, critique, revise", flush=True)
        for name, student in students.items():
            e = expl.get(name, expl.get("all"))
            for p in tqdm(practice, desc=f"practice  {name:<12}", unit="q", dynamic_ncols=True):
                a = student_answer(llm, student, topic, p, e)
                records.append({"student": name, **p, **a,
                                "correct": same(a["answer"], p["correct_answer"])})
        questions = {}
        for name, student in students.items():
            wrong = [x for x in records if x["student"] == name and not x["correct"]]
            if wrong:
                questions[name] = student_question(llm, student, topic,
                                                   expl.get(name, expl.get("all")), wrong[0])
        review = (critic_review(llm, topic, records, misconceptions)
                  if args.critic else {"advice": {}})
        for lv in levels:
            if args.critic:
                advice = review.get("advice", {})
                fb = advice.get(lv) if lv != "all" else json.dumps(advice)
            else:  # no critic: tutor reads the raw wrong answers itself
                fb = "\n".join(f"{x['student']}: {x['problem_text']} -> {x['answer']}"
                               for x in records if not x["correct"])[:3000]
            qs = list(questions.values()) if lv == "all" else [questions[lv]] if lv in questions else []
            expl[lv] = tutor_explain(llm, topic, practice, level=None if lv == "all" else lv,
                                     previous=expl[lv], feedback=fb, questions=qs)
        # Critic accuracy: only on wrong answers whose misconception we know.
        by_key = {(x["student"], str(x["problem_hash"])): x for x in records}
        hits = total = 0
        for d in review.get("diagnoses", []):
            x = by_key.get((d.get("student"), str(d.get("problem_id"))))
            truth = x and true_misconception(x, students)
            if truth:
                total += 1
                hits += d.get("misconception") == truth
        log["rounds"].append({"round": r + 1, "practice": records, "questions": questions,
                              "review": review, "explanations": dict(expl),
                              "critic_accuracy": hits / total if total else None})

    # 6. Posttest with the final explanation in context.
    post = take_test(llm, students, topic, test, expl, label="posttest")

    pre_s, post_s = summarize(pre), summarize(post)
    results = {}
    for name in students:
        p0, p1 = pre_s[name]["accuracy"], post_s[name]["accuracy"]
        results[name] = {"pre": p0, "post": p1, "gain": p1 - p0,
                         "normalized_gain": (p1 - p0) / (1 - p0) if p0 < 1 else None,
                         "pre_held_accuracy": pre_s[name]["held_accuracy"],
                         "post_held_accuracy": post_s[name]["held_accuracy"],
                         "pre_by_misconception": pre_s[name]["by_misconception"],
                         "post_by_misconception": post_s[name]["by_misconception"]}
        if "misconception_rate" in pre_s[name]:
            results[name]["pre_misconception_rate"] = pre_s[name]["misconception_rate"]
            results[name]["post_misconception_rate"] = post_s[name]["misconception_rate"]
    log.update(pretest=pre, posttest=post, results=results)
    fname = f"run_{args.category}_r{args.rounds}_{'critic' if args.critic else 'nocritic'}" \
            f"_{'perlevel' if args.per_level else 'shared'}_s{args.seed}{'_mock' if args.mock else ''}.json"
    path = os.path.join(OUT_DIR, fname)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("Saved", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA, help="problems CSV")
    ap.add_argument("--category", default="algebra")
    ap.add_argument("--misconceptions", nargs=3, metavar="NAME",
                    help="the 3 misconceptions to use (default: the 3 most common). "
                         "The novice holds the first two, the intermediate the first.")
    ap.add_argument("--rounds", type=int, default=2, help="0 = baseline (explain once)")
    ap.add_argument("--no-critic", dest="critic", action="store_false")
    ap.add_argument("--per-level", action="store_true", help="one explanation per student")
    ap.add_argument("--n-practice", type=int, default=6, help="practice problems per misconception")
    ap.add_argument("--n-test", type=int, default=20, help="test problems per misconception")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true", default=os.environ.get("MOCK_LLM") == "1",
                    help="use a stand-in model to test the code without a GPU")
    run(ap.parse_args())
