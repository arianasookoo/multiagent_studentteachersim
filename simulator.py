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
Run without an NVIDIA GPU, through a local Ollama server
(install Ollama, then `ollama pull gpt-oss:20b`):
    python simulator.py --backend ollama --rounds 1 --n-test 3
If Ollama fails to load the model on a small GPU, add e.g. --gpu-layers 6.

This file runs one session and scores it. The rest is in:
    prompts.py   the text each agent is given
    agents.py    the tutor, students and critic
    llm.py       the model and its reply cache
    problems.py  loading and splitting the problems
    grading.py   comparing answers by value
"""

import argparse
import json
import os
import time

import pandas as pd

from agents import (critic_feedback, critic_review, make_students, student_answers,
                    student_learn, student_question, tutor_explain)
from grading import same
from llm import LLM
from problems import DEFAULT_DATA, ROOT, load_problems, load_split

OUT_DIR = os.path.join(ROOT, "runs")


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


def take_test(llm, students, topic, test):
    """Each student answers from their own notes; no lesson is in view."""
    out = []
    for name, student in students.items():
        for p, a in zip(test, student_answers(llm, student, topic, test)):
            row = {"student": name, "problem_hash": p["problem_hash"],
                   "malrule_name": p["malrule_name"], "problem_text": p["problem_text"],
                   "correct_answer": p["correct_answer"], **a,
                   "correct": same(a["answer"], p["correct_answer"]),
                   "held_misconception": p["malrule_name"] in student["holds"]}
            if "malrule_answer" in p:
                row["followed_misconception"] = same(a["answer"], p["malrule_answer"])
            out.append(row)
    return out


def study(llm, students, topic, expl, only=None):
    """Each student studies the lesson meant for them and rewrites their
    notes. Returns what each said they learned."""
    learned = {}
    for name, student in students.items():
        audience = name if name in expl else "all"
        if only is None or audience in only:
            learned[name] = student_learn(llm, student, topic, expl[audience])
    return learned


def notes_of(students):
    return {name: s["notes"] for name, s in students.items()}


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
    llm = LLM(cache_path=os.path.join(OUT_DIR, cache), mock=args.mock, backend=args.backend,
              gpu_layers=args.gpu_layers, batch_size=args.batch_size)
    df = load_problems(args.data, args.category)
    misconceptions, practice, test = load_split(df, args.n_practice, args.n_test, args.seed,
                                                args.misconceptions)
    topic = args.category.replace("_", " ")
    students = make_students(misconceptions)
    log = {"config": vars(args), "misconceptions": misconceptions,
           "students": {n: s["holds"] for n, s in students.items()}, "rounds": []}
    print("Misconceptions:", misconceptions, flush=True)

    # 1. Pretest: the students answer from the notes they came in with.
    log["notes_start"] = notes_of(students)
    pre = take_test(llm, students, topic, test)

    # 2. Teach: the tutor explains, then each student rewrites their notes.
    levels = list(students) if args.per_level else ["all"]
    expl = {lv: tutor_explain(llm, topic, practice, level=None if lv == "all" else lv) for lv in levels}
    log["first_explanation"] = dict(expl)
    log["first_learned"] = study(llm, students, topic, expl)
    log["first_notes"] = notes_of(students)

    # 3-5. Practice, questions, critique, revise.
    for r in range(args.rounds):
        records = []
        print(f"Round {r + 1}/{args.rounds}: practice, questions, critique, revise", flush=True)
        for name, student in students.items():
            for p, a in zip(practice, student_answers(llm, student, topic, practice)):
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
        rewritten = []
        for lv in levels:
            # Nothing went wrong for this audience: keep the explanation. Asking
            # for a rewrite with no errors to fix made the tutor invent some.
            if not any(not x["correct"] and lv in ("all", x["student"]) for x in records):
                continue
            if args.critic:
                fb, label = critic_feedback(review, None if lv == "all" else lv), "Critic feedback"
            else:  # no critic: the tutor reads the same wrong work the critic would
                fb = "\n".join(f"{x['student']}: {x['problem_text']} | work: {x['work'][:200]}"
                               f" | answer: {x['answer']}" for x in records
                               if not x["correct"] and lv in ("all", x["student"]))[:6000]
                label = "Students' wrong practice answers"
            qs = list(questions.values()) if lv == "all" else [questions[lv]] if lv in questions else []
            expl[lv] = tutor_explain(llm, topic, practice, level=None if lv == "all" else lv,
                                     previous=expl[lv], feedback=fb, questions=qs,
                                     feedback_label=label)
            rewritten.append(lv)
        # Students study only a lesson that changed.
        learned = study(llm, students, topic, expl, only=rewritten)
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
                              "learned": learned, "notes": notes_of(students),
                              "critic_accuracy": hits / total if total else None})

    # 6. Posttest: from the students' final notes, with no lesson in view.
    post = take_test(llm, students, topic, test)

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
    # Every run gets its own folder, named by when it finished, so a rerun
    # never overwrites an earlier result. The reply cache stays in runs/ and
    # is shared, so setups of the same seed still reuse each other's replies.
    folder = os.path.join(OUT_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}_{fname[4:-5]}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, fname)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, default=str, ensure_ascii=False)
    print()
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
    ap.add_argument("--backend", choices=["transformers", "ollama"],
                    default=os.environ.get("LLM_BACKEND", "transformers"),
                    help="transformers needs an NVIDIA GPU; ollama runs on any machine "
                         "with a local Ollama server (also settable with LLM_BACKEND)")
    ap.add_argument("--gpu-layers", type=int, default=None,
                    help="ollama only: how many model layers to put on the GPU "
                         "(default: Ollama decides; lower it if the model fails to load)")
    ap.add_argument("--batch-size", type=int, default=8,
                    help="transformers only: problems the GPU answers at once "
                         "(lower it if you run out of GPU memory)")
    run(ap.parse_args())
