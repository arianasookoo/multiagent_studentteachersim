"""The five agents. Each function is one agent doing one job: it builds that
agent's prompt from only the information the agent is allowed to see."""

from collections import Counter

from llm import parse_json
from prompts import (CRITIC_SYSTEM, DESCRIPTIONS, MISCONCEPTION_BELIEFS, STUDENT_SCOPE,
                     STUDENT_SYSTEM, TUTOR_SYSTEM)


def make_students(misconceptions):
    a, b, _ = misconceptions
    def beliefs(names):
        if not names:
            return "You understand this topic well and solve problems carefully and correctly."
        lines = [f"- {DESCRIPTIONS.get(n, n)} {STUDENT_SCOPE.get(n, '')}".rstrip() for n in names]
        return MISCONCEPTION_BELIEFS.format(methods="\n".join(lines))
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


def critic_feedback(review, level=None):
    """Turn the critic's review into the text the tutor reads: per student,
    the misconceptions it diagnosed (with what they mean) and its advice."""
    advice = review.get("advice")
    advice = advice if isinstance(advice, dict) else {}
    found = {}
    for d in review.get("diagnoses") or []:
        if isinstance(d, dict) and d.get("misconception") in DESCRIPTIONS:
            found.setdefault(d.get("student"), Counter())[d["misconception"]] += 1
    names = [level] if level else list(dict.fromkeys(list(found) + list(advice)))
    lines = []
    for name in names:
        lines.append(f"{name}:")
        for m, n in found.get(name, Counter()).most_common():
            lines.append(f"  wrong method behind {n} wrong answer(s): {m}. "
                         f"The student wrongly thinks: \"{DESCRIPTIONS[m]}\"")
        if advice.get(name):
            lines.append(f"  advice: {advice[name]}")
    return "\n".join(lines)


def tutor_explain(llm, topic, practice, level=None, previous=None, feedback=None, questions=None,
                  feedback_label="Critic feedback"):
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
        # The same closing instruction with and without the critic, so the
        # two setups differ only in what the feedback contains.
        user += (f"\n{feedback_label}:\n{feedback}\n\nRewrite your explanation. Cover every "
                 "wrong method the students actually used above, and no other mistakes. For "
                 "each one: say what the wrong method is, say that it is never a valid way to "
                 "solve a problem, and show the right method on a fresh example.")
    return llm.chat(TUTOR_SYSTEM.format(topic=topic), user, max_new_tokens=1024, tag=level or "all")


def critic_review(llm, topic, records, misconceptions):
    catalog = "\n".join(f"- {n}: {DESCRIPTIONS.get(n, '')}" for n in misconceptions)
    wrong = [r for r in records if not r["correct"]]
    work = "\n".join(
        f"[{r['student']} | id {r['problem_hash']}] {r['problem_text']} | correct: {r['correct_answer']}"
        f" | student work: {r['work']} | student answer: {r['answer']}" for r in wrong)
    user = (f"Topic: {topic}\nKnown misconceptions (each is a wrong method, written the way a "
            f"student who holds it would say it):\n{catalog}\n\n"
            f"Wrong practice answers:\n{work or '(none)'}")
    return parse_json(llm.chat(CRITIC_SYSTEM, user, max_new_tokens=1024, temperature=0, tag="critic"))
