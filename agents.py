"""The five agents. Each function is one agent doing one job: it builds that
agent's prompt from only the information the agent is allowed to see."""

from collections import Counter

from llm import parse_json
from prompts import (CRITIC_SYSTEM, DESCRIPTIONS, LEARN_TASK, NO_MISCONCEPTION_NOTES,
                     NOTES_HEADER, QUESTION_TASK, SOLVE_TASK, STUDENT_SCOPE,
                     STUDENT_SYSTEMS, TUTOR_SYSTEM)


def make_students(misconceptions):
    """The three students. `holds` is what each was given at the start and
    never changes; `notes` is what the student knows now and changes whenever
    the student studies a lesson."""
    a, b, _ = misconceptions
    def notes(names):
        if not names:
            return NO_MISCONCEPTION_NOTES
        return "\n".join(f"- {DESCRIPTIONS.get(n, n)} {STUDENT_SCOPE.get(n, '')}".rstrip()
                         for n in names)
    return {
        "novice": {"label": "novice", "holds": [a, b], "notes": notes([a, b])},
        "intermediate": {"label": "intermediate", "holds": [a], "notes": notes([a])},
        "advanced": {"label": "advanced", "holds": [], "notes": notes([])},
    }


def student_system(student, topic, task):
    """Who the student is, what they know right now, and what to do."""
    persona = STUDENT_SYSTEMS[student["label"]].format(topic=topic)
    return f"{persona}\n\n{NOTES_HEADER}\n{student['notes']}\n\n{task}"


def student_answer(llm, student, topic, problem):
    """The student sees the problem and their own notes, never the lesson."""
    return student_answers(llm, student, topic, [problem])[0]


def student_answers(llm, student, topic, problems):
    """One student answers several problems. The problems don't see each
    other, so the model can work on them as one batch."""
    replies = llm.chat_many([(student_system(student, topic, SOLVE_TASK),
                              f"Problem: {p['problem_text']}") for p in problems],
                            max_new_tokens=512, tag=student["label"])
    return [{"work": str(r.get("work", "")), "answer": str(r.get("answer", ""))}
            for r in map(parse_json, replies)]


def student_learn(llm, student, topic, lesson):
    """The student studies a lesson and rewrites their notes. Returns the
    student's one-sentence account of what they took from it."""
    reply = parse_json(llm.chat(student_system(student, topic, LEARN_TASK),
                                f"The tutor's lesson:\n{lesson}",
                                max_new_tokens=768, tag="learn-" + student["label"]))
    notes = reply.get("notes")
    if isinstance(notes, list):
        notes = "\n".join(str(n) for n in notes)
    if isinstance(notes, str) and notes.strip():  # an unreadable reply changes nothing
        student["notes"] = notes.strip()
    return str(reply.get("learned", ""))


def student_question(llm, student, topic, explanation, record):
    user = (f"Your tutor explained:\n{explanation}\n\nYou answered "
            f"'{record['problem_text']}' with {record['answer']}. "
            "Ask the tutor the one question you are most confused about.")
    return parse_json(llm.chat(student_system(student, topic, QUESTION_TASK), user,
                               max_new_tokens=256, tag="q")).get("question", "")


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
