# Tutor Student Simulation

A multi-agent simulation where a tutor teaches a math topic to three students with different levels of understanding, and a critic diagnoses the students' mistakes using expert-labeled misconceptions and feeds that diagnosis back to the tutor. We measure whether this feedback loop raises posttest scores more than a tutor that explains once.

> CMPSC 448 Final Project |
> Team leader: Ariana Sookoo | Members: Raj Mamidala, Aditya Raj

## Agents

All five agents run on the same model (`openai/gpt-oss-20b`), each with its own system prompt and its own view of the information.

| Agent | Role | Information available |
|---|---|---|
| **Tutor** | Patient teacher who adapts explanations to the whole group of students | Topic notes, student answers and questions, critic feedback. No test questions. |
| **Student 1 (novice)** | Weak on prerequisites; holds 2 misconceptions | Only what the tutor says. No answer keys or test questions. |
| **Student 2 (intermediate)** | Knows the prerequisites; holds 1 misconception | Only what the tutor says. No answer keys or test questions. |
| **Student 3 (advanced)** | Solid understanding; asks for deeper explanations | Only what the tutor says. No answer keys or test questions. |
| **Critic** | Identifies the misconception behind each wrong answer and advises the tutor | Practice questions, answer keys, MalruleLib misconception labels. No test questions. |

## How a session runs

1. **Pretest:** each student solves the held-out test problems with no explanation.
2. **Teach:** the tutor writes an explanation of the topic with a worked example.
3. **Practice:** students solve practice problems, and each student with a wrong answer asks the tutor one question.
4. **Critique:** the critic names the misconception behind each wrong answer and gives the tutor advice for each student.
5. **Revise:** the tutor rewrites its explanation using the questions and feedback. Steps 3–5 repeat for `--rounds` rounds.
6. **Posttest:** students solve the test problems again with the final explanation in context.

With `--rounds 0` the loop is skipped. That is the baseline: the tutor explains once, with no feedback.

## Dataset

We use the algebra problems from [MalruleLib](https://github.com/sonkar-lab/malrulelib), stored in `data/raw_data_algebra.csv`: 180 problems covering 6 misconceptions ("malrules"). The columns we use:

| Column | Used for |
|---|---|
| `category` | The topic taught in a session (`algebra`) |
| `malrule_name` | The misconception a problem targets |
| `problem_text` | The problem shown to students |
| `correct_answer` | Grading; shown only to the tutor (practice problems) and the critic |

| Misconception | Problems | Example |
|---|---|---|
| `Variable-Letter-Has-Value` | 49 | `a + 1 = 9` gives `a = 1` (a is the 1st letter) |
| `Distribute-Over-Non-Distributive Malrule` | 45 | `(x+9)²` gives `x² + 81`; `√(9+16)` gives `3 + 4 = 7` |
| `Cancel-Across-Equals` | 36 | `3x = 2x + 3`: cross out 2x, so `x = 1` |
| `Change-Side-Change-Sign` | 10 | `3x + 9 = 117` gives `3x = 117 + 9` |
| `Divide-One-Term-Only` | 10 | `4x + 18 = 58` gives `x + 18 = 14.5` |
| `Forget-Negative-Division` | 7 | `-3x < -17` gives `x < 5.67` |

Counts are after removing three kinds of problem, which leaves 157:
- duplicates;
- 6 problems whose answer key is a sentence (e.g. `6x = 2x + 16 has larger solution`), which cannot be graded by value;
- 8 problems whose answer key is wrong, listed in `BAD_KEYS` in `problems.py` (e.g. `14x + -29 = 7x + 13` has key −2.29, but the answer is 6).

The plain-English description of each misconception, used in the student personas and the critic's catalog, is in `DESCRIPTIONS` in `prompts.py`, next to the system prompt of every agent.

The algebra file has no problem ID or misconception-answer column, so the script:
- makes a problem ID from a hash of the problem text,
- fixes text garbled by a wrong encoding (`(x+9)Â²` becomes `(x+9)²`),
- scores the critic against the misconception we gave the student (see [Output](#output)).

For each run, the script takes the 3 most common misconceptions and splits their problems into 6 practice and 20 test problems per misconception, so no test problem appears during practice. They are ordered `Distribute-Over-Non-Distributive Malrule`, `Cancel-Across-Equals`, `Variable-Letter-Has-Value` (`DEFAULT_ORDER` in `problems.py`). The novice holds the first two and the intermediate student holds the first; no student holds the third, so its problems act as a control. `Variable-Letter-Has-Value` is the control because the model would not hold it naturally: in pilots it either ignored the belief or announced it ("y = 4, but using my belief y = 25"). Use `--misconceptions` to pick others.

## Setup

You need a GPU with about 16 GB of memory for gpt-oss-20b, such as a Colab L4 or A100.

```bash
pip install -r requirements.txt
```

To test the code without a GPU, use the built-in stand-in model:

```bash
python simulator.py --mock --rounds 1 --n-test 3
```

## Usage

```bash
python simulator.py --rounds 0                         # baseline: explain once
python simulator.py --rounds 2                         # full loop, 2 feedback rounds
python simulator.py --rounds 2 --no-critic             # baseline: tutor reads the wrong work itself
python simulator.py --rounds 2 --per-level             # one explanation per student
python simulator.py --rounds 2 --misconceptions Cancel-Across-Equals Variable-Letter-Has-Value "Distribute-Over-Non-Distributive Malrule"
```

| Flag | Default | Meaning |
|---|---|---|
| `--data` | `data/raw_data_algebra.csv` | Problems CSV |
| `--category` | `algebra` | Category to teach |
| `--misconceptions` | 3 most common | The 3 misconceptions to use; the novice holds the first two |
| `--rounds` | `2` | Feedback rounds; `0` is the baseline |
| `--no-critic` | off | Remove the critic |
| `--per-level` | off | Tutor writes a separate explanation for each student |
| `--n-practice` | `6` | Practice problems per misconception |
| `--n-test` | `20` | Test problems per misconception |
| `--seed` | `0` | Controls the practice/test split and the cache; run seeds 0, 1 and 2 for each setup |
| `--mock` | off | Use a stand-in model to test the code without a GPU |

Replies are cached in `runs/cache_seed<N>.jsonl`, so rerunning the same setup costs no extra model calls. Delete the cache to get fresh replies. Mock runs use a separate cache.

## Output

Each run saves `runs/run_<category>_r<rounds>_<critic|nocritic>_<shared|perlevel>_s<seed>.json` and prints a summary per student:

| Field | Meaning |
|---|---|
| `pre`, `post` | Test accuracy before and after teaching |
| `gain` | `post - pre` |
| `normalized_gain` | `(post - pre) / (1 - pre)`, so students with little room to improve are compared fairly |
| `pre_held_accuracy`, `post_held_accuracy` | Accuracy on problems that target a misconception the student holds (`null` for the advanced student) |
| `pre_by_misconception`, `post_by_misconception` | Accuracy on each misconception's problems |

Each round in the log also stores every practice answer, the students' questions, the critic's review, the tutor's explanations and `critic_accuracy`. Critic accuracy is scored on wrong answers to problems that target a misconception the student holds; the true label is that misconception. With `--data data/raw_data.csv`, which has a `malrule_answer` column, it is scored on answers that match the misconception answer instead, and the summary also reports `pre_misconception_rate` and `post_misconception_rate`.

Answers are compared by value with sympy: `x = 3` matches `3`, `81 + 18x + x^2` matches `x² + 18x + 81`, and `x > 17/3` matches `x > 5.67` (numbers within 0.01 count as equal, to allow for rounding), and `√14` or `\sqrt{14}` matches `3.74`.

## Viewing a session

`viewer.html` replays a saved run step by step: pretest, the tutor's explanation, practice and questions, the critic's review, the revised explanation, posttest and results. It can show two runs side by side, e.g. the critic run next to the baseline.

```bash
python make_viewer_data.py   # collects runs/run_*.json into viewer_data.js
```

Then open `viewer.html` in a browser. It needs no model, GPU or server.

`classroom.html` plays the same runs as a pixel-art classroom scene: the tutor at the board, the three students at their desks and the critic at the back, with a dialogue box, a running log and each student's score before and after. Use it for the demo and `viewer.html` for the full detail. Run the script again after new runs finish. Mock runs are left out.

## Experiments

| Comparison | Command flags | What it shows |
|---|---|---|
| **Tutor alone vs. tutor with critic (main)** | `--rounds 2 --no-critic` vs. `--rounds 2` | Whether the critic adds anything |
| No feedback (reference) | `--rounds 0` | What one explanation achieves on its own |
| Number of rounds | `--rounds 1/2/3` | How many rounds are worth the cost |
| Shared vs. per-level | `--rounds 2` vs. `--rounds 2 --per-level` | Whether tailoring to each student helps |

The main comparison holds the amount of instruction equal: both tutors get the same number of rounds, the same student questions and the same closing instruction, and the tutor without a critic reads the students' wrong work directly. The only difference is the critic's diagnosis. `--rounds 0` gets less instruction, so it is a reference point, not the baseline.

Before running these, check the personas: on the pretest, accuracy should rank novice < intermediate < advanced, and the novice's `pre_held_accuracy` should be low. If not, fix the student prompts first.

## Files

```
simulator.py               # runs one session and scores it (the entry point)
prompts.py                 # the text each agent is given
agents.py                  # tutor, students and critic: one function per job
llm.py                     # the model and its reply cache
problems.py                # loading and splitting the problems
grading.py                 # comparing answers by value
viewer.html                # step-by-step replay of saved runs
classroom.html             # the same runs as a pixel-art classroom scene
make_viewer_data.py        # builds viewer_data.js for the viewer
data/raw_data_algebra.csv  # algebra problems used by default
runs/cache_seed<N>.jsonl   # cached model replies (created on first run)
runs/run_*.json            # one log per run
```

## Acknowledgments

Problems and misconceptions come from MalruleLib: *MalruleLib: Large-Scale Executable Misconception Reasoning with Step Traces for Modeling Student Thinking in Mathematics* ([arXiv:2601.03217](https://arxiv.org/abs/2601.03217)), ACL 2026.
