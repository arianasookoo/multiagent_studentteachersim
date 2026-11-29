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

We use [MalruleLib](https://github.com/sonkar-lab/malrulelib) (`data/raw_data.csv`): 4,991 generated math problems covering 101 misconceptions ("malrules") in 22 categories. The columns we use:

| Column | Used for |
|---|---|
| `category` | The topic taught in a session (default `fractions`) |
| `malrule_name` | The misconception a problem targets; ground truth for the critic |
| `problem_text` | The problem shown to students |
| `correct_answer` | Grading; shown only to the tutor (practice problems) and the critic |
| `malrule_answer` | The answer a student with that misconception would give |
| `problem_hash` | Problem ID, used to split practice and test |

Each misconception's plain-English description is read from `malrules/<category>/<name>/malrule_algorithm.py` and used in the student personas.

For each run, the script takes the 3 most common misconceptions in the chosen category and splits their problems into 6 practice and 20 test problems per misconception, so no test problem appears during practice. The novice holds the first two misconceptions and the intermediate student holds the first.

## Setup

You need a GPU with about 16 GB of memory for gpt-oss-20b, such as a Colab L4 or A100.

```bash
git clone https://github.com/sonkar-lab/malrulelib
cd malrulelib
# copy simulator.py into this folder
pip install torch transformers accelerate pandas
```

To test the code without a GPU, use the built-in stand-in model:

```bash
MOCK_LLM=1 python simulator.py --rounds 1 --n-test 3
```

If `simulator.py` is not in the malrulelib folder, point it to the repo with `MALRULE_REPO=/path/to/malrulelib`.

## Usage

```bash
python simulator.py --rounds 0                         # baseline: explain once
python simulator.py --rounds 2                         # full loop, 2 feedback rounds
python simulator.py --rounds 2 --no-critic             # tutor reads raw wrong answers itself
python simulator.py --rounds 2 --per-level             # one explanation per student
python simulator.py --rounds 2 --category decimals     # another topic
```

| Flag | Default | Meaning |
|---|---|---|
| `--category` | `fractions` | MalruleLib category to teach |
| `--rounds` | `2` | Feedback rounds; `0` is the baseline |
| `--no-critic` | off | Remove the critic |
| `--per-level` | off | Tutor writes a separate explanation for each student |
| `--n-practice` | `6` | Practice problems per misconception |
| `--n-test` | `20` | Test problems per misconception |
| `--seed` | `0` | Controls the practice/test split and the cache; run seeds 0, 1 and 2 for each setup |

Replies are cached in `cache_seed<N>.jsonl`, so rerunning the same setup costs no extra model calls. Delete the cache to get fresh replies.

## Output

Each run saves `run_<category>_r<rounds>_<critic|nocritic>_<shared|perlevel>_s<seed>.json` and prints a summary per student:

| Field | Meaning |
|---|---|
| `pre`, `post` | Test accuracy before and after teaching |
| `gain` | `post - pre` |
| `normalized_gain` | `(post - pre) / (1 - pre)`, so students with little room to improve are compared fairly |
| `pre_misconception_rate`, `post_misconception_rate` | Share of answers matching the misconception answer |

Each round in the log also stores every practice answer, the students' questions, the critic's review, the tutor's explanations and `critic_accuracy`. Critic accuracy is the share of misconception-matching answers that the critic labeled with the correct misconception.

Answers are compared by value, so `3/1` matches `3` and `0.5` matches `1/2`.

## Experiments

| Comparison | Command flags | What it shows |
|---|---|---|
| Baseline vs. full loop | `--rounds 0` vs. `--rounds 2` | Whether the feedback loop helps |
| Number of rounds | `--rounds 0/1/2/3` | How many rounds are worth the cost |
| With vs. without critic | `--rounds 2` vs. `--rounds 2 --no-critic` | Whether the critic adds anything |
| Shared vs. per-level | `--rounds 2` vs. `--rounds 2 --per-level` | Whether tailoring to each student helps |

Before running these, check the personas: on the pretest, accuracy should rank novice < intermediate < advanced, and the novice's misconception rate should be high. If not, fix the student prompts first.

## Files

```
simulator.py               # agents, session loop, metrics
README.md
cache_seed<N>.jsonl        # cached model replies (created on first run)
run_*.json                 # one log per run
```

## Acknowledgments

Problems and misconceptions come from MalruleLib: *MalruleLib: Large-Scale Executable Misconception Reasoning with Step Traces for Modeling Student Thinking in Mathematics* ([arXiv:2601.03217](https://arxiv.org/abs/2601.03217)), ACL 2026.
