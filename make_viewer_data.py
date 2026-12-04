"""Collect the saved runs into viewer_data.js so viewer.html can show them.

Run from the project root, any time after a run finishes:
    python make_viewer_data.py
To show runs saved in another folder (e.g. results made on another machine):
    python make_viewer_data.py runs_friend
Then open viewer.html in a browser. Nothing in the runs folder is modified.
"""

import glob
import hashlib
import json
import os
import re
import sys

import simulator as sim
from agents import tutor_explain
from problems import DEFAULT_DATA, ROOT, load_problems, load_split
from prompts import DESCRIPTIONS


RUNS_DIR = sim.OUT_DIR


class CacheOnly:
    """Looks replies up in a run's cache file. Never calls a model and never
    writes, so it is safe to use while a run is in progress."""

    def __init__(self, path):
        self.cache = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                        self.cache[row["key"]] = row["reply"]
                    except (json.JSONDecodeError, KeyError):
                        pass  # a line still being written

    def chat(self, system, user, max_new_tokens=768, temperature=0.7, tag=""):
        system = "Reasoning: low\n\n" + system
        key = hashlib.sha256(json.dumps([system, user, temperature, tag]).encode()).hexdigest()
        return self.cache.get(key)


def first_explanation(log):
    """The tutor's first explanation is not stored in the run log, so rebuild
    its prompt and look the reply up in the cache."""
    cfg = log["config"]
    try:
        df = load_problems(DEFAULT_DATA, cfg["category"])
        _, practice, _ = load_split(df, cfg["n_practice"], cfg["n_test"], cfg["seed"],
                                        cfg.get("misconceptions"))
        cache = f"cache_seed{cfg['seed']}{'_mock' if cfg.get('mock') else ''}.jsonl"
        llm = CacheOnly(os.path.join(RUNS_DIR, cache))
        levels = list(log["students"]) if cfg.get("per_level") else ["all"]
        topic = cfg["category"].replace("_", " ")
        return {lv: tutor_explain(llm, topic, practice, level=None if lv == "all" else lv)
                for lv in levels}
    except Exception as e:  # the viewer still works without it
        print("  could not rebuild the first explanation:", e)
        return {}


def label(cfg):
    if cfg["rounds"] == 0:
        kind = "One explanation, no feedback"
    else:
        kind = "Tutor with critic" if cfg["critic"] else "Tutor alone (baseline)"
        kind += f", {cfg['rounds']} round{'s' if cfg['rounds'] > 1 else ''}"
    if cfg.get("per_level"):
        kind += ", one explanation per student"
    return f"{kind}, seed {cfg['seed']}"


def latest_runs(folder):
    """One result file per setup: the newest. Each run is saved in its own
    folder named by date and time; a file directly in the runs folder is from
    before that and counts as the oldest."""
    newest = {}
    dated = [p for p in glob.glob(os.path.join(folder, "*", "run_*.json"))
             if re.match(r"\d{8}-\d{6}_", os.path.basename(os.path.dirname(p)))]
    for path in sorted(glob.glob(os.path.join(folder, "run_*.json"))) + sorted(dated):
        if not path.endswith("_mock.json"):
            newest[os.path.basename(path)] = path
    return [newest[name] for name in sorted(newest)]


def main():
    global RUNS_DIR
    if len(sys.argv) > 1:
        RUNS_DIR = os.path.abspath(sys.argv[1])
    if not os.path.isdir(RUNS_DIR):
        sys.exit(f"No such folder: {RUNS_DIR}")
    runs = []
    for path in latest_runs(RUNS_DIR):
        with open(path, encoding="utf-8") as f:
            log = json.load(f)
        if "results" not in log:
            continue
        log["config"]["data"] = os.path.basename(log["config"].get("data", ""))
        log["file"] = os.path.basename(path)
        log["label"] = label(log["config"])
        if "first_explanation" not in log:  # runs saved before it was logged
            log["first_explanation"] = first_explanation(log)
        log["descriptions"] = {m: DESCRIPTIONS.get(m, "") for m in log["misconceptions"]}
        runs.append(log)
        print("added", log["file"], "-", log["label"])
    out = os.path.join(ROOT, "viewer_data.js")
    with open(out, "w", encoding="utf-8") as f:
        f.write("window.RUNS = " + json.dumps(runs, ensure_ascii=False) + ";\n")
    print(f"Wrote {out} with {len(runs)} run(s). Open viewer.html to see them.")


if __name__ == "__main__":
    main()
