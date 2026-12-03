"""The model every agent talks to, with a disk cache of its replies."""

import hashlib
import json
import os
import re
import urllib.error
import urllib.request

MODEL_ID = "openai/gpt-oss-20b"
OLLAMA_MODEL = "gpt-oss:20b"
OLLAMA_URL = "http://localhost:11434"


class LLM:
    """One shared model for every agent. Caches replies on disk so a rerun
    with the same prompts costs nothing."""

    def __init__(self, cache_path, mock=False, backend="transformers", gpu_layers=None):
        self.mock = mock
        self.backend = backend
        self.gpu_layers = gpu_layers
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    self.cache[row["key"]] = row["reply"]
        if not self.mock and self.backend == "transformers":
            from transformers import pipeline
            self.pipe = pipeline("text-generation", model=MODEL_ID,
                                 torch_dtype="auto", device_map="auto")

    def _ollama(self, system, user, max_new_tokens, temperature):
        """Ask a local Ollama server. It keeps the model's reasoning in a
        separate field, so the content is already just the final answer."""
        body = {"model": OLLAMA_MODEL, "stream": False, "think": "low",
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}],
                "options": {"temperature": temperature, "num_predict": max_new_tokens,
                            "num_ctx": 8192}}
        if self.gpu_layers is not None:
            body["options"]["num_gpu"] = self.gpu_layers
        req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3600) as resp:
                return json.load(resp)["message"]["content"]
        except urllib.error.HTTPError as e:
            raise SystemExit(f"Ollama error {e.code}: {e.read().decode(errors='replace')}\n"
                             f"Have you run `ollama pull {OLLAMA_MODEL}`?")
        except urllib.error.URLError as e:
            raise SystemExit(f"Could not reach Ollama at {OLLAMA_URL} ({e.reason}). "
                             "Is the Ollama app running?")

    def chat(self, system, user, max_new_tokens=768, temperature=0.7, tag=""):
        # gpt-oss reads its reasoning effort from the system prompt;
        # "low" keeps replies fast and leaves tokens for the answer.
        system = "Reasoning: low\n\n" + system
        key = hashlib.sha256(json.dumps([system, user, temperature, tag]).encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self.mock:
            reply = mock_reply(system, user)
        elif self.backend == "ollama":
            reply = self._ollama(system, user, max_new_tokens, temperature).strip()
            if not reply:  # the reasoning used up every token; allow more once
                reply = self._ollama(system, user, max_new_tokens * 2, temperature).strip()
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
        self.calls = getattr(self, "calls", 0) + 1
        if not self.mock:  # real calls are slow, so show that the run is alive
            print(f"\rmodel calls finished: {self.calls}", end="", flush=True)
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
    if "rewrite your notes." in system:
        return json.dumps({"learned": "mock lesson", "notes": "mock notes"})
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
