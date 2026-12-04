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

    def __init__(self, cache_path, mock=False, backend="transformers", gpu_layers=None,
                 batch_size=8):
        self.batch_size = max(1, batch_size)
        self.mock = mock
        self.backend = backend
        self.gpu_layers = gpu_layers
        self.cache_path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    # Skip replies saved before reasoning-only replies were
                    # caught (see final_answer), and empty ones (still cut off
                    # after the retry), so they are asked again.
                    if row["reply"].strip() and not REASONING_ONLY.match(row["reply"]):
                        self.cache[row["key"]] = row["reply"]
        if not self.mock and self.backend == "transformers":
            from transformers import pipeline
            self.pipe = pipeline("text-generation", model=MODEL_ID,
                                 torch_dtype="auto", device_map="auto")
            # Tutor, critic and study calls each depend on the previous reply,
            # so they can't be batched; hide transformers' advice to do so.
            import logging
            logging.getLogger("transformers.pipelines.base").addFilter(
                lambda r: "pipelines sequentially on GPU" not in r.getMessage())
            # Batched generation pads prompts; a decoder-only model needs the
            # padding on the left so every reply starts right after its prompt.
            tok = self.pipe.tokenizer
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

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
        return self.chat_many([(system, user)], max_new_tokens, temperature, tag)[0]

    def chat_many(self, prompts, max_new_tokens=768, temperature=0.7, tag=""):
        """Answer several independent (system, user) prompts. On the
        transformers backend the uncached ones go to the GPU in batches,
        which is much faster than one at a time. Replies come back in order."""
        # gpt-oss reads its reasoning effort from the system prompt;
        # "low" keeps replies fast and leaves tokens for the answer.
        prompts = [("Reasoning: low\n\n" + system, user) for system, user in prompts]
        keys = [hashlib.sha256(json.dumps([s, u, temperature, tag]).encode()).hexdigest()
                for s, u in prompts]
        todo, seen = [], set()
        for i, k in enumerate(keys):  # uncached, and each distinct prompt once
            if k not in self.cache and k not in seen:
                seen.add(k)
                todo.append(i)
        if todo:
            if self.mock:
                replies = [mock_reply(*prompts[i]) for i in todo]
            elif self.backend == "ollama":
                replies = []
                for i in todo:
                    reply = self._ollama(*prompts[i], max_new_tokens, temperature).strip()
                    if not reply:  # the reasoning used up every token; allow more once
                        reply = self._ollama(*prompts[i], max_new_tokens * 2, temperature).strip()
                    replies.append(reply)
            else:
                replies = self._generate([prompts[i] for i in todo], max_new_tokens, temperature)
                # The reasoning used up every token; allow more once, as with Ollama.
                cut = [n for n, reply in enumerate(replies) if not reply]
                if cut:
                    again = self._generate([prompts[todo[n]] for n in cut],
                                           max_new_tokens * 2, temperature)
                    for n, reply in zip(cut, again):
                        replies[n] = reply
            with open(self.cache_path, "a", encoding="utf-8") as f:
                for i, reply in zip(todo, replies):
                    self.cache[keys[i]] = reply
                    f.write(json.dumps({"key": keys[i], "reply": reply}) + "\n")
            self.calls = getattr(self, "calls", 0) + len(todo)
            if not self.mock:  # real calls are slow, so show that the run is alive
                print(f"\rmodel calls finished: {self.calls}", end="", flush=True)
        return [self.cache[k] for k in keys]

    def _generate(self, prompts, max_new_tokens, temperature):
        gen = {"max_new_tokens": max_new_tokens}
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature)
        else:
            gen.update(do_sample=False)
        chats = [[{"role": "system", "content": s}, {"role": "user", "content": u}]
                 for s, u in prompts]
        replies = []
        for b in range(0, len(chats), self.batch_size):
            chunk = chats[b:b + self.batch_size]
            out = self.pipe(chunk, batch_size=len(chunk), **gen)
            for o in out:
                replies.append(final_answer(o[0]["generated_text"][-1]["content"]))
            if not self.mock:
                print(f"\rmodel calls finished: {getattr(self, 'calls', 0) + len(replies)}",
                      end="", flush=True)
        return replies


# gpt-oss writes its reasoning as "analysis...", then "assistantfinal" and the answer.
REASONING_ONLY = re.compile(r"analysis\S")


def final_answer(text):
    """The answer part of a raw transformers reply. A reply that ran out of
    tokens while still reasoning has no answer, and counts as empty: its
    reasoning quotes the prompt, so parsing it would pick up the wrong JSON."""
    if "assistantfinal" in text:
        return text.split("assistantfinal")[-1].strip()
    return "" if REASONING_ONLY.match(text) else text.strip()


def mock_reply(system, user):
    if "You are the critic" in system:
        return json.dumps({"diagnoses": [], "advice": {"novice": "Contrast the rule with a worked example.",
                                                       "intermediate": "Check edge cases.",
                                                       "advanced": "Go deeper."}})
    if "You are a math tutor" in system:
        return "Explanation: work each step carefully. Worked example included."
    if '"changes"' in system:
        return json.dumps({"learned": "mock lesson",
                           "changes": [{"replaces": 1, "method": "mock method"},
                                       {"replaces": 0, "method": "second mock method"}]})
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
