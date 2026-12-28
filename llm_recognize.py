"""LLM stage: name the complex action from the ST-GCN's sequence of sub-action guesses.

    ST-GCN (per 2-s window): "0.0-2.1 s: brushing teeth 0.62 | brushing hair 0.11 | ..."
    LLM (Gemini):            complex action + medical/everyday + short explanation

The LLM never sees skeleton numbers, only the action names the ST-GCN produced, with
its top-3 guesses and their probabilities for every window (the top guess alone is
right only about half the time, so the alternatives matter).

Backends
    gemini : Google Gemini API (free tier available). Needs   pip install google-genai
             and an API key from Google AI Studio in the environment variable
             GEMINI_API_KEY  (PowerShell:  $env:GEMINI_API_KEY="your-key")
    mock   : a simple rule-based stand-in (no LLM) used only to test the code

Answers are cached in runs/llm_cache.json, so the same question is never sent twice
(re-running an evaluation costs nothing), and rate-limit errors (429) are retried
with increasing waits.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import time

from prepare_ntu import NTU_ACTIONS

MEDICAL = list(range(41, 50))
DEFAULT_MODEL = "gemini-3.8-flash"


# ---------------------------------------------------------------------------
# What the LLM is told
# ---------------------------------------------------------------------------
def class_definitions(classes, taxonomy="combo_taxonomy.json", medical="medical_sequences.json"):
    """{class name: [NTU action numbers]} for the classes the model knows."""
    tax = {k: [int(x[1:]) for x in v] for k, v in json.load(open(taxonomy)).items()}
    med = json.load(open(medical)) if os.path.exists(medical) else {}
    defs = {}
    for c in classes:
        if c == med.get("class_name", "Medical_Sequence"):
            defs[c] = MEDICAL
        elif c in tax:
            defs[c] = tax[c]
        elif "_or_" in c:              # merged classes, e.g. Homecoming_or_Full_Undress_Sequence
            parts = [p if p.endswith("_Sequence") else p + "_Sequence" for p in c.split("_or_")]
            acts = sorted({x for p in parts if p in tax for x in tax[p]})
            defs[c] = acts
    return defs


def describe_windows(probs, starts, ends, step, fps, top=3):
    """probs [n, 60] -> one text line per window with its top guesses."""
    lines = []
    for p, s, e in zip(probs, starts, ends):
        v, i = p.topk(top)
        guesses = " | ".join(f"{NTU_ACTIONS[int(k) + 1]} {float(x):.2f}" for x, k in zip(v, i))
        lines.append(f"{s * step / fps:5.1f}-{e * step / fps:5.1f} s: {guesses}")
    return "\n".join(lines)


def build_prompt(window_text, defs):
    med_names = ", ".join(NTU_ACTIONS[x] for x in MEDICAL)
    cls_lines = []
    for c, acts in defs.items():
        names = ", ".join(NTU_ACTIONS[x] for x in acts)
        if acts == MEDICAL:
            cls_lines.append(f"- {c}: any 3 or 4 of the medical actions ({names}), in any order")
        else:
            cls_lines.append(f"- {c}: 3 or 4 of [{names}], in any order")
    return f"""You recognise complex human activities from a skeleton-based action classifier.
A video was cut into overlapping ~2-second windows. For each window the classifier gives
its top 3 guesses of the short action being performed, with probabilities. The guesses are
noisy: the top guess is right only about half the time, so use the alternatives, the
probabilities and the overall pattern across windows.

Complex activities (choose exactly one name from this list):
{chr(10).join(cls_lines)}

Category rule: "medical" if the person performs any medical action ({med_names});
otherwise "everyday".

Classifier output for the video:
{window_text}

Reply with JSON only, in this exact form:
{{"complex_action": "<one name from the list>", "category": "medical" or "everyday",
 "detected_sequence": ["<short action>", "..."], "explanation": "<one or two sentences>"}}"""


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class LLM:
    def __init__(self, backend="gemini", model=DEFAULT_MODEL, cache="runs/llm_cache.json",
                 sleep=0.0, max_retries=6):
        self.backend, self.model, self.sleep, self.max_retries = backend, model, sleep, max_retries
        self.cache_path = cache
        self.cache = json.load(open(cache)) if cache and os.path.exists(cache) else {}
        self.calls = 0
        if backend == "gemini":
            try:
                from google import genai
                from google.genai import types
            except ImportError as e:
                raise SystemExit("Gemini needs:  pip install google-genai") from e
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise SystemExit('Set your key first.  PowerShell:  $env:GEMINI_API_KEY="your-key"')
            if not key.startswith("AIza"):
                print("note: Gemini API keys from Google AI Studio usually start with 'AIza'. "
                      "If calls fail, create one at aistudio.google.com -> Get API key.")
            # 3-minute limit per request (Gemini can think for a while; a blocked network
            # still gives an error instead of hanging forever)
            self._client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=180_000))
            self._config = types.GenerateContentConfig(temperature=0.0,
                                                       response_mime_type="application/json")

    def _key(self, prompt):
        return hashlib.sha1(f"{self.backend}|{self.model}|{prompt}".encode()).hexdigest()

    def ask(self, prompt, defs, mock_fn=None):
        k = self._key(prompt)
        if k in self.cache:
            return self.cache[k]
        if self.backend == "mock":
            text = (mock_fn or mock_answer)(prompt, defs)
        else:
            text = self._gemini(prompt)
            self.calls += 1
            if self.sleep:
                time.sleep(self.sleep)
        self.cache[k] = text
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            json.dump(self.cache, open(self.cache_path, "w"))
        return text

    def _gemini(self, prompt):
        wait = 10
        for attempt in range(self.max_retries):
            try:
                r = self._client.models.generate_content(model=self.model, contents=prompt,
                                                         config=self._config)
                return r.text
            except Exception as e:              # rate limit / temporary server errors -> retry
                msg = str(e)
                short = " ".join(msg.split())[:300]
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    if "limit: 0" in msg.replace("'", "").replace('"', ""):
                        raise SystemExit(
                            f"\nGemini says model '{self.model}' has NO free quota on your account.\n"
                            "List the models you can use:\n"
                            '  python -c "from google import genai; [print(m.name) for m in genai.Client().models.list()]"\n'
                            "then rerun with --model <a Flash or Flash-Lite name>.\n\nGemini's message: " + short)
                    if "PerDay" in msg or "per day" in msg.lower():
                        raise SystemExit("\nDaily free limit reached. Answers so far are saved; run the same "
                                         "command again tomorrow and it continues.\n\nGemini's message: " + short)
                if "timed out" in msg.lower() or "timeout" in type(e).__name__.lower():
                    if attempt >= 1:
                        raise SystemExit("\nNo reply from Gemini within 3 minutes (twice). Usually the network is "
                                         "blocking generativelanguage.googleapis.com (college/office Wi-Fi, "
                                         "firewall, VPN) or the key is not a Gemini API key. Try another "
                                         "network (e.g. phone hotspot) or a new key from AI Studio.")
                    print("   (no reply from Gemini within 3 minutes; trying once more)")
                    continue
                # dropped / refused connections are temporary too
                dropped = any(x in (msg + type(e).__name__) for x in (
                    "disconnected", "RemoteProtocolError", "ConnectError", "ConnectionReset",
                    "Connection aborted", "Connection reset", "ReadError", "WriteError"))
                if (dropped or any(x in msg for x in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500",
                                          "504", "DEADLINE_EXCEEDED"))) \
                        and attempt < self.max_retries - 1:
                    print(f"   (Gemini: {short[:160]} ... waiting {wait}s, attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait); wait = min(wait * 2, 60)
                    continue
                raise SystemExit(f"\nGemini error: {short}\n(Answers so far are saved; "
                                 "run the same command again to continue.)")
        raise SystemExit("\nGemini kept failing. Answers so far are saved; run the same command again to continue.")


def mock_answer(prompt, defs):
    """Rule-based stand-in for testing the code without an API key: scores each class
    by how much probability its actions get across the windows."""
    name_to_num = {v: k for k, v in NTU_ACTIONS.items()}
    score = {c: 0.0 for c in defs}
    med = 0.0
    for line in prompt.split("Classifier output for the video:")[1].split("Reply with JSON")[0].strip().splitlines():
        for part in line.split(": ", 1)[1].split(" | "):
            name, p = part.rsplit(" ", 1)
            n, p = name_to_num.get(name), float(p)
            if n is None:
                continue
            for c, acts in defs.items():
                if n in acts:
                    score[c] += p
            if n in MEDICAL:
                med = max(med, p)
    best = max(score, key=score.get)
    cat = "medical" if (med >= 0.3 or defs[best] == MEDICAL) else "everyday"
    return json.dumps({"complex_action": best, "category": cat, "detected_sequence": [],
                       "explanation": "mock backend (rule-based stand-in, not an LLM)"})


def parse_answer(text, classes):
    """Robust JSON parsing; snaps the class name to the closest valid one."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    c = str(d.get("complex_action", ""))
    if c not in classes:
        close = difflib.get_close_matches(c, classes, n=1, cutoff=0.0)
        d["complex_action_raw"] = c
        c = close[0] if close else classes[0]
    cat = str(d.get("category", "")).lower()
    d["complex_action"] = c
    d["category"] = "medical" if cat.startswith("med") else "everyday"
    d["parsed_ok"] = bool(m) and "complex_action_raw" not in d
    return d


# ---------------------------------------------------------------------------
# "The graph decides, the LLM explains"
# ---------------------------------------------------------------------------
def readable(name):
    return name.replace("_or_", " / ").replace("_", " ")


def build_explain_prompt(decision, timeline, defs):
    """decision: {"category", "category_confidence", "complex_action", "complex_confidence"}
    timeline: [{"name", "start_s", "end_s", "medical"}] detected short actions in order."""
    cls = decision["complex_action"]
    acts = defs.get(cls, [])
    members = ", ".join(NTU_ACTIONS[x] for x in acts)
    med_names = ", ".join(NTU_ACTIONS[x] for x in MEDICAL)
    tl = "\n".join(f"- {e['start_s']:.1f}-{e['end_s']:.1f} s: {e['name']}"
                   + (" (medical sign)" if e["medical"] else "") for e in timeline)
    return f"""You explain the decision of a video activity-recognition system to a non-expert
(e.g. a caregiver). The system has ALREADY decided; do not change or question its labels.

Decision:
- Category: {decision['category'].upper()} (confidence {decision['category_confidence']:.2f})
- Activity: {readable(cls)} (confidence {decision['complex_confidence']:.2f})
- This activity normally consists of: {members}
- Medical signs the system knows: {med_names}

Short actions the system detected, in time order (these detections can be wrong):
{tl}

Write 2-3 plain sentences explaining WHY the system reached this decision:
- refer to the detected actions and their times; mention ONLY actions listed above
- point out which detected actions fit the activity (and, if medical, which are medical signs)
- if the activity confidence is below 0.6, say clearly that the system is unsure and the
  result should be checked
- if the confidence is 0.6 or more but the detected actions mostly do not fit the activity,
  say that the individual actions were not recognised clearly and the decision rests mainly
  on the overall movement pattern (the system also uses movement details not listed here)
- no technical words (no "model", "window", "probability", "skeleton")

Reply with JSON only:
{{"explanation": "<2-3 sentences>", "key_evidence": ["<time>: <action>", "..."]}}"""


def template_explanation(decision, timeline, defs):
    """Rule-based explanation (no LLM, works offline)."""
    acts = set(defs.get(decision["complex_action"], []))
    name_to_num = {v: k for k, v in NTU_ACTIONS.items()}
    fit = [e for e in timeline if name_to_num.get(e["name"]) in acts]
    med = [e for e in timeline if e["medical"]]
    when = lambda e: f"{e['name']} ({e['start_s']:.1f}-{e['end_s']:.1f} s)"
    cat = decision["category"]
    parts = [f"The video was classified as {cat.upper()}, activity '{readable(decision['complex_action'])}'."]
    if fit:
        parts.append("This fits the actions detected: " + ", ".join(when(e) for e in fit) + ".")
    if cat == "medical" and med:
        parts.append("Medical signs seen: " + ", ".join(when(e) for e in med) + ".")
    elif cat == "everyday" and med:
        parts.append("A possible medical sign was briefly detected (" + ", ".join(when(e) for e in med)
                     + "), but not strongly enough to call the video medical.")
    unclear = len(fit) < max(1, (len(timeline) + 1) // 2)
    if decision["complex_confidence"] < 0.6:
        parts.append("The system is not confident about this, so please check the result.")
    elif unclear:
        parts.append("The individual short actions were not recognised clearly, so this decision rests "
                     "mainly on the overall movement pattern across the video.")
    return {"explanation": " ".join(parts),
            "key_evidence": [f"{e['start_s']:.1f}-{e['end_s']:.1f} s: {e['name']}" for e in (fit or timeline)],
            "source": "template"}


def explain_decision(decision, timeline, defs, llm=None):
    """Graph decision -> plain-language explanation. llm=None uses the template."""
    if llm is None:
        return template_explanation(decision, timeline, defs)
    prompt = build_explain_prompt(decision, timeline, defs)
    text = llm.ask(prompt, defs, mock_fn=lambda p, d: json.dumps(
        {k: v for k, v in template_explanation(decision, timeline, defs).items() if k != "source"}))
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    if not d.get("explanation"):                       # unreadable answer -> safe fallback
        out = template_explanation(decision, timeline, defs)
        out["source"] = "template (LLM answer unreadable)"
        return out
    # keep only evidence that refers to actions that were really detected
    names = {e["name"] for e in timeline}
    ev = [x for x in d.get("key_evidence", []) if any(n in str(x) for n in names)]
    return {"explanation": d["explanation"], "key_evidence": ev,
            "source": "gemini" if llm.backend == "gemini" else llm.backend}
