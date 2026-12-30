"""Talks to a language model: OpenRouter (needs OPENROUTER_API_KEY) or Claude Code (your logged-in plan).

The key is read from the environment or from a local .env file that git ignores. It is never written,
printed or sent to the web page.
"""
import base64, json, os, re, subprocess, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "anthropic/claude-sonnet-5.6"


class LLMError(RuntimeError):
    """A model call failed for a reason worth showing to the person."""


def setting(name, default=None):
    if os.environ.get(name): return os.environ[name]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name and v.strip(): return v.strip().strip("'\"")
    return default


def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m: raise ValueError("no JSON in model reply")
    return json.loads(m.group())


def openrouter(prompt, image=None, timeout=90):
    key = setting("OPENROUTER_API_KEY")
    if not key: raise LLMError("No OpenRouter key found. Copy .env.example to .env and put your key there.")
    content = [{"type": "text", "text": prompt}]
    if image: content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(Path(image).read_bytes()).decode()}})
    body = {"model": setting("OPENROUTER_MODEL", DEFAULT_MODEL), "max_tokens": 900, "temperature": 0, "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(setting("OPENROUTER_URL", "https://openrouter.ai/api/v1/chat/completions"), json.dumps(body).encode(), {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: d = json.load(r)
    except urllib.error.HTTPError as e:
        raise LLMError({401: "OpenRouter rejected the key. Check it, or create a new one.", 402: "The OpenRouter account is out of credit.",
                        404: "OpenRouter does not offer that model. Check OPENROUTER_MODEL.", 429: "OpenRouter is rate limiting. Wait a minute and try again."}.get(e.code, f"OpenRouter returned error {e.code}.")) from None
    except OSError as e: raise LLMError(f"Could not reach OpenRouter ({type(e).__name__}).") from None
    if d.get("error"): raise LLMError(f"OpenRouter: {d['error'].get('message', 'unknown error')}")
    return parse_json(d["choices"][0]["message"]["content"])


def claude_code(prompt, image=None, timeout=120):
    cmd = ["claude", "-p", (f"Read the image at {image}.\n" if image else "") + prompt, "--output-format", "json"] + (["--allowedTools", "Read"] if image else [])
    try: r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except FileNotFoundError: raise LLMError("Claude Code is not installed.") from None
    except subprocess.TimeoutExpired: raise LLMError("Claude Code took too long.") from None
    try: d = json.loads(r.stdout)
    except ValueError: raise LLMError("Claude Code did not answer. Is it logged in?") from None
    if d.get("is_error"): raise LLMError(f"Claude Code: {str(d.get('result'))[:200]}")
    return parse_json(d["result"])


PROVIDERS = {"openrouter": openrouter, "claude-code": claude_code}
