"""
gemini_client.py
Centralised Gemini API wrapper with multi-key rotation for HierRAG.

KEY ROTATION:
    Add up to N API keys in your .env file:
        GEMINI_API_KEY_1=your_first_key
        GEMINI_API_KEY_2=your_second_key
        GEMINI_API_KEY_3=your_third_key
        ...

    The client tracks how many calls each key has made.
    After CALLS_PER_KEY (default 490) calls, it automatically
    rotates to the next key.

    490 is chosen conservatively below the standard Gemini free-tier
    limit of 500 requests/day per key, leaving 10 calls of buffer.

    If all keys are exhausted, raises KeysExhaustedError so the
    pipeline can stop cleanly rather than failing mid-run.

BACKWARDS COMPATIBILITY:
    Still reads GEMINI_API_KEY (single key, no number suffix) as a
    fallback — so existing .env files with one key still work.

SECURITY:
    Never hardcode API keys in source. Always load from .env.
"""

import os
import time
import json
import google.genai as genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# ── configuration ──────────────────────────────────────────────────────────────
CALLS_PER_KEY = 490   # rotate after this many calls per key


# ── custom exception ───────────────────────────────────────────────────────────
class KeysExhaustedError(Exception):
    """Raised when all API keys have their call limit."""
    pass


# ── key pool ───────────────────────────────────────────────────────────────────
def _load_keys() -> list:
    """
    Load API keys from environment in order:
        GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... (numbered, preferred)
        GEMINI_API_KEY                          (single key fallback)

    Returns list of key strings. Raises EnvironmentError if none found.
    """
    keys = []

    # numbered keys — try 1..10
    for i in range(1, 11):
        k = os.getenv(f"GEMINI_API_KEY_{i}")
        if k and k.strip():
            keys.append(k.strip())

    # single-key fallback for backwards compatibility
    if not keys:
        k = os.getenv("GEMINI_API_KEY")
        if k and k.strip():
            keys.append(k.strip())

    if not keys:
        raise EnvironmentError(
            "No Gemini API keys found. Add to .env:\n"
            "  GEMINI_API_KEY_1=your_first_key\n"
            "  GEMINI_API_KEY_2=your_second_key\n"
            "  (or GEMINI_API_KEY=your_key for a single key)"
        )

    return keys


# ── persistent call count file ────────────────────────────────────────────────
_COUNTS_FILE = "data/gemini_key_counts.json"

def _load_counts(n_keys: int) -> tuple:
    """
    Load persisted call counts from disk.
    Returns (call_counts, current_idx).
    Creates fresh counts if file does not exist.
    """
    os.makedirs("data", exist_ok=True)
    if os.path.exists(_COUNTS_FILE):
        try:
            with open(_COUNTS_FILE) as f:
                saved = json.load(f)
            counts      = saved.get("call_counts", [0] * n_keys)
            current_idx = saved.get("current_idx", 0)
            # pad/trim if number of keys changed
            if len(counts) < n_keys:
                counts += [0] * (n_keys - len(counts))
            counts = counts[:n_keys]
            current_idx = min(current_idx, n_keys - 1)
            return counts, current_idx
        except Exception:
            pass
    return [0] * n_keys, 0


def _save_counts(call_counts: list, current_idx: int):
    """Persist call counts to disk immediately after every call."""
    os.makedirs("data", exist_ok=True)
    with open(_COUNTS_FILE, "w") as f:
        json.dump({
            "call_counts" : call_counts,
            "current_idx" : current_idx,
        }, f)


# ── key manager ────────────────────────────────────────────────────────────────
class _KeyManager:
    """
    Tracks call counts per key and rotates when CALLS_PER_KEY is reached.
    Counts are persisted to disk so they survive process restarts.
    """

    def __init__(self, keys: list, calls_per_key: int = CALLS_PER_KEY):
        self.keys          = keys
        self.calls_per_key = calls_per_key
        self._clients      = [genai.Client(api_key=k) for k in keys]

        # load persisted counts — survives Ctrl+C and restarts
        self.call_counts, self.current_idx = _load_counts(len(keys))

        print(f"  [gemini] loaded {len(keys)} API key(s)  "
              f"(rotate after {calls_per_key} calls each)")
        print(f"  [gemini] restored counts from disk: "
              f"{dict(zip([f'key_{i+1}' for i in range(len(keys))], self.call_counts))}  "
              f"active={self.current_key_label}")

    @property
    def current_client(self) -> genai.Client:
        return self._clients[self.current_idx]

    @property
    def current_key_label(self) -> str:
        return f"key_{self.current_idx + 1}"

    def record_call(self):
        """Increment counter for current key, persist to disk, rotate if limit reached."""
        self.call_counts[self.current_idx] += 1
        count = self.call_counts[self.current_idx]
        _save_counts(self.call_counts, self.current_idx)  # persist immediately

        if count >= self.calls_per_key:
            next_idx = self.current_idx + 1
            if next_idx >= len(self.keys):
                raise KeysExhaustedError(
                    f"All {len(self.keys)} API key(s) have reached "
                    f"{self.calls_per_key} calls. "
                    f"Total calls made: {sum(self.call_counts)}. "
                    f"Add more keys to .env or wait for quota reset."
                )
            print(f"  [gemini] {self.current_key_label} reached {count} calls "
                  f"— rotating to key_{next_idx + 1}")
            self.current_idx = next_idx
            _save_counts(self.call_counts, self.current_idx)  # persist rotation

    def status(self) -> dict:
        """Return current usage stats for all keys."""
        return {
            "active_key"   : self.current_key_label,
            "total_calls"  : sum(self.call_counts),
            "calls_per_key": {
                f"key_{i+1}": self.call_counts[i]
                for i in range(len(self.keys))
            },
            "calls_remaining_on_active": (
                self.calls_per_key - self.call_counts[self.current_idx]
            ),
        }


# ── initialise key manager once at import time ─────────────────────────────────
_keys      = _load_keys()
_key_mgr   = _KeyManager(_keys, CALLS_PER_KEY)


# ── core call with retry ────────────────────────────────────────────────────────
def call_gemini(prompt: str, temperature: float = 0.0) -> str:
    """
    Send a prompt to Gemini and return the response text.

    Retries up to 3 times with exponential backoff on transient failures.
    On quota/rate-limit errors, rotates to the next key before retrying.

    Args:
        prompt      : full prompt string
        temperature : 0.0 for deterministic output (default)

    Returns:
        response text as a plain string

    Raises:
        KeysExhaustedError : all keys have hit their call limit
        RuntimeError       : all retries failed for non-quota reasons
    """
    config = types.GenerateContentConfig(temperature=temperature)

    last_error = None
    for attempt in range(3):
        try:
            response = _key_mgr.current_client.models.generate_content(
                model="gemini-3.1-flash-lite-preview",
                contents=prompt,
                config=config,
            )
            # success — record the call AFTER so failed calls don't count
            _key_mgr.record_call()
            return response.text.strip()

        except KeysExhaustedError:
            raise   # don't retry — all keys are gone

        except Exception as e:
            last_error  = e
            err_str     = str(e).lower()
            is_quota    = any(w in err_str for w in
                              ["quota", "rate", "429", "resource_exhausted",
                               "too many requests"])
            is_expired  = any(w in err_str for w in
                              ["expired", "invalid", "api_key_invalid"])

            if is_quota or is_expired:
                # key-level problem — rotate immediately, don't wait
                print(f"  [gemini] {_key_mgr.current_key_label} "
                      f"{'expired' if is_expired else 'quota hit'} "
                      f"— rotating key")
                # force rotation by setting count to limit
                _key_mgr.call_counts[_key_mgr.current_idx] = _key_mgr.calls_per_key
                try:
                    _key_mgr.record_call()   # triggers rotation
                except KeysExhaustedError:
                    raise
            else:
                # transient error — wait and retry same key
                wait = 2 ** attempt
                print(f"  [gemini] attempt {attempt + 1} failed "
                      f"({_key_mgr.current_key_label}): {e} "
                      f"— retrying in {wait}s")
                time.sleep(wait)

    raise RuntimeError(
        f"Gemini call failed after 3 retries "
        f"({_key_mgr.current_key_label}): {last_error}"
    )


# ── json-specific call ──────────────────────────────────────────────────────────
def call_gemini_json(prompt: str, temperature: float = 0.0) -> dict:
    """
    Call Gemini and parse the response as JSON.
    Strips markdown code fences if Gemini wraps the output in them.

    Args:
        prompt      : prompt that instructs Gemini to reply in JSON only
        temperature : default 0.0

    Returns:
        parsed dict

    Raises:
        ValueError         : response cannot be parsed as JSON
        KeysExhaustedError : all keys exhausted
        RuntimeError       : all retries failed
    """
    raw = call_gemini(prompt, temperature=temperature)

    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.splitlines()
        clean = "\n".join(lines[1:-1]).strip()

    try:
        return json.loads(clean)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Gemini returned invalid JSON.\nRaw response:\n{raw}\nError: {e}"
        )


# ── rate-limit helper ───────────────────────────────────────────────────────────
def sleep_between_calls(seconds: float = 10.0):
    """Sleep between back-to-back Gemini requests to avoid rate limiting."""
    time.sleep(seconds)


# ── status helper — useful for long runs ───────────────────────────────────────
def key_status() -> dict:
    """Return current key usage stats. Call this to monitor a long run."""
    return _key_mgr.status()


def reset_key_counts():
    """
    Reset all key call counts to zero.
    Call this at the start of a new day when Gemini quotas have refreshed.
    """
    _key_mgr.call_counts  = [0] * len(_key_mgr.keys)
    _key_mgr.current_idx  = 0
    _save_counts(_key_mgr.call_counts, _key_mgr.current_idx)
    print(f"  [gemini] all key counts reset to 0")


def print_key_status():
    """Print a human-readable key usage summary."""
    s = _key_mgr.status()
    print(f"  [gemini] active={s['active_key']}  "
          f"total_calls={s['total_calls']}  "
          f"remaining_on_active={s['calls_remaining_on_active']}")
    for key, count in s["calls_per_key"].items():
        bar = "#" * (count // 50) + "-" * ((CALLS_PER_KEY - count) // 50)
        print(f"    {key}: {count:>3}/{CALLS_PER_KEY}  [{bar}]")


# ── TEST ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("gemini_client.py — running tests")
    print("=" * 55)

    # test 1 — key loading
    print("\nTest 1: key loading")
    status = key_status()
    print(f"  Keys loaded : {len(_key_mgr.keys)}")
    print(f"  Active key  : {status['active_key']}")
    assert len(_key_mgr.keys) >= 1, "No keys loaded"
    print("  PASS\n")

    # test 2 — basic call
    print("Test 2: basic text call")
    response = call_gemini("Reply with exactly the words: HierRAG online",
                           temperature=0.0)
    assert "HierRAG" in response, f"Unexpected response: {response}"
    print(f"  PASS — got: {response}")
    print_key_status()
    print()

    # test 3 — json call
    print("Test 3: JSON call")
    result = call_gemini_json(
        'Reply with JSON only, no markdown. '
        'Keys: "status" = "ok", "system" = "HierRAG"'
    )
    assert result.get("status") == "ok",       f"Bad JSON: {result}"
    assert result.get("system") == "HierRAG",  f"Bad JSON: {result}"
    print(f"  PASS — got: {result}")
    print_key_status()
    print()

    # test 4 — call counting
    print("Test 4: call counter increments")
    before = _key_mgr.call_counts[_key_mgr.current_idx]
    call_gemini("Say: count test", temperature=0.0)
    after = _key_mgr.call_counts[_key_mgr.current_idx]
    assert after == before + 1, f"Counter didn't increment: {before} → {after}"
    print(f"  PASS — counter: {before} → {after}\n")

    # test 5 — rotation logic (simulate by lowering limit temporarily)
    print("Test 5: key rotation simulation")
    if len(_key_mgr.keys) >= 2:
        original_limit  = _key_mgr.calls_per_key
        original_idx    = _key_mgr.current_idx
        original_counts = _key_mgr.call_counts[:]

        # push current key to limit - 1 so next call triggers rotation
        _key_mgr.calls_per_key                         = _key_mgr.call_counts[original_idx] + 1
        _key_mgr.call_counts[original_idx]             = _key_mgr.calls_per_key - 1

        call_gemini("Say: rotation test", temperature=0.0)
        assert _key_mgr.current_idx == original_idx + 1, \
            f"Expected rotation to key {original_idx + 2}, still on {_key_mgr.current_idx + 1}"
        print(f"  PASS — rotated from key_{original_idx+1} to key_{_key_mgr.current_idx+1}\n")

        # restore
        _key_mgr.calls_per_key = original_limit
        _key_mgr.call_counts   = original_counts
        _key_mgr.current_idx   = original_idx
    else:
        print("  SKIP — only 1 key loaded, rotation needs 2+ keys\n")

    # test 6 — rate limit helper
    print("Test 6: sleep helper")
    sleep_between_calls(2.0)
    print("  PASS\n")

    print("=" * 55)
    print("Final key status:")
    print_key_status()
    print("=" * 55)
    print("All tests passed.")
    print("=" * 55)