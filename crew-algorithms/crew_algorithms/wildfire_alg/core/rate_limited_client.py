"""OpenAI-compatible clients with a shared, paced HTTP request budget.

HTTP hooks count every attempt, including SDK retries. SQLite coordinates threads,
event loops, and ORCH processes belonging to the same OS user. All models and API
keys on an endpoint share its budget; secrets are never written to the database.
"""

import asyncio
import hashlib
import math
import os
import random
import sqlite3
import time
from contextlib import closing
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

from openai import APIConnectionError, APIStatusError
from openai import AsyncOpenAI as _AsyncOpenAI, OpenAI as _OpenAI


class RequestBudget:
    def __init__(self, path, scope, rpm, *, window=60.0, margin=0.05):
        if not math.isfinite(rpm) or rpm <= 0:
            raise ValueError("Request budget must be a positive finite number")
        self.path = Path(path)
        self.scope = scope
        self.interval = window / rpm + margin
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS request_budget "
                "(scope TEXT PRIMARY KEY, next_at REAL NOT NULL)"
            )
            db.commit()

    def try_acquire(self):
        """Claim a slot now, or return how long to wait before trying again."""
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            row = db.execute(
                "SELECT next_at FROM request_budget WHERE scope=?", (self.scope,)
            ).fetchone()
            delay = max(0.0, row[0] - now) if row else 0.0
            if delay == 0:
                db.execute(
                    "INSERT OR REPLACE INTO request_budget VALUES (?, ?)",
                    (self.scope, now + self.interval),
                )
            db.commit()
        return delay

    def defer(self, seconds):
        """Extend the shared cooldown after a provider returns HTTP 429."""
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO request_budget VALUES (?, ?) "
                "ON CONFLICT(scope) DO UPDATE SET next_at=max(next_at, excluded.next_at)",
                (self.scope, time.time() + seconds),
            )
            db.commit()

    def before_request(self, request):
        while True:
            delay = self.try_acquire()
            if delay == 0:
                return
            time.sleep(delay)

    async def before_async_request(self, request):
        while True:
            delay = await asyncio.to_thread(self.try_acquire)
            if delay == 0:
                return
            # Waiting agents do not block the event loop or reserve future slots.
            await asyncio.sleep(delay)

    def after_response(self, response):
        if response.status_code == 429:
            delay = retry_delay(response.headers)
            self.defer(delay)
            print(f"[LLM rate limit] HTTP 429: pausing {self.scope} for {delay:.1f}s", flush=True)

    async def after_async_response(self, response):
        if response.status_code == 429:
            await asyncio.to_thread(self.after_response, response)


def retry_delay(headers):
    """Respect numeric/HTTP-date Retry-After, including delays above SDK limits."""
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) * scale
        except ValueError:
            try:
                date = parsedate_to_datetime(value)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                seconds = date.timestamp() - time.time()
            except (ValueError, TypeError, OverflowError):
                continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds + 0.05
    return 60.0


def _read_keys():
    """API keys from ORCH_API_KEYS: one per line; blank lines and # comments are ignored."""
    keys = []
    for line in os.environ.get("ORCH_API_KEYS", "").splitlines():
        key = line.strip()
        if key and not key.startswith("#") and key not in keys:
            keys.append(key)
    return keys


class FailoverBudgets:
    """Several API keys on one endpoint: use the first key that is not cooling down.

    Each key has its own paced budget. An HTTP 429 puts only that key on cooldown
    (Retry-After, or 60 seconds) and the next key serves the request. Cooldowns are
    shared through SQLite like the pacing slots. Keys are never written to the
    database, logs or messages: scopes use a truncated SHA-256 and messages use
    the key's position. A key is attributed from the request's own Authorization
    header, so concurrent requests cannot blame the wrong key.
    """

    def __init__(self, path, host, keys, rpm):
        self.path = Path(path)
        self.host = host
        self.keys = list(keys)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS key_cooldown "
                "(scope TEXT PRIMARY KEY, until REAL NOT NULL)"
            )
            db.commit()
        self.budgets = {key: RequestBudget(path, self._scope(key), rpm) for key in self.keys}

    def _scope(self, key):
        digest = hashlib.sha256(f"{self.host}\0{key}".encode()).hexdigest()[:12]
        return f"{self.host}#{digest}"

    def pick(self):
        """Return (key, 0.0) for the first key not cooling down, else (None, wait)."""
        now = time.time()
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            until = dict(db.execute("SELECT scope, until FROM key_cooldown").fetchall())
        soonest = None
        for key in self.keys:
            remaining = until.get(self._scope(key), 0.0) - now
            if remaining <= 0:
                return key, 0.0
            soonest = remaining if soonest is None else min(soonest, remaining)
        return None, soonest

    def available(self):
        return self.pick()[0] is not None

    def block(self, key, seconds):
        """Cool one key down; a later, shorter cooldown never shortens an earlier one."""
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO key_cooldown VALUES (?, ?) "
                "ON CONFLICT(scope) DO UPDATE SET until=max(until, excluded.until)",
                (self._scope(key), time.time() + seconds),
            )
            db.commit()

    def before_request(self, request):
        while True:
            key, wait = self.pick()
            if key is None:
                time.sleep(wait)
                continue
            delay = self.budgets[key].try_acquire()
            if delay == 0:
                request.headers["Authorization"] = f"Bearer {key}"
                return
            time.sleep(delay)

    async def before_async_request(self, request):
        while True:
            key, wait = await asyncio.to_thread(self.pick)
            if key is None:
                await asyncio.sleep(wait)
                continue
            delay = await asyncio.to_thread(self.budgets[key].try_acquire)
            if delay == 0:
                request.headers["Authorization"] = f"Bearer {key}"
                return
            await asyncio.sleep(delay)

    def _key_of(self, response):
        try:
            auth = response.request.headers.get("authorization", "")
        except RuntimeError:
            return None
        key = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        return key if key in self.budgets else None

    def after_response(self, response):
        if response.status_code != 429:
            return
        key = self._key_of(response)
        if key is None:
            return
        delay = retry_delay(response.headers)
        self.block(key, delay)
        position = f"key {self.keys.index(key) + 1} of {len(self.keys)}"
        nxt = "switching to the next key" if self.available() else "all keys cooling down; waiting"
        print(f"[LLM rate limit] HTTP 429 on {position}: cooling it for {delay:.1f}s, {nxt}", flush=True)

    async def after_async_response(self, response):
        if response.status_code == 429:
            await asyncio.to_thread(self.after_response, response)


def _install_budget(client, *, asynchronous):
    host = client.base_url.host.lower()
    is_nvidia = host == "integrate.api.nvidia.com"
    rpm = float(os.environ.get("ORCH_LLM_RPM", "40" if is_nvidia else "0"))
    if not math.isfinite(rpm) or rpm < 0 or (is_nvidia and rpm == 0):
        raise ValueError("ORCH_LLM_RPM must be positive for NVIDIA (0 disables other endpoints)")
    if is_nvidia:
        rpm = min(rpm, 40.0)
    if rpm == 0:
        return

    # Reused clients (including SDK with_options copies) must not acquire twice.
    hooks = client._client.event_hooks
    for hook in hooks.get("request", []):
        owner = getattr(hook, "__self__", None)
        if isinstance(owner, (RequestBudget, FailoverBudgets)):
            if isinstance(owner, FailoverBudgets):
                client._orch_failover = owner
            return
    path = os.environ.get(
        "ORCH_RATE_LIMIT_DB", str(Path.home() / ".cache" / "orch" / "request_budget.sqlite3")
    )
    # Two or more keys in ORCH_API_KEYS, and this client uses one of them: fail over
    # between keys. Other endpoints and other keys keep the single shared budget.
    keys = _read_keys()
    if len(keys) >= 2 and getattr(client, "api_key", None) in keys:
        failover = FailoverBudgets(path, host, keys, rpm)
        hooks.setdefault("request", []).append(
            failover.before_async_request if asynchronous else failover.before_request
        )
        hooks.setdefault("response", []).append(
            failover.after_async_response if asynchronous else failover.after_response
        )
        client._orch_failover = failover
        # The SDK's own retries would sleep out a Retry-After before trying another
        # key; the recovery loops below retry instead (and switch keys at once).
        client.max_retries = 0
        return
    budget = RequestBudget(path, host, rpm)
    hooks.setdefault("request", []).append(
        budget.before_async_request if asynchronous else budget.before_request
    )
    hooks.setdefault("response", []).append(
        budget.after_async_response if asynchronous else budget.after_response
    )


def _recoverable(error, options, stream):
    """Only replay buffered chat requests, never uploads or partial streams."""
    if os.environ.get("ORCH_NETWORK_RECOVERY", "1") == "0" or stream:
        return False
    if options.method.upper() != "POST" or not urlsplit(str(options.url)).path.endswith("/chat/completions"):
        return False
    return isinstance(error, APIConnectionError) or (
        isinstance(error, APIStatusError)
        and error.status_code in {408, 429, 500, 502, 503, 504}
    )


def _recovery_delay(error, attempt, client=None):
    failover = getattr(client, "_orch_failover", None)
    if (failover is not None and isinstance(error, APIStatusError)
            and error.status_code == 429 and failover.available()):
        return 0.0  # the 429'd key is already cooling; retry now on the next key
    delay = min(60.0, 5.0 * 2 ** min(attempt - 1, 4))
    delay = min(60.0, delay * random.uniform(1.0, 1.2))
    if isinstance(error, APIStatusError):
        headers = error.response.headers
        if "retry-after" in headers or "retry-after-ms" in headers:
            delay = max(delay, retry_delay(headers))
    return delay


def _report_wait(error, attempt, delay):
    # Do not log exception text: provider responses may contain request data.
    reason = f"HTTP {error.status_code}" if isinstance(error, APIStatusError) else type(error).__name__
    print(f"[LLM recovery] {reason}; keeping current request pending. "
          f"Retry {attempt} in {delay:.1f}s (Ctrl+C to stop).", flush=True)


class OpenAI(_OpenAI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _install_budget(self, asynchronous=False)

    def request(self, cast_to, options, *, stream=False, stream_cls=None):
        attempt = 0
        while True:
            try:
                response = super().request(cast_to, options, stream=stream, stream_cls=stream_cls)
            except (APIConnectionError, APIStatusError) as error:
                if not _recoverable(error, options, stream) or self.is_closed():
                    raise
                attempt += 1
                delay = _recovery_delay(error, attempt, self)
                _report_wait(error, attempt, delay)
                time.sleep(delay)
            else:
                if attempt:
                    print("[LLM recovery] Request succeeded; continuing current experiment.", flush=True)
                return response


class AsyncOpenAI(_AsyncOpenAI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _install_budget(self, asynchronous=True)

    async def request(self, cast_to, options, *, stream=False, stream_cls=None):
        attempt = 0
        while True:
            try:
                response = await super().request(cast_to, options, stream=stream, stream_cls=stream_cls)
            except (APIConnectionError, APIStatusError) as error:
                if not _recoverable(error, options, stream) or self.is_closed():
                    raise
                attempt += 1
                delay = _recovery_delay(error, attempt, self)
                _report_wait(error, attempt, delay)
                # Cancellation must propagate so Ctrl+C and task cancellation still work.
                await asyncio.sleep(delay)
            else:
                if attempt:
                    print("[LLM recovery] Request succeeded; continuing current experiment.", flush=True)
                return response
