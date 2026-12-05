"""
Concurrency + failure handling for agent tool calls (offline, standard library only).

Shows: parallel tool calls (asyncio.gather), bounded concurrency (Semaphore), per-call timeout,
retry with exponential backoff + jitter for TRANSIENT errors only, a circuit breaker,
and partial-failure handling (one bad tool doesn't kill the batch).

Run: python async_tool_orchestration.py
"""
import asyncio
import random
import time

random.seed(7)


class TransientError(Exception):
    """Timeouts, 429, 5xx: safe to retry."""


class PermanentError(Exception):
    """Bad input, 4xx: retrying will not help."""


# ---------------- fake tools ----------------
async def weather(city):
    await asyncio.sleep(0.2)
    return f"{city}: 31C"


async def flaky_stock_price(ticker, _calls={"n": 0}):
    _calls["n"] += 1
    await asyncio.sleep(0.1)
    if _calls["n"] < 3:                      # fails twice, then succeeds
        raise TransientError("HTTP 503")
    return f"{ticker}: $187.20"


async def slow_search(query):
    await asyncio.sleep(5)                   # hangs -> must be cut by the timeout
    return "never returned"


async def bad_input_tool(order_id):
    raise PermanentError("400: order_id must be numeric")


# ---------------- circuit breaker ----------------
class CircuitBreaker:
    def __init__(self, threshold=3, cooldown=10):
        self.failures, self.threshold, self.cooldown, self.opened_at = 0, threshold, cooldown, None

    def allow(self):
        if self.opened_at and time.monotonic() - self.opened_at < self.cooldown:
            return False
        return True

    def record(self, ok):
        self.failures = 0 if ok else self.failures + 1
        if self.failures >= self.threshold:
            self.opened_at = time.monotonic()


BREAKERS = {}
SEM = asyncio.Semaphore(3)                   # at most 3 tool calls in flight (rate limits / pools)


async def call_tool(call_id, fn, *args, timeout=1.0, retries=3):
    breaker = BREAKERS.setdefault(fn.__name__, CircuitBreaker())
    if not breaker.allow():
        return call_id, {"ok": False, "error": "circuit open: tool temporarily disabled"}
    for attempt in range(1, retries + 1):
        try:
            async with SEM:
                result = await asyncio.wait_for(fn(*args), timeout=timeout)
            breaker.record(True)
            return call_id, {"ok": True, "result": result, "attempts": attempt}
        except PermanentError as e:          # don't retry client errors
            breaker.record(False)
            return call_id, {"ok": False, "error": str(e), "attempts": attempt}
        except (TransientError, asyncio.TimeoutError) as e:
            breaker.record(False)
            if attempt == retries:
                return call_id, {"ok": False, "error": f"{type(e).__name__}: {e}", "attempts": attempt}
            backoff = 0.1 * 2 ** (attempt - 1) + random.uniform(0, 0.05)   # exponential + jitter
            print(f"  [{call_id}] {fn.__name__} attempt {attempt} failed ({e!r}); retry in {backoff:.2f}s")
            await asyncio.sleep(backoff)


async def main():
    # Imagine the LLM returned these 4 independent tool calls in ONE turn (parallel tool calling).
    calls = [
        ("call_1", weather, "Pune"),
        ("call_2", flaky_stock_price, "AAPL"),
        ("call_3", slow_search, "agent frameworks"),
        ("call_4", bad_input_tool, "ABC"),
    ]
    t0 = time.perf_counter()
    results = await asyncio.gather(*(call_tool(cid, fn, *args) for cid, fn, *args in calls),
                                   return_exceptions=True)
    elapsed = time.perf_counter() - t0
    print("\nResults (sent back to the LLM as Observations, matched by tool_call_id):")
    for item in results:
        if isinstance(item, Exception):
            print("  unexpected:", item)
        else:
            cid, res = item
            print(f"  {cid}: {res}")
    print(f"\nWall time {elapsed:.2f}s = roughly the SLOWEST call (the hung search: 3 timeouts + backoff), "
          "not the sum of all calls. Without the timeout it would have waited 5s+ per attempt.")
    print("The LLM now sees 2 successes + 2 clear errors and can decide: answer partially, retry later, or ask the user.")


if __name__ == "__main__":
    asyncio.run(main())
