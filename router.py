# risk-router: a small LLM router that weighs price against risk.
#
# It speaks the OpenAI chat API. For every request we
#   1. drop the providers that must never see the request,
#   2. rank the rest by cost, interruption risk, reliability and speed,
#   3. try the best ones in order until one answers.
#
# Start it with:  uvicorn router:app --port 8091

import json
import logging
import os
import time

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("router")

config = yaml.safe_load(open(os.environ.get("ROUTER_CONFIG", "config.yaml"), encoding="utf-8"))
rules = config["rules"]
weights = config["weights"]
limits = config["limits"]

# How much one call moves the stats. With 0.2 the last five or so calls count the most
ALPHA = 0.2

# After ten quiet minutes, bad news only counts half (see Offer.forget)
HALF_LIFE = 600


# One circuit breaker per model and provider
class Breaker:
    def __init__(self, fail_limit=5, open_seconds=30, close_after=3):
        self.fail_limit = fail_limit
        self.open_seconds = open_seconds
        self.close_after = close_after
        # failures in a row, and good answers in a row since the breaker opened
        self.fails = 0
        self.wins = 0
        # 0 means closed
        self.open_until = 0

    def state(self):
        if self.open_until == 0:
            return "closed"
        if time.monotonic() < self.open_until:
            return "open"
        # The pause is over, we let requests through again to see if it works
        return "half_open"

    def success(self):
        self.fails = 0
        if self.state() == "half_open":
            self.wins += 1
            # one good answer could be luck, we want a few in a row
            if self.wins >= self.close_after:
                self.open_until = 0

    def failure(self):
        self.fails += 1
        # while we are testing, one failure is enough to open it again
        if self.fails >= self.fail_limit or self.state() == "half_open":
            self.trip()

    def trip(self):
        self.open_until = time.monotonic() + self.open_seconds
        self.fails = 0
        self.wins = 0


# One model at one provider, plus what we have seen from it so far
class Offer:
    def __init__(self, provider, name, m):
        self.provider = provider
        # the client asks for "name", the provider may call the model something else
        self.name = name
        self.model_id = m.get("id", name)
        # prices are USD per million tokens
        self.price_in = m["price_in"]
        self.price_out = m["price_out"]
        self.context = m.get("context", 8192)
        self.tools = m.get("tools", False)
        self.breaker = Breaker(**config.get("breaker", {}))

        # a new provider starts with a clean record
        # ok_rate: share of calls that worked
        # cut_rate: share of calls where spot capacity went away under us
        # tps: output tokens per second, 0 until we have measured it
        self.ok_rate = 1.0
        self.cut_rate = 0.0
        self.tps = 0.0
        self.last_seen = time.monotonic()

    def __str__(self):
        return f"{self.provider['name']}/{self.name}"

    def record(self, ok, cut=False, tps=None):
        self.forget()
        self.cut_rate += ALPHA * (cut - self.cut_rate)
        # Spot capacity that goes away is a risk we take for the low price.
        # It goes into cut_rate only, otherwise we would count it twice
        if not cut:
            self.ok_rate += ALPHA * (ok - self.ok_rate)
        if tps:
            if self.tps == 0:
                self.tps = tps
            else:
                self.tps += ALPHA * (tps - self.tps)

    # A provider at the bottom of the list gets no calls, so its stats would
    # never get better. So we let bad news fade with time
    def forget(self):
        now = time.monotonic()
        keep = 0.5 ** ((now - self.last_seen) / HALF_LIFE)
        self.cut_rate *= keep
        self.ok_rate = 1 - (1 - self.ok_rate) * keep
        self.last_seen = now


# The client asks for a model name, every provider that has it is a candidate
offers_by_model = {}
for p in config["providers"]:
    for name, m in p["models"].items():
        offers_by_model.setdefault(name, []).append(Offer(p, name, m))


def needs(body):
    # We guess four characters per token. Good enough to check the context size
    text = json.dumps(body.get("messages", []), ensure_ascii=False)
    return {
        "tokens": len(text) // 4,
        "max_out": body.get("max_completion_tokens") or body.get("max_tokens") or 1000,
        "tools": bool(body.get("tools")),
    }


# Hard rules: returns why an offer may not take the request, or None if it may
def blocked(o, need):
    p = o.provider
    if rules.get("regions") and p.get("region") not in rules["regions"]:
        return "region " + str(p.get("region"))
    # if the config doesn't say, we assume the provider keeps data
    if rules.get("no_data_retention") and p.get("keeps_data", True):
        return "keeps data"
    if need["tools"] and not o.tools:
        return "no tool calls"
    if need["tokens"] + need["max_out"] > o.context:
        return "context too small"
    if o.breaker.state() == "open":
        return "breaker open"
    return None


def cost(o, need):
    return (need["tokens"] * o.price_in + need["max_out"] * o.price_out) / 1e6


# Soft rules: sort what is left, lowest score first
def rank(offers, need):
    if not offers:
        return []
    for o in offers:
        o.forget()

    # A weak provider may slide down the list, but we don't want to pay
    # three times the price for the next one. A free local model always stays in
    paid = [cost(o, need) for o in offers if cost(o, need) > 0]
    if paid:
        limit = min(paid) * rules.get("max_price_factor", 3)
        offers = [o for o in offers if cost(o, need) <= limit]

    # scale cost and speed to 0..1, so a weight means the same for every model
    top_cost = max(cost(o, need) for o in offers) or 1
    top_tps = max(o.tps for o in offers) or 1

    def score(o):
        if o.tps:
            slow = 1 - o.tps / top_tps
        else:
            # not measured yet, we assume average
            slow = 0.5
        return (weights["cost"] * cost(o, need) / top_cost
                + weights["risk"] * o.cut_rate
                + weights["reliability"] * (1 - o.ok_rate)
                + weights["speed"] * slow)

    return sorted(offers, key=score)


class ProviderError(Exception):
    def __init__(self, status, text):
        super().__init__(f"{status}: {text}")
        # status is None for a timeout or when we could not connect
        self.status = status
        self.text = text


client = httpx.AsyncClient()


async def call(o, body, seconds):
    p = o.provider
    url = p["base_url"].rstrip("/") + "/chat/completions"
    key = os.environ.get(p.get("key_env", ""), "")
    # a local model needs no key, and some servers reject an empty "Bearer "
    headers = {"Authorization": "Bearer " + key} if key else {}
    # a host that is down should cost us 10 seconds, not the whole deadline
    timeout = httpx.Timeout(seconds, connect=10)

    start = time.perf_counter()
    try:
        r = await client.post(url, json=dict(body, model=o.model_id), headers=headers, timeout=timeout)
    except httpx.TransportError as e:
        raise ProviderError(None, repr(e))
    if r.status_code >= 400:
        raise ProviderError(r.status_code, r.text[:300])

    # we measure the speed on real answers, so we need no extra test calls
    data = r.json()
    out = (data.get("usage") or {}).get("completion_tokens") or 0
    secs = time.perf_counter() - start
    o.record(ok=True, tps=out / secs if out and secs > 0 else None)
    o.breaker.success()
    return JSONResponse(data, headers={"x-router-provider": p["name"]})


def note_failure(o, e):
    log.warning("%s failed: %s", o, e)
    # spot capacity that went away raises the risk, but the breaker stays out of it
    if o.provider.get("spot") and e.status in (None, 503, 504):
        o.record(ok=False, cut=True)
        return
    o.record(ok=False)
    if e.status == 404:
        # the model is not there, so we don't ask again for a while
        o.breaker.trip()
    else:
        o.breaker.failure()


def error(text, status):
    return JSONResponse({"error": text}, status_code=status)


async def route(body):
    offers = offers_by_model.get(body.get("model"))
    if not offers:
        return error(f"unknown model {body.get('model')!r}", 404)
    if body.get("stream"):
        return error("streaming is not supported", 400)

    need = needs(body)
    candidates = []
    for o in offers:
        why = blocked(o, need)
        if why:
            log.info("skip %s: %s", o, why)
        else:
            candidates.append(o)

    # One deadline for all attempts. Thinking models can be quiet for a long
    # time before the first token, so we give them 100 seconds by default
    deadline = time.monotonic() + limits["deadline_seconds"]
    last = None
    for o in rank(candidates, need)[:limits["max_attempts"]]:
        # less than a second left is not worth a try
        left = deadline - time.monotonic()
        if left <= 1:
            break
        try:
            return await call(o, body, left)
        except ProviderError as e:
            # a bad request stays bad, the next provider would say the same
            if e.status in (400, 422):
                return error(e.text, e.status)
            note_failure(o, e)
            last = e
        # We don't wait before the next attempt. Backoff makes sense when you
        # ask the same service again, but we go to a different provider

    return error(f"no provider could answer ({last})", 503)


app = FastAPI()


@app.post("/v1/chat/completions")
async def chat(request: Request):
    return await route(await request.json())


# Shows what we have learned so far, one row per model and provider
@app.get("/status")
async def status():
    rows = []
    for offers in offers_by_model.values():
        for o in offers:
            o.forget()
            rows.append({
                "offer": str(o),
                "breaker": o.breaker.state(),
                "ok_rate": round(o.ok_rate, 2),
                "cut_rate": round(o.cut_rate, 2),
                "tps": round(o.tps, 1),
            })
    return rows
