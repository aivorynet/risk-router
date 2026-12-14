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

# How fast do we forget? With 0.2 the last five or so calls count the most,
# so a provider that recovers climbs back up within minutes, not days
ALPHA = 0.2


# One circuit breaker per model and provider
class Breaker:
    def __init__(self, fail_limit=5, open_seconds=30, close_after=3):
        self.fail_limit = fail_limit
        self.open_seconds = open_seconds
        self.close_after = close_after
        self.fails = 0          # failures in a row
        self.wins = 0           # good answers in a row since the breaker opened
        self.open_until = 0     # 0 = closed

    def state(self):
        if self.open_until == 0:
            return "closed"
        if time.monotonic() < self.open_until:
            return "open"
        # The pause is over. We let requests through again, but on probation
        return "half_open"

    def success(self):
        self.fails = 0
        if self.open_until:
            self.wins += 1
            # One good answer can be luck, so it takes a few in a row to close
            if self.wins >= self.close_after:
                self.open_until = 0

    def failure(self):
        self.fails += 1
        # On probation one failure is enough to open it again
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
        self.name = name                    # the model name the client asks for
        self.model_id = m.get("id", name)   # providers often spell the same model differently
        self.price_in = m["price_in"]       # USD per million tokens
        self.price_out = m["price_out"]
        self.context = m.get("context", 8192)
        self.tools = m.get("tools", False)
        self.breaker = Breaker(**config.get("breaker", {}))
        self.ok_rate = 1.0    # start optimistic, a new provider should get a chance
        self.cut_rate = 0.0   # how often spot capacity went away under us
        self.tps = 0.0        # output tokens per second, 0 until we have measured it

    def __str__(self):
        return f"{self.provider['name']}/{self.name}"

    def record(self, ok, cut=False, tps=None):
        self.cut_rate += ALPHA * (cut - self.cut_rate)
        # An interruption is the price of cheap spot capacity, not a broken provider.
        # If we counted it here too, spot offers would get punished twice
        if not cut:
            self.ok_rate += ALPHA * (ok - self.ok_rate)
        if tps:
            if self.tps == 0:
                self.tps = tps
            else:
                self.tps += ALPHA * (tps - self.tps)


# The client asks for a model name, every provider that has it is a candidate
offers_by_model = {}
for p in config["providers"]:
    for name, m in p["models"].items():
        offers_by_model.setdefault(name, []).append(Offer(p, name, m))


def needs(body):
    # Four characters per token is rough, but good enough to check the context size
    return {
        "tokens": len(json.dumps(body.get("messages", []))) // 4,
        "max_out": body.get("max_completion_tokens") or body.get("max_tokens") or 1000,
        "tools": bool(body.get("tools")),
    }


# Hard rules: returns why an offer may not take the request, or None if it may
def blocked(o, need):
    p = o.provider
    if rules.get("regions") and p.get("region") not in rules["regions"]:
        return "region " + str(p.get("region"))
    # If we don't know, we assume it keeps data. Better to skip a provider than leak prompts
    if rules.get("no_data_retention") and p.get("keeps_data", True):
        return "keeps data"
    if need["tools"] and not o.tools:
        return "no tool calls"
    if need["tokens"] > o.context:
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

    # A weak provider may slide down the list, but we never pay a multiple of the
    # cheapest price for it. A free local model has no price to compare against,
    # so the cap only works when the cheapest offer costs something
    cheapest = min(cost(o, need) for o in offers)
    if cheapest > 0:
        limit = cheapest * rules.get("max_price_factor", 3)
        offers = [o for o in offers if cost(o, need) <= limit]

    # Scale cost and speed to 0..1, so a weight means the same for every model
    top_cost = max(cost(o, need) for o in offers) or 1
    top_tps = max(o.tps for o in offers) or 1

    def score(o):
        if o.tps:
            slow = 1 - o.tps / top_tps
        else:
            slow = 0.5   # not measured yet, so we assume average
        return (weights["cost"] * cost(o, need) / top_cost
                + weights["risk"] * o.cut_rate
                + weights["reliability"] * (1 - o.ok_rate)
                + weights["speed"] * slow)

    return sorted(offers, key=score)


class Failed(Exception):
    def __init__(self, status, text):
        super().__init__(f"{status}: {text}")
        self.status = status   # None = timeout or no connection
        self.text = text


client = httpx.AsyncClient(timeout=httpx.Timeout(limits["deadline_seconds"], connect=10))


async def call(o, body, seconds):
    p = o.provider
    url = p["base_url"].rstrip("/") + "/chat/completions"
    key = os.environ.get(p.get("key_env", ""), "")
    # A local model needs no key, and an empty "Bearer " header breaks some servers
    headers = {"Authorization": "Bearer " + key} if key else {}

    start = time.perf_counter()
    try:
        r = await client.post(url, json=dict(body, model=o.model_id), headers=headers, timeout=seconds)
    except httpx.TransportError as e:
        raise Failed(None, repr(e))
    if r.status_code >= 400:
        raise Failed(r.status_code, r.text[:300])

    # Measure speed from the real answer, so we don't need extra test calls
    data = r.json()
    out = (data.get("usage") or {}).get("completion_tokens") or 0
    secs = time.perf_counter() - start
    o.record(ok=True, tps=out / secs if out and secs > 0 else None)
    o.breaker.success()
    return JSONResponse(data, headers={"x-router-provider": p["name"]})


def failed(o, e):
    log.warning("%s failed: %s", o, e)
    # Spot capacity going away raises the risk, but leaves the breaker alone
    if o.provider.get("spot") and e.status in (None, 503, 504):
        o.record(ok=False, cut=True)
        return
    o.record(ok=False)
    if e.status == 404:
        # The model is not there. Asking again in a second won't change that
        o.breaker.trip()
    else:
        o.breaker.failure()


async def route(body):
    offers = offers_by_model.get(body.get("model"))
    if not offers:
        return JSONResponse({"error": f"unknown model {body.get('model')!r}"}, status_code=404)
    if body.get("stream"):
        return JSONResponse({"error": "streaming is not supported"}, status_code=400)

    need = needs(body)
    candidates = []
    for o in offers:
        why = blocked(o, need)
        if why:
            log.info("skip %s: %s", o, why)
        else:
            candidates.append(o)

    # One deadline for all attempts together. Thinking models can stay quiet for
    # a long time, so it can't be too short, but the client shouldn't wait forever
    deadline = time.monotonic() + limits["deadline_seconds"]
    last = None
    for o in rank(candidates, need)[:limits["max_attempts"]]:
        left = deadline - time.monotonic()
        if left <= 1:
            break
        try:
            return await call(o, body, left)
        except Failed as e:
            # The request itself is wrong, the next provider would say the same
            if e.status in (400, 422):
                return JSONResponse({"error": e.text}, status_code=e.status)
            failed(o, e)
            last = e
        # No backoff here. Backoff helps when you ask the same service again,
        # but our next attempt goes to a different provider

    return JSONResponse({"error": f"no provider could answer ({last})"}, status_code=503)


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
            rows.append({
                "offer": str(o),
                "breaker": o.breaker.state(),
                "ok_rate": round(o.ok_rate, 2),
                "cut_rate": round(o.cut_rate, 2),
                "tps": round(o.tps, 1),
            })
    return rows
