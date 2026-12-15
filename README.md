# risk-router

A small LLM router you run yourself. It speaks the OpenAI chat API, so any client that lets you change the base URL can use it.

I wrote it as the example for my IT Spektrum article on inference costs. The whole router is one file, `router.py`, about 300 lines with comments. Read it, change it, or copy parts into your own setup.

## What it does

The cheapest provider is often the one that does not answer when you need it. So for every request the router:

1. Drops the offers that must never get the request: wrong region, the provider keeps prompts, no tool calls, a context window that is too small, or an open circuit breaker.
2. Ranks the rest by a weighted score of cost, interruption risk, reliability and speed. You set the weights. A provider that has trouble slides down the list, but `max_price_factor` stops it before you pay a multiple of the cheapest price.
3. Tries the top three in order, within 100 seconds in total. It does not wait between attempts, because the next attempt goes to a different provider.

Every model at every provider has its own circuit breaker. Five failures in a row open it for 30 seconds, then three good answers in a row close it again. A 404 opens it right away, since the model is not there.

Spot capacity is cheap because it can go away at any time. For a provider marked `spot: true`, a 503, 504 or timeout counts as interruption risk. It pushes the provider down the list but leaves the breaker alone.

## Try it without API keys

You need Python 3.10 or newer.

```bash
git clone https://github.com/aivorynet/risk-router
cd risk-router
pip install -r requirements.txt
```

Start the fake providers (one process, three behaviours):

```bash
python demo/fake_provider.py
```

In a second terminal, start the router with the demo config:

```bash
ROUTER_CONFIG=demo/config.yaml uvicorn router:app --port 8091
```

On Windows PowerShell, set the variable first with `$env:ROUTER_CONFIG="demo/config.yaml"`, and use `curl.exe` instead of `curl` below.

Send a few requests:

```bash
curl http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "demo-model", "messages": [{"role": "user", "content": "Hi"}]}'
```

The `x-router-provider` header tells you who answered. To see what the router has learned:

```bash
curl http://localhost:8091/status
```

The breaker of `missing-model` is open. `us-only` is the cheapest, but it never gets a request because the demo only allows the EU. `flaky-spot` has a rising `cut_rate`.

Now stop the fake providers and send five more requests. The breaker of `steady` opens. Start them again, wait 30 seconds, and send a few more. The `/status` output shows `half_open` for `steady` until it has answered three times in a row, then `closed`. `missing-model` goes to `half_open` too, gets one more try, answers 404 again and opens again.

## Use it with real providers

1. Edit `config.yaml`. For each provider, give the base URL, the region, whether it keeps data, whether it is spot capacity, and the price per million tokens for each model.
2. Put each API key in the environment variable that `key_env` names.
3. Start the router with `uvicorn router:app --port 8091`.
4. Point your client at `http://localhost:8091/v1`.

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8091/v1", api_key="unused")
reply = client.chat.completions.create(
    model="gpt-oss-120b",
    messages=[{"role": "user", "content": "Why is inference still expensive?"}],
)
print(reply.choices[0].message.content)
```

A local server works as a provider too, for example Ollama, the llama.cpp server or LM Studio. With a price of 0 it ranks first on cost, and the speed weight decides whether a slow local model still wins.

## What it does not do

- No streaming. A stream that breaks halfway cannot move to another provider anyway, so I left it out.
- The stats live in memory. If you run two copies, each one learns on its own.
- It guesses four characters per token. That is good enough to check the context size, not for billing.
- No auth, no rate limits, no embeddings, no dashboard.

A full gateway such as LiteLLM covers most of that. If you use it, pin the version: in March 2026, two backdoored LiteLLM releases went out on PyPI. This code is for the case where the routing has to follow your own rules, for example on where your data may go.

## Buy me a coffee

The router is free. If it saves you time, I'd love a coffee:

<p>
  <a href="https://aivory.net/coffee/"><img src="docs/coffee-mug.svg" width="96" height="96" alt="Buy Paul a coffee"></a><br>
  <a href="https://aivory.net/coffee/"><b>Buy Paul a coffee</b></a>
</p>

## License

MIT
