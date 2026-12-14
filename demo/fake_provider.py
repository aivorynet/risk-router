# Three fake providers in one process, so we can try the router without API keys.
#
#   python demo/fake_provider.py
#
#   http://localhost:9000/flaky/v1    answers 503 half of the time, like spot capacity
#   http://localhost:9000/ok/v1       always answers
#   http://localhost:9000/missing/v1  doesn't have the model (404)

import random

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI()


@app.post("/{mode}/v1/chat/completions")
async def chat(mode: str, request: Request):
    body = await request.json()
    if mode == "missing":
        return JSONResponse({"error": "model not found"}, status_code=404)
    if mode == "flaky" and random.random() < 0.5:
        return JSONResponse({"error": "capacity gone"}, status_code=503)
    # Just enough of a real answer for the router: it reads usage to measure speed
    return {
        "object": "chat.completion",
        "model": body["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": f"Hello from {mode}"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


uvicorn.run(app, port=9000, log_level="warning")
