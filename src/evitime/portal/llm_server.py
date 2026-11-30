"""Minimal OpenAI-compatible chat server on Hugging Face transformers.
Used on Ada because its Pascal GPUs (compute 6.1) are not supported by vLLM 0.8.

    python -m evitime.portal.llm_server --model <path> --port 8001
"""
from __future__ import annotations
import argparse
from typing import Callable
from fastapi import FastAPI
from pydantic import BaseModel


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[dict]
    temperature: float = 0
    max_tokens: int = 1500


def create_server(generate: Callable[[str, int], str], model_name: str) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/models")
    def models():
        return {"data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        prompt = "\n\n".join(m.get("content", "") for m in req.messages if m.get("role") == "user")
        text = generate(prompt, req.max_tokens)
        return {"object": "chat.completion", "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}

    return app


def hf_generator(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")

    def generate(prompt: str, max_tokens: int) -> str:
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_tokens, do_sample=False)
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return generate


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--name", default="qwen")
    ap.add_argument("--port", type=int, default=8001)
    a = ap.parse_args()
    uvicorn.run(create_server(hf_generator(a.model), a.name), host="127.0.0.1", port=a.port)
