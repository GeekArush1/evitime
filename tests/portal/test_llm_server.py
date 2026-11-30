from fastapi.testclient import TestClient
from evitime.portal.llm_server import create_server


def test_server_speaks_openai_chat_protocol():
    seen = []
    app = create_server(lambda prompt, max_tokens: seen.append((prompt, max_tokens)) or "pong", model_name="qwen-test")
    tc = TestClient(app)
    assert tc.get("/v1/models").json()["data"][0]["id"] == "qwen-test"
    r = tc.post("/v1/chat/completions", json={"model": "qwen-test", "temperature": 0, "max_tokens": 1500,
                                              "messages": [{"role": "user", "content": "ping"}]})
    assert r.json()["choices"][0]["message"]["content"] == "pong" and seen == [("ping", 1500)]
