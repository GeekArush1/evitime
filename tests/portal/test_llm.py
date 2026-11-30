import json, httpx, pytest
from evitime.portal.llm import VLLMClient, FakeLLM


def test_vllm_client_posts_chat_completion():
    seen = {}
    def handler(req):
        seen["url"] = str(req.url); seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    c = VLLMClient("http://x:8001", "qwen", transport=httpx.MockTransport(handler))
    assert c.complete("hi") == "ok"
    assert seen["url"] == "http://x:8001/v1/chat/completions"
    assert seen["body"]["temperature"] == 0 and seen["body"]["model"] == "qwen"


def test_fake_llm_repeats_last_and_refuses_when_empty():
    f = FakeLLM(["a", "b"])
    assert [f.complete("q") for _ in range(3)] == ["a", "b", "b"]
    with pytest.raises(AssertionError):
        FakeLLM([]).complete("q")
