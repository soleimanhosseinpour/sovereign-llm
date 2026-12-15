import asyncio

from sovereign.cost import CostInputs, break_even, explain
from sovereign.finetune import to_chat_records
from sovereign.serving import RequestResult, run_load
from sovereign.tasks import BillSum, Example, PubMedQA


def test_pubmedqa_parse_and_score():
    t = PubMedQA()
    assert t.parse("Yes.") == "yes" and t.parse("The answer is maybe") == "maybe"
    assert t.parse("unclear") == "invalid"
    ex = [Example(str(i), "p", g) for i, g in enumerate(["yes", "no", "maybe", "yes"])]
    m = t.score(["yes", "no", "yes", "invalid"], ex)
    assert m["accuracy"] == 0.5 and m["invalid_rate"] == 0.25 and 0 < m["macro_f1"] < 1


def test_billsum_rouge():
    t = BillSum()
    ex = [Example("1", "p", "This bill amends the tax code to expand credits for small businesses.")]
    perfect = t.score([ex[0].target], ex)
    worse = t.score(["The weather was sunny."], ex)
    assert perfect["rouge1"] > 0.99 and worse["rouge1"] < 0.2


def test_sft_records_are_prompt_completion():
    rec = to_chat_records([Example("1", "Q?", "yes")])[0]
    assert rec["prompt"][-1] == {"role": "user", "content": "Q?"}
    assert rec["completion"] == [{"role": "assistant", "content": "yes"}]


def test_break_even():
    c = CostInputs(gpu_usd_per_hour=1.0, measured_tokens_per_s=1000, api_usd_per_1m_input=1.0,
                   api_usd_per_1m_output=4.0, input_tokens_per_request=500, output_tokens_per_request=100,
                   utilization=0.5, ops_usd_per_month=270)
    r = break_even(c)
    assert abs(r["api_usd_per_request"] - 0.0009) < 1e-12
    assert abs(r["self_host_usd_per_month"] - 1000) < 1e-9          # 730 h * $1 + $270
    assert abs(r["break_even_requests_per_month"] - 1000 / 0.0009) < 1e-3
    assert r["feasible_on_this_hardware"]                           # capacity 13.1M req/month
    assert "requests per day" in explain(c, r)


def test_run_load_counts_and_percentiles():
    async def fake_send(prompt):
        await asyncio.sleep(0.01)
        return RequestResult(True, 0.01 * len(prompt), 0.005, 10)

    r = asyncio.run(run_load(fake_send, ["a", "bb", "ccc", "dddd"], concurrency=2))
    assert r["requests"] == 4 and r["errors"] == 0 and r["latency_p50_s"] > 0
    assert r["output_tokens_per_s"] > 0


def test_precision_falls_back_to_fp16_on_t4(monkeypatch):
    """T4 = compute capability 7.5: '16bit' and 'bf16' must become fp16; L4 (8.9) keeps bf16."""
    import sys
    import types

    from sovereign.backends import resolve_dtype

    def fake_torch(major):
        cuda = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (major, 5))
        return types.SimpleNamespace(cuda=cuda, float16="fp16-dtype", bfloat16="bf16-dtype")

    monkeypatch.setitem(sys.modules, "torch", fake_torch(7))
    assert resolve_dtype("16bit") == ("fp16-dtype", "fp16")
    assert resolve_dtype("bf16") == ("fp16-dtype", "fp16")
    monkeypatch.setitem(sys.modules, "torch", fake_torch(8))
    assert resolve_dtype("16bit") == ("bf16-dtype", "bf16")
    assert resolve_dtype("fp16") == ("fp16-dtype", "fp16")


def test_gemini_config_keeps_room_for_thinking(monkeypatch):
    from sovereign.backends import GeminiBackend

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    g = GeminiBackend()
    assert g.model == "gemini-3.5-flash-lite" and g.thinking_budget is None
    assert g._config(8).max_output_tokens >= 4096
    old = GeminiBackend("gemini-2.5-flash")
    cfg = old._config(8)
    assert cfg.thinking_config.thinking_budget == 0 and cfg.max_output_tokens == 256
