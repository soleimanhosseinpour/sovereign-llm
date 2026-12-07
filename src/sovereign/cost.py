"""When does hosting our own model become cheaper than paying per token?

Self-hosting is a fixed cost per hour (GPU rental or amortised hardware + ops);
an API is a variable cost per token. With the throughput we *measured* we can
compute the monthly token volume where the two lines cross.
"""
from __future__ import annotations

from dataclasses import dataclass

HOURS_PER_MONTH = 730


@dataclass
class CostInputs:
    gpu_usd_per_hour: float              # e.g. one L4 / A10G / A100 on a cloud
    measured_tokens_per_s: float         # sustained output tok/s from the serving benchmark
    api_usd_per_1m_input: float
    api_usd_per_1m_output: float
    input_tokens_per_request: int
    output_tokens_per_request: int
    utilization: float = 0.5             # share of each hour the GPU does useful work
    ops_usd_per_month: float = 500.0     # monitoring, on-call, upgrades (rough)
    gpus: int = 1


def api_cost_per_request(c: CostInputs) -> float:
    return (c.input_tokens_per_request * c.api_usd_per_1m_input
            + c.output_tokens_per_request * c.api_usd_per_1m_output) / 1e6


def self_host_capacity_requests_per_month(c: CostInputs) -> float:
    req_per_s = c.measured_tokens_per_s / c.output_tokens_per_request
    return req_per_s * 3600 * HOURS_PER_MONTH * c.utilization * c.gpus


def self_host_monthly_cost(c: CostInputs) -> float:
    return c.gpu_usd_per_hour * HOURS_PER_MONTH * c.gpus + c.ops_usd_per_month


def break_even(c: CostInputs) -> dict:
    per_req_api = api_cost_per_request(c)
    fixed = self_host_monthly_cost(c)
    capacity = self_host_capacity_requests_per_month(c)
    be = fixed / per_req_api if per_req_api else float("inf")
    return {
        "api_usd_per_request": per_req_api,
        "self_host_usd_per_month": fixed,
        "self_host_capacity_requests_per_month": capacity,
        "break_even_requests_per_month": be,
        "break_even_requests_per_day": be / 30,
        "feasible_on_this_hardware": be <= capacity,
        "self_host_usd_per_request_at_capacity": fixed / capacity if capacity else float("inf"),
    }


def explain(c: CostInputs, r: dict) -> str:
    """Plain-language explanation for a non-technical manager."""
    verdict = ("one GPU can carry that volume" if r["feasible_on_this_hardware"]
               else "one GPU cannot carry that volume, so more GPUs (and more cost) are needed")
    return (
        f"Using the API costs about ${r['api_usd_per_request']:.4f} per request, so the bill grows with usage. "
        f"Running our own model costs about ${r['self_host_usd_per_month']:,.0f} per month whether we use it or not. "
        f"The two cost the same at about {r['break_even_requests_per_day']:,.0f} requests per day; "
        f"above that, self-hosting is cheaper, and {verdict}. "
        "Below that volume the API is cheaper. Self-hosting also keeps the data inside our own "
        "infrastructure, which may matter more than cost for privacy or regulatory reasons."
    )
