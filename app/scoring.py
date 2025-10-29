import os, httpx, json, random
from typing import Any

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL")

def _call_llm(system: str, user: str) -> str:
    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": "nvidia/llama-3_3-nemotron-super-49b-v1_5",
        "temperature": 0.2,
        "messages": [{"role":"system","content":system},{"role":"user","content":user}],
        "response_format": {"type":"json_object"}
    }
    r = httpx.post(f"{NVIDIA_BASE_URL}/chat/completions", headers=headers, json=body, timeout=60)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]

def compute_signal(mapping: list[dict], market: dict[str,Any], ctx: list[dict]):
    # Very simple prompt asking for JSON with fields we need.
    system = (
        "You are an agentic financial analyst. Use only PUBLIC info provided.\n"
        "Return strict JSON with: rating{Bullish|Neutral|Bearish}, holding_period{days|weeks|months}, "
        "sell_conditions[list of strings], rationale, citations[list of URLs], confidence[0..1].\n"
        "If evidence is weak, prefer Neutral with low confidence. This is NOT investment advice."
    )
    user = json.dumps({"mapping": mapping, "market_ctx": list(market.keys()), "retrieved": ctx})
    try:
        content = _call_llm(system, user)
        payload = json.loads(content)
    except Exception:
        payload = {
            "rating": "Neutral",
            "holding_period": "days",
            "sell_conditions": ["If official announcement contradicts rumor","If price breaks intraday VWAP"],
            "rationale": "Insufficient evidence in MVP stub",
            "citations": [],
            "confidence": 0.2
        }
    # Attach a single ticker (first mapping) for the response surface
    ticker = mapping[0]["ticker"] if mapping else None
    payload["ticker"] = ticker
    return payload
