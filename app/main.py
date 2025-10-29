# app/main.py
# update2: full FastAPI app with real ticker resolution path
# - health endpoint
# - /score endpoint orchestrating: ingest -> resolve -> market -> RAG -> Nemotron
# - robust fallbacks so you always get a valid JSON

from __future__ import annotations

import os
import json
import logging
from typing import List, Optional

from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

# Load .env once at import time
load_dotenv()

app = FastAPI(title="Trump Investor App", version="0.1")


class ScoreRequest(BaseModel):
    meeting_time: Optional[str] = None  # ISO timestamp or "latest" (future use)
    participant: Optional[str] = None   # e.g., "Jamie Dimon" or company/person
    ticker: Optional[str] = None        # direct override, e.g., "JPM"


class ScoreResponse(BaseModel):
    ticker: Optional[str]
    rating: str                        # Bullish | Neutral | Bearish
    holding_period: str                # days | weeks | months
    sell_conditions: List[str]
    rationale: str
    citations: List[str]
    confidence: float                  # 0..1


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    """Main scoring endpoint.
    Steps:
      1) ingest latest calendar rows
      2) resolve participant/company to tickers
      3) pull intraday market context (Yahoo v8 chart)
      4) retrieve context (RAG; placeholder index until NeMo Embeddings/Reranker wired)
      5) ask Nemotron-49B to synthesize verdict
    Always returns a well-formed JSON, even on errors.
    """
    try:
        from app.ingest import get_latest_events
        from app.mapping import resolve_entities_to_tickers
        from app.market import get_intraday_context
        from app.rag import build_or_load_index, retrieve_context
        from app.scoring import compute_signal

        # 1) Ingest
        events = get_latest_events(limit=30)

        # 2) Resolve -> tickers
        mappings = resolve_entities_to_tickers(
            events_df=events,
            hint=req.participant,
            ticker=req.ticker,
        )

        if not mappings:
            # graceful neutral if we can't confidently map to a ticker
            return {
                "ticker": None,
                "rating": "Neutral",
                "holding_period": "days",
                "sell_conditions": [
                    "If contradictory official announcement",
                    "If price breaks intraday VWAP",
                ],
                "rationale": (
                    "No reliable ticker mapping found for the provided participant/company. "
                    "Pass a ticker directly (e.g., {\"ticker\":\"JPM\"}) or try a different participant."
                ),
                "citations": [],
                "confidence": 0.2,
            }

        # 3) Market context
        market = get_intraday_context(mappings)

        # 4) Retrieval context (placeholder; upgrade to NeMo Embeddings + Reranker)
        idx = build_or_load_index(events)
        ctx = retrieve_context(idx, mappings)

        # 5) Ask Nemotron for the final structured verdict
        result = compute_signal(mappings, market, ctx)

        # Ensure required keys are present and sensible defaults applied
        if isinstance(result, dict):
            result.setdefault("ticker", mappings[0].get("ticker") if mappings else None)
            result.setdefault("rating", "Neutral")
            result.setdefault("holding_period", "days")
            result.setdefault("sell_conditions", [
                "If contradictory official announcement",
                "If price breaks intraday VWAP",
            ])
            result.setdefault("rationale", "MVP reasoning stub")
            result.setdefault("citations", [])
            result.setdefault("confidence", 0.2)
            return result

        # If the model returned something unexpected, coerce to a safe neutral
        return {
            "ticker": mappings[0].get("ticker") if mappings else None,
            "rating": "Neutral",
            "holding_period": "days",
            "sell_conditions": [
                "If contradictory official announcement",
                "If price breaks intraday VWAP",
            ],
            "rationale": "Unexpected LLM output format; returning safe neutral.",
            "citations": [],
            "confidence": 0.2,
        }

    except Exception as e:
        logging.exception("/score failed: %s", e)
        return {
            "ticker": None,
            "rating": "Neutral",
            "holding_period": "days",
            "sell_conditions": [
                "If contradictory official announcement",
                "If price breaks intraday VWAP",
            ],
            "rationale": f"Error: {type(e).__name__}. Returning neutral.",
            "citations": [],
            "confidence": 0.1,
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
