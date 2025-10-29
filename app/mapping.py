# app/mapping.py
# update1: real participant -> ticker resolution
# - Fast path: KNOWN_PEOPLE dict for common names (Jamie Dimon -> JPM, etc.)
# - SEC fallback: download/cache company_tickers.json, match company names
# - Event-title scan: look for obvious company names in the latest calendar rows

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import httpx
import pandas as pd

SEC_BASE = os.environ.get("SEC_BASE", "https://data.sec.gov/submissions/")
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "trump-investor-app (contact@example.com)")

# --- 1) Known people quick map (extend as needed for demo) ---
KNOWN_PEOPLE: Dict[str, Dict[str, str]] = {
    # CEOs / leaders commonly relevant
    "jamie dimon": {"name": "JPMorgan Chase & Co.", "ticker": "JPM"},
    "tim cook": {"name": "Apple Inc.", "ticker": "AAPL"},
    "sundar pichai": {"name": "Alphabet Inc.", "ticker": "GOOGL"},
    "andy jassy": {"name": "Amazon.com, Inc.", "ticker": "AMZN"},
    "satya nadella": {"name": "Microsoft Corporation", "ticker": "MSFT"},
    "mary barra": {"name": "General Motors Company", "ticker": "GM"},
    "jensen huang": {"name": "NVIDIA Corporation", "ticker": "NVDA"},
    "elon musk": {"name": "Tesla, Inc.", "ticker": "TSLA"},
    "darren woods": {"name": "Exxon Mobil Corporation", "ticker": "XOM"},
    "linda yaccarino": {"name": "X (Twitter)", "ticker": None},   # private
    "brian moynihan": {"name": "Bank of America Corporation", "ticker": "BAC"},
    "jane fraser": {"name": "Citigroup Inc.", "ticker": "C"},
    "charlie scherf": {"name": "Wells Fargo & Company", "ticker": "WFC"},  # placeholder; adjust names as needed
    "charlie scharf": {"name": "Wells Fargo & Company", "ticker": "WFC"},
}

CACHE_DIR = Path(os.environ.get("APP_CACHE_DIR", "./data"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SEC_COMPANY_MAP_PATH = CACHE_DIR / "company_tickers.json"

# --- helpers ---

def _headers() -> Dict[str, str]:
    return {
        "User-Agent": SEC_USER_AGENT,
        "Accept": "application/json, text/plain, */*",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
    }

def load_sec_company_map(force_refresh: bool = False) -> Dict[str, str]:
    """
    Load or download SEC company_tickers.json -> dict{name_lower: ticker}
    """
    if SEC_COMPANY_MAP_PATH.exists() and not force_refresh:
        with open(SEC_COMPANY_MAP_PATH, "r") as f:
            data = json.load(f)
    else:
        # Common public location for SEC ticker mapping
        url = "https://www.sec.gov/files/company_tickers.json"
        r = httpx.get(url, headers=_headers(), timeout=30)
        r.raise_for_status()
        data = r.json()
        with open(SEC_COMPANY_MAP_PATH, "w") as f:
            json.dump(data, f)

    # Build mapping
    # SEC file is a dict keyed by index -> {cik_str, ticker, title}
    name_to_ticker: Dict[str, str] = {}
    for _, row in (data.items() if isinstance(data, dict) else enumerate(data)):
        name = (row.get("title") or "").strip()
        ticker = (row.get("ticker") or "").strip()
        if not name or not ticker:
            continue
        name_lower = _normalize_name(name)
        name_to_ticker[name_lower] = ticker
        # Add some simple variants (strip suffixes)
        for variant in _name_variants(name):
            name_to_ticker.setdefault(_normalize_name(variant), ticker)
    return name_to_ticker

def _normalize_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

def _name_variants(name: str) -> List[str]:
    variants = set([name])
    # Strip common suffixes
    for suf in [" Inc.", ", Inc.", " Incorporated", " Corp.", " Corporation", ", Corp.", " Company", " Co.", ", LLC", " LLC", " Limited", " Plc", ", Plc"]:
        if name.endswith(suf):
            variants.add(name[: -len(suf)])
    return list(variants)

def _match_company_freeform(text: str, name_to_ticker: Dict[str, str]) -> Optional[Dict[str, str]]:
    """
    Given a title/description, try to find a company name that maps to a ticker by simple containment checks.
    """
    t = _normalize_name(text)
    for name_norm, ticker in name_to_ticker.items():
        # both-ways containment heuristic (cheap but effective for hackathon scale)
        if name_norm and (name_norm in t or t in name_norm) and len(name_norm) > 3:
            return {"name": name_norm, "ticker": ticker}
    return None

# --- public API used by main.py ---

def resolve_entities_to_tickers(
    events_df: Optional[pd.DataFrame],
    hint: Optional[str] = None,
    ticker: Optional[str] = None,
) -> List[Dict[str, object]]:
    """
    Return a list of mapping dicts like: {"ticker": "JPM", "name": "JPMorgan Chase & Co.", "confidence": 0.9, "source": "known|sec|title"}
    Priority: explicit ticker > known people > event-title match via SEC map
    """
    mappings: List[Dict[str, object]] = []

    # 0) Explicit ticker from user
    if ticker:
        mappings.append({"ticker": ticker.upper(), "name": ticker.upper(), "confidence": 0.95, "source": "user"})
        return mappings

    # 1) Known people map
    if hint:
        key = hint.strip().lower()
        if key in KNOWN_PEOPLE and KNOWN_PEOPLE[key].get("ticker"):
            kp = KNOWN_PEOPLE[key]
            mappings.append({
                "ticker": kp["ticker"],
                "name": kp["name"],
                "confidence": 0.95,
                "source": "known",
            })
            return mappings

    # 2) Scan latest event titles for obvious company names using SEC map
    try:
        name_to_ticker = load_sec_company_map()
    except Exception:
        name_to_ticker = {}

    if events_df is not None and not events_df.empty and name_to_ticker:
        # join some context text
        for _, row in events_df.iterrows():
            title = str(row.get("title", "")) + " " + str(row.get("venue", ""))
            match = _match_company_freeform(title, name_to_ticker)
            if match:
                mappings.append({
                    "ticker": match["ticker"].upper(),
                    "name": match["name"],
                    "confidence": 0.7,
                    "source": "title",
                })
                # return first decent match
                return mappings

    # 3) Fallback: if KNOWN_PEOPLE had a name but private / unknown ticker, return empty → caller will neutral
    return mappings
