import os, httpx, math, time

YF_BASE = os.environ.get("YF_CHART_BASE")  # https://query1.finance.yahoo.com/v8/finance/chart

def fetch_intraday_1m(symbol: str):
    url = f"{YF_BASE}/{symbol}?range=1d&interval=1m&includePrePost=true"
    r = httpx.get(url, timeout=30)
    r.raise_for_status()
    return r.json()

def get_intraday_context(mappings):
    out = {}
    for m in mappings:
        sym = m["ticker"]
        try:
            data = fetch_intraday_1m(sym)
            out[sym] = data
            time.sleep(0.5)  # be polite to Yahoo
        except Exception:
            out[sym] = None
    return out
