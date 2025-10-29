from __future__ import annotations

import os
import io
from typing import List

import httpx
import pandas as pd

FACTBASE_CSV = os.environ.get("FACTBASE_CALENDAR_CSV")

# Use a descriptive UA; SEC_USER_AGENT is fine to reuse here
DEFAULT_HEADERS = {
    "User-Agent": os.environ.get("SEC_USER_AGENT", "trump-investor-app"),
    "Accept": "text/csv, */*;q=0.1",
    "Accept-Encoding": "gzip, deflate, br",
}

def fetch_calendar_csv(url: str | None = None) -> str:
    """
    Download the Factba.se / Roll Call calendar CSV as text.
    """
    src = url or FACTBASE_CSV
    if not src:
        raise RuntimeError("FACTBASE_CALENDAR_CSV is not set")
    r = httpx.get(src, headers=DEFAULT_HEADERS, timeout=30)
    r.raise_for_status()
    return r.text

def _standardize(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """
    Normalize a variable-column CSV frame to:
      [timestamp, date, time, weekday, category, title, venue, link]
    Heuristics:
      - date = col0, time = col1, weekday = col2 (if present), category = col3 (if present)
      - title = join of cols 4 .. (n-2) when n >= 7
      - venue = col(n-2) when n >= 7; else blank
      - link  = last column (n-1) when available
    """
    n = df.shape[1]
    if n < 2:
        # Not enough to form a timestamp
        return pd.DataFrame(columns=["timestamp", "date", "time", "weekday", "category", "title", "venue", "link"])

    # Base fields
    date = df.iloc[:, 0].astype(str)
    time_s = df.iloc[:, 1].astype(str)
    weekday = df.iloc[:, 2].astype(str) if n > 2 else ""
    category = df.iloc[:, 3].astype(str) if n > 3 else ""

    # Title / venue / link
    if n >= 7:
        # Many rows have trailing venue + link
        title_cols: List[int] = list(range(4, n - 2))
        title = (
            df.iloc[:, title_cols]
            .astype(str)
            .apply(lambda row: ", ".join([x for x in row if x and x != "nan"]), axis=1)
        )
        venue = df.iloc[:, n - 2].astype(str)
        link = df.iloc[:, n - 1].astype(str)
    elif n == 6:
        # Probably: [date, time, weekday, category, title, link]
        title = df.iloc[:, 4].astype(str)
        venue = pd.Series([""] * len(df))
        link = df.iloc[:, 5].astype(str)
    elif n == 5:
        # Minimal: [date, time, weekday, category, title]
        title = df.iloc[:, 4].astype(str)
        venue = pd.Series([""] * len(df))
        link = pd.Series([""] * len(df))
    else:
        # Fallback for odd shapes
        title = pd.Series([""] * len(df))
        venue = pd.Series([""] * len(df))
        link = df.iloc[:, n - 1].astype(str) if n >= 3 else pd.Series([""] * len(df))

    out = pd.DataFrame(
        {
            "date": date,
            "time": time_s,
            "weekday": weekday,
            "category": category,
            "title": title,
            "venue": venue,
            "link": link,
        }
    )

    # Build timestamp and sort
    out["timestamp"] = pd.to_datetime(out["date"] + " " + out["time"], errors="coerce")
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp", ascending=False).head(limit)

    # Final column order
    return out[["timestamp", "date", "time", "weekday", "category", "title", "venue", "link"]]

def get_latest_events(limit: int = 50) -> pd.DataFrame:
    """
    Fetch and parse the latest events from the calendar CSV with tolerant parsing.
    """
    text = fetch_calendar_csv()
    # Tolerant parse: python engine + skip malformed rows
    df = pd.read_csv(io.StringIO(text), header=None, engine="python", on_bad_lines="skip")
    return _standardize(df, limit)
