"""
scripts/nse_data.py
-------------------
Fetches real-time and historical NSE India market data and official NSE
security metadata:
  - Official NSE listed equities master (EQUITY_L.csv from nsearchives.nseindia.com)
  - Real-time & historical OHLCV + fundamentals via yfinance (.NS NSE symbols)
"""

from __future__ import annotations

import io
import os
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

NSE_EQUITY_CSV_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_EQUITY_CACHE_PATH = os.path.join("data", "nse_equities.csv")
RAW_DATA_PATH = os.path.join("data", "stock_data.csv")
PROCESSED_DATA_PATH = os.path.join("data", "processed_stock_data.csv")

DEFAULT_NSE_STOCKS = [
    {"symbol": "RELIANCE", "company": "Reliance Industries Limited", "sector": "Energy"},
    {"symbol": "TCS", "company": "Tata Consultancy Services Limited", "sector": "IT"},
    {"symbol": "INFY", "company": "Infosys Limited", "sector": "IT"},
    {"symbol": "HDFCBANK", "company": "HDFC Bank Limited", "sector": "Banking"},
    {"symbol": "ICICIBANK", "company": "ICICI Bank Limited", "sector": "Banking"},
    {"symbol": "SBIN", "company": "State Bank of India", "sector": "Banking"},
    {"symbol": "ITC", "company": "ITC Limited", "sector": "FMCG"},
    {"symbol": "WIPRO", "company": "Wipro Limited", "sector": "IT"},
    {"symbol": "BHARTIARTL", "company": "Bharti Airtel Limited", "sector": "Telecom"},
    {"symbol": "MARUTI", "company": "Maruti Suzuki India Limited", "sector": "Automobile"},
]

_HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_EQUITIES_DF: pd.DataFrame | None = None
_QUOTE_CACHE: dict[str, Any] = {"ts": 0.0, "data": {}}
_TERMINAL_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}

QUOTE_TTL_SECONDS = 45
TERMINAL_TTL_SECONDS = 120


def normalize_symbol(symbol: str) -> str:
    """Normalizes an NSE ticker symbol (strips whitespace and .NS suffix)."""
    clean = symbol.strip().upper()
    if clean.endswith(".NS"):
        clean = clean[:-3]
    return clean


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        num = float(val)
        return num if np.isfinite(num) else None
    except (TypeError, ValueError):
        return None


def load_nse_equities(force_refresh: bool = False) -> pd.DataFrame:
    """Loads the official NSE EQUITY_L.csv directory, caching locally for 24 hours."""
    global _EQUITIES_DF
    if _EQUITIES_DF is not None and not force_refresh:
        return _EQUITIES_DF

    cache_fresh = (
        os.path.exists(NSE_EQUITY_CACHE_PATH)
        and (time.time() - os.path.getmtime(NSE_EQUITY_CACHE_PATH)) < 86400
    )

    if force_refresh or not cache_fresh:
        try:
            resp = requests.get(NSE_EQUITY_CSV_URL, headers=_HTTP_HEADERS, timeout=15)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip() for c in df.columns]
            os.makedirs("data", exist_ok=True)
            df.to_csv(NSE_EQUITY_CACHE_PATH, index=False)
            _EQUITIES_DF = df
            return df
        except Exception:
            if not os.path.exists(NSE_EQUITY_CACHE_PATH):
                fallback = pd.DataFrame(
                    [
                        {
                            "SYMBOL": s["symbol"],
                            "NAME OF COMPANY": s["company"],
                            "SERIES": "EQ",
                            "DATE OF LISTING": "",
                            "ISIN NUMBER": "",
                            "FACE VALUE": "",
                            "MARKET LOT": "1",
                        }
                        for s in DEFAULT_NSE_STOCKS
                    ]
                )
                _EQUITIES_DF = fallback
                return fallback

    df = pd.read_csv(NSE_EQUITY_CACHE_PATH)
    df.columns = [c.strip() for c in df.columns]
    _EQUITIES_DF = df
    return df


def get_nse_security_meta(symbol: str) -> dict[str, Any]:
    """Returns official NSE security metadata for a symbol from EQUITY_L.csv."""
    sym = normalize_symbol(symbol)
    df = load_nse_equities()
    match = df[df["SYMBOL"].astype(str).str.upper() == sym]
    if match.empty:
        return {
            "symbol": sym,
            "company": sym,
            "series": "EQ",
            "listing_date": None,
            "isin": None,
            "face_value": None,
            "market_lot": 1,
        }
    row = match.iloc[0]
    return {
        "symbol": sym,
        "company": str(row.get("NAME OF COMPANY", sym)).strip(),
        "series": str(row.get("SERIES", "EQ")).strip(),
        "listing_date": str(row.get("DATE OF LISTING", "")).strip() or None,
        "isin": str(row.get("ISIN NUMBER", "")).strip() or None,
        "face_value": _safe_float(row.get("FACE VALUE")),
        "market_lot": int(row.get("MARKET LOT", 1)) if pd.notna(row.get("MARKET LOT")) else 1,
    }


def search_nse_equities(query: str, limit: int = 15) -> list[dict[str, str]]:
    """Searches NSE-listed companies by symbol or company name."""
    q = query.strip().upper()
    df = load_nse_equities()
    if not q:
        sample = df.head(limit)
    else:
        sym_col = df["SYMBOL"].astype(str).str.upper()
        name_col = df["NAME OF COMPANY"].astype(str).str.upper()
        exact_or_prefix = sym_col.str.startswith(q)
        contains = sym_col.str.contains(q, regex=False) | name_col.str.contains(q, regex=False)
        ordered = pd.concat([df[exact_or_prefix], df[contains & ~exact_or_prefix]]).drop_duplicates(
            subset=["SYMBOL"]
        )
        sample = ordered.head(limit)

    return [
        {
            "symbol": str(r["SYMBOL"]).strip(),
            "company": str(r["NAME OF COMPANY"]).strip(),
            "series": str(r.get("SERIES", "EQ")).strip(),
        }
        for _, r in sample.iterrows()
    ]


def _ticker_metadata(symbol: str) -> tuple[str, str]:
    """Resolves (company_name, sector) using NSE master + yfinance info."""
    meta = get_nse_security_meta(symbol)
    company = meta["company"]
    sector = "NSE Equity"
    for default in DEFAULT_NSE_STOCKS:
        if default["symbol"] == meta["symbol"]:
            sector = default["sector"]
            break
    try:
        info = yf.Ticker(f"{meta['symbol']}.NS").info or {}
        if info.get("longName") and company == meta["symbol"]:
            company = str(info["longName"])
        if info.get("sector"):
            sector = str(info["sector"])
    except Exception:
        pass
    return company, sector


def _format_ohlcv_frame(hist: pd.DataFrame, symbol: str, company: str, sector: str) -> pd.DataFrame:
    """Converts a yfinance history DataFrame into StockSense's OHLCV layout."""
    if hist is None or hist.empty:
        return pd.DataFrame()
    clean = hist.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if clean.empty:
        return pd.DataFrame()

    dates = pd.to_datetime(clean.index).tz_localize(None).strftime("%Y-%m-%d")
    return pd.DataFrame(
        {
            "symbol": symbol,
            "company": company,
            "sector": sector,
            "date": dates,
            "open": clean["Open"].round(2).to_numpy(),
            "high": clean["High"].round(2).to_numpy(),
            "low": clean["Low"].round(2).to_numpy(),
            "close": clean["Close"].round(2).to_numpy(),
            "volume": clean["Volume"].fillna(0).round(0).astype(int).to_numpy(),
        }
    )


def fetch_batch_history(
    symbols: list[dict[str, str]],
    period: str = "18mo",
) -> pd.DataFrame:
    """Downloads real NSE historical OHLCV for a list of stock dicts."""
    if not symbols:
        return pd.DataFrame()

    yf_tickers = [f"{normalize_symbol(s['symbol'])}.NS" for s in symbols]
    raw = yf.download(
        yf_tickers,
        period=period,
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    frames = []
    single = len(yf_tickers) == 1
    for item, yf_sym in zip(symbols, yf_tickers):
        sym = normalize_symbol(item["symbol"])
        sub = raw if single else (raw[yf_sym] if yf_sym in raw.columns.get_level_values(0) else pd.DataFrame())
        formatted = _format_ohlcv_frame(sub, sym, item["company"], item["sector"])
        if not formatted.empty:
            frames.append(formatted)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fetch_live_quotes(symbols: list[str], force: bool = False) -> dict[str, dict[str, Any]]:
    """Returns latest real-time/session quotes for tracked NSE symbols with short TTL caching."""
    now = time.time()
    cached = _QUOTE_CACHE["data"]
    if (
        not force
        and (now - _QUOTE_CACHE["ts"]) < QUOTE_TTL_SECONDS
        and all(normalize_symbol(s) in cached for s in symbols)
    ):
        return cached

    norm_syms = [normalize_symbol(s) for s in symbols]
    yf_syms = [f"{s}.NS" for s in norm_syms]
    if not yf_syms:
        return {}

    try:
        raw = yf.download(
            yf_syms,
            period="5d",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception:
        _QUOTE_CACHE["ts"] = now
        return cached

    results: dict[str, dict[str, Any]] = dict(cached)
    single = len(yf_syms) == 1
    for sym, yf_sym in zip(norm_syms, yf_syms):
        try:
            sub = raw if single else raw[yf_sym]
            sub = sub.dropna(subset=["Close"])
            if sub.empty:
                continue
            last_row = sub.iloc[-1]
            prev_close = float(sub.iloc[-2]["Close"]) if len(sub) >= 2 else float(last_row["Open"])
            close = float(last_row["Close"])
            daily_return = (close - prev_close) / prev_close if prev_close else 0.0
            dt = pd.to_datetime(sub.index[-1]).tz_localize(None).strftime("%Y-%m-%d")
            results[sym] = {
                "close": round(close, 2),
                "previous_close": round(prev_close, 2),
                "change": round(close - prev_close, 2),
                "daily_return": round(daily_return, 6),
                "open": round(float(last_row["Open"]), 2),
                "high": round(float(last_row["High"]), 2),
                "low": round(float(last_row["Low"]), 2),
                "volume": int(last_row["Volume"]) if pd.notna(last_row["Volume"]) else 0,
                "date": dt,
            }
        except Exception:
            continue

    _QUOTE_CACHE["ts"] = now
    _QUOTE_CACHE["data"] = results
    return results


def fetch_intraday_points(symbol: str) -> list[dict[str, Any]]:
    """Fetches 1-day 5-minute intraday OHLCV points for the 1D chart."""
    sym = normalize_symbol(symbol)
    try:
        hist = yf.Ticker(f"{sym}.NS").history(period="1d", interval="5m", auto_adjust=True)
    except Exception:
        return []
    if hist is None or hist.empty:
        return []
    clean = hist.dropna(subset=["Close"]).copy()
    if clean.empty:
        return []

    clean["sma5"] = clean["Close"].rolling(5, min_periods=1).mean()
    clean["sma10"] = clean["Close"].rolling(10, min_periods=1).mean()
    times = pd.to_datetime(clean.index).tz_localize(None).strftime("%H:%M")

    return [
        {
            "date": t,
            "open": round(float(r["Open"]), 2),
            "high": round(float(r["High"]), 2),
            "low": round(float(r["Low"]), 2),
            "close": round(float(r["Close"]), 2),
            "volume": int(r["Volume"]) if pd.notna(r["Volume"]) else 0,
            "sma5": round(float(r["sma5"]), 2),
            "sma10": round(float(r["sma10"]), 2),
        }
        for t, (_, r) in zip(times, clean.iterrows())
    ]


def _extract_shareholding(info: dict[str, Any]) -> dict[str, float]:
    insiders = _safe_float(info.get("heldPercentInsiders")) or 0.0
    institutions = _safe_float(info.get("heldPercentInstitutions")) or 0.0
    # Convert fractional holdings to percentages and clamp total <= 100
    promoters_pct = round(min(max(insiders * 100, 0.0), 100.0), 2)
    institutions_pct = round(min(max(institutions * 100, 0.0), max(0.0, 100.0 - promoters_pct)), 2)
    public_pct = round(max(0.0, 100.0 - promoters_pct - institutions_pct), 2)
    return {
        "promoters_pct": promoters_pct,
        "institutions_pct": institutions_pct,
        "public_pct": public_pct,
    }


def _extract_financials(ticker: yf.Ticker) -> list[dict[str, Any]]:
    try:
        q = ticker.quarterly_income_stmt
    except Exception:
        return []
    if q is None or q.empty:
        return []

    rev_row = next((r for r in ("Total Revenue", "Operating Revenue") if r in q.index), None)
    profit_row = next(
        (r for r in ("Net Income", "Net Income Common Stockholders") if r in q.index), None
    )
    if rev_row is None and profit_row is None:
        return []

    results = []
    for col in list(q.columns[:4])[::-1]:
        rev = _safe_float(q.loc[rev_row, col]) if rev_row else None
        profit = _safe_float(q.loc[profit_row, col]) if profit_row else None
        label = pd.to_datetime(col).strftime("%b %Y")
        results.append(
            {
                "period": label,
                "revenue_cr": round(rev / 1e7, 2) if rev is not None else None,
                "net_profit_cr": round(profit / 1e7, 2) if profit is not None else None,
            }
        )
    return results


def fetch_company_terminal(
    symbol: str,
    tracked_symbols: list[str] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """
    Returns an NSE-style company profile for any NSE symbol:
    live quote, trade/price/securities info, shareholding pattern,
    quarterly financials, intraday series, and peer comparison.
    """
    sym = normalize_symbol(symbol)
    now = time.time()
    if not force and sym in _TERMINAL_CACHE:
        ts, cached = _TERMINAL_CACHE[sym]
        if (now - ts) < TERMINAL_TTL_SECONDS:
            return cached

    sec_meta = get_nse_security_meta(sym)
    ticker = yf.Ticker(f"{sym}.NS")

    info: dict[str, Any] = {}
    try:
        info = ticker.info or {}
    except Exception:
        info = {}

    quotes = fetch_live_quotes([sym], force=force)
    q_row = quotes.get(sym, {})

    last_price = _safe_float(info.get("currentPrice")) or q_row.get("close")
    prev_close = _safe_float(info.get("previousClose")) or q_row.get("previous_close")
    change = round(last_price - prev_close, 2) if (last_price is not None and prev_close is not None) else q_row.get("change")
    pct_change = (
        round((change / prev_close) * 100, 2)
        if (change is not None and prev_close)
        else (round(q_row["daily_return"] * 100, 2) if "daily_return" in q_row else None)
    )

    open_px = _safe_float(info.get("open")) or q_row.get("open")
    day_high = _safe_float(info.get("dayHigh")) or q_row.get("high")
    day_low = _safe_float(info.get("dayLow")) or q_row.get("low")
    volume = info.get("volume") or q_row.get("volume")
    vwap = (
        round((day_high + day_low + last_price) / 3, 2)
        if all(v is not None for v in (day_high, day_low, last_price))
        else last_price
    )

    company_name = sec_meta["company"]
    if company_name == sym and info.get("longName"):
        company_name = str(info["longName"])

    sector = str(info.get("sector") or "").strip()
    if not sector:
        sector = next((s["sector"] for s in DEFAULT_NSE_STOCKS if s["symbol"] == sym), "NSE Equity")

    # Build lightweight peer comparison using tracked symbols + live quotes
    peer_candidates = [normalize_symbol(s) for s in (tracked_symbols or [d["symbol"] for d in DEFAULT_NSE_STOCKS])]
    if sym not in peer_candidates:
        peer_candidates.insert(0, sym)
    peer_quotes = fetch_live_quotes(peer_candidates)

    peers = []
    for p_sym in peer_candidates[:8]:
        pq = peer_quotes.get(p_sym)
        if not pq:
            continue
        p_meta = get_nse_security_meta(p_sym)
        peers.append(
            {
                "symbol": p_sym,
                "company": p_meta["company"],
                "ltp": pq["close"],
                "pct_change": round(pq["daily_return"] * 100, 2),
                "high": pq["high"],
                "low": pq["low"],
                "volume": pq["volume"],
            }
        )

    payload = {
        "symbol": sym,
        "company": company_name,
        "source": "NSE India (.NS Live)",
        "quote": {
            "last_price": round(last_price, 2) if last_price is not None else None,
            "previous_close": round(prev_close, 2) if prev_close is not None else None,
            "change": change,
            "pct_change": pct_change,
            "open": round(open_px, 2) if open_px is not None else None,
            "high": round(day_high, 2) if day_high is not None else None,
            "low": round(day_low, 2) if day_low is not None else None,
            "vwap": vwap,
            "volume": int(volume) if volume is not None else None,
            "traded_value_cr": (
                round((float(volume) * float(vwap)) / 1e7, 2)
                if (volume is not None and vwap is not None)
                else None
            ),
            "as_of": q_row.get("date") or pd.Timestamp.today().strftime("%Y-%m-%d"),
        },
        "price_info": {
            "week_52_high": _safe_float(info.get("fiftyTwoWeekHigh")),
            "week_52_low": _safe_float(info.get("fiftyTwoWeekLow")),
            "market_cap_cr": (
                round(float(info["marketCap"]) / 1e7, 2)
                if _safe_float(info.get("marketCap")) is not None
                else None
            ),
            "trailing_pe": round(float(info["trailingPE"]), 2) if _safe_float(info.get("trailingPE")) is not None else None,
            "price_to_book": round(float(info["priceToBook"]), 2) if _safe_float(info.get("priceToBook")) is not None else None,
            "dividend_yield_pct": (
                round(float(info["dividendYield"]), 2)
                if _safe_float(info.get("dividendYield")) is not None
                else None
            ),
            "avg_volume": int(info["averageVolume"]) if _safe_float(info.get("averageVolume")) is not None else None,
        },
        "security_info": {
            "symbol": sym,
            "company": company_name,
            "sector": sector,
            "industry": info.get("industry") or sector,
            "series": sec_meta["series"],
            "isin": sec_meta["isin"],
            "listing_date": sec_meta["listing_date"],
            "face_value": sec_meta["face_value"],
            "market_lot": sec_meta["market_lot"],
        },
        "shareholding": _extract_shareholding(info),
        "financials": _extract_financials(ticker),
        "peers": peers,
    }
    _TERMINAL_CACHE[sym] = (now, payload)
    return payload


def add_or_update_stock(symbol: str, period: str = "18mo") -> dict[str, Any]:
    """
    Fetches real NSE historical OHLCV for `symbol`, merges it into
    data/stock_data.csv, and re-runs preprocessing so the new company is
    immediately available across the dashboard and ML predictor.
    """
    from ml.preprocessing import run as run_preprocessing

    sym = normalize_symbol(symbol)
    company, sector = _ticker_metadata(sym)
    hist = yf.Ticker(f"{sym}.NS").history(period=period, interval="1d", auto_adjust=True)
    new_df = _format_ohlcv_frame(hist, sym, company, sector)
    if new_df.empty or len(new_df) < 20:
        raise KeyError(f"Could not fetch enough NSE historical data for '{sym}'")

    os.makedirs("data", exist_ok=True)
    if os.path.exists(RAW_DATA_PATH):
        existing = pd.read_csv(RAW_DATA_PATH)
        existing = existing[existing["symbol"].astype(str).str.upper() != sym]
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(RAW_DATA_PATH, index=False)
    run_preprocessing()

    # Invalidate caches so the newly added stock gets fresh quotes immediately
    _QUOTE_CACHE["ts"] = 0.0
    _TERMINAL_CACHE.pop(sym, None)

    latest = new_df.iloc[-1]
    prev = new_df.iloc[-2]
    daily_return = (float(latest["close"]) - float(prev["close"])) / float(prev["close"]) if float(prev["close"]) else 0.0
    return {
        "symbol": sym,
        "company": company,
        "sector": sector,
        "rows": len(new_df),
        "close": float(latest["close"]),
        "daily_return": round(daily_return, 6),
        "date": str(latest["date"]),
    }


def refresh_all_stocks(symbols: list[str], period: str = "18mo") -> int:
    """Refreshes historical OHLCV for all tracked symbols and reruns preprocessing."""
    from ml.preprocessing import run as run_preprocessing

    if not os.path.exists(RAW_DATA_PATH):
        stock_defs = list(DEFAULT_NSE_STOCKS)
    else:
        raw = pd.read_csv(RAW_DATA_PATH)
        meta_rows = raw.sort_values("date").groupby("symbol").tail(1)
        stock_defs = [
            {
                "symbol": str(r["symbol"]),
                "company": str(r["company"]),
                "sector": str(r["sector"]),
            }
            for _, r in meta_rows.iterrows()
        ]
        known = {d["symbol"].upper() for d in stock_defs}
        for s in symbols:
            ns = normalize_symbol(s)
            if ns not in known:
                c, sec = _ticker_metadata(ns)
                stock_defs.append({"symbol": ns, "company": c, "sector": sec})

    fresh = fetch_batch_history(stock_defs, period=period)
    if fresh.empty:
        raise RuntimeError("Unable to fetch live NSE history")

    fresh.to_csv(RAW_DATA_PATH, index=False)
    run_preprocessing()
    _QUOTE_CACHE["ts"] = 0.0
    _TERMINAL_CACHE.clear()
    return len(fresh)
