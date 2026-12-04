"""
backend/main.py
----------------
FastAPI application tying the ML model and the generative-AI layer
together behind a small REST API, and serving the static dashboard.

Run with:
    uvicorn backend.main:app --reload
Then open:
    http://127.0.0.1:8000
"""

import os
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from ai.insight_generator import build_explanation, build_insight_summary, build_verdict, parse_query
from backend.schemas import AddStockRequest, AssistantQueryRequest
from ml.predictor import list_symbols, predict_trend, reload_data
from ml.preprocessing import PROCESSED_PATH
from scripts.nse_data import (
    add_or_update_stock,
    fetch_company_terminal,
    fetch_intraday_points,
    fetch_live_quotes,
    refresh_all_stocks,
    search_nse_equities,
)

app = FastAPI(
    title="StockSense API",
    description="AI-Powered Intelligent Stock Trend Prediction and Investment Insight System",
    version="1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/stocks")
def get_stocks(refresh: bool = False):
    """List all tracked stocks with live NSE close price and daily return."""
    return list_symbols(live=True, force_refresh=refresh)


@app.get("/nse/search")
def search_nse(q: str = Query("", description="Symbol or company name prefix")):
    """Search across all official NSE-listed companies (EQUITY_L.csv)."""
    return search_nse_equities(q, limit=15)


@app.post("/stocks/add")
def add_stock(req: AddStockRequest):
    """Add any NSE-listed company using real NSE historical OHLCV data."""
    try:
        added = add_or_update_stock(req.symbol)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to add stock: {e}")

    reload_data()
    return added


@app.post("/stocks/refresh")
def refresh_stocks():
    """Refresh live NSE historical data for all currently tracked stocks."""
    symbols = [s["symbol"] for s in list_symbols(live=False)]
    rows = refresh_all_stocks(symbols)
    reload_data()
    return {"refreshed_stocks": len(symbols), "total_rows": rows}


@app.get("/quote/{symbol}")
def get_company_quote(symbol: str, refresh: bool = False):
    """NSE-style live company quote, trade/price/security info, shareholding, financials, and peers."""
    tracked = [s["symbol"] for s in list_symbols(live=False)]
    return fetch_company_terminal(symbol, tracked_symbols=tracked, force=refresh)


@app.get("/predict/{symbol}")
def get_prediction(symbol: str, horizon_days: int = 5):
    """Raw model output: trend, confidence, feature importances/values."""
    try:
        return predict_trend(symbol, horizon_days=horizon_days)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/insight/{symbol}")
def get_insight(symbol: str, horizon_days: int = 5):
    """Prediction plus a plain-language explanation, narrative summary,
    and an actionable 'is this a good time to invest' verdict."""
    try:
        prediction = predict_trend(symbol, horizon_days=horizon_days)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "prediction": prediction,
        "explanation": build_explanation(prediction),
        "summary": build_insight_summary(prediction),
        "verdict": build_verdict(prediction),
    }


@app.get("/history/{symbol}")
def get_history(
    symbol: str,
    start: date | None = Query(None, description="YYYY-MM-DD, inclusive"),
    end: date | None = Query(None, description="YYYY-MM-DD, inclusive"),
    range: str | None = Query(None, description="Optional preset such as '1D' for intraday"),
):
    """
    Historical OHLCV + indicator series for charting, optionally filtered
    to a date range or '1D' intraday mode.
    """
    if range and range.upper() == "1D":
        points = fetch_intraday_points(symbol)
        if not points:
            raise HTTPException(status_code=404, detail=f"Intraday NSE data unavailable for '{symbol}'")
        today_str = date.today().isoformat()
        return {
            "symbol": symbol.upper(),
            "intraday": True,
            "available_start": today_str,
            "available_end": today_str,
            "points": points,
        }

    if not os.path.exists(PROCESSED_PATH):
        raise HTTPException(status_code=503, detail="Processed dataset not found. Run the ML pipeline first.")

    df = pd.read_csv(PROCESSED_PATH, parse_dates=["date"])
    rows = df[df["symbol"].str.upper() == symbol.upper()].sort_values("date")

    if rows.empty:
        raise HTTPException(status_code=404, detail=f"Stock '{symbol}' not found")

    if start is not None:
        rows = rows[rows["date"] >= pd.Timestamp(start)]
    if end is not None:
        rows = rows[rows["date"] <= pd.Timestamp(end)]

    if rows.empty:
        raise HTTPException(status_code=404, detail="No data in the requested date range")

    columns = ["date", "open", "high", "low", "close", "volume", "sma5", "sma10", "rsi14", "trend"]
    rows = rows[columns].copy()
    rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
    points = rows.to_dict(orient="records")

    # Append latest live NSE session bar when showing up to the latest available date
    if end is None or end >= date.today():
        live_q = fetch_live_quotes([symbol]).get(symbol.upper())
        if live_q and points and live_q["date"] > points[-1]["date"]:
            last_p = points[-1]
            points.append(
                {
                    "date": live_q["date"],
                    "open": live_q["open"],
                    "high": live_q["high"],
                    "low": live_q["low"],
                    "close": live_q["close"],
                    "volume": live_q["volume"],
                    "sma5": last_p["sma5"],
                    "sma10": last_p["sma10"],
                    "rsi14": last_p["rsi14"],
                    "trend": last_p["trend"],
                }
            )

    full_range = df[df["symbol"].str.upper() == symbol.upper()]["date"]

    return {
        "symbol": symbol.upper(),
        "intraday": False,
        "available_start": full_range.min().strftime("%Y-%m-%d"),
        "available_end": points[-1]["date"] if points else full_range.max().strftime("%Y-%m-%d"),
        "points": points,
    }


@app.post("/assistant/ask")
def ask_assistant(req: AssistantQueryRequest):
    """Conversational endpoint: free-text query in, natural-language reply out."""
    parsed = parse_query(req.message)
    try:
        prediction = predict_trend(parsed.symbol, horizon_days=parsed.horizon_days)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))

    reply = build_explanation(prediction, intent=parsed.intent)
    verdict = build_verdict(prediction)

    return {
        "symbol": parsed.symbol,
        "intent": parsed.intent,
        "horizon_days": parsed.horizon_days,
        "prediction": prediction,
        "reply": reply,
        "verdict": verdict,
    }


# Serve the static dashboard at "/"
_frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.isdir(_frontend_dir):
    app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")
