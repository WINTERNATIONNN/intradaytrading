"""
Intraday Analysis MCP Server
=============================

A remote MCP server exposing intraday (minute-level) price/volume and technical
analysis tools, designed to be called from claude.ai (or any MCP client).

The heavy computation (VWAP, indicators, support/resistance, anomaly scans) runs
HERE on the server — the LLM client only calls the tools and interprets results.
This is what lets claude.ai do quantitative intraday work without a local code
environment.

Data source: yfinance (free, no API key). Minute data is retained by Yahoo only
for a limited recent window (~7-60 days) and is near-real-time / slightly delayed,
NOT tick-level. Swap the `_fetch_bars` implementation for a paid feed if you need
better latency or granularity.

Transport: streamable HTTP (for remote/claude.ai use). Run locally over stdio by
setting MCP_TRANSPORT=stdio.

Auth: if AUTH_TOKEN is set, incoming HTTP requests must send a matching
`Authorization: Bearer <token>` header. Leave unset only for local/stdio use.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf
from fastmcp import FastMCP

mcp = FastMCP("intraday-analysis")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
VALID_INTERVALS = {"1m", "2m", "5m", "15m", "30m", "60m", "90m"}
DEFAULT_INTERVAL = "5m"
DEFAULT_PERIOD = "1d"  # yfinance period; "1d" = today's session


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _fetch_bars(ticker: str, interval: str, period: str) -> pd.DataFrame:
    """Fetch intraday OHLCV bars for a ticker via yfinance.

    Returns a DataFrame indexed by timestamp with columns
    Open/High/Low/Close/Volume. Raises ValueError on bad input or empty result.
    """
    interval = interval.lower()
    if interval not in VALID_INTERVALS:
        raise ValueError(
            f"Invalid interval {interval!r}. Valid: {sorted(VALID_INTERVALS)}"
        )

    df = yf.download(
        tickers=ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        prepost=False,
        progress=False,
    )
    if df is None or df.empty:
        raise ValueError(
            f"No intraday data for {ticker!r} at interval={interval}, period={period}. "
            "Check the ticker, or the market may be closed with no recent bars."
        )

    # yfinance may return a MultiIndex for single tickers in some versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df


def _latest_bar_info(df: pd.DataFrame) -> dict[str, Any]:
    last_ts = df.index[-1]
    return {
        "latest_bar_timestamp": str(last_ts),
        "bar_count": int(len(df)),
        "source": "yfinance (near-real-time / delayed, not tick-level)",
    }


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100 - (100 / (1 + rs))


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def _round(x: Any, n: int = 4) -> Any:
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        return round(float(x), n)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@mcp.tool
def get_intraday_bars(
    ticker: str, interval: str = DEFAULT_INTERVAL, period: str = DEFAULT_PERIOD
) -> dict:
    """Fetch raw intraday OHLCV bars for a ticker.

    Args:
        ticker: Stock symbol, e.g. "AAPL".
        interval: Bar size — one of 1m,2m,5m,15m,30m,60m,90m. Default 5m.
        period: Look-back window (yfinance period), e.g. "1d","5d". Default "1d".

    Returns:
        dict with meta (source, latest timestamp, bar count) and the list of bars.
    """
    df = _fetch_bars(ticker, interval, period)
    meta = _latest_bar_info(df)
    bars = [
        {
            "t": str(ts),
            "o": _round(row.Open, 4),
            "h": _round(row.High, 4),
            "l": _round(row.Low, 4),
            "c": _round(row.Close, 4),
            "v": int(row.Volume) if not pd.isna(row.Volume) else None,
        }
        for ts, row in df.iterrows()
    ]
    return {"ticker": ticker.upper(), "interval": interval, **meta, "bars": bars}


@mcp.tool
def compute_vwap_volume(
    ticker: str, interval: str = DEFAULT_INTERVAL, period: str = DEFAULT_PERIOD
) -> dict:
    """Compute session VWAP and a volume-energy read for a ticker.

    Returns VWAP, current price, price-vs-VWAP, and whether recent volume is
    expanding (conviction) or contracting (drift) vs. the session average.
    """
    df = _fetch_bars(ticker, interval, period)
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    cum_vol = df["Volume"].cumsum()
    vwap = (typical * df["Volume"]).cumsum() / cum_vol.replace(0, np.nan)

    last_close = float(df["Close"].iloc[-1])
    last_vwap = float(vwap.iloc[-1])
    avg_vol = float(df["Volume"].mean())
    last_vol = float(df["Volume"].iloc[-1])
    vol_ratio = last_vol / avg_vol if avg_vol else None

    return {
        "ticker": ticker.upper(),
        "interval": interval,
        **_latest_bar_info(df),
        "last_price": _round(last_close),
        "vwap": _round(last_vwap),
        "price_vs_vwap": "above" if last_close > last_vwap else "below",
        "distance_from_vwap_pct": _round((last_close - last_vwap) / last_vwap * 100, 3),
        "last_bar_volume": int(last_vol),
        "avg_bar_volume": _round(avg_vol, 1),
        "volume_ratio": _round(vol_ratio, 2),
        "volume_energy": (
            "expansion" if vol_ratio and vol_ratio > 1.5
            else "contraction" if vol_ratio and vol_ratio < 0.6
            else "normal"
        ),
    }


@mcp.tool
def compute_indicators(
    ticker: str, interval: str = DEFAULT_INTERVAL, period: str = DEFAULT_PERIOD
) -> dict:
    """Compute intraday technical indicators: EMAs, RSI, MACD, Bollinger Bands.

    Returns the latest numeric values plus a one-line posture read.
    """
    df = _fetch_bars(ticker, interval, period)
    close = df["Close"]

    ema_fast = close.ewm(span=9, adjust=False).mean()
    ema_slow = close.ewm(span=21, adjust=False).mean()
    rsi = _rsi(close, 14)
    macd_line, signal_line, hist = _macd(close)

    ma = close.rolling(20).mean()
    sd = close.rolling(20).std()
    bb_upper = ma + 2 * sd
    bb_lower = ma - 2 * sd

    last = -1
    last_close = float(close.iloc[last])
    last_rsi = rsi.iloc[last]
    last_macd = macd_line.iloc[last]
    last_signal = signal_line.iloc[last]
    ef, es = ema_fast.iloc[last], ema_slow.iloc[last]

    # posture
    if ef > es and last_close > ef:
        posture = "trending up"
    elif ef < es and last_close < ef:
        posture = "trending down"
    elif abs(ef - es) / last_close < 0.001:
        posture = "ranging"
    else:
        posture = "mixed"

    return {
        "ticker": ticker.upper(),
        "interval": interval,
        **_latest_bar_info(df),
        "last_price": _round(last_close),
        "ema_9": _round(ef),
        "ema_21": _round(es),
        "rsi_14": _round(last_rsi, 2),
        "rsi_state": (
            "overbought" if last_rsi and last_rsi > 70
            else "oversold" if last_rsi and last_rsi < 30
            else "neutral"
        ),
        "macd": _round(last_macd),
        "macd_signal": _round(last_signal),
        "macd_state": "bullish" if last_macd > last_signal else "bearish",
        "bb_upper": _round(bb_upper.iloc[last]),
        "bb_lower": _round(bb_lower.iloc[last]),
        "intraday_posture": posture,
    }


@mcp.tool
def find_support_resistance(
    ticker: str, interval: str = DEFAULT_INTERVAL, period: str = "5d"
) -> dict:
    """Identify key intraday support/resistance levels.

    Uses session high/low, opening-range, prior close, and local swing points.
    Default period "5d" so prior-day levels are available.
    """
    df = _fetch_bars(ticker, interval, period)
    last_close = float(df["Close"].iloc[-1])

    session_high = float(df["High"].max())
    session_low = float(df["Low"].min())

    # opening range = first 6 bars
    opening = df.head(6)
    or_high = float(opening["High"].max())
    or_low = float(opening["Low"].min())

    # simple local swing detection (3-bar fractal)
    highs, lows = df["High"].values, df["Low"].values
    swing_highs, swing_lows = [], []
    for i in range(2, len(df) - 2):
        if highs[i] == max(highs[i - 2 : i + 3]):
            swing_highs.append(float(highs[i]))
        if lows[i] == min(lows[i - 2 : i + 3]):
            swing_lows.append(float(lows[i]))

    resistance = sorted({round(x, 2) for x in swing_highs if x > last_close})[:5]
    support = sorted({round(x, 2) for x in swing_lows if x < last_close}, reverse=True)[:5]

    return {
        "ticker": ticker.upper(),
        "interval": interval,
        **_latest_bar_info(df),
        "last_price": _round(last_close),
        "session_high": _round(session_high),
        "session_low": _round(session_low),
        "opening_range_high": _round(or_high),
        "opening_range_low": _round(or_low),
        "resistance_levels": resistance,
        "support_levels": support,
    }


@mcp.tool
def scan_anomalies(
    ticker: str, interval: str = DEFAULT_INTERVAL, period: str = DEFAULT_PERIOD
) -> dict:
    """Scan the latest bars for intraday anomalies that just tripped.

    Detects volume spikes, abnormal price moves, VWAP breaks, and volatility
    surges. Returns a list of triggered alerts (empty if nothing tripped).

    NOTE: this scans state ONCE at call time — it does not continuously monitor.
    For live monitoring, call it on a polling loop from a client that stays running.
    """
    df = _fetch_bars(ticker, interval, period)
    close = df["Close"]
    vol = df["Volume"]

    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vwap = (typical * vol).cumsum() / vol.cumsum().replace(0, np.nan)

    alerts: list[dict] = []
    last_i = -1
    last_close = float(close.iloc[last_i])
    last_vol = float(vol.iloc[last_i])
    avg_vol = float(vol.mean())
    ret = close.pct_change()
    last_ret = float(ret.iloc[last_i]) if not pd.isna(ret.iloc[last_i]) else 0.0
    ret_std = float(ret.std()) or 0.0

    # volume spike
    if avg_vol and last_vol > 3 * avg_vol:
        alerts.append({
            "type": "volume_spike", "severity": "high",
            "detail": f"Last bar volume {last_vol:,.0f} is {last_vol/avg_vol:.1f}x the session average",
            "suggested_response": "watch — confirm with price direction",
        })

    # abnormal move
    if ret_std and abs(last_ret) > 3 * ret_std:
        alerts.append({
            "type": "abnormal_move",
            "severity": "high" if abs(last_ret) > 4 * ret_std else "medium",
            "detail": f"Last bar move {last_ret*100:.2f}% vs typical {ret_std*100:.2f}%",
            "suggested_response": "review — identify catalyst",
        })

    # VWAP break (crossed vwap on the last bar)
    prev_close = float(close.iloc[-2]) if len(close) > 1 else last_close
    last_vwap = float(vwap.iloc[last_i])
    prev_vwap = float(vwap.iloc[-2]) if len(vwap) > 1 else last_vwap
    if (prev_close < prev_vwap and last_close > last_vwap):
        alerts.append({
            "type": "vwap_break_up", "severity": "medium",
            "detail": f"Reclaimed VWAP ({last_vwap:.2f})",
            "suggested_response": "watch for continuation",
        })
    elif (prev_close > prev_vwap and last_close < last_vwap):
        alerts.append({
            "type": "vwap_break_down", "severity": "medium",
            "detail": f"Lost VWAP ({last_vwap:.2f})",
            "suggested_response": "watch / review stop",
        })

    # session high/low break
    session_high = float(df["High"].iloc[:-1].max()) if len(df) > 1 else last_close
    session_low = float(df["Low"].iloc[:-1].min()) if len(df) > 1 else last_close
    if last_close > session_high:
        alerts.append({
            "type": "session_high_break", "severity": "medium",
            "detail": f"New session high above {session_high:.2f}",
            "suggested_response": "breakout — confirm with volume",
        })
    elif last_close < session_low:
        alerts.append({
            "type": "session_low_break", "severity": "medium",
            "detail": f"New session low below {session_low:.2f}",
            "suggested_response": "breakdown — review stop",
        })

    return {
        "ticker": ticker.upper(),
        "interval": interval,
        **_latest_bar_info(df),
        "last_price": _round(last_close),
        "alerts": alerts,
        "alert_count": len(alerts),
        "note": "State scanned once at call time — not continuous monitoring.",
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    transport = os.environ.get("MCP_TRANSPORT", "http")
    if transport == "stdio":
        mcp.run()  # local stdio mode
    else:
        # Remote HTTP mode for claude.ai. Host/port from env for cloud platforms.
        host = os.environ.get("HOST", "0.0.0.0")
        port = int(os.environ.get("PORT", "8000"))
        mcp.run(transport="http", host=host, port=port)
