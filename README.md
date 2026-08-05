# Intraday Analysis MCP Server

A remote [MCP](https://modelcontextprotocol.io) server that gives an LLM client
(claude.ai, Claude Desktop, Claude Code) real **intraday price/volume and technical
analysis** tools. The computation runs on the server, so claude.ai can do quantitative
intraday work without any local code environment.

## Tools exposed

| Tool | What it returns |
|------|-----------------|
| `get_intraday_bars` | Raw minute OHLCV bars |
| `compute_vwap_volume` | Session VWAP, price-vs-VWAP, volume expansion/contraction |
| `compute_indicators` | EMA(9/21), RSI(14), MACD, Bollinger Bands + posture read |
| `find_support_resistance` | Session high/low, opening range, swing-based S/R levels |
| `scan_anomalies` | Volume spikes, abnormal moves, VWAP breaks, session breaks |

## Data source & honest limits

- Uses **yfinance** (free, no API key).
- Minute data is retained by Yahoo for only a **limited recent window** (~7–60 days) and is
  **near-real-time / slightly delayed, not tick-level**. Every response reports its
  `latest_bar_timestamp` and source.
- `scan_anomalies` scans state **once per call** — it does not continuously monitor. For live
  monitoring, call it on a polling loop from a client that stays running.
- To upgrade latency/granularity, swap the `_fetch_bars` function for a paid feed (Polygon,
  IBKR, etc.).

## Run locally (stdio — for Claude Code / Claude Desktop)

```bash
pip install -r requirements.txt
MCP_TRANSPORT=stdio python server.py
```

Then register it with your local MCP client (e.g. in Claude Desktop's MCP config, point a
server entry at `python /path/to/server.py` with `MCP_TRANSPORT=stdio`).

## Run as a remote HTTP server (for claude.ai)

```bash
pip install -r requirements.txt
python server.py            # defaults to HTTP on 0.0.0.0:8000
```

### Deploy to a cloud platform

Any host that runs a container works. A `Dockerfile` is included.

- **Railway / Render / Fly.io**: connect this GitHub repo; the platform builds the Dockerfile
  and injects `PORT`. You get a public HTTPS URL.
- Then in **claude.ai → Settings → Connectors**, add a custom MCP connector pointing at your
  server's public URL.

### ⚠️ Security — read before exposing publicly

`.env.example` includes an `AUTH_TOKEN`, but **bearer-token enforcement is NOT yet wired into
`server.py`** — as written, a public deployment is unauthenticated and anyone with the URL can
call your tools. Before exposing it publicly you should either:

- put the server behind the hosting platform's auth / a reverse proxy that checks a header, or
- add FastMCP authentication middleware to verify `Authorization: Bearer <AUTH_TOKEN>`.

The tools are **read-only market data** (no brokerage account, no order placement), so the risk
is data-scraping / abuse of your compute, not financial loss — but still lock it down.

## Pairs with the `intraday-analysis` skill

This server provides the *data*; the `intraday-analysis` Agent Skill provides the *method*
(how to read VWAP/volume/levels/indicators and connect them to a thesis). Use them together.

## License

MIT
