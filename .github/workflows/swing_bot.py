import json
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))
STATE_FILE = "bot_state.json"

# മാതൃകാ NSE സ്റ്റോക്കുകൾ (നിങ്ങൾക്ക് ആവശ്യാനുസരണം കൂട്ടുകയോ മാറ്റുകയോ ചെയ്യാം)
WATCHLIST = [
    {"symbol": "RELIANCE.NS", "name": "Reliance Industries", "sector_pe": 24.0},
    {"symbol": "TCS.NS", "name": "TCS", "sector_pe": 29.0},
    {"symbol": "HDFCBANK.NS", "name": "HDFC Bank", "sector_pe": 19.0},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank", "sector_pe": 19.0},
    {"symbol": "INFY.NS", "name": "Infosys", "sector_pe": 27.0},
    {"symbol": "ITC.NS", "name": "ITC", "sector_pe": 26.0},
    {"symbol": "LT.NS", "name": "Larsen & Toubro", "sector_pe": 34.0},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharma", "sector_pe": 36.0},
]

INDEX_SYMBOLS = {
    "Nifty 50": "^NSEI",
    "Bank Nifty": "^NSEBANK",
    "Sensex": "^BSESN",
}


def now_ist():
    return datetime.now(IST)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"active_alerts": [], "completed_results": [], "backtest_summary": {}}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def send_telegram(text):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram credentials missing; printing message instead:\n", text)
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    # Telegram message length safety (~4000 chars per chunk)
    for i in range(0, len(text), 3800):
        chunk = text[i : i + 3800]
        resp = requests.post(url, json={"chat_id": chat_id, "text": chunk}, timeout=20)
        if not resp.ok:
            print("Telegram error:", resp.text)


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)


def fetch_stock_metrics(item):
    sym = item["symbol"]
    df = yf.download(sym, period="2y", interval="1d", progress=False, auto_adjust=True)
    if df is None or df.empty or len(df) < 210:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()
    high = df["High"].reindex(close.index).ffill()
    low = df["Low"].reindex(close.index).ffill()
    if len(close) < 210:
        return None

    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    rsi14 = compute_rsi(close, 14)

    cmp_price = float(close.iloc[-1])
    prev_ema50, prev_ema200 = float(ema50.iloc[-2]), float(ema200.iloc[-2])
    cur_ema50, cur_ema200 = float(ema50.iloc[-1]), float(ema200.iloc[-1])

    prev_sma50, prev_sma200 = float(sma50.iloc[-2]), float(sma200.iloc[-2])
    cur_sma50, cur_sma200 = float(sma50.iloc[-1]), float(sma200.iloc[-1])

    crossover = "None"
    if (prev_ema50 <= prev_ema200 and cur_ema50 > cur_ema200) or (
        prev_sma50 <= prev_sma200 and cur_sma50 > cur_sma200
    ):
        crossover = "Golden Crossover"
    elif (prev_ema50 >= prev_ema200 and cur_ema50 < cur_ema200) or (
        prev_sma50 >= prev_sma200 and cur_sma50 < cur_sma200
    ):
        crossover = "Death Crossover"

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())
    drop_from_52w = ((cmp_price - high_52w) / high_52w) * 100.0 if high_52w else 0.0
    rebound_from_low = ((cmp_price - low_52w) / low_52w) * 100.0 if low_52w else 0.0

    idx_1y = -252 if len(close) >= 252 else 0
    ret_1y = ((cmp_price - float(close.iloc[idx_1y])) / float(close.iloc[idx_1y])) * 100.0

    # Fundamental fields from yfinance info (best effort)
    pe_ratio = None
    pb_ratio = None
    book_val = None
    try:
        info = yf.Ticker(sym).info or {}
        pe_ratio = info.get("trailingPE")
        pb_ratio = info.get("priceToBook")
        book_val = info.get("bookValue")
    except Exception:
        pass

    return {
        "symbol": sym,
        "name": item["name"],
        "cmp": round(cmp_price, 2),
        "ema50": round(cur_ema50, 2),
        "ema200": round(cur_ema200, 2),
        "sma50": round(cur_sma50, 2),
        "sma200": round(cur_sma200, 2),
        "crossover": crossover,
        "rsi14": round(float(rsi14.iloc[-1]), 1),
        "drop_52w_pct": round(drop_from_52w, 1),
        "rebound_52w_pct": round(rebound_from_52w, 1),
        "ret_1y_pct": round(ret_1y, 1),
        "pe": round(float(pe_ratio), 1) if pe_ratio else None,
        "industry_pe": item.get("sector_pe"),
        "pb": round(float(pb_ratio), 2) if pb_ratio else None,
        "book_value": round(float(book_val), 2) if book_val else None,
    }


def get_market_brief():
    lines = [f"📊 MARKET OPEN / INDEX BRIEF ({now_ist().strftime('%d %b %Y, %I:%M %p IST')})", "(Data: Yahoo Finance ~15m delay)"]
    for label, ticker in INDEX_SYMBOLS.items():
        try:
            df = yf.download(ticker, period="5d", interval="1d", progress=False, auto_adjust=True)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                c = df["Close"].dropna()
                if len(c) >= 2:
                    last_val = float(c.iloc[-1])
                    prev_val = float(c.iloc[-2])
                    chg_pct = ((last_val - prev_val) / prev_val) * 100.0
                    lines.append(f"• {label}: {last_val:,.2f} ({chg_pct:+.2f}%)")
        except Exception:
            lines.append(f"• {label}: Data unavailable")
    lines.append("• Global/News Note: Check US/Asian cues & gift/index open volatility before entries.")
    return "\n".join(lines)


def evaluate_swing_candidate(m):
    # ലളിതമായ Swing setup നിയമം: 200 EMA/SMA-ന് അടുത്തോ മുകളിലോ, RSI 38-62 പരിധിയിൽ, 52w high-ൽ നിന്ന് pullback/recovery
    above_200 = m["cmp"] >= m["ema200"] * 0.97
    rsi_ok = 35.0 <= m["rsi14"] <= 65.0
    if not (above_200 and rsi_ok):
        return None

    action = "BUY ZONE" if m["rsi14"] <= 55 else "WATCH / HOLD"
    entry = m["cmp"]
    stop_loss = round(entry * 0.95, 2)     # ~5% risk buffer
    target_1 = round(entry * 1.07, 2)    # ~7% swing target
    target_2 = round(entry * 1.12, 2)    # ~12% swing target
    est_days = "7 - 20 trading days (~1-4 weeks)"

    pe_str = f"{m['pe']} vs Ind ~{m['industry_pe']}" if m["pe"] else f"N/A vs Ind ~{m['industry_pe']}"
    pb_str = f"{m['pb']}" if m["pb"] is not None else "N/A"
    bv_str = f"₹{m['book_value']}" if m["book_value"] is not None else "N/A"

    return {
        "id": f"{m['symbol']}_{now_ist().strftime('%Y%m%d%H%M')}",
        "symbol": m["symbol"],
        "name": m["name"],
        "created_at": now_ist().isoformat(),
        "max_days": 20,
        "status": "ACTIVE",
        "cmp": m["cmp"],
        "entry": entry,
        "target_1": target_1,
        "target_2": target_2,
        "stop_loss": stop_loss,
        "action": action,
        "est_days": est_days,
        "rsi14": m["rsi14"],
        "ema50": m["ema50"],
        "ema200": m["ema200"],
        "sma50": m["sma50"],
        "sma200": m["sma200"],
        "crossover": m["crossover"],
        "drop_52w_pct": m["drop_52w_pct"],
        "rebound_52w_pct": m["rebound_52w_pct"],
        "ret_1y_pct": m["ret_1y_pct"],
        "pe_str": pe_str,
        "pb_str": pb_str,
        "bv_str": bv_str,
    }


def format_swing_alert(a):
    return (
        f"[SWING] {a['name']} ({a['symbol']})\n"
        f"• Action: {a['action']} (Paper/Watch mode)\n"
        f"• CMP / Entry: ₹{a['cmp']} | Entry ~₹{a['entry']}\n"
        f"• Targets: T1 ₹{a['target_1']} | T2 ₹{a['target_2']}\n"
        f"• Stop-Loss (Risk): ₹{a['stop_loss']}\n"
        f"• Expected Time: {a['est_days']}\n"
        f"• RSI(14): {a['rsi14']} | Crossover: {a['crossover']}\n"
        f"• EMA 50/200: {a['ema50']} / {a['ema200']} | SMA 50/200: {a['sma50']} / {a['sma200']}\n"
        f"• 52W High Drop: {a['drop_52w_pct']}% | 52W Low Rebound: +{a['rebound_52w_pct']}%\n"
        f"• 1Y Return: {a['ret_1y_pct']}% | P/E: {a['pe_str']} | P/B: {a['pb_str']} | BV: {a['bv_str']}\n"
        f"⚠️ Note: ~15m delayed free data; educational/paper-trade tracking only, not SEBI investment advice."
    )


def check_results(state):
    updates = []
    still_active = []
    current_dt = now_ist()

    for alert in state.get("active_alerts", []):
        created_dt = datetime.fromisoformat(alert["created_at"])
        elapsed_days = (current_dt - created_dt).days
        try:
            df = yf.download(alert["symbol"], period="1mo", interval="1d", progress=False, auto_adjust=True)
            if df is None or df.empty:
                still_active.append(alert)
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            recent_high = float(df["High"].tail(max(1, elapsed_days + 1)).max())
            recent_low = float(df["Low"].tail(max(1, elapsed_days + 1)).min())
        except Exception:
            still_active.append(alert)
            continue

        if recent_high >= alert["target_1"]:
            alert["status"] = "Achieved"
            alert["reason"] = f"Target 1 (₹{alert['target_1']}) reached within {elapsed_days} day(s) (High ₹{round(recent_high, 2)})."
            state["completed_results"].append(alert)
            updates.append(f"✅ RESULT: {alert['name']} ({alert['symbol']}) — Achieved\nReason: {alert['reason']}")
        elif recent_low <= alert["stop_loss"]:
            alert["status"] = "Not Achieved"
            alert["reason"] = f"Stop-Loss (₹{alert['stop_loss']}) triggered within {elapsed_days} day(s) (Low ₹{round(recent_low, 2)})."
            state["completed_results"].append(alert)
            updates.append(f"❌ RESULT: {alert['name']} ({alert['symbol']}) — Not Achieved\nReason: {alert['reason']}")
        elif elapsed_days >= alert.get("max_days", 20):
            alert["status"] = "Not Achieved"
            alert["reason"] = f"Time window ({alert.get('max_days', 20)} days) completed without hitting Target 1 (₹{alert['target_1']})."
            state["completed_results"].append(alert)
            updates.append(f"⏱️ RESULT: {alert['name']} ({alert['symbol']}) — Not Achieved\nReason: {alert['reason']}")
        else:
            still_active.append(alert)

    state["active_alerts"] = still_active
    return updates


def run_backtest(metrics_list):
    # ലളിതമായ historical 15-day swing backtest (EMA200 proximity & RSI 35-65)
    wins = 0
    total = 0
    for item in WATCHLIST:
        df = yf.download(item["symbol"], period="2y", interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty or len(df) < 230:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        close = df["Close"].dropna()
        ema200 = close.ewm(span=200, adjust=False).mean()
        rsi = compute_rsi(close, 14)

        for i in range(205, len(close) - 15, 5):
            c_val = float(close.iloc[i])
            e_val = float(ema200.iloc[i])
            r_val = float(rsi.iloc[i])
            if c_val >= e_val * 0.97 and 35.0 <= r_val <= 65.0:
                future_max = float(close.iloc[i + 1 : i + 16].max())
                total += 1
                if future_max >= c_val * 1.07:
                    wins += 1

    win_rate = round((wins / total) * 100.0, 1) if total > 0 else 0.0
    return {"trades_tested": total, "wins": wins, "win_rate_pct": win_rate, "updated_at": now_ist().strftime("%d %b %Y %I:%M %p IST")}


def main():
    mode = os.environ.get("RUN_MODE", "all").lower()
    state = load_state()
    messages = []

    if mode in ("all", "brief"):
        messages.append(get_market_brief())

    result_updates = check_results(state)
    if result_updates:
        messages.append("📌 SWING RESULT UPDATES\n" + "\n\n".join(result_updates))

    all_metrics = []
    if mode in ("all", "swing", "backtest"):
        for item in WATCHLIST:
            m = fetch_stock_metrics(item)
            if m:
                all_metrics.append(m)

    if mode in ("all", "swing"):
        new_alerts = []
        existing_symbols = {a["symbol"] for a in state.get("active_alerts", [])}
        for m in all_metrics:
            if m["symbol"] not in existing_symbols:
                cand = evaluate_swing_candidate(m)
                if cand:
                    new_alerts.append(cand)
                    state["active_alerts"].append(cand)
                    existing_symbols.add(m["symbol"])

        if new_alerts:
            messages.append("\n\n".join(format_swing_alert(a) for a in new_alerts[:4]))
        else:
            messages.append("ℹ️ [SWING] നിലവിലെ നിയമങ്ങൾ പ്രകാരം പുതിയ Swing സെറ്റപ്പുകൾ ഒന്നും കണ്ടെത്തിയില്ല (Watchlist scanned).")

    if mode in ("all", "backtest"):
        bt = run_backtest(all_metrics)
        state["backtest_summary"] = bt
        messages.append(
            f"🧪 BACKTEST & LEARNING SUMMARY\n"
            f"• Sample Swing Setups Tested: {bt['trades_tested']}\n"
            f"• Target Hit (+7% in 15d): {bt['wins']} | Win Rate: {bt['win_rate_pct']}%\n"
            f"• Target Goal: 60–70%+ (Paper-trade first 10 alerts & refine rules)"
        )

    save_state(state)
    if messages:
        send_telegram("\n\n--------------------\n\n".join(messages))


if __name__ == "__main__":
    main()
