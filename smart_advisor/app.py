from predictor import predict, generate_advice, TICKERS, TICKER_NAMES, HORIZON, get_model_last_trained
from flask import Flask, render_template, request, jsonify
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for Flask
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import base64
import io
from predictor import predict, generate_advice, TICKERS, TICKER_NAMES, HORIZON

# In-memory cache: { ticker: (model, scaler, timestamp) }
_cache = {}
CACHE_TTL_SECONDS = 3600  # refresh cache every 1 hour

import time

app = Flask(__name__)


def build_chart(ticker, current_price, pred_prices, df, action):
    last_90       = df["close"].iloc[-90:]
    last_90_dates = last_90.index
    last_date     = df.index[-1]
    future_dates  = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=HORIZON)

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    ax.plot(last_90_dates, last_90.values,
            color="#1a6fcf", linewidth=1.6, label="Historical Price")
    ax.plot([last_date, future_dates[0]],
            [current_price, pred_prices[0]],
            color="#e6a817" if action == "HOLD" else ("#22a861" if action == "BUY" else "#e03131"),
            linewidth=1.4, linestyle="--")
    ax.plot(future_dates, pred_prices,
            color="#e6a817" if action == "HOLD" else ("#22a861" if action == "BUY" else "#e03131"),
            linewidth=2.0, marker="o", markersize=4,
            linestyle="--", label="Predicted Price")
    ax.axvspan(future_dates[0], future_dates[-1], alpha=0.06,
               color="#e6a817" if action == "HOLD" else ("#22a861" if action == "BUY" else "#e03131"))

    for d, p in zip(future_dates, pred_prices):
        ax.annotate(f"${p:.0f}", xy=(d, p), xytext=(0, 9),
                    textcoords="offset points", ha="center",
                    fontsize=8, color="#555")

    badge_colors = {"BUY": "#22a861", "HOLD": "#e6a817", "SELL": "#e03131"}
    ax.text(0.01, 0.97, f"  {action}  ", transform=ax.transAxes,
            fontsize=10, fontweight="bold", color="white",
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor=badge_colors[action], alpha=0.95))

    for spine in ax.spines.values():
        spine.set_edgecolor("#e0e0e0")
    ax.tick_params(colors="#555", labelsize=8)
    ax.set_title(f"{ticker} – Price History & 5-Day Forecast",
                 color="#1a1a1a", fontsize=11, pad=10)
    ax.set_xlabel("Date", color="#555", fontsize=9)
    ax.set_ylabel("Price (USD)", color="#555", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=25, color="#555")
    plt.yticks(color="#555")
    # Legend moved to upper left to avoid covering forecast
    ax.legend(facecolor="#fff", edgecolor="#e0e0e0",
              labelcolor="#333", loc="upper left", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color="#ccc")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=120, facecolor="#ffffff")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", tickers=TICKERS,
ticker_names=TICKER_NAMES, selected_ticker=None, advice=None,
chart_img=None, last_trained=None,)


@app.route("/analyze", methods=["POST"])
def analyze():
    ticker = request.form.get("ticker", "NVDA").upper()

    if ticker not in TICKERS:
        return jsonify({"error": "Ticker not supported"}), 400

    # Check cache — if result is fresh, skip re-fetching data
    now = time.time()
    if ticker in _cache and (now - _cache[ticker]["timestamp"]) < CACHE_TTL_SECONDS:
        print(f"⚡ Serving {ticker} from cache")
        cached       = _cache[ticker]
        current_price = cached["current_price"]
        pred_prices   = cached["pred_prices"]
        df            = cached["df"]
    else:
        print(f"🔄 Fetching fresh data for {ticker}")
        current_price, pred_prices, df = predict(ticker)
        _cache[ticker] = {
            "current_price": current_price,
            "pred_prices":   pred_prices,
            "df":            df,
            "timestamp":     now
        }

    advice    = generate_advice(ticker, current_price, pred_prices, df)
    chart_img = build_chart(ticker, current_price, pred_prices, df, advice["action"])
    last_trained = get_model_last_trained(ticker)

    return render_template(
        "index.html",
        tickers=TICKERS,
        ticker_names=TICKER_NAMES,
        advice=advice,
        chart_img=chart_img,
        selected_ticker=ticker,
        last_trained=last_trained,
    )

if __name__ == "__main__":
    app.run(debug=True)
