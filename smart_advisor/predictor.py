import os
from datetime import datetime
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import yfinance as yf
import random
import os
from sklearn.preprocessing import MinMaxScaler

# ── Reproducibility ──
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ── Constants ──
WINDOW_SIZE = 60
HORIZON     = 5
TICKERS = ["NVDA", "AAPL", "GOOGL", "MSFT", "AMZN",
           "META", "TSLA", "NFLX", "AMD", "INTC"]

TICKER_NAMES = {
    "NVDA":  "NVIDIA Corporation",
    "AAPL":  "Apple Inc.",
    "GOOGL": "Alphabet (Google)",
    "MSFT":  "Microsoft Corporation",
    "AMZN":  "Amazon.com Inc.",
    "META":  "Meta Platforms Inc.",
    "TSLA":  "Tesla Inc.",
    "NFLX":  "Netflix Inc.",
    "AMD":   "Advanced Micro Devices",
    "INTC":  "Intel Corporation"
}


# ── Model definition ──
class StockLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, horizon=5, dropout=0.2):
        super(StockLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        self.fc = nn.Linear(hidden_size, horizon)

    def forward(self, x):
        out, _     = self.lstm(x)
        last_step  = out[:, -1, :]
        return self.fc(last_step)


# ── Data download ──
def get_stock_data(ticker):
    df = yf.download(ticker, period="5y", interval="1d", auto_adjust=True)
    df = df[["Close"]].dropna()
    df.columns = ["close"]
    return df


# ── Train and save model for a ticker ──
def train_and_save(ticker):
    from torch.utils.data import TensorDataset, DataLoader

    df           = get_stock_data(ticker)
    prices       = df["close"].values.reshape(-1, 1)
    scaler       = MinMaxScaler(feature_range=(0, 1))
    prices_scaled = scaler.fit_transform(prices).flatten()

    X, y = [], []
    for i in range(len(prices_scaled) - WINDOW_SIZE - HORIZON + 1):
        X.append(prices_scaled[i:i + WINDOW_SIZE])
        y.append(prices_scaled[i + WINDOW_SIZE:i + WINDOW_SIZE + HORIZON])
    X = np.array(X).reshape(-1, WINDOW_SIZE, 1)
    y = np.array(y)

    n_train  = int(len(X) * 0.8)
    X_train, y_train = X[:n_train], y[:n_train]

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=32, shuffle=True)

    model     = StockLSTM(horizon=HORIZON)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(30):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), f"models/lstm_{ticker}.pt")
    return model, scaler, df


# ── Load a saved model ──
def load_model(ticker):
    model = StockLSTM(horizon=HORIZON)
    model.load_state_dict(torch.load(f"models/lstm_{ticker}.pt", map_location="cpu"))
    model.eval()
    return model


# ── Predict next HORIZON days ──
def predict(ticker):
    df     = get_stock_data(ticker)
    prices = df["close"].values.reshape(-1, 1)

    # Fit scaler on full price history
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(prices)

    model_path = f"models/lstm_{ticker}.pt"

    # Train only if no saved model exists
    if not os.path.exists(model_path):
        print(f"No saved model found for {ticker}, training now...")
        train_and_save(ticker)

    # Load the saved model
    model = load_model(ticker)

    # Build input from most recent WINDOW_SIZE days
    scaled      = scaler.transform(prices).flatten()
    last_window = scaled[-WINDOW_SIZE:]
    input_seq   = torch.tensor(
        last_window.reshape(1, WINDOW_SIZE, 1),
        dtype=torch.float32
    )

    with torch.no_grad():
        pred_scaled = model(input_seq).numpy().flatten()

    pred_prices   = scaler.inverse_transform(
        pred_scaled.reshape(-1, 1)
    ).flatten()
    current_price = float(prices[-1])

    return current_price, pred_prices, df



# ── Generate advice ──
def generate_advice(ticker, current_price, pred_prices, df):
    avg_predicted    = float(np.mean(pred_prices))
    predicted_return = (avg_predicted - current_price) / current_price * 100
    peak_price       = float(np.max(pred_prices))
    peak_day         = int(np.argmax(pred_prices)) + 1

    recent_prices = df["close"].values[-60:]
    trend_return  = (recent_prices[-1] - recent_prices[0]) / recent_prices[0] * 100
    positive_days = int(np.sum(np.diff(recent_prices) > 0))
    total_days    = len(recent_prices) - 1
    daily_returns = np.diff(recent_prices) / recent_prices[:-1] * 100
    volatility    = float(np.std(daily_returns))

    trend_label = (
        "strong upward"   if trend_return > 10  else
        "moderate upward" if trend_return > 3   else
        "relatively flat" if trend_return > -3  else
        "moderate downward" if trend_return > -10 else
        "strong downward"
    )
    vol_label = (
        "low"      if volatility < 1.5 else
        "moderate" if volatility < 3.0 else
        "high"
    )

    if predicted_return > 5:
        action   = "BUY"
        strength = "moderately" if predicted_return < 10 else "strongly"
    elif predicted_return < -5:
        action   = "SELL"
        strength = "moderately" if predicted_return > -10 else "strongly"
    else:
        action   = "HOLD"
        strength = "cautiously"

    explanation = (
        f"{ticker} has shown a {trend_label} trend over the last 3 months "
        f"({trend_return:+.1f}%), with prices closing higher on "
        f"{positive_days} out of {total_days} trading days. "
        f"Current volatility is {vol_label} ({volatility:.1f}% avg daily move). "
        f"The model predicts an average price of ${avg_predicted:.2f} over the next "
        f"{HORIZON} trading days, peaking at ${peak_price:.2f} on Day {peak_day}. "
        f"This represents a projected change of {predicted_return:+.1f}% from today's "
        f"price of ${current_price:.2f}, suggesting a {strength} {action.lower()} opportunity."
    )

    return {
        "ticker":           ticker,
        "current_price":    round(current_price, 2),
        "action":           action,
        "predicted_return": round(predicted_return, 2),
        "avg_predicted":    round(avg_predicted, 2),
        "peak_price":       round(peak_price, 2),
        "peak_day":         peak_day,
        "trend_label":      trend_label,
        "trend_return":     round(trend_return, 2),
        "volatility_label": vol_label,
        "volatility":       round(volatility, 2),
        "explanation":      explanation,
        "pred_prices":      [round(float(p), 2) for p in pred_prices]
    }

def get_model_last_trained(ticker: str) -> str | None:
    """
    Returns a last trained timestamp for a ticker's model,
    e.g. '2026-03-25 17:32', or None if the file does not exist.
    """
    model_path = f"models/lstm_{ticker}.pt"
    if not os.path.exists(model_path):
        return None

    ts = os.path.getmtime(model_path)  # seconds since epoch
    dt = datetime.fromtimestamp(ts)
    # Format as 'YYYY-MM-DD HH:MM' (24h)
    return dt.strftime("%Y-%m-%d %H:%M")

