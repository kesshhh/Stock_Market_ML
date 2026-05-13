import os
import sys
import torch
import numpy as np
import random
from predictor import train_and_save, TICKERS

# Fix seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Usage:
#   python train_all.py          -> train only missing models
#   python train_all.py --force  -> retrain all models
force = "--force" in sys.argv

print("=" * 60)
print("  Smart Stock Advisor — Training Models")
print("  Mode:", "FORCE retrain all models" if force else "Only missing models")
print("=" * 60)

for ticker in TICKERS:
    model_path = f"models/lstm_{ticker}.pt"

    if os.path.exists(model_path) and not force:
        print(f"\n⏭  {ticker} — model already exists, skipping")
        continue

    print(f"\n▶ Training model for {ticker}...")
    try:
        train_and_save(ticker)
        print(f" {ticker} — saved to {model_path}")
    except Exception as e:
        print(f" {ticker} — failed: {e}")

print("\n" + "=" * 60)
print("  Done!")
print("=" * 60)
