"""
Flask API for serving the trained PPO trading model.

Loads the saved PPO model once at startup and exposes a /predict endpoint
that accepts the current market features + position state, builds the
observation vector in the exact order the model was trained on, and
returns a decoded trading action.

Run locally:
    python app.py

Run in production:
    gunicorn -w 1 -b 0.0.0.0:5000 app:app
    (use -w 1 : a single worker, since the model is loaded per-process
    and PPO inference is fast; scale with more workers only if needed)
"""

import numpy as np
from flask import Flask, request, jsonify
from stable_baselines3 import PPO

app = Flask(__name__)

# ---------------------------------------------------------------------
# Load model once at startup (NOT inside the request handler)
# ---------------------------------------------------------------------
MODEL_PATH = "models/trading_ppo_model"
model = PPO.load(MODEL_PATH)
print(f"Loaded model from {MODEL_PATH}")

# Must match the exact order used in TradingEnvironment.feature_cols
FEATURE_ORDER = [
    "rsi", "macd", "macd_signal", "bb_width",
    "candle_body", "candle_range", "price_change", "pattern",
]

# Action-space mapping constants (must match TradingEnvironment)
SL_MIN, SL_MAX = 0.005, 0.03   # 0.5% - 3%
TP_MIN, TP_MAX = 0.01, 0.06    # 1%  - 6%


def build_observation(data: dict) -> np.ndarray:
    """
    Assemble the observation vector in the exact order the model expects:
    [8 market features] + [position, unrealized_pnl, steps_in_trade]
    """
    missing = [f for f in FEATURE_ORDER if f not in data]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")

    market_features = [float(data[f]) for f in FEATURE_ORDER]

    position = float(data.get("position", 0))            # 0=flat, 1=long, -1=short
    unrealized_pnl = float(data.get("unrealized_pnl", 0))
    steps_in_trade = float(data.get("steps_in_trade", 0))

    obs = np.array(
        market_features + [position, unrealized_pnl, steps_in_trade],
        dtype=np.float32,
    )
    return obs


def decode_action(raw_action: np.ndarray) -> dict:
    """
    Convert the model's raw [0,1]^3 output into a human-readable action,
    using the same thresholds as TradingEnvironment.
    """
    action_type_raw, sl_raw, tp_raw = raw_action

    if action_type_raw < 0.25:
        action_type = "hold"
    elif action_type_raw < 0.50:
        action_type = "long"
    elif action_type_raw < 0.75:
        action_type = "short"
    else:
        action_type = "close"

    stop_loss_pct = round((SL_MIN + sl_raw * (SL_MAX - SL_MIN)) * 100, 3)
    take_profit_pct = round((TP_MIN + tp_raw * (TP_MAX - TP_MIN)) * 100, 3)

    return {
        "action": action_type,
        "stop_loss_pct": stop_loss_pct,
        "take_profit_pct": take_profit_pct,
        "raw_action": [round(float(x), 4) for x in raw_action],
    }


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Expected JSON body:
    {
        "rsi": 55.2,
        "macd": 12.4,
        "macd_signal": 10.1,
        "bb_width": 340.5,
        "candle_body": 25.0,
        "candle_range": 80.0,
        "price_change": 0.002,
        "pattern": 3,
        "position": 0,
        "unrealized_pnl": 0,
        "steps_in_trade": 0
    }
    (position, unrealized_pnl, steps_in_trade are optional, default to 0)
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON"}), 400

    try:
        obs = build_observation(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    raw_action, _ = model.predict(obs, deterministic=True)
    result = decode_action(raw_action)

    return jsonify(result)


if __name__ == "__main__":
    # Debug server for local testing only — use gunicorn for production
    app.run(host="0.0.0.0", port=5000, debug=True)
