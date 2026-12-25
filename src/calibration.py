"""Kalibrasi probabilitas model (isotonic) dan kurva reliabilitas."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split
from train_lightgbm import load_data, FEATURES, train

ROOT = Path(__file__).resolve().parents[1]


def calibrate_and_plot(out=ROOT / "kalibrasi.png"):
    res = train()
    df = load_data()
    X, y = df[FEATURES], df["dropout"]
    _, Xcal, _, ycal = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)
    booster, meta = __import__("train_lightgbm").load_booster()
    raw_cal = booster.predict(Xcal); raw_test = res["prob"]
    iso = IsotonicRegression(out_of_bounds="clip").fit(raw_cal, ycal)
    prob_iso = iso.predict(raw_test)
    brier_before = float(brier_score_loss(res["yte"], raw_test)); brier_after = float(brier_score_loss(res["yte"], prob_iso))
    frac_pos_raw, mean_pred_raw = calibration_curve(res["yte"], raw_test, n_bins=10, strategy="quantile")
    frac_pos_iso, mean_pred_iso = calibration_curve(res["yte"], prob_iso, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "k--", label="kalibrasi sempurna")
    ax.plot(mean_pred_raw, frac_pos_raw, "o-", label=f"sebelum (Brier={brier_before:.3f})")
    ax.plot(mean_pred_iso, frac_pos_iso, "s-", label=f"isotonic (Brier={brier_after:.3f})")
    ax.set_xlabel("Probabilitas prediksi"); ax.set_ylabel("Proporsi aktual putus sekolah")
    ax.set_title("Kurva Kalibrasi Model Risiko Putus Sekolah"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    (ROOT / "models/calibration.json").write_text(json.dumps({"brier_before": round(brier_before, 4), "brier_after": round(brier_after, 4)}))
    return {"brier_before": round(brier_before, 4), "brier_after": round(brier_after, 4), "plot": str(out)}


if __name__ == "__main__":
    print(calibrate_and_plot())
