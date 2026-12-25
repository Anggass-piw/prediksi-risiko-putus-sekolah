"""Penjelasan model risiko putus sekolah dengan SHAP (TreeExplainer)."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from train_lightgbm import load_data, FEATURES, load_booster

ROOT = Path(__file__).resolve().parents[1]


def explain(out=ROOT / "shap_dropout.png", n=120, seed=42):
    df = load_data()
    booster, meta = load_booster()
    X = df[FEATURES].sample(min(n, len(df)), random_state=seed)
    contrib = booster.predict(X, pred_contrib=True)
    vals = contrib[:, :-1]
    importance = pd.Series(np.abs(vals).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance.index[::-1], importance.values[::-1], color="#2e7d32")
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("Kepentingan Fitur Model Risiko Putus Sekolah (SHAP TreeExplainer)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout(); fig.savefig(out, dpi=120, bbox_inches="tight"); plt.close(fig)
    (ROOT / "models/shap_importance.json").write_text(json.dumps(importance.round(4).to_dict(), indent=2))
    return {"importance": importance.round(3), "plot": str(out)}


if __name__ == "__main__":
    res = explain()
    print("fitur paling berpengaruh:\n", res["importance"].head(6).to_string())
    print("grafik:", res["plot"])
