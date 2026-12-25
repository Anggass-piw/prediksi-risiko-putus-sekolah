"""Latih model LightGBM untuk prediksi risiko putus sekolah siswa."""
import json
from pathlib import Path
import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["age", "gender_code", "distance_km", "attendance_rate", "grades_avg", "fee_arrears",
            "working_hours_per_week", "parent_education_years", "siblings"]


def load_data():
    df = pd.read_csv(ROOT / "data/student_features.csv")
    df["gender_code"] = (df["gender"] == "L").astype(int)
    return df


def train(seed=42, n_estimators=300):
    df = load_data()
    X, y = df[FEATURES], df["dropout"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = lgb.LGBMClassifier(n_estimators=n_estimators, learning_rate=0.05, num_leaves=23, subsample=0.85,
                               colsample_bytree=0.85, random_state=seed, verbose=-1)
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    metrics = {"roc_auc": round(float(roc_auc_score(yte, prob)), 3),
               "average_precision": round(float(average_precision_score(yte, prob)), 3),
               "n_train": len(Xtr), "n_test": len(Xte),
               "report": classification_report(yte, (prob >= 0.5).astype(int), output_dict=True)}
    (ROOT / "models").mkdir(exist_ok=True)
    model.booster_.save_model(str(ROOT / "models/lightgbm_dropout.txt"))
    (ROOT / "models/meta.json").write_text(json.dumps({"features": FEATURES, "metrics": metrics, "seed": seed}, indent=2))
    return {"model": model, "metrics": metrics, "Xte": Xte, "yte": yte, "prob": prob}


def load_booster():
    meta = json.loads((ROOT / "models/meta.json").read_text())
    return lgb.Booster(model_file=str(ROOT / "models/lightgbm_dropout.txt")), meta


if __name__ == "__main__":
    res = train()
    print("metrik:", {k: res["metrics"][k] for k in ("roc_auc", "average_precision", "n_train", "n_test")})
