# ワインのスコア予測モデルの学習
# データ: Kaggle "Wine Reviews" (Wine Enthusiast のレビュー集、CC BY-NC-SA 4.0)
# 入力は国・産地・品種・価格・収穫年で、専門家スコア (points) を予測する

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "winemag.csv.gz"
MODEL_DIR = BASE_DIR / "model"

CAT_COLS = ["country", "province", "variety"]


def top_or_other(s, n):
    # 件数の多いものだけ残して、残りは Other にまとめる
    top = s.value_counts().nlargest(n).index
    return s.where(s.isin(top), "Other")


def build_stats(df):
    # アプリの表示に使う統計 (選択肢リストや平均スコア) を作る
    provinces_by_country = {}
    for country, g in df.groupby("country"):
        if country == "Other":
            continue
        provs = [p for p in g["province"].value_counts().index if p != "Other"]
        provinces_by_country[country] = provs
    varieties = [v for v in df["variety"].value_counts().index if v != "Other"]

    group_mean = {}
    for (prov, var), g in df.groupby(["province", "variety"]):
        if len(g) >= 20:
            group_mean[f"{prov}|{var}"] = round(float(g["points"].mean()), 2)
    variety_mean = {
        str(k): round(float(v), 2)
        for k, v in df.groupby("variety")["points"].mean().items()
    }
    province_mean = {
        str(k): round(float(v), 2)
        for k, v in df.groupby("province")["points"].mean().items()
    }

    bins = [0, 10, 15, 20, 30, 50, 80, 120, 200, 10000]
    labels = []
    bucket_mean = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        label = f"{lo}-{hi if hi < 10000 else 'over'}"
        labels.append(label)
        m = df[(df["price"] > lo) & (df["price"] <= hi)]["points"].mean()
        bucket_mean[label] = round(float(m), 2)

    return {
        "provinces_by_country": provinces_by_country,
        "varieties": varieties,
        "group_mean_points": group_mean,
        "variety_mean_points": variety_mean,
        "province_mean_points": province_mean,
        "price_bucket_labels": labels,
        "price_bucket_mean_points": bucket_mean,
        "overall_mean_points": round(float(df["points"].mean()), 2),
        "n_rows": int(len(df)),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["country", "province", "variety", "price", "points"])
    df = df[(df["price"] >= 3) & (df["price"] <= 1000)]

    # 価格は桁の差が大きいので対数をとる
    df["price_log"] = np.log1p(df["price"])

    top_categories = {}
    for col, n in [("country", 25), ("province", 60), ("variety", 60)]:
        top_categories[col] = df[col].value_counts().nlargest(n).index.tolist()
        df[col] = top_or_other(df[col].astype(str), n)

    # 収穫年の欠損は中央値で埋める
    vintage_median = float(df["vintage"].median())
    df["vintage"] = df["vintage"].fillna(vintage_median)

    y = df["points"].astype(float)
    X = pd.get_dummies(df[CAT_COLS + ["price_log", "vintage"]], columns=CAT_COLS)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0
    )
    print(f"rows={len(X)} train={len(X_train)} test={len(X_test)} features={X.shape[1]}")

    model = XGBRegressor(
        n_estimators=400,
        learning_rate=0.06,
        max_depth=7,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=-1,
        random_state=0,
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    metrics = {
        "model": "XGBoost",
        "mae": float(mean_absolute_error(y_test, pred)),
        "r2": float(model.score(X_test, y_test)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    print(metrics)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # stats はグルーピング後のカテゴリで作るので、元データを読み直して同じ加工をする
    df_raw = pd.read_csv(DATA_PATH)
    df_raw = df_raw.dropna(subset=["country", "province", "variety", "price", "points"])
    df_raw = df_raw[(df_raw["price"] >= 3) & (df_raw["price"] <= 1000)]
    for col in CAT_COLS:
        top = top_categories[col]
        df_raw[col] = df_raw[col].astype(str).where(df_raw[col].isin(top), "Other")
    stats = build_stats(df_raw)
    stats["feature_columns"] = X.columns.tolist()
    stats["top_categories"] = top_categories
    stats["vintage_median"] = vintage_median
    (MODEL_DIR / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    size_mb = (MODEL_DIR / "model.joblib").stat().st_size / 1e6
    print(f"saved model: XGBoost ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
