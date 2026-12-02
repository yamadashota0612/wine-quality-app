"""
ワインスコア予測アプリ (Streamlit) - 一般のワイン消費者向け / シンプルUI版

産地・品種・価格・年という「ラベルや店頭で分かる情報」だけから、
Wine Enthusiast の専門家スコア（80-100点）を予測します。
学習済みモデルをこのアプリ自身のプロセスで読み込んで推論します（外部APIは不使用）。
モデル学習は train_model.py を参照。
"""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model.joblib"
STATS_PATH = BASE_DIR / "model" / "stats.json"

USD_JPY = 150  # 円換算の目安

HIDE_CHROME_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}
[data-testid="stToolbar"] {visibility: hidden;}
[data-testid="stDecoration"] {display: none;}
[data-testid="stStatusWidget"] {visibility: hidden;}
[data-testid="stSidebar"] {display: none;}
</style>
"""


def _file_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


# ファイルのハッシュをキーに含める: モデル差し替え時に古いキャッシュを掴まないため
@st.cache_resource
def load_model(_hash: str):
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_stats(_hash: str) -> dict:
    return json.loads(STATS_PATH.read_text(encoding="utf-8"))


def price_bucket(price: float, labels: list) -> str:
    bins = [0, 10, 15, 20, 30, 50, 80, 120, 200, float("inf")]
    for i, label in enumerate(labels):
        if bins[i] < price <= bins[i + 1]:
            return label
    return labels[-1]


def main() -> None:
    st.set_page_config(page_title="ワインスコア予測", page_icon="🍷")
    st.markdown(HIDE_CHROME_CSS, unsafe_allow_html=True)

    st.title("🍷 ワインスコア予測")
    st.write("産地・品種・価格から、専門家の評価スコア（100点満点）を予測するアプリです。")

    model = load_model(_file_hash(MODEL_PATH))
    stats = load_stats(_file_hash(STATS_PATH))

    countries = list(stats["provinces_by_country"].keys())
    country = st.selectbox("生産国", countries, index=countries.index("Italy"))

    provinces = stats["provinces_by_country"][country]
    default_prov = provinces.index("Piedmont") if "Piedmont" in provinces else 0
    province = st.selectbox("産地", provinces, index=default_prov)

    varieties = stats["varieties"]
    default_var = varieties.index("Barbera") if "Barbera" in varieties else 0
    variety = st.selectbox("品種", varieties, index=default_var)

    price = st.slider("価格（USD）", min_value=4, max_value=300, value=20, step=1)
    st.caption(f"目安: 約 ¥{price * USD_JPY:,}（1ドル=150円で換算）")

    vintage = st.slider("ヴィンテージ（収穫年）", min_value=1990, max_value=2017, value=2015, step=1)

    # 学習時（train_model.py）と同じ前処理を推論時にも行う
    top_categories = stats["top_categories"]
    row = {}
    for col, value in [
        ("country", country),
        ("province", province),
        ("variety", variety),
    ]:
        row[col] = value if value in top_categories[col] else "Other"
    row["price_log"] = float(np.log1p(price))
    row["vintage"] = float(vintage)
    X = pd.get_dummies(pd.DataFrame([row]), columns=["country", "province", "variety"])
    X = X.reindex(columns=stats["feature_columns"], fill_value=0).astype(float)
    pred = float(model.predict(X)[0])
    pred = max(80.0, min(100.0, pred))

    # 比較の基準: 同じ産地×品種の平均（なければ品種平均→産地平均→全体平均）
    group_mean = stats["group_mean_points"].get(f"{province}|{variety}")
    if group_mean is not None:
        base_label = f"{province}の{variety}の平均"
    elif variety in stats["variety_mean_points"]:
        group_mean = stats["variety_mean_points"][variety]
        base_label = f"{variety}全体の平均"
    else:
        group_mean = stats["province_mean_points"].get(province, stats["overall_mean_points"])
        base_label = f"{province}の平均"

    bucket = price_bucket(price, stats["price_bucket_labels"])
    bucket_mean = stats["price_bucket_mean_points"][bucket]

    col1, col2 = st.columns(2)
    col1.metric(label="予測スコア", value=f"{pred:.1f} 点")
    col2.metric(
        label=base_label,
        value=f"{group_mean:.1f} 点",
        delta=f"{pred - group_mean:+.1f}",
    )
    st.write(
        f"この価格帯（${bucket}）の平均スコアは {bucket_mean:.1f} 点です。"
        f"予測は平均より {pred - bucket_mean:+.1f} 点です。"
    )

    # データのライセンス上必要な出典表記のみ残す
    st.caption(
        "データ: Wine Reviews (Kaggle, zynicide) / Wine Enthusiast reviews, CC BY-NC-SA 4.0"
    )


if __name__ == "__main__":
    main()
