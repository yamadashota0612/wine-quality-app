# ワインスコア予測アプリ

産地・品種・価格・ヴィンテージという「ラベルや店頭で分かる情報」だけから、
ワイン専門誌 Wine Enthusiast の専門家スコア（80〜100点）を予測する機械学習アプリです。

## 誰の何のためのアプリか

ワインを買い始めた一般の消費者・学習者のためのアプリです。
以前は成分のラボ測定値から品質を予測するアプリを作りましたが、固定酸度や硫酸塩のような値は
生産者でも分析に出さないと分からず、消費者が自分のワインで試すことができませんでした。
そこで入力を「店頭で分かる情報」に置き換え、買おうとしているワインの
おおよその評価水準と、価格帯の平均と比べてどうかを掴めるようにしました。

## アプリの使い方

1. 生産国と産地を選ぶ（例: Italy → Piedmont）
2. 品種を選ぶ（例: Barbera）
3. 価格（USD）とヴィンテージをスライダーで指定する
4. 予測スコアと、同じ産地×品種の平均スコアとの差が表示される

## 使用データ

- Kaggle「Wine Reviews」(zynicide): https://www.kaggle.com/datasets/zynicide/wine-reviews
  - Wine Enthusiast (winemag.com) のレビューを収集したデータセット（2017年時点）
  - ライセンス: **CC BY-NC-SA 4.0**（非営利・表示・継承）
- 価格が記録されている 200,650 件を使用（価格 $3〜$1,000 に限定）
- 特徴量: 生産国、産地、品種（それぞれ頻度上位のみ、残りは Other）、価格（対数変換）、ヴィンテージ（タイトルから抽出）
- 目的変数: Wine Enthusiast の専門家スコア points（80〜100）

## モデルと学習・推論の実装

- 学習スクリプト: `train_model.py`（ノートブック版: `notebooks/train_model.ipynb`）
- 前処理: カテゴリは pd.get_dummies で数値化、ヴィンテージの欠損は中央値で補完（fillna）、
  種類の多いカテゴリは上位のみ残して残りを Other にグルーピング、価格は対数変換
- モデルは XGBoost（勾配ブースティング）を使用。テストデータでの評価は
  MAE 1.80 / R² 0.48（結果は `model/metrics.json`）
- 学習済みモデルを `model/model.joblib` に保存し、アプリ (`app.py`) が読み込んで推論する。
  外部 API は使っていない。

## ファイル構成

- `app.py` — Streamlit アプリ本体
- `train_model.py` — 学習・評価スクリプト
- `notebooks/train_model.ipynb` — 同内容のノートブック
- `data/winemag.csv.gz` — 学習データ（必要列のみ抽出）
- `model/model.joblib` — 学習済みモデル
- `model/metrics.json` — モデル比較結果
- `model/stats.json` — アプリ表示用の統計（選択肢・グループ平均・価格帯平均）

## ローカル実行

```bash
pip install -r requirements.txt
python train_model.py   # モデルの学習（任意）
streamlit run app.py
```
