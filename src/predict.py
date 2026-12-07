"""用最新一个交易日的行情，给出次日上涨概率排名（仅做课程演示，不构成投资建议）。"""
import os

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from config import RANDOM_STATE
from features import FEATURES, build
from load import load_panel

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def main():
    panel = load_panel()
    df = build(panel, drop_unlabeled=False)
    df["y"] = (df["next_pct"] > 0).astype(int)

    last_date = df["trade_date"].max()
    train = df.dropna(subset=["next_pct"])
    latest = df[df["trade_date"] == last_date].copy()

    feats = [c for c in FEATURES if train[c].notna().any()]
    model = HistGradientBoostingClassifier(
        max_depth=6, learning_rate=0.05, max_iter=300,
        min_samples_leaf=100, random_state=RANDOM_STATE,
    )
    model.fit(train[feats], train["y"])

    latest["prob_up"] = model.predict_proba(latest[feats])[:, 1]
    cols = ["ts_code", "trade_date", "close", "pct_chg", "turnover_rate",
            "volume_ratio", "total_mv_yi", "main_net_amount", "limit_flag", "prob_up"]
    result = (latest.sort_values("prob_up", ascending=False)[cols]
              .assign(prob_up=lambda d: d["prob_up"].round(4)))

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "latest_candidates.csv")
    result.to_csv(path, index=False, encoding="utf-8-sig")

    print(f"base date: {pd.Timestamp(last_date):%Y-%m-%d}, universe: {len(result):,} stocks")
    print(f"median prob_up: {result['prob_up'].median():.4f}")
    print("\ntop 15 by prob_up:")
    print(result.head(15).to_string(index=False))
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()