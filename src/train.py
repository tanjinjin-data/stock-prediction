"""训练与评估：按时间切分，输出 AUC、分组收益、特征重要性。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

from config import RANDOM_STATE, TEST_RATIO
from features import FEATURES, build, split_by_date
from load import load_panel

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def walk_forward(df: pd.DataFrame, n_folds: int = 4):
    """滚动验证：每次用前面的日期训练、紧跟的一段日期测试，避免单次切分的偶然性。"""
    dates = np.sort(df["trade_date"].unique())
    # 训练窗口至少 30 个交易日，之后每 10 个交易日滚一次
    cuts = [c for c in range(30, len(dates) - 10, 10)]
    rows = []
    for k, cut in enumerate(cuts[:n_folds]):
        tr = df[df["trade_date"].isin(dates[:cut])]
        te = df[df["trade_date"].isin(dates[cut:cut + 10])]
        feats = [c for c in FEATURES if tr[c].notna().any()]  # 早期窗口个别列可能全空
        m = HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.05, max_iter=300,
            min_samples_leaf=100, random_state=RANDOM_STATE,
        )
        m.fit(tr[feats], tr["y"])
        p = m.predict_proba(te[feats])[:, 1]
        thr = np.quantile(p, 0.9)
        rows.append({
            "fold": k + 1,
            "test_window": f"{pd.Timestamp(te.trade_date.min()):%m-%d}~{pd.Timestamp(te.trade_date.max()):%m-%d}",
            "auc": round(float(roc_auc_score(te["y"], p)), 4),
            "top10pct_return_pct": round(float(te.loc[p >= thr, "next_pct"].mean()), 3),
            "market_return_pct": round(float(te["next_pct"].mean()), 3),
        })
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    print("[1/4] load ...")
    panel = load_panel()

    print("[2/4] features ...")
    df = build(panel)
    train, test, train_dates, test_dates = split_by_date(df, TEST_RATIO)
    print(f"      train {len(train):,} rows / {len(train_dates)} trading days; "
          f"test {len(test):,} rows / {len(test_dates)} trading days")

    print("[3/4] train ...")
    model = HistGradientBoostingClassifier(
        max_depth=6, learning_rate=0.05, max_iter=300,
        min_samples_leaf=100, random_state=RANDOM_STATE,
    )
    model.fit(train[FEATURES], train["y"])

    proba = model.predict_proba(test[FEATURES])[:, 1]
    test = test.assign(proba=proba)

    auc = roc_auc_score(test["y"], proba)
    acc = accuracy_score(test["y"], (proba > 0.5).astype(int))

    # 分 5 档看真实次日收益：好的模型应该单调
    test["bucket"] = pd.qcut(test["proba"], 5, labels=[1, 2, 3, 4, 5])
    bucket = test.groupby("bucket", observed=True)["next_pct"].agg(["mean", "count"])
    spread = bucket.loc[5, "mean"] - bucket.loc[1, "mean"]

    baseline = test["next_pct"].mean()
    top10 = test[test["proba"] >= test["proba"].quantile(0.9)]["next_pct"].mean()

    print("[4/4] output ...")
    wf = walk_forward(df)
    wf_auc = [r["auc"] for r in wf]
    metrics = {
        "sample": {"train_rows": int(len(train)), "test_rows": int(len(test)),
                   "train_days": int(len(train_dates)), "test_days": int(len(test_dates))},
        "auc": round(float(auc), 4),
        "accuracy": round(float(acc), 4),
        "test_positive_rate": round(float(test["y"].mean()), 4),
        "market_next_day_return_pct": round(float(baseline), 3),
        "top10pct_next_day_return_pct": round(float(top10), 3),
        "spread_top_minus_bottom_pct": round(float(spread), 3),
        "bucket_return_pct": {str(k): round(float(v), 3) for k, v in bucket["mean"].items()},
        "bucket_rows": {str(k): int(v) for k, v in bucket["count"].items()},
        "walk_forward": wf,
        "walk_forward_auc_mean": round(float(np.mean(wf_auc)), 4),
        "walk_forward_auc_std": round(float(np.std(wf_auc)), 4),
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 图 1：分组收益柱状图
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(bucket.index.astype(str), bucket["mean"], color="#4C4C4C")
    bars[-1].set_color("#C0504D")
    ax.axhline(baseline, color="#888", ls="--", lw=1)
    ax.set_xlabel("predicted probability bucket (1 lowest -> 5 highest)")
    ax.set_ylabel("avg next-day return (%)")
    ax.set_title("Prediction buckets vs realized next-day return")
    for x, v in zip(bucket.index.astype(str), bucket["mean"]):
        ax.text(x, v, f"{v:.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "group_return.png"), dpi=150)
    plt.close(fig)

    # 图 2：特征重要性（置换重要性，比树自带的重要性更稳）
    from sklearn.inspection import permutation_importance
    sample = test.sample(min(20000, len(test)), random_state=RANDOM_STATE)
    r = permutation_importance(model, sample[FEATURES], sample["y"],
                               n_repeats=5, random_state=RANDOM_STATE, scoring="roc_auc")
    imp = pd.Series(r.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp.tail(12).plot(kind="barh", ax=ax, color="#4C4C4C")
    ax.set_title("Feature importance (AUC drop after permutation, top 12)")
    ax.set_xlabel("AUC drop")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "feature_importance.png"), dpi=150)
    plt.close(fig)

    imp.sort_values(ascending=False).round(4).to_csv(
        os.path.join(OUT, "feature_importance.csv"), encoding="utf-8-sig", header=["importance"])
    test.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False, encoding="utf-8-sig")

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()