"""特征工程：只用 t 日及以前的数据，标签用 t+1 日涨跌幅，避免未来函数。"""
import numpy as np
import pandas as pd

from config import LABEL_THRESHOLD

FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20",
    "ma_dev_5", "ma_dev_10", "ma_dev_20",
    "vol_20", "amp_5",
    "turnover_rate", "volume_ratio", "turn_rank",
    "pe_ttm", "pb", "log_mv", "mv_rank",
    "mf_ratio", "mf20_ratio", "mf_pos_days", "avg_pct_chg_20d",
    "is_limit",
    "mkt_ret", "mkt_breadth", "mkt_vol",
]


def build(panel: pd.DataFrame, drop_unlabeled: bool = True) -> pd.DataFrame:
    df = panel.copy()
    # 金额单位：net_mf_amount 是万元，amount 是千元，除一下换成同一量纲
    df["amount_wan"] = df["amount"] / 10.0

    g = df.groupby("ts_code", group_keys=False)

    df["ret_1"] = df["pct_chg"]
    for n in (5, 10, 20):
        df[f"ret_{n}"] = g["pct_chg"].transform(lambda s, n=n: s.rolling(n, min_periods=n).sum())
        ma = g["close"].transform(lambda s, n=n: s.rolling(n, min_periods=n).mean())
        df[f"ma_dev_{n}"] = df["close"] / ma - 1

    df["vol_20"] = g["pct_chg"].transform(lambda s: s.rolling(20, min_periods=10).std())
    df["amp_5"] = g["amplitude"].transform(lambda s: s.rolling(5, min_periods=3).mean())

    # 截面排名：同一天内比较，消除市场整体涨跌的影响
    df["turn_rank"] = df.groupby("trade_date")["turnover_rate"].rank(pct=True)
    df["mv_rank"] = df.groupby("trade_date")["total_mv_yi"].rank(pct=True)

    df["log_mv"] = np.log1p(df["total_mv_yi"].clip(lower=0))
    df["mf_ratio"] = df["main_net_amount"] / df["amount_wan"].replace(0, np.nan)
    df["mf20_ratio"] = df["net_mf_sum_20d"] / (df["amount_wan"] * 20).replace(0, np.nan)
    df["is_limit"] = (df["limit_flag"].fillna("正常") != "正常").astype(int)
    df["mf_pos_days"] = df["net_mf_pos_days"]

    # 市场层面：当天收盘就能算出来，属于已知信息，不算未来函数
    df["mkt_ret"] = df.groupby("trade_date")["pct_chg"].transform("mean")
    df["mkt_breadth"] = df.groupby("trade_date")["pct_chg"].transform(lambda s: (s > 0).mean())
    df["mkt_vol"] = df.groupby("trade_date")["pct_chg"].transform("std")

    # 标签：次日涨跌幅
    df["next_pct"] = g["pct_chg"].shift(-1)
    df["y"] = (df["next_pct"] > LABEL_THRESHOLD).astype(int)

    if drop_unlabeled:
        df = df.dropna(subset=["next_pct", "ret_20", "vol_20"])
    else:
        # 预测最新交易日时，次日涨跌还不存在，只要求历史特征齐全
        df = df.dropna(subset=["ret_20", "vol_20"])
    # 极端值截断，防止个别妖股把树模型带偏
    for col in ("pe_ttm", "pb", "mf_ratio", "mf20_ratio"):
        lo, hi = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(lo, hi)

    return df


def split_by_date(df: pd.DataFrame, test_ratio: float):
    """按交易日切分：前面的日期训练，最后的日期测试。"""
    dates = np.sort(df["trade_date"].unique())
    cut = int(len(dates) * (1 - test_ratio))
    train_dates, test_dates = dates[:cut], dates[cut:]
    train = df[df["trade_date"].isin(train_dates)]
    test = df[df["trade_date"].isin(test_dates)]
    return train, test, train_dates, test_dates