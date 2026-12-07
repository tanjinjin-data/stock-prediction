"""从数仓 DWS 层取数，拼成一张股票-日期面板。"""
import warnings

import pandas as pd
import pymysql

from config import DB, DWS_STOCK_DAILY, DWS_MONEYFLOW_20D

# pandas 对 pymysql 直连会提示“建议用 SQLAlchemy”，功能不受影响，这里只屏蔽这条提示
warnings.filterwarnings("ignore", message=".*only supports SQLAlchemy connectable.*")

DAILY_SQL = f"""
SELECT ts_code, trade_date, close, pct_chg, amplitude, amount,
       turnover_rate, volume_ratio, pe_ttm, pb, total_mv_yi, circ_mv_yi,
       net_mf_amount, main_net_amount, limit_flag
FROM {DWS_STOCK_DAILY}
ORDER BY ts_code, trade_date
"""

MF_SQL = f"""
SELECT ts_code, stat_date, net_mf_sum_20d, main_net_sum_20d, net_mf_pos_days, avg_pct_chg_20d
FROM {DWS_MONEYFLOW_20D}
"""


def connect():
    return pymysql.connect(**DB)


def load_panel():
    """读明细 + 20 日资金流，按股票和日期左连接。"""
    conn = connect()
    try:
        daily = pd.read_sql(DAILY_SQL, conn)
        mf = pd.read_sql(MF_SQL, conn)
    finally:
        conn.close()

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])

    # stat_date 在库里是 20261026 这种整数形式，不能直接 to_datetime（会被当纳秒）
    if pd.api.types.is_numeric_dtype(mf["stat_date"]):
        mf["stat_date"] = pd.to_datetime(mf["stat_date"].astype("int64").astype(str), format="%Y%m%d")
    else:
        mf["stat_date"] = pd.to_datetime(mf["stat_date"])

    # 金额字段在库里是 Decimal，统一转 float，否则后面 rolling 会报错
    for col in daily.columns:
        if daily[col].dtype == object and col not in ("ts_code", "limit_flag"):
            daily[col] = pd.to_numeric(daily[col], errors="coerce")
    for col in mf.columns:
        if col not in ("ts_code", "stat_date"):  # 日期列不能转数值
            mf[col] = pd.to_numeric(mf[col], errors="coerce")

    panel = daily.merge(
        mf, left_on=["ts_code", "trade_date"], right_on=["ts_code", "stat_date"], how="left"
    ).drop(columns=["stat_date"])

    return panel.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)


if __name__ == "__main__":
    df = load_panel()
    print(f"面板行数 {len(df):,}，股票 {df.ts_code.nunique():,}，"
          f"交易日 {df.trade_date.nunique()}，区间 {df.trade_date.min():%Y-%m-%d} ~ {df.trade_date.max():%Y-%m-%d}")