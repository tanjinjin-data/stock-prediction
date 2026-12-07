"""数据库与运行参数。改这里就能换库、换时间范围。"""

DB = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "123456",
    "charset": "utf8mb4",
}

# 数仓分层：取 DWS 宽表，不再回 ODS 明细表，避免大表扫描
DWS_STOCK_DAILY = "tushare_dws.stock_daily"
DWS_MONEYFLOW_20D = "tushare_dws.stock_moneyflow_20d"

# 时间切分点：之前的交易日训练，之后的交易日测试（严格按时间，不随机打乱）
TEST_RATIO = 0.25

# 预测目标：次日涨跌幅大于该阈值算正样本
LABEL_THRESHOLD = 0.0

RANDOM_STATE = 42