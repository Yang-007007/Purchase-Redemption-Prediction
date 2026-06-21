import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

def add_date_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["report_date"].astype(str), format="%Y%m%d")
    df["weekday"] = df["date"].dt.weekday
    df["day"] = df["date"].dt.day

    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_month_start"] = (df["day"] <= 3).astype(int)
    df["is_month_end"] = (df["day"] >= 28).astype(int)

    # 2014 年中秋节是 2014-09-08
    df["is_holiday"] = (df["date"] == pd.Timestamp("2014-09-08")).astype(int)
    df["is_before_holiday"] = df["date"].isin(
        pd.to_datetime(["2014-09-06", "2014-09-07"])
    ).astype(int)
    df["is_after_holiday"] = df["date"].isin(
        pd.to_datetime(["2014-09-09", "2014-09-10"])
    ).astype(int)

    return df

def make_features(df):
    df = add_date_features(df)

    for col in ["purchase", "redeem"]:
        df[f"{col}_lag_1"] = df[col].shift(1)
        df[f"{col}_lag_2"] = df[col].shift(2)
        df[f"{col}_lag_3"] = df[col].shift(3)
        df[f"{col}_lag_7"] = df[col].shift(7)

        df[f"{col}_mean_7"] = df[col].shift(1).rolling(7).mean()
        df[f"{col}_mean_14"] = df[col].shift(1).rolling(14).mean()
        df[f"{col}_mean_30"] = df[col].shift(1).rolling(30).mean()

    return df

feature_cols = [
    "weekday", "day", "is_weekend", "is_month_start", "is_month_end",
    "is_holiday", "is_before_holiday", "is_after_holiday",

    "purchase_lag_1", "purchase_lag_2", "purchase_lag_3", "purchase_lag_7",
    "purchase_mean_7", "purchase_mean_14", "purchase_mean_30",

    "redeem_lag_1", "redeem_lag_2", "redeem_lag_3", "redeem_lag_7",
    "redeem_mean_7", "redeem_mean_14", "redeem_mean_30",
]

def get_model(name):
    if name == "linear":
        return LinearRegression()

    if name == "tree":
        return DecisionTreeRegressor(
            max_depth=5,
            min_samples_leaf=5,
            random_state=42
        )

    if name == "forest":
        return RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )

def train_one_model(history, model_name):
    train_data = make_features(history).dropna()

    x = train_data[feature_cols]
    y_purchase = train_data["purchase"]
    y_redeem = train_data["redeem"]

    purchase_model = get_model(model_name)
    redeem_model = get_model(model_name)

    purchase_model.fit(x, y_purchase)
    redeem_model.fit(x, y_redeem)

    return purchase_model, redeem_model

def weekday_baseline(history, target_date):
    temp = add_date_features(history)
    target_weekday = target_date.weekday()

    recent = temp.tail(90)
    same_weekday = recent[recent["weekday"] == target_weekday]

    purchase = same_weekday["purchase"].mean()
    redeem = same_weekday["redeem"].mean()

    return purchase, redeem

def predict_month_fusion(history, start_date, end_date):
    history = history.copy()

    models = {
        "linear": train_one_model(history, "linear"),
        "tree": train_one_model(history, "tree"),
        "forest": train_one_model(history, "forest"),
    }

    pred_dates = pd.date_range(start_date, end_date)
    results = []

    for d in pred_dates:
        new_row = pd.DataFrame({
            "report_date": [int(d.strftime("%Y%m%d"))],
            "purchase": [0],
            "redeem": [0],
        })

        temp = pd.concat([history, new_row], ignore_index=True)
        feat = make_features(temp).iloc[-1:][feature_cols]

        weekday_purchase, weekday_redeem = weekday_baseline(history, d)

        linear_purchase = models["linear"][0].predict(feat)[0]
        linear_redeem = models["linear"][1].predict(feat)[0]

        tree_purchase = models["tree"][0].predict(feat)[0]
        tree_redeem = models["tree"][1].predict(feat)[0]

        forest_purchase = models["forest"][0].predict(feat)[0]
        forest_redeem = models["forest"][1].predict(feat)[0]

        # purchase 和 redeem 分开融合
        purchase_pred = (
            0.20 * weekday_purchase +
            0.20 * linear_purchase +
            0.20 * tree_purchase +
            0.40 * forest_purchase
        )

        redeem_pred = (
            0.30 * weekday_redeem +
            0.15 * linear_redeem +
            0.20 * tree_redeem +
            0.35 * forest_redeem
        )

        # 对中秋节附近做轻微调整
        if d == pd.Timestamp("2014-09-08"):
            purchase_pred *= 0.92
            redeem_pred *= 0.95

        if d in pd.to_datetime(["2014-09-06", "2014-09-07"]):
            purchase_pred *= 0.95
            redeem_pred *= 0.97

        if d in pd.to_datetime(["2014-09-09", "2014-09-10"]):
            purchase_pred *= 1.03
            redeem_pred *= 1.02

        # 限制极端值，避免模型预测过高或过低
        recent_30 = history.tail(30)

        purchase_min = recent_30["purchase"].min() * 0.75
        purchase_max = recent_30["purchase"].max() * 1.25
        redeem_min = recent_30["redeem"].min() * 0.75
        redeem_max = recent_30["redeem"].max() * 1.25

        purchase_pred = min(max(purchase_pred, purchase_min), purchase_max)
        redeem_pred = min(max(redeem_pred, redeem_min), redeem_max)

        purchase_pred = max(0, int(purchase_pred))
        redeem_pred = max(0, int(redeem_pred))

        results.append([int(d.strftime("%Y%m%d")), purchase_pred, redeem_pred])

        # 把预测值加入历史，用于下一天的 lag 特征
        history = pd.concat([
            history,
            pd.DataFrame({
                "report_date": [int(d.strftime("%Y%m%d"))],
                "purchase": [purchase_pred],
                "redeem": [redeem_pred],
            })
        ], ignore_index=True)

    return pd.DataFrame(results, columns=["report_date", "purchase", "redeem"])

# 1. 读取并汇总数据
balance = pd.read_csv("user_balance_table.csv")

daily = balance.groupby("report_date")[[
    "total_purchase_amt",
    "total_redeem_amt"
]].sum().reset_index()

daily = daily.rename(columns={
    "total_purchase_amt": "purchase",
    "total_redeem_amt": "redeem"
})

daily["date"] = pd.to_datetime(daily["report_date"].astype(str), format="%Y%m%d")

# 只能使用 2014-08-31 及以前数据
daily = daily[daily["date"] <= "2014-08-31"]
daily = daily[["report_date", "purchase", "redeem"]]

# 2. 预测 2014 年 9 月 30 天
submit = predict_month_fusion(daily, "2014-09-01", "2014-09-30")

# 3. 保存提交文件，无表头
submit.to_csv("tc_comp_predict_table.csv", index=False, header=False)

print("已生成：tc_comp_predict_table.csv")
print(submit.head())
print(submit.tail())
print("总行数：", len(submit))