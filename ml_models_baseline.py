import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

def make_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["report_date"].astype(str), format="%Y%m%d")
    df["weekday"] = df["date"].dt.weekday
    df["day"] = df["date"].dt.day
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["is_month_start"] = (df["day"] <= 3).astype(int)
    df["is_month_end"] = (df["day"] >= 28).astype(int)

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
    "purchase_lag_1", "purchase_lag_2", "purchase_lag_3", "purchase_lag_7",
    "purchase_mean_7", "purchase_mean_14", "purchase_mean_30",
    "redeem_lag_1", "redeem_lag_2", "redeem_lag_3", "redeem_lag_7",
    "redeem_mean_7", "redeem_mean_14", "redeem_mean_30",
]

def get_model(name):
    if name == "linear":
        return LinearRegression()
    if name == "tree":
        return DecisionTreeRegressor(max_depth=5, random_state=42)
    if name == "forest":
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=8,
            random_state=42,
            n_jobs=-1
        )

def train_models(history, model_name):
    train_data = make_features(history).dropna()

    x = train_data[feature_cols]
    y_purchase = train_data["purchase"]
    y_redeem = train_data["redeem"]

    purchase_model = get_model(model_name)
    redeem_model = get_model(model_name)

    purchase_model.fit(x, y_purchase)
    redeem_model.fit(x, y_redeem)

    return purchase_model, redeem_model

def predict_month(history, start_date, end_date, model_name):
    history = history.copy()
    purchase_model, redeem_model = train_models(history, model_name)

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

        purchase_pred = purchase_model.predict(feat)[0]
        redeem_pred = redeem_model.predict(feat)[0]

        purchase_pred = max(0, int(purchase_pred))
        redeem_pred = max(0, int(redeem_pred))

        results.append([int(d.strftime("%Y%m%d")), purchase_pred, redeem_pred])

        history = pd.concat([
            history,
            pd.DataFrame({
                "report_date": [int(d.strftime("%Y%m%d"))],
                "purchase": [purchase_pred],
                "redeem": [redeem_pred],
            })
        ], ignore_index=True)

    return pd.DataFrame(results, columns=["report_date", "purchase", "redeem"])

def validation_error(pred, true):
    merged = pred.merge(true, on="report_date", suffixes=("_pred", "_true"))

    purchase_err = (
        abs(merged["purchase_pred"] - merged["purchase_true"])
        / (merged["purchase_true"] + 1)
    ).mean()

    redeem_err = (
        abs(merged["redeem_pred"] - merged["redeem_true"])
        / (merged["redeem_true"] + 1)
    ).mean()

    return purchase_err * 0.45 + redeem_err * 0.55

# 1. 读取数据
balance = pd.read_csv("user_balance_table.csv")

daily = balance.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum().reset_index()
daily = daily.rename(columns={
    "total_purchase_amt": "purchase",
    "total_redeem_amt": "redeem"
})

daily["date"] = pd.to_datetime(daily["report_date"].astype(str), format="%Y%m%d")
daily = daily[daily["date"] <= "2014-08-31"]
daily = daily[["report_date", "purchase", "redeem"]]

# 2. 用 8 月做本地验证
train_until_july = daily[daily["report_date"] <= 20140731]
true_august = daily[(daily["report_date"] >= 20140801) & (daily["report_date"] <= 20140831)]

model_names = ["linear", "tree", "forest"]
scores = {}

for name in model_names:
    pred_august = predict_month(train_until_july, "2014-08-01", "2014-08-31", name)
    err = validation_error(pred_august, true_august)
    scores[name] = err
    print(name, "本地验证误差：", err)

best_model = min(scores, key=scores.get)
print("选择模型：", best_model)

# 3. 用全部 8 月 31 日之前数据训练，预测 9 月
submit = predict_month(daily, "2014-09-01", "2014-09-30", best_model)

submit.to_csv("tc_comp_predict_table.csv", index=False, header=False)

print("已生成：tc_comp_predict_table.csv")
print(submit.head())
print(submit.tail())
print("总行数：", len(submit))