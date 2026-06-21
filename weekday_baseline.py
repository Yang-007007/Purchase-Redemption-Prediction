import pandas as pd

balance = pd.read_csv("user_balance_table.csv")

daily = balance.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum().reset_index()

daily["date"] = pd.to_datetime(daily["report_date"].astype(str), format="%Y%m%d")
daily["weekday"] = daily["date"].dt.weekday

# 只用 2014-08-31 及以前的数据
daily = daily[daily["date"] <= "2014-08-31"]

# 用最近 90 天计算星期几平均值
recent = daily.tail(90)
weekday_mean = recent.groupby("weekday")[["total_purchase_amt", "total_redeem_amt"]].mean()

# 加一个温和趋势修正：最近14天 / 前14天
last14 = daily.tail(14)
prev14 = daily.tail(28).head(14)

purchase_factor = last14["total_purchase_amt"].mean() / prev14["total_purchase_amt"].mean()
redeem_factor = last14["total_redeem_amt"].mean() / prev14["total_redeem_amt"].mean()

# 防止修正过猛
purchase_factor = max(0.9, min(1.1, purchase_factor))
redeem_factor = max(0.9, min(1.1, redeem_factor))

# 生成 2014年9月完整30天
submit = pd.DataFrame({
    "report_date": pd.date_range("2014-09-01", "2014-09-30")
})

submit["weekday"] = submit["report_date"].dt.weekday
submit["purchase"] = submit["weekday"].map(weekday_mean["total_purchase_amt"]) * purchase_factor
submit["redeem"] = submit["weekday"].map(weekday_mean["total_redeem_amt"]) * redeem_factor

submit["report_date"] = submit["report_date"].dt.strftime("%Y%m%d").astype(int)
submit["purchase"] = submit["purchase"].astype(int)
submit["redeem"] = submit["redeem"].astype(int)

result = submit[["report_date", "purchase", "redeem"]]
result.to_csv("tc_comp_predict_table.csv", index=False, header=False)

print("已生成：tc_comp_predict_table.csv")
print(result.head())
print(result.tail())
print("总行数：", len(result))