import pandas as pd

# 1. 读取用户申购赎回数据
balance = pd.read_csv("user_balance_table.csv")

# 2. 按日期汇总每天的申购总额和赎回总额
daily = balance.groupby("report_date")[["total_purchase_amt", "total_redeem_amt"]].sum().reset_index()

# 3. 使用最近 30 天的平均值作为预测
recent_30 = daily.tail(30)

purchase_mean = int(recent_30["total_purchase_amt"].mean())
redeem_mean = int(recent_30["total_redeem_amt"].mean())

# 4. 读取提交样例
submit = pd.read_csv("comp_predict_table.csv")

# 5. 填入预测值
submit["purchase"] = purchase_mean
submit["redeem"] = redeem_mean

# 6. 保存提交文件
submit.to_csv("tc_comp_predict_table.csv", index=False, header=False)

print("提交文件已生成：tc_comp_predict_table.csv")
print(submit.head())