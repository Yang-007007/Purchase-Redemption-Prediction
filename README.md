# Purchase-Redemption-Prediction

本项目基于阿里云天池「资金流入流出预测-挑战Baseline」竞赛，目标是根据余额宝用户历史申购、赎回数据，预测 2014 年 9 月每日资金流入 purchase 和资金流出 redeem。

## 项目结构

```text
Purchase-Redemption-Prediction/
├─ README.md
├─ baseline_submit.py
├─ weekday_baseline.py
├─ ml_models_baseline.py
├─ ml_fusion_baseline.py
├─ requirements.txt
├─ tc_comp_predict_table.csv
└─ screenshots/
   ├─ score.png
   ├─ submission.png
   └─ run_result.png
```

## 方法说明

1. `baseline_submit.py`：使用最近 30 天申购、赎回均值作为 baseline，主要用于验证提交格式。
2. `weekday_baseline.py`：按星期几统计历史均值，并加入完整 30 天预测和趋势修正。
3. `ml_models_baseline.py`：构造日期特征、滞后特征和滑动平均特征，分别使用线性回归、决策树回归、随机森林回归进行预测。
4. `ml_fusion_baseline.py`：尝试多模型融合，并加入节假日相关特征。

## 运行环境

```bash
pip install -r requirements.txt
```

## 运行方式

生成提交文件：

```bash
python ml_models_baseline.py
```

或运行融合模型：

```bash
python ml_fusion_baseline.py
```

生成的 `tc_comp_predict_table.csv` 可上传至天池平台提交。

## 实验结果

在多轮实验中，模型由简单均值 baseline 逐步改进为星期特征、趋势修正和机器学习回归模型。最终较稳定的方案为线性回归、决策树、随机森林对比后选择较优模型，平台最高成绩约为 122.9161。
