import pandas as pd
import numpy as np
import xgboost as xgb

CHUNK_SIZE = 100000

def agg_trade_data(file_name):
    daily_dict = {}
    chunk_reader = pd.read_csv(
        file_name,
        chunksize=CHUNK_SIZE,
        usecols=["report_date", "total_purchase_amt", "total_redeem_amt"]
    )

    for chunk in chunk_reader:
        chunk["report_date"] = pd.to_datetime(chunk["report_date"], format="%Y%m%d")
        group_data = chunk.groupby("report_date").agg(
            purchase=("total_purchase_amt", "sum"),
            redeem=("total_redeem_amt", "sum")
        )

        for date, row in group_data.iterrows():
            if date not in daily_dict:
                daily_dict[date] = [0, 0]
            daily_dict[date][0] += row["purchase"]
            daily_dict[date][1] += row["redeem"]

    df = pd.DataFrame([
        {"date": k, "purchase": v[0], "redeem": v[1]}
        for k, v in daily_dict.items()
    ])
    df = df.sort_values("date").reset_index(drop=True)
    df["weekday"] = df["date"].dt.weekday
    return df

def make_features(df, target_col):
    df["lag1"] = df[target_col].shift(1)
    df["lag2"] = df[target_col].shift(2)
    df["lag3"] = df[target_col].shift(3)
    df = df.dropna()
    x_cols = ["lag1", "lag2", "lag3", "weekday"]
    X = df[x_cols]
    y = df[target_col]
    return X, y

def train_predict_xgb(df, target_col):
    X, y = make_features(df, target_col)
    model = xgb.XGBRegressor()
    model.fit(X, y)

    # 保证一定读取到3条历史数据
    last = list(df[target_col].tail(3).values)
    pred = []

    for i in range(30):
        weekday = i % 7
        x_in = [[last[0], last[1], last[2], weekday]]
        p = model.predict(x_in)[0]
        p = max(0, round(p))
        pred.append(p)
        last = [p] + last[:2]
    return np.array(pred)

if __name__ == "__main__":
    daily_data = agg_trade_data(r"D:\新建文件夹 (4)\user_balance_table.csv")

    print("开始训练申购预测模型")
    pred_purchase = train_predict_xgb(daily_data, "purchase")
    print("开始训练赎回预测模型")
    pred_redeem = train_predict_xgb(daily_data, "redeem")

    result_df = pd.DataFrame()
    result_df["purchase"] = pred_purchase
    result_df["redeem"] = pred_redeem

    result_df.to_csv("tc_comp_predict_table.csv", index=False, encoding="utf-8")
    print("预测完成，结果文件已生成！")