"""Compare v1 with a multiplicative weekday model, with and without damped trend."""
from itertools import combinations

import numpy as np
import pandas as pd

from fund_flow_model import ORIGINS, ROOT, TOTALS, aggregate_users, forecast, reconcile


OUTPUT = ROOT / "Results" / "level_trend_weekday"
MODELS = ["v1", "近期水平", "近期水平与趋势"]


def predict_at_origin(daily, origin):
    origin = pd.Timestamp(origin)
    history = daily.loc[:origin]
    dates = pd.date_range(end=origin, periods=28)
    block = history.loc[dates, TOTALS]
    if not np.isfinite(block).all().all() or (block <= 0).any().any():
        raise ValueError("Trend fitting requires 28 days of positive, finite amounts")
    v1 = forecast(history, origin)
    result = pd.DataFrame(index=v1.index)
    result["预测起点"] = origin
    params = []
    # Day one starts at the recent level. Later log growth increments decay by half each week.
    steps = np.r_[0., np.cumsum(0.5 ** (np.arange(29) / 7))]
    for target, column, base in zip(["申购", "赎回"], TOTALS, ["detail_purchase", "detail_redeem"]):
        amounts = block[column].to_numpy().reshape(4, 7)
        weekly = amounts.mean(axis=1)
        seasonal = pd.Series((amounts / weekly[:, None]).mean(axis=0), index=dates[:7].dayofweek)
        slope = np.median([np.log(weekly[j] / weekly[i]) / (7 * (j - i))
                           for i, j in combinations(range(4), 2)])
        level = block[column].iloc[-14:].mean()
        stationary = level * seasonal.loc[v1.index.dayofweek].to_numpy()
        result["v1" + target] = v1[base]
        result["近期水平" + target] = stationary
        result["近期水平与趋势" + target] = stationary * np.exp(steps * slope)
        params.append({"预测起点": origin, "业务": target, "近期日均_分": level,
                       "拟合周增长率_pct": 100 * np.expm1(7*slope),
                       "第30天较第1天水平变动_pct": 100 * np.expm1(steps[-1]*slope),
                       **{f"星期{day + 1}系数": seasonal.loc[day] for day in range(7)}})
    return result.rename_axis("日期"), params


def evaluate(rows, label):
    summary = []
    for model in MODELS:
        purchase, redeem = [rows[model + s + "APE_pct"].mean() for s in ["申购", "赎回"]]
        weighted_daily = .45 * rows[model + "申购APE_pct"] + .55 * rows[model + "赎回APE_pct"]
        base = .45 * rows["v1申购APE_pct"] + .55 * rows["v1赎回APE_pct"]
        summary.append({"期间": label, "模型": model, "预测数": len(rows), "申购MAPE_pct": purchase,
                        "赎回MAPE_pct": redeem, "加权MAPE_pct": weighted_daily.mean(),
                        "较v1改善_百分点": (base-weighted_daily).mean(),
                        "加权误差低于v1次数": (weighted_daily < base).sum()})
    return summary


def main():
    daily = aggregate_users()
    reconcile(daily)
    origins = pd.date_range(daily.index.min() + pd.Timedelta(days=27), ORIGINS[-1],
                            freq=pd.offsets.MonthEnd())
    frames, params = [], []
    for origin in origins:
        pred, fitted = predict_at_origin(daily, origin)
        for target, col in zip(["申购", "赎回"], TOTALS):
            actual = daily.loc[pred.index, col]
            pred["实际" + target] = actual
            for model in MODELS:
                pred[model + target + "APE_pct"] = 100 * (pred[model + target] / actual - 1).abs()
        frames.append(pred)
        params.extend(fitted)
    panel = pd.concat(frames)
    recent = panel["预测起点"] >= pd.Timestamp(ORIGINS[0])
    months = (panel["预测起点"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m")
    periods = [*panel.groupby(months), ("更早10轮", panel.loc[~recent]),
               ("2014年6–7月", panel.loc[recent & (panel["预测起点"] < ORIGINS[-1])]),
               ("2014年6–8月", panel.loc[recent]), ("全部13轮", panel),
               ("每个日期取最近起点", panel.loc[~panel.index.duplicated(keep="last")])]
    summary = pd.DataFrame([r for label, rows in periods for r in evaluate(rows, label)])
    september, fitted = predict_at_origin(daily, daily.index[-1])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame, index in [("逐日回测", panel, True), ("分月对照", summary, False),
                               ("各期参数", pd.DataFrame(params + fitted), False),
                               ("9月模型对照_分", september, True)]:
        frame.to_csv(OUTPUT / f"{name}.csv", encoding="utf-8-sig", index=index)
    print(summary.loc[summary["期间"].isin(["全部13轮", "更早10轮", "2014年6–8月", "2014-08"])]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
