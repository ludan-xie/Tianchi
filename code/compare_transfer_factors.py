"""Backtest mid-month discounts on the four-week model's transfer component."""
import numpy as np
import pandas as pd

from diagnose_redemption_channels import backtest, read_daily
from fund_flow_model import ORIGINS, ROOT


OUTPUT = ROOT / "Results" / "midmonth_transfer_factors"
MODELS = ["原模型", "固定95折", "历史自适应"]


def adaptive_factor(monthly_ratios, target_month):
    previous = monthly_ratios.reindex(pd.period_range(target_month - 3, target_month - 1, freq="M"))
    if previous.isna().any():
        return 1.0
    return min(1.0, (1 + previous.median()) / 2)


def compare(channels):
    months = channels.index.to_period("M")
    mid = (channels.index.day >= 11) & (channels.index.day <= 20)
    ratios = channels["实际人均转出_元"] / channels["预测人均转出_元"]
    monthly_ratios = ratios[mid].groupby(months[mid]).median()
    assert ratios[mid].groupby(months[mid]).count().eq(10).all()
    factors = {m: adaptive_factor(monthly_ratios, m) for m in months.unique()}
    out = channels[["预测起点", "实际赎回总额_分", "预测转出_分", "预测赎回总额_分"]].copy()
    out.rename(columns={"预测赎回总额_分": "原模型预测_分"}, inplace=True)
    out["固定95折系数"] = np.where(mid, .95, 1.)
    out["历史自适应系数"] = np.where(mid, months.map(factors).to_numpy(dtype=float), 1.)
    for model in MODELS[1:]:
        out[model + "预测_分"] = out["原模型预测_分"] + (out[model + "系数"] - 1) * out["预测转出_分"]
    for model in MODELS:
        bias = 100 * (out[model + "预测_分"] / out["实际赎回总额_分"] - 1)
        out[model + "绝对误差_pct"] = bias.abs()
    return out


def summarize(period, days):
    mid = period.loc[(period.index.day >= 11) & (period.index.day <= 20)]
    rows = []
    for window, data in [("全部预测日", period), ("中旬", mid)]:
        for model in MODELS:
            errors = data[model + "绝对误差_pct"]
            gain = data["原模型绝对误差_pct"] - errors
            rows.append({"期间": days, "时段": window, "方案": model, "天数": len(data),
                         "赎回MAPE_pct": errors.mean(), "较原模型改善_百分点": gain.mean(),
                         "改善天数": gain.gt(0).sum(), "变差天数": gain.lt(0).sum(),
                         "综合加权改善_百分点": .55 * gain.mean()})
    return rows


def main():
    daily = read_daily()
    origins = pd.date_range(daily.index.min() + pd.Timedelta(days=27), ORIGINS[-1],
                            freq=pd.offsets.MonthEnd())
    out = compare(pd.concat([backtest(daily, origin) for origin in origins]))
    months = out.index.to_period("M")
    summaries = []
    for key, period in [*out.groupby(months), ("全部13个月", out),
                        ("满3个月校准历史", out.loc[months >= months.min() + 3]),
                        ("更早10个月", out.loc[:"2014-05"]), ("近期3个月", out.loc["2014-06":])]:
        summaries.extend(summarize(period, str(key)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT / "逐日预测.csv", encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(OUTPUT / "回测对照.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
