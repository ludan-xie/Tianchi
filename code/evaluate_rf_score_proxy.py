"""Compare historical RF submissions under several explicit score proxies."""

import numpy as np
import pandas as pd

from fund_flow_model import ROOT


SOURCE = ROOT / "Results" / "direct_random_forest" / "逐日回测.csv"
OUTPUT = ROOT / "Results" / "rf_score_proxy"
MODELS = {
    "v1": ("v1申购", "v1赎回"),
    "v9_仅RF申购": ("随机森林申购", "v1赎回"),
    "v10_仅RF赎回": ("v1申购", "随机森林赎回"),
    "双侧原始RF": ("随机森林申购", "随机森林赎回"),
}
WEIGHTS = {"申购": .45, "赎回": .55}
ONLINE = {"v1": 112.0948, "v9_仅RF申购": 119.2319,
          "v10_仅RF赎回": 115.9905, "双侧原始RF": 123.1276}


def points(error, method):
    """Unit score in [0, 1]; all shapes are assumptions, not official rules."""
    error = np.asarray(error)
    if method == "零到30线性":
        return np.clip(1 - error / .3, 0, 1)
    scaled = np.clip((error - .1) / .2, 0, 1)
    if method == "10到30线性":
        return 1 - scaled
    if method == "10到30平方":
        return 1 - scaled**2
    if method == "10到30平方根":
        return 1 - np.sqrt(scaled)
    raise ValueError(method)


def prepare():
    rows = pd.read_csv(SOURCE, parse_dates=["日期", "预测起点"])
    if len(rows) != 120 or not rows["日期"].is_unique:
        raise ValueError("Expected four nonoverlapping 30-day forecasts")
    if (rows[["实际申购", "实际赎回"]] <= 0).any().any():
        raise ValueError("Relative error requires positive actuals")
    rows["预测月份"] = (rows["预测起点"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m")
    for model, (purchase, redeem) in MODELS.items():
        for label, prediction in (("申购", purchase), ("赎回", redeem)):
            rows[f"{model}{label}APE"] = (rows[prediction] / rows[f"实际{label}"] - 1).abs()
        for method in ("零到30线性", "10到30线性", "10到30平方", "10到30平方根"):
            rows[f"{model}{method}得分"] = 10 * sum(
                WEIGHTS[label] * points(rows[f"{model}{label}APE"], method)
                for label in ("申购", "赎回")
            )
    return rows


def evaluate(rows, scope):
    output = []
    for model in MODELS:
        p, r = (rows[f"{model}{label}APE"] for label in ("申购", "赎回"))
        record = {"范围": scope, "模型": model, "天数": len(rows),
                  "申购MAPE_pct": 100 * p.mean(), "赎回MAPE_pct": 100 * r.mean(),
                  "加权MAPE_pct": 100 * (.45 * p.mean() + .55 * r.mean()),
                  "申购误差不超过10_pct天数": int((p <= .1).sum()),
                  "申购误差10至30_pct天数": int(((p > .1) & (p <= .3)).sum()),
                  "申购误差超过30_pct天数": int((p > .3).sum()),
                  "赎回误差不超过10_pct天数": int((r <= .1).sum()),
                  "赎回误差10至30_pct天数": int(((r > .1) & (r <= .3)).sum()),
                  "赎回误差超过30_pct天数": int((r > .3).sum())}
        for method in ("零到30线性", "10到30线性", "10到30平方", "10到30平方根"):
            # Normalize to a 30-day month: scores remain comparable across scopes.
            record[f"{method}代理_30天"] = rows[f"{model}{method}得分"].mean() * 30
        output.append(record)
    return output


def main():
    rows = prepare()
    full = pd.DataFrame(evaluate(rows, "四轮合计"))
    monthly = pd.DataFrame([item for month, part in rows.groupby("预测月份", sort=True)
                            for item in evaluate(part, month)])
    leave_one_out = pd.DataFrame([item for month in sorted(rows["预测月份"].unique())
                                  for item in evaluate(rows.loc[rows["预测月份"] != month],
                                                       f"剔除{month}")])
    online = pd.DataFrame([{"模型": model, "9月线上得分": score,
                            "得分性质": "单侧实测" if model in ("v9_仅RF申购", "v10_仅RF赎回")
                            else ("实测" if model == "v1" else "由分项加和推算")}
                           for model, score in ONLINE.items()])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, frame in (("逐日误差与代理", rows), ("四轮汇总", full),
                        ("分月对照", monthly), ("剔除单月敏感性", leave_one_out),
                        ("9月线上成绩参照", online)):
        frame.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(full.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(monthly[["范围", "模型", "加权MAPE_pct", "申购误差超过30_pct天数",
                   "赎回误差超过30_pct天数", "10到30线性代理_30天"]]
          .to_string(index=False, float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main()
