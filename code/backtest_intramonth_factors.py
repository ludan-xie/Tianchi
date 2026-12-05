"""Walk-forward test of calendar-day and forecast-lead corrections to v1."""

from pathlib import Path

import numpy as np
import pandas as pd

from fund_flow_model import ROOT, TOTALS, aggregate_users, forecast, reconcile


OUTPUT = ROOT / "Results" / "intramonth_factors"
TARGETS = ("申购", "赎回")
FIRST_TEST = pd.Timestamp("2013-10-31")
LAST_TEST = pd.Timestamp("2014-07-31")


def make_panel(daily):
    origins = pd.date_range("2013-07-31", "2014-07-31", freq="ME")
    origins = sorted(set(origins) | set(pd.date_range("2013-08-01", "2014-07-01", freq="MS")
                                        + pd.Timedelta(days=14)))
    rows = []
    for origin in origins:
        predicted = forecast(daily.loc[:origin], origin)
        predicted = predicted.loc[predicted.index <= daily.index.max()]
        for date, line in predicted.iterrows():
            row = {"日期": date, "预测起点": origin,
                   "起点类型": "月末" if origin.is_month_end else "月中",
                   "月内段": min((date.day - 1) // 10, 2),
                   "提前段": min(((date - origin).days - 1) // 10, 2)}
            for target, actual_col, pred_col in zip(TARGETS, TOTALS,
                                                     ("detail_purchase", "detail_redeem")):
                row[f"实际{target}"] = daily.loc[date, actual_col]
                row[f"v1{target}"] = line[pred_col]
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["预测起点", "日期"]).reset_index(drop=True)


def factors(history, feature, target):
    ratio = history[f"实际{target}"] / history[f"v1{target}"]
    if (ratio <= 0).any():
        raise ValueError("Correction requires positive amounts")
    logs = np.log(ratio)
    result = {}
    for group in range(3):
        sample = logs.loc[history[feature] == group]
        # Fixed rule: median log ratio, then shrink toward zero with 30 pseudo-days.
        estimate = 0 if sample.empty else np.median(sample) * len(sample) / (len(sample) + 30)
        result[group] = float(np.clip(np.exp(estimate), .85, 1.15))
    return result


def score(rows, model):
    p = (rows[f"{model}申购"] / rows["实际申购"] - 1).abs() * 100
    r = (rows[f"{model}赎回"] / rows["实际赎回"] - 1).abs() * 100
    return {"申购MAPE_pct": p.mean(), "赎回MAPE_pct": r.mean(),
            "加权MAPE_pct": .45 * p.mean() + .55 * r.mean(),
            "申购超过30_pct天数": int((p > 30).sum()),
            "赎回超过30_pct天数": int((r > 30).sum())}


def main():
    daily = aggregate_users()
    reconcile(daily)
    panel = make_panel(daily)
    test_origins = pd.date_range(FIRST_TEST, LAST_TEST, freq="ME")
    predictions, fitted = [], []
    for origin in test_origins:
        # Only historical outcomes already observed by the forecast origin are used.
        # The 90-day lookback is fixed before evaluating any candidate.
        history = panel.loc[(panel["预测起点"] < origin)
                            & (panel["日期"] <= origin)
                            & (panel["日期"] > origin - pd.Timedelta(days=90))]
        test = panel.loc[(panel["预测起点"] == origin) & (panel["起点类型"] == "月末")].copy()
        if len(test) != 30 or len(history) < 30:
            raise ValueError(f"Incomplete forecast or fitting history at {origin}")
        for target in TARGETS:
            for model, feature in (("日期因子", "月内段"), ("提前因子", "提前段")):
                estimated = factors(history, feature, target)
                test[f"{model}{target}因子"] = test[feature].map(estimated)
                test[f"{model}{target}"] = test[f"v1{target}"] * test[f"{model}{target}因子"]
                for group, factor in estimated.items():
                    fitted.append({"预测起点": origin, "模型": model, "业务": target,
                                   "分段": group + 1, "因子": factor,
                                   "历史样本数": int((history[feature] == group).sum())})
        predictions.append(test)
    comparison = pd.concat(predictions, ignore_index=True)
    # Adjacent monthly windows overlap on March 1–2; match the unified evaluator.
    comparison = (comparison.sort_values(["日期", "预测起点"])
                  .drop_duplicates("日期", keep="last").sort_values(["预测起点", "日期"]))
    models = ("v1", "日期因子", "提前因子")
    summary = pd.DataFrame([{"范围": label, "模型": model, "天数": len(rows), **score(rows, model)}
                            for label, rows in (("十轮全部", comparison),
                                                ("最近三轮", comparison.loc[comparison["预测起点"] >= "2014-05-31"]))
                            for model in models])
    monthly = pd.DataFrame([{"预测月份": (origin + pd.Timedelta(days=1)).strftime("%Y-%m"),
                             "模型": model, "天数": len(rows), **score(rows, model)}
                            for origin, rows in comparison.groupby("预测起点") for model in models])
    # Compare calendar and lead effects within each origin type, using the same
    # historical date range and observed/forecast ratio, before correction.
    diagnosis = []
    diagnostic_rows = panel.loc[(panel["日期"] >= "2013-11-01") & (panel["日期"] <= "2014-08-30")]
    for kind, kind_rows in diagnostic_rows.groupby("起点类型"):
        for feature in ("月内段", "提前段"):
            for group, rows in kind_rows.groupby(feature):
                for target in TARGETS:
                    ratio = rows[f"v1{target}"] / rows[f"实际{target}"]
                    diagnosis.append({"起点类型": kind, "分段类型": feature, "分段": group + 1,
                                      "业务": target, "样本数": len(rows),
                                      "预测比实际均值": ratio.mean(),
                                      "预测比实际中位数": ratio.median()})
    # The same actual day was forecast from two origins on days 16–30. Pairing
    # removes actual-day mix as a source of the origin-type comparison.
    paired = (diagnostic_rows.loc[diagnostic_rows["日期"].dt.day.between(16, 30)]
              .pivot_table(index="日期", columns="起点类型",
                           values=["v1申购", "v1赎回"], aggfunc="first").dropna())
    pair_summary = []
    for target in TARGETS:
        actual = daily.loc[paired.index, TOTALS[TARGETS.index(target)]]
        for kind in ("月末", "月中"):
            ratio = paired[(f"v1{target}", kind)] / actual
            pair_summary.append({"业务": target, "起点类型": kind, "配对天数": len(paired),
                                 "预测比实际均值": ratio.mean(),
                                 "预测比实际中位数": ratio.median(),
                                 "MAPE_pct": (ratio - 1).abs().mean() * 100})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("逐日回测", comparison), ("分月对照", monthly),
                       ("汇总", summary), ("历史估计因子", pd.DataFrame(fitted)),
                       ("起点与分段诊断", pd.DataFrame(diagnosis)),
                       ("同日双起点配对", pd.DataFrame(pair_summary))):
        data.to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(monthly.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(diagnosis).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(pair_summary).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
