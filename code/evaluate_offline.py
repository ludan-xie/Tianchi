"""Summarize existing rolling backtests with one reproducible offline metric."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Results" / "level_trend_weekday" / "逐日回测.csv"
OUTPUT = ROOT / "Results" / "offline_evaluation"
MODELS = ("v1", "近期水平", "近期水平与趋势")
TARGETS = ("申购", "赎回")
WEIGHTS = {"申购": 0.45, "赎回": 0.55}


def load_panel():
    panel = pd.read_csv(SOURCE, parse_dates=["日期", "预测起点"])
    expected = [f"{model}{target}" for model in MODELS for target in TARGETS]
    expected += [f"实际{target}" for target in TARGETS]
    if panel[expected].isna().any().any() or (panel[[f"实际{t}" for t in TARGETS]] <= 0).any().any():
        raise ValueError("Predictions and positive actual amounts are required")
    for model in MODELS:
        for target in TARGETS:
            panel[f"{model}{target}APE_pct"] = (
                (panel[f"{model}{target}"] / panel[f"实际{target}"] - 1).abs() * 100
            )
        panel[f"{model}加权APE_pct"] = sum(
            WEIGHTS[target] * panel[f"{model}{target}APE_pct"] for target in TARGETS
        )
    # Two dates were forecast twice by adjacent month-end origins. Keep the newer origin.
    unique = panel.sort_values(["日期", "预测起点"]).drop_duplicates("日期", keep="last").copy()
    unique["预测月份"] = (unique["预测起点"] + pd.Timedelta(days=1)).dt.strftime("%Y-%m")
    return panel, unique.sort_values("日期")


def summarize(rows, scope):
    result = []
    for model in MODELS:
        purchase = rows[f"{model}申购APE_pct"]
        redeem = rows[f"{model}赎回APE_pct"]
        weighted = rows[f"{model}加权APE_pct"]
        baseline = rows["v1加权APE_pct"]
        result.append({
            "范围": scope, "模型": model, "天数": len(rows),
            "申购MAPE_pct": purchase.mean(), "赎回MAPE_pct": redeem.mean(),
            "加权MAPE_pct": weighted.mean(),
            "较v1改善_百分点": (baseline - weighted).mean(),
            "较v1逐日改善天数": int((weighted < baseline).sum()),
        })
    return result


def error_bins(rows, scope):
    result = []
    for model in MODELS:
        for target in TARGETS:
            error = rows[f"{model}{target}APE_pct"]
            counts = ((error <= 10).sum(), ((error > 10) & (error <= 30)).sum(), (error > 30).sum())
            result.append({
                "范围": scope, "模型": model, "业务": target, "天数": len(rows),
                "误差不超过10_pct天数": counts[0], "误差10至30_pct天数": counts[1],
                "误差超过30_pct天数": counts[2],
                "误差不超过10_pct占比": counts[0] / len(rows),
                "误差超过30_pct占比": counts[2] / len(rows),
            })
    return result


def main():
    all_rows, unique = load_panel()
    if len(all_rows) != 390 or len(unique) != 388:
        raise ValueError(f"Unexpected backtest coverage: {len(all_rows)} rows, {len(unique)} dates")
    monthly = pd.DataFrame([
        item for month, rows in unique.groupby("预测月份", sort=True)
        for item in summarize(rows, month)
    ])
    v1_monthly = monthly.loc[monthly["模型"] == "v1"]
    easiest_month = v1_monthly.loc[v1_monthly["加权MAPE_pct"].idxmin(), "范围"]
    scopes = {
        "全部唯一日期": unique,
        "最近三轮_2014年6至8月": unique.loc[unique["预测月份"].isin(["2014-06", "2014-07", "2014-08"])],
        f"剔除v1最容易月份_{easiest_month}": unique.loc[unique["预测月份"] != easiest_month],
    }
    summary = pd.DataFrame([item for scope, rows in scopes.items() for item in summarize(rows, scope)])
    bins = pd.DataFrame([item for scope, rows in scopes.items() for item in error_bins(rows, scope)])

    # Remove the month in which each challenger gains most over v1, using the same
    # remaining dates for the challenger and baseline comparison.
    stress = []
    for model in MODELS[1:]:
        candidate = monthly.loc[monthly["模型"] == model]
        best_month = candidate.loc[candidate["较v1改善_百分点"].idxmax(), "范围"]
        remaining = unique.loc[unique["预测月份"] != best_month]
        outcome = next(item for item in summarize(remaining, "") if item["模型"] == model)
        stress.append({"模型": model, "剔除最大优势月份": best_month,
                       "剩余天数": len(remaining),
                       "v1加权MAPE_pct": remaining["v1加权APE_pct"].mean(),
                       "模型加权MAPE_pct": outcome["加权MAPE_pct"],
                       "较v1改善_百分点": outcome["较v1改善_百分点"]})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    unique.to_csv(OUTPUT / "唯一日期逐日评估.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(OUTPUT / "分月评估.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(OUTPUT / "汇总评估.csv", index=False, encoding="utf-8-sig")
    bins.to_csv(OUTPUT / "误差分布.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(stress).to_csv(OUTPUT / "剔除最佳月份敏感性.csv", index=False, encoding="utf-8-sig")
    print(f"Source: {len(all_rows)} predictions; {len(unique)} unique dates")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(bins.loc[bins["范围"] == "全部唯一日期"].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(pd.DataFrame(stress).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"v1 easiest month: {easiest_month}")


if __name__ == "__main__":
    main()
