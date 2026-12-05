"""Tianchi fund-flow forecasts.

The primary model (detail) forecasts flows from ungrouped daily user counts,
per-user amounts, and credited income. The four-week mean of daily totals
(baseline) is retained for comparison. Monetary columns are in fen unless stated otherwise.
"""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Purchase Redemption Data" / "user_balance_table.csv"
OUTPUT = ROOT / "Results" / "four_week_models"
TOTALS = ["total_purchase_amt", "total_redeem_amt"]
PARTS = ["buyers", "purchase_per_buyer", "share_amt", "redeemers", "redeem_per_redeemer"]
ORIGINS = ["2014-05-31", "2014-06-30", "2014-07-31"]


def dates_from_source(series):
    return pd.to_datetime(series.astype(str), format="%Y%m%d")


def aggregate_users():
    cols = ["user_id", "report_date", "direct_purchase_amt", "share_amt", *TOTALS]
    raw = pd.read_csv(SOURCE, usecols=cols, dtype="int64")
    if raw.duplicated(["user_id", "report_date"]).any():
        raise ValueError("Expected one observation per user and day")
    raw["buyers"] = raw.direct_purchase_amt.gt(0)
    raw["redeemers"] = raw.total_redeem_amt.gt(0)
    daily = raw.groupby("report_date")[
        TOTALS + ["direct_purchase_amt", "share_amt", "buyers", "redeemers"]
    ].sum()
    daily.index = dates_from_source(daily.index)
    daily.index.name = "date"
    daily["purchase_per_buyer"] = daily.direct_purchase_amt.div(daily.buyers.replace(0, np.nan))
    daily["redeem_per_redeemer"] = daily.total_redeem_amt.div(daily.redeemers.replace(0, np.nan))
    return daily


def reconcile(daily):
    expected = pd.date_range("2013-07-01", "2014-08-31")
    if not daily.index.equals(expected):
        raise ValueError("Historical date coverage mismatch")
    if daily[PARTS].isna().any().any():
        raise ValueError("Undefined historical component")
    purchase = daily.buyers * daily.purchase_per_buyer + daily.share_amt
    redeem = daily.redeemers * daily.redeem_per_redeemer
    np.testing.assert_array_equal(purchase.round(), daily.total_purchase_amt)
    np.testing.assert_array_equal(redeem.round(), daily.total_redeem_amt)
    np.testing.assert_array_equal(daily.direct_purchase_amt + daily.share_amt,
                                  daily.total_purchase_amt)


def weekday_forecast(daily, origin, columns, weeks):
    """Average each weekday over complete weeks ending at the forecast origin."""
    origin = pd.Timestamp(origin)
    history = pd.date_range(end=origin, periods=7 * weeks)
    window = daily.loc[history, columns]
    if window.isna().any().any():
        raise ValueError("Missing observations in the historical window")
    weekday_means = window.groupby(window.index.dayofweek).mean()
    horizon = pd.date_range(origin + pd.Timedelta(days=1), periods=30, name="date")
    result = weekday_means.loc[horizon.dayofweek].copy()
    result.index = horizon
    return result


def four_week_forecast(daily, origin, columns):
    return weekday_forecast(daily, origin, columns, weeks=4)


def forecast(daily, origin, weeks=4):
    baseline = four_week_forecast(daily, origin, TOTALS).rename(
        columns=dict(zip(TOTALS, ["baseline_purchase", "baseline_redeem"])))
    means = baseline.join(weekday_forecast(daily, origin, PARTS, weeks))
    means["detail_purchase"] = means.buyers * means.purchase_per_buyer + means.share_amt
    means["detail_redeem"] = means.redeemers * means.redeem_per_redeemer
    return means.rename(columns={name: "pred_" + name for name in PARTS})


def simulate(daily):
    forecasts = []
    for origin in ORIGINS:
        result = forecast(daily.loc[:origin], origin)
        result.insert(0, "origin", origin)
        result.insert(1, "phase", "test" if origin == ORIGINS[-1] else "validation")
        forecasts.append(result)
    return pd.concat(forecasts)


def compare_daily(daily):
    predictions = simulate(daily)
    actuals = daily[TOTALS + PARTS].rename(columns={
        TOTALS[0]: "actual_purchase", TOTALS[1]: "actual_redeem",
        **{part: "actual_" + part for part in PARTS},
    })
    comparison = predictions.join(actuals, validate="one_to_one")
    for target in ["purchase", "redeem"]:
        actual = comparison["actual_" + target]
        if (actual <= 0).any():
            raise ValueError("Relative error requires positive actual amounts")
        for model in ["baseline", "detail"]:
            error = comparison[model + "_" + target] - actual
            comparison[f"{model}_{target}_ape_pct"] = 100 * error.abs() / actual
    return comparison


def evaluate(period):
    rows = []
    for model in ["baseline", "detail"]:
        p, r = period[[f"{model}_purchase_ape_pct", f"{model}_redeem_ape_pct"]].mean()
        rows.append((model, p, r, .45 * p + .55 * r))
    return pd.DataFrame(rows, columns=["model", "purchase_mape_pct", "redeem_mape_pct",
                                      "weighted_mape_pct"]).set_index("model")


def diagnose(comparison):
    frames = []
    for target, count, per_person in [("purchase", "buyers", "purchase_per_buyer"),
                                      ("redeem", "redeemers", "redeem_per_redeemer")]:
        c = comparison
        number = c["pred_" + count]
        actual_number = c["actual_" + count]
        unit = c["pred_" + per_person]
        actual_unit = c["actual_" + per_person]
        contributions = pd.DataFrame(index=c.index)
        contributions["phase"] = c.phase
        contributions["target"] = target
        contributions["ape_pct"] = c[f"detail_{target}_ape_pct"]
        contributions["error_fen"] = c["detail_" + target] - c["actual_" + target]
        # Symmetric product decomposition splits the interaction equally.
        contributions["count_effect_fen"] = (number - actual_number) * (unit + actual_unit) / 2
        contributions["per_user_effect_fen"] = (unit - actual_unit) * (number + actual_number) / 2
        contributions["income_effect_fen"] = c.pred_share_amt - c.actual_share_amt if target == "purchase" else 0
        effects = ["count_effect_fen", "per_user_effect_fen", "income_effect_fen"]
        np.testing.assert_allclose(contributions[effects].sum(axis=1),
                                   contributions.error_fen, rtol=0, atol=1e-5)
        contributions["largest_abs_effect"] = contributions[effects].abs().idxmax(axis=1)
        contributions["history_covariance_fen"] = c["baseline_" + target] - c["detail_" + target]
        frames.append(contributions)
    return pd.concat(frames)


def main():
    daily = aggregate_users()
    reconcile(daily)
    comparison = compare_daily(daily)
    validation = comparison.loc[comparison.phase.eq("validation")]
    attribution = diagnose(comparison)
    summaries = {month: evaluate(rows) for month, rows in
                 comparison.groupby(comparison.index.strftime("%Y-%m"))}
    summaries["2014-06+07_validation"] = evaluate(validation)
    summary = pd.concat(summaries, names=["period", "model"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for filename, table in [("daily_actuals", daily), ("daily_comparison", comparison),
                            ("error_attribution", attribution), ("model_metrics", summary)]:
        table.to_csv(OUTPUT / f"{filename}.csv")
    print(summary.round(4))


if __name__ == "__main__":
    main()
