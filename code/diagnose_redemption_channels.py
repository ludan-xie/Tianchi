"""Break down the four-week redemption forecast and compare actual month ends."""
import numpy as np
import pandas as pd

from fund_flow_model import ORIGINS, ROOT, SOURCE, dates_from_source, four_week_forecast


DEST = ROOT / "Results" / "redemption_channels"
CHANNELS = {"消费": "consume_amt", "转出": "transfer_amt"}


def read_daily():
    cols = ["user_id", "report_date", "total_redeem_amt", *CHANNELS.values()]
    raw = pd.read_csv(SOURCE, usecols=cols, dtype="int64")
    assert not raw.duplicated(["user_id", "report_date"]).any()
    np.testing.assert_array_equal(raw.total_redeem_amt, raw.consume_amt + raw.transfer_amt)
    raw["redeemers"] = raw.total_redeem_amt.gt(0)
    d = raw.groupby("report_date")[["redeemers", "total_redeem_amt", *CHANNELS.values()]].sum()
    d.index = dates_from_source(d.index)
    assert (d.redeemers > 0).all()
    for col in ["total_redeem_amt", *CHANNELS.values()]:
        d["per_" + col] = d[col] / d.redeemers
    return d


def backtest(daily, origin):
    cols = ["redeemers", "per_total_redeem_amt", *["per_" + c for c in CHANNELS.values()]]
    means = four_week_forecast(daily.loc[:origin], origin, cols)
    # Assign each date to its own calendar month's origin, including February.
    means = means.loc[means.index.to_period("M") == means.index[0].to_period("M")]
    actual = daily.loc[means.index]
    out = pd.DataFrame(index=means.index)
    out["预测起点"] = origin
    out["实际赎回人数"] = actual.redeemers
    out["预测赎回人数"] = means.redeemers
    out["实际赎回总额_分"] = actual.total_redeem_amt
    out["预测赎回总额_分"] = means.redeemers * means.per_total_redeem_amt
    for name, col in CHANNELS.items():
        u, p = actual["per_" + col], means["per_" + col]
        a, f = actual[col], means.redeemers * p
        out[f"实际{name}_分"] = a
        out[f"预测{name}_分"] = f
        out[f"实际人均{name}_元"] = u / 100
        out[f"预测人均{name}_元"] = p / 100
        out[f"{name}对人均偏差_百分点"] = 100 * (p - u) / actual.per_total_redeem_amt
        out[f"{name}对总额偏差_百分点"] = 100 * (f - a) / actual.total_redeem_amt
    np.testing.assert_allclose(out["预测消费_分"] + out["预测转出_分"], out["预测赎回总额_分"], rtol=1e-12)
    np.testing.assert_allclose(out["消费对人均偏差_百分点"] + out["转出对人均偏差_百分点"],
                               100 * (means.per_total_redeem_amt / actual.per_total_redeem_amt - 1), atol=1e-9)
    return out.rename_axis("日期")


def summary(frame):
    c, t = frame["消费对人均偏差_百分点"], frame["转出对人均偏差_百分点"]
    return {
        "天数": len(frame), "实际转出金额占比_pct": 100 * frame["实际转出_分"].sum() / frame["实际赎回总额_分"].sum(),
        "人均赎回MAPE_pct": (c+t).abs().mean(), "人均赎回有向偏差_pct": (c+t).mean(),
        "消费对人均有向偏差_百分点": c.mean(), "转出对人均有向偏差_百分点": t.mean(),
        "消费人均贡献绝对值均值_百分点": c.abs().mean(), "转出人均贡献绝对值均值_百分点": t.abs().mean(),
        "转出人均贡献绝对值较大天数": int(t.abs().gt(c.abs()).sum()),
        "消费对总额有向偏差_百分点": frame["消费对总额偏差_百分点"].mean(),
        "转出对总额有向偏差_百分点": frame["转出对总额偏差_百分点"].mean(),
    }


def observed_month_ends(daily):
    rows = []
    for month, group in daily.groupby(daily.index.to_period("M")):
        assert len(group) == month.days_in_month
        rest, end = group.iloc[:-5], group.iloc[-5:]
        # Match each of the last five dates to the other occurrences of its weekday.
        reference = rest.groupby(rest.index.dayofweek).mean().loc[end.index.dayofweek]
        row = {"月份": str(month)}
        for name, col in CHANNELS.items():
            for label, metric in [("总额", col), ("人均", "per_" + col)]:
                observed, expected = end[metric].mean(), reference[metric].mean()
                row[f"{name}{label}_月末日均_元"] = observed / 100
                row[f"{name}{label}_同星期参照日均_元"] = expected / 100
                row[f"{name}{label}_月末变动_pct"] = 100 * (observed / expected - 1)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    daily = read_daily()
    origins = pd.date_range(daily.index.min() + pd.Timedelta(days=27), ORIGINS[-1],
                            freq=pd.offsets.MonthEnd())
    out = pd.concat([backtest(daily, o) for o in origins])
    assert out.index.is_unique and len(out) == 388
    rows = []
    for period, frame in [("全期13个月", out), ("近期2014年6至8月", out.loc["2014-06":]),
                          *out.groupby(out.index.strftime("%Y-%m"))]:
        days = frame.index.day
        for window, mask in [("上旬", days <= 10), ("中旬", (days >= 11) & (days <= 20)),
                             ("下旬", days >= 21), ("11–15日", (days >= 11) & (days <= 15)),
                             ("日历月末5日内的预测日", frame.index.days_in_month - days < 5)]:
            rows.append({"范围": period, "时段": window, **summary(frame.loc[mask])})
    ends = observed_month_ends(daily.loc[out.index.min():])
    DEST.mkdir(parents=True, exist_ok=True)
    out.to_csv(DEST / "逐日拆解.csv", encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(DEST / "分时段汇总.csv", index=False, encoding="utf-8-sig")
    ends.to_csv(DEST / "月末同星期对照.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
