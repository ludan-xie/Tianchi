"""September 2014 submission with holiday and weekend-workday adjustments."""
import numpy as np
import pandas as pd

from diagnose_calendar_events import HOLIDAY, WORKDAY, calendar_labels
from fund_flow_model import ROOT, aggregate_users, forecast, reconcile


def september_factors(daily, origin, labels):
    observations = []
    origins = pd.date_range(daily.index.min() + pd.Timedelta(days=27),
                            origin - pd.offsets.MonthEnd(1), freq=pd.offsets.MonthEnd())
    for cutoff in origins:
        history = forecast(daily.loc[:cutoff], cutoff)
        for date, row in history.iterrows():
            if date.month != (cutoff + pd.Timedelta(days=1)).month or date not in labels:
                continue
            festival, kind = labels[date]
            actual = daily.loc[date]
            if kind == HOLIDAY:
                observations.extend([
                    (festival, "放假主动申购人数", actual.buyers / row.pred_buyers),
                    (festival, "放假人均赎回", actual.redeem_per_redeemer / row.pred_redeem_per_redeemer),
                ])
            elif kind == WORKDAY:
                observations.append((festival, "补班赎回总额", actual.total_redeem_amt / row.detail_redeem))
    ratios = pd.DataFrame(observations, columns=["festival", "term", "ratio"])
    # Each festival has equal weight; apply half of its typical relative adjustment.
    by_festival = ratios.groupby(["term", "festival"]).ratio.median()
    factors = {}
    for term, values in by_festival.groupby(level="term"):
        typical = values.median()
        directed = max(1, typical) if term == "补班赎回总额" else min(1, typical)
        factors[term] = (1 + directed) / 2 if len(values) >= 2 else 1.
    return factors


def main():
    origin = pd.Timestamp("2014-08-31")
    daily = aggregate_users().loc[:origin]
    reconcile(daily)
    labels = calendar_labels()
    base = forecast(daily, origin)
    factors = september_factors(daily, origin, labels)
    adjusted = base[["detail_purchase", "detail_redeem"]].copy()
    for date, row in base.iterrows():
        kind = labels.get(date, ("", ""))[1]
        if kind == HOLIDAY:
            adjusted.loc[date, "detail_purchase"] = (
                row.pred_buyers * factors["放假主动申购人数"] * row.pred_purchase_per_buyer + row.pred_share_amt
            )
            adjusted.loc[date, "detail_redeem"] = row.detail_redeem * factors["放假人均赎回"]
        elif kind == WORKDAY:
            adjusted.loc[date, "detail_redeem"] = row.detail_redeem * factors["补班赎回总额"]
    dates = pd.date_range("2014-09-01", "2014-09-30")
    assert adjusted.index.equals(dates) and np.isfinite(adjusted).all().all() and adjusted.gt(0).all().all()
    output = np.floor(adjusted + .5).astype("int64")
    output.index = output.index.strftime("%Y%m%d")
    file = ROOT / "Submissions" / "v4_节假日与调休修正.csv"
    content = output.to_csv(header=False, lineterminator="\r\n").encode("ascii")
    if file.exists():
        if file.read_bytes() != content:
            raise FileExistsError(file)
    else:
        file.write_bytes(content)
    print(file.name, factors)


if __name__ == "__main__":
    main()
