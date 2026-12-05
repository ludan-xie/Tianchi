"""Export direct-RF purchase and redemption as separate v1 online probes."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "Results" / "direct_random_forest" / "9月预测对照_分.csv"
V1 = ROOT / "Submissions" / "v1_主模型（4周均值）_112.0948.csv"
V9 = ROOT / "Submissions" / "v9_仅原始随机森林申购.csv"
V10 = ROOT / "Submissions" / "v10_仅原始随机森林赎回.csv"


def check(frame):
    expected = [int(x) for x in pd.date_range("2014-09-01", periods=30).strftime("%Y%m%d")]
    if frame.shape != (30, 3) or frame["date"].tolist() != expected:
        raise ValueError("Submission must contain September 1–30 in three columns")
    if (frame[["purchase", "redeem"]] <= 0).any().any():
        raise ValueError("Amounts must be positive")


def main():
    prediction = pd.read_csv(PREDICTIONS, parse_dates=["日期"])
    baseline = pd.read_csv(V1, header=None, names=["date", "purchase", "redeem"], dtype="int64")
    check(baseline)
    dates = prediction["日期"].dt.strftime("%Y%m%d").astype("int64")
    if not dates.equals(baseline.date):
        raise ValueError("September dates differ from v1")
    if not np.rint(prediction["v1申购"]).astype("int64").equals(baseline.purchase):
        raise ValueError("Baseline purchase amounts differ")
    if not np.rint(prediction["v1赎回"]).astype("int64").equals(baseline.redeem):
        raise ValueError("Baseline redemption amounts differ")
    rf_purchase = np.rint(prediction["随机森林申购"]).astype("int64")
    rf_redeem = np.rint(prediction["随机森林赎回"]).astype("int64")
    v9 = pd.DataFrame({"date": dates, "purchase": rf_purchase,
                       "redeem": baseline.redeem})
    v10 = pd.DataFrame({"date": dates, "purchase": baseline.purchase,
                        "redeem": rf_redeem})
    for path, frame in ((V9, v9), (V10, v10)):
        check(frame)
        frame.to_csv(path, index=False, header=False)
        saved = pd.read_csv(path, header=None, names=frame.columns, dtype="int64")
        if not saved.equals(frame):
            raise ValueError(f"Written file differs: {path}")
    if not v9.redeem.equals(baseline.redeem) or not v10.purchase.equals(baseline.purchase):
        raise ValueError("A control column changed")
    print(f"v9: {V9.name}, changed purchase on {(v9.purchase != baseline.purchase).sum()} days")
    print(f"v10: {V10.name}, changed redemption on {(v10.redeem != baseline.redeem).sum()} days")


if __name__ == "__main__":
    main()
