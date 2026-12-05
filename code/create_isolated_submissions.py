"""Create one-factor September submissions against the scored v1 baseline."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PREDICTIONS = ROOT / "Results" / "hybrid_selection" / "9月预测对照_分.csv"
V1 = ROOT / "Submissions" / "v1_主模型（4周均值）_112.0948.csv"
V6 = ROOT / "Submissions" / "v6_申购人均中位数_固定余额赎回_109.3651.csv"
V7 = ROOT / "Submissions" / "v7_仅申购人均中位数.csv"
V8 = ROOT / "Submissions" / "v8_仅固定余额赎回.csv"


def read_submission(path):
    frame = pd.read_csv(path, header=None, names=["date", "purchase", "redeem"], dtype="int64")
    if len(frame) != 30 or frame.date.tolist() != [int(x) for x in
            pd.date_range("2014-09-01", periods=30).strftime("%Y%m%d")]:
        raise ValueError(f"Invalid submission dates: {path}")
    if (frame[["purchase", "redeem"]] <= 0).any().any():
        raise ValueError(f"Nonpositive amount: {path}")
    return frame


def main():
    predictions = pd.read_csv(PREDICTIONS, parse_dates=["日期"])
    v1, v6 = read_submission(V1), read_submission(V6)
    dates = predictions["日期"].dt.strftime("%Y%m%d").astype("int64")
    if not dates.equals(v1.date) or not dates.equals(v6.date):
        raise ValueError("Dates differ between model files")
    expected = {
        "v1申购_分": v1.purchase,
        "v1赎回_分": v1.redeem,
        "候选申购_分": v6.purchase,
        "候选赎回_分": v6.redeem,
    }
    for name, archived in expected.items():
        calculated = np.rint(predictions[name]).astype("int64")
        if not calculated.equals(archived):
            raise ValueError(f"Archived submission differs from {name}")
    v7 = pd.DataFrame({"date": v1.date, "purchase": v6.purchase, "redeem": v1.redeem})
    v8 = pd.DataFrame({"date": v1.date, "purchase": v1.purchase, "redeem": v6.redeem})
    for path, frame in ((V7, v7), (V8, v8)):
        frame.to_csv(path, index=False, header=False)
        if not read_submission(path).equals(frame):
            raise ValueError(f"Written submission differs: {path}")
    assert v7.redeem.equals(v1.redeem) and v7.purchase.equals(v6.purchase)
    assert v8.purchase.equals(v1.purchase) and v8.redeem.equals(v6.redeem)
    print(f"v7: {V7.name}, only purchase changed on {(v7.purchase != v1.purchase).sum()} dates")
    print(f"v8: {V8.name}, only redeem changed on {(v8.redeem != v1.redeem).sum()} dates")


if __name__ == "__main__":
    main()
