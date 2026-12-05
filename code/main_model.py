"""Current main submission: v9 RF purchase plus v1 user-detail redemption."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from compare_direct_random_forest import START, features
from fund_flow_model import ROOT, TOTALS, aggregate_users, forecast, reconcile


OUTPUT = ROOT / "Submissions" / "v9_仅原始随机森林申购.csv"
SCORED_ARCHIVE = ROOT / "Submissions" / "v9_仅原始随机森林申购_119.2319.csv"
DETAIL = ROOT / "Results" / "main_v9" / "9月预测明细.csv"
ORIGIN = pd.Timestamp("2014-08-31")


def predict(daily, origin):
    """Use only information available at origin for both forecast branches."""
    origin = pd.Timestamp(origin)
    training = daily.loc[START:origin]
    if len(training) < 30:
        raise ValueError("Insufficient RF training history")
    v1 = forecast(daily.loc[:origin], origin)
    x_train = features(training.index, "absolute")
    x_future = features(v1.index, "absolute")
    if list(x_train.columns) != list(x_future.columns):
        raise ValueError("RF feature schema mismatch")
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                               max_features=.8, random_state=2026, n_jobs=-1)
    rf.fit(x_train, training[TOTALS[0]])
    return pd.DataFrame({"日期": v1.index,
                         "v9申购_分": np.maximum(rf.predict(x_future), 0),
                         "v9赎回_分": v1.detail_redeem.to_numpy(),
                         "v1申购_分": v1.detail_purchase.to_numpy(),
                         "训练截至": origin})


def main():
    daily = aggregate_users()
    reconcile(daily)
    detail = predict(daily, ORIGIN)
    submission = pd.DataFrame({
        "report_date": detail["日期"].dt.strftime("%Y%m%d").astype("int64"),
        "purchase": np.rint(detail["v9申购_分"]).astype("int64"),
        "redeem": np.rint(detail["v9赎回_分"]).astype("int64"),
    })
    expected_dates = [int(x) for x in pd.date_range("2014-09-01", periods=30).strftime("%Y%m%d")]
    if submission.shape != (30, 3) or submission.report_date.tolist() != expected_dates:
        raise ValueError("Submission must have 30 September dates")
    if (submission[["purchase", "redeem"]] <= 0).any().any():
        raise ValueError("Amounts must be positive")
    if not SCORED_ARCHIVE.exists():
        raise FileNotFoundError(f"Scored v9 archive is required for verification: {SCORED_ARCHIVE}")
    archived = pd.read_csv(SCORED_ARCHIVE, header=None, names=submission.columns, dtype="int64")
    if not submission.equals(archived):
        raise ValueError("Rebuilt v9 differs from the already scored submission")
    if OUTPUT.exists():
        previous = pd.read_csv(OUTPUT, header=None, names=submission.columns, dtype="int64")
        if not submission.equals(previous):
            raise ValueError("Rebuilt v9 differs from the existing main output")
    DETAIL.parent.mkdir(parents=True, exist_ok=True)
    detail.to_csv(DETAIL, index=False, encoding="utf-8-sig")
    submission.to_csv(OUTPUT, index=False, header=False)
    print(f"Main model: v9, {len(submission)} rows, {OUTPUT}")


if __name__ == "__main__":
    main()
