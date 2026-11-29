"""R3 study: when does a fancy forecast lose to a boring one?

Same data and models as the small-shop-forecast repo (400 M5 items, store CA_1).
We change three things: how much history the shop has (28/56/84/365 days),
how many sales the item has (low/mid/high volume) and how many zero-sales days
it has (few/some/many). We score three forecast windows, not one, and keep the
error of every item so we can check if the gaps are real or just luck.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_m5, load_prices
from evaluate import rmsse
from models import GlobalLGBM, MovingAverage, SeasonalNaive

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
HISTORIES = [28, 56, 84, 365]
HORIZON = 28
BACKS = [int(sys.argv[1])] if len(sys.argv) > 1 else [0, 28, 56]


def add_prices(long, prices):
    out = long.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
    out["sell_price"] = out.groupby("item_id", observed=True)["sell_price"].ffill().bfill()
    return out


def per_item(test, preds, train):
    df = test.merge(preds, on=["item_id", "day_idx"], how="left")
    df["yhat"] = df["yhat"].fillna(0)
    rows = []
    for item, g in df.groupby("item_id", observed=True):
        tr = train.loc[train["item_id"] == item, "sales"]
        rows.append({"item_id": item,
                     "abs_err": float(np.abs(g["sales"] - g["yhat"]).sum()),
                     "sales_sum": float(g["sales"].sum()),
                     "rmsse": rmsse(g["sales"], g["yhat"], tr)})
    return pd.DataFrame(rows)


def main():
    long, _ = load_m5("CA_1")
    prices = load_prices("CA_1", items=set(long["item_id"].unique()))
    long = add_prices(long, prices)
    long["item_id"] = long["item_id"].astype(str)
    t_max = long["day_idx"].max()
    rows = []
    import warnings; warnings.filterwarnings("ignore")
    for back in BACKS:
        end = t_max - back
        train_full = long[long["day_idx"] <= end - HORIZON]
        test = long[(long["day_idx"] > end - HORIZON) & (long["day_idx"] <= end)]
        start_day = test["day_idx"].min()
        future_cal = (test[["day_idx", "date", "weekday", "month", "dow", "has_event",
                            "snap_CA", "wm_yr_wk"]].drop_duplicates("day_idx").sort_values("day_idx"))
        for h in HISTORIES:
            t0 = time.time()
            train = train_full[train_full["day_idx"] > train_full["day_idx"].max() - h].copy()
            items = sorted(train["item_id"].unique())
            g = train.groupby("item_id")["sales"]
            info = pd.DataFrame({"mean_sales": g.mean(), "zero_rate": g.apply(lambda s: (s == 0).mean())}).reset_index()
            res = {}
            res["seasonal_naive"] = SeasonalNaive().fit(train).predict(HORIZON, items, start_day)
            res["moving_avg"] = MovingAverage().fit(train).predict(HORIZON, items, start_day)
            res["global_lgbm"] = GlobalLGBM().fit(train).predict(HORIZON, items, start_day, train, future_cal)
            for name, preds in res.items():
                d = per_item(test, preds, train)
                d["model"], d["history"], d["back"] = name, h, back
                rows.append(d.merge(info, on="item_id"))
            pd.concat(rows).to_csv(OUT / f"per_item_back{BACKS[0]}.csv", index=False)
            print(f"back={back} hist={h} done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
