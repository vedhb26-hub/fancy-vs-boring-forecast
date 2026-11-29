# When does a fancy forecast lose to a boring one?

A small study on M5 grocery sales data. It follows my [small-shop-forecast](https://github.com/vedhb26-hub/small-shop-forecast) project, where the boring moving average beat the fancy model on one score and lost on another. Here I try to find out why.

## The question

In the first project, the moving average had a better RMSSE than the LightGBM model. But LightGBM had a better WAPE. So who is actually better? This study checks if that split is real or just luck, and where it comes from.

## What I did

- Data: M5 Forecasting, store CA_1, 400 items.
- Models: seasonal naive, moving average, and one global LightGBM model.
- I changed how much history the shop has: 28, 56, 84 or 365 days.
- I scored three different 28-day forecast windows, not just one.
- I split items into three groups by how much they sell (low, mid, high) and by how many zero-sales days they have (smooth, mid, intermittent).
- I kept the error of every single item, and used a paired bootstrap (500 resamples) on the per-item RMSSE differences to see if the gaps are bigger than luck.

## What I found

![plot](plot.svg)

1. The split is real. The moving average wins on RMSSE at every history length (for example 0.807 vs 0.865 with 365 days). LightGBM wins on WAPE at every history length (about 0.73 vs 0.79).
2. In every volume group and every zero-sales group, the moving average has the better RMSSE. The one close call is high-volume items with 56 days of history, where the gap is about zero.
3. Why they disagree: WAPE adds up all the error and divides by all the sales, so the high-volume items count the most. RMSSE gives every item the same vote, and most items sell little or have lots of zero days. For those items the simple average is the safer guess.
4. The moving average is worst on WAPE for low-volume items (1.31 vs 1.00 for LightGBM), but even there it still wins on RMSSE. So the score you pick really changes the winner.

## One thing that looks odd

The WAPE lines for the moving average and seasonal naive are flat. That is on purpose: they only look at the last few weeks, so extra history does not change them.

## Limits

It is 400 items from one store, three forecast windows, one dataset. I would not claim this holds everywhere. It is a student study, and I want to check it on more stores next.

## Files

- `run_study.py` runs the models for one forecast window. `analyze.py` makes the tables. `plot.py` makes the plot.
- `data.py`, `models.py`, `features.py`, `evaluate.py` are shared with the first project.
- `results/` has the per-item errors and `segments.csv` with the group results.
- Get the M5 files from Hugging Face (`denephew/M5_Forecasting`) and put them in `data/`.
