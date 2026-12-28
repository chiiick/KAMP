# Manufacturing Electricity Demand Forecasting

## Overview

A day-ahead forecasting pipeline that uses observations through 23:00
to predict the next day's 24 hourly power values and flag peak days.

## Contributions

In a two-person competition team, I worked on aligning time-stamped
electricity and production records and accounting for idle load. The
final model combines operating-state projection, a stable-week baseline
blend, and a recent-error correction. The implementation includes a
prior-week baseline and a LightGBM residual model for comparison.

## Results

The submitted pipeline was rerun from the original inputs. Over 45
days and 1,080 hourly targets (August 1 to September 14, 2021), MAE fell
from **31.521** for the prior-week baseline to **6.908** in the source
data's power units. Using the January–July hourly 95th-percentile
threshold, it detected **19 of 21** peak days, with six false alarms
and a peak-day F1 of **0.826**.

![Observed and predicted mean power by week](assets/observed-vs-predicted.png)

Both series use the observed 45-day mean as the index baseline (100).
The last bin covers three days.

## Getting Started

Use Python 3.12 and obtain the competition's Task 5 resource optimization
CSV through an authorized source. Keep the original column headers
expected by [the loader](src/data.py).

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
# Place the authorized CSV at data/okm_augumented_2021.csv
python -m unittest discover -s tests
python run_all.py
python forecast.py --date 2021-09-15
```

For a different input location, pass `--data /path/to/file.csv` to
`forecast.py`. The full evaluation script uses the default path and
writes its outputs to `outputs/`.

## Limitations

The 45-day period was revisited during development. These results
describe a retrospective comparison on that period. The model does
not require advance knowledge of next-day production. The original
industrial records are distributed separately under their own terms.
