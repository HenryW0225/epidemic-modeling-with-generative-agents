# Results

Written by `src/summarize.py` from the result files; `results/run_all.log` records when they were made, the code version and the checksums of the inputs.

Infections per week = reported cases (NYT) / detection rate (CDC Michigan serosurvey). Every model is fitted to the 7 weeks reported Sep 16 - Nov 3, 2020, and forecasts the 7 weeks Nov 4 - Dec 22; Michigan's order took effect on Nov 18, two weeks into the forecast. The agent model's forecast is the mean of its runs (100 per version, paired by seed; runs whose outbreak died out before the last fitted week are dropped).

## Forecast error (RMSE, infections per week)

| model | Sanilac, 7 fitted weeks | Sanilac, 7 predicted weeks | Huron, 7 fitted weeks | Huron, 7 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 51 | 308 | 36 | 355 |
| agent model, fall schedules throughout | 51 | 297 | 36 | 336 |
| SEIR | 52 | 279 | 38 | 358 |
| XGBoost | - | 429 | - | 422 |
| reference: SEIR told the order (18% cut) | 52 | 304 | 38 | 396 |

## From the data, fitted, and the order's effect

| | Sanilac | Huron |
|---|---|---|
| from the data, both models: share already immune | 0.99% | 1.98% |
| from the data, both models: infected at the start | 36 | 36 |
| SEIR, fitted: transmission rate per day (R0) | 0.2036 (1.35) | 0.1903 (1.29) |
| agent model, fitted: multiplier on every place's risk | 1.6291 | 1.5376 |
| agent model: runs kept (outbreak still going in the last fitted week) | 100 of 100 | 100 of 100 |
| effect of the order on infections over the 7 predicted weeks: agent model, Nov 18 schedules | -10.5% (lower in 91% of the kept runs) | -10.1% (lower in 86% of the kept runs) |
| the same for SEIR told an 18% cut in transmission | -24.0% | -22.2% |
| XGBoost: tree depth, trees (chosen by validation) | 3, 100 | 3, 100 |

## Weekly infections: real and forecast

Sanilac (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 8 | 15 | 12 | 26 | 81 | 222 | 391 | 351 | 562 | 731 | 787 | 398 | 329 |
| agent model, Nov 18 schedules | 40 | 43 | 51 | 65 | 81 | 101 | 126 | 157 | 191 | 229 | 263 | 290 | 313 | 336 |
| agent model, fall schedules throughout | 40 | 43 | 51 | 65 | 81 | 101 | 126 | 157 | 191 | 229 | 274 | 334 | 375 | 427 |
| SEIR | 37 | 46 | 58 | 72 | 90 | 112 | 138 | 171 | 210 | 257 | 313 | 377 | 450 | 531 |
| XGBoost |  |  |  |  |  |  |  | 185 | 148 | 120 | 108 | 109 | 84 | 71 |
| SEIR told the order | 37 | 46 | 58 | 72 | 90 | 112 | 138 | 171 | 210 | 257 | 276 | 273 | 281 | 287 |

Huron (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 19 | 15 | 37 | 26 | 39 | 164 | 347 | 370 | 555 | 475 | 722 | 737 | 357 |
| agent model, Nov 18 schedules | 33 | 34 | 41 | 52 | 64 | 77 | 95 | 117 | 140 | 168 | 192 | 206 | 222 | 238 |
| agent model, fall schedules throughout | 33 | 34 | 41 | 52 | 64 | 77 | 95 | 117 | 140 | 168 | 202 | 240 | 266 | 295 |
| SEIR | 34 | 40 | 48 | 57 | 67 | 80 | 94 | 111 | 130 | 151 | 176 | 203 | 234 | 266 |
| XGBoost |  |  |  |  |  |  |  | 105 | 167 | 139 | 123 | 116 | 100 | 79 |
| SEIR told the order | 34 | 40 | 48 | 57 | 67 | 80 | 94 | 111 | 130 | 151 | 156 | 148 | 147 | 146 |

## Inside the agent model (no change unless stated; `diagnose.txt` has the full tables)

- Sanilac, where infections happen: gathering 35.8%, home 29.0%, store 10.5%, work 7.6%, healthcare 4.0%, care home 4.0%, restaurant 3.2%, school 2.1%, recreation 1.8%, car 1.7%, church 0.3%
- Sanilac, hours per day, healthy residents, fall 2020 -> after the order (school: high school and college students get their weekday without school): work 2.55 -> 2.50 (-2%), school 0.91 -> 0.56 (-39%), stores and errands 0.40 -> 0.43 (+8%), doctor 0.00 -> 0.00 (+2%), eating out 0.25 -> 0.16 (-37%), visits 0.86 -> 0.71 (-17%), gatherings 0.28 -> 0.18 (-37%), church 0.03 -> 0.03 (-1%), recreation 0.14 -> 0.08 (-41%)
- Huron, where infections happen: gathering 34.8%, home 25.5%, store 18.3%, work 7.2%, healthcare 3.6%, care home 3.2%, restaurant 3.0%, recreation 1.6%, school 1.5%, car 1.1%, church 0.3%
- Huron, hours per day, healthy residents, fall 2020 -> after the order (school: high school and college students get their weekday without school): work 2.51 -> 2.45 (-2%), school 0.78 -> 0.48 (-39%), stores and errands 0.40 -> 0.43 (+9%), doctor 0.00 -> 0.00 (-11%), eating out 0.25 -> 0.17 (-34%), visits 0.84 -> 0.70 (-17%), gatherings 0.28 -> 0.17 (-38%), church 0.03 -> 0.03 (-0%), recreation 0.13 -> 0.08 (-41%)

## Stability

The whole fit and forecast repeated: with seeds 100-199 (other starting infections, coworkers, classmates, friends and the places picked each day; `run_experiment_seeds100.npz`), and with the second draw of the schedules (the same prompts, other sampling seeds; its own place risks, `risk_values_d2.json`; `run_experiment_d2.npz`).

| | Sanilac: main run | Sanilac: seeds 100-199 | Sanilac: draw 2 | Huron: main run | Huron: seeds 100-199 | Huron: draw 2 |
|---|---|---|---|---|---|---|
| agent model, fitted: multiplier | 1.6291 | 1.6291 | 1.5827 | 1.5376 | 1.5376 | 1.5827 |
| runs kept | 100 of 100 | 100 of 100 | 100 of 100 | 100 of 100 | 100 of 100 | 100 of 100 |
| RMSE, 7 fitted weeks | 51 | 52 | 51 | 36 | 36 | 37 |
| RMSE, 7 predicted weeks: Nov 18 schedules | 308 | 319 | 330 | 355 | 365 | 373 |
| RMSE, 7 predicted weeks: fall schedules throughout | 297 | 306 | 317 | 336 | 349 | 357 |
| effect of the order on infections over the 7 predicted weeks | -10.5% | -11.8% | -10.4% | -10.1% | -9.0% | -9.2% |

- Sanilac, each place's risk per day together (draw 1, `calibrate_risk.py`): home 0.3837, care home 0.3837, work 0.2273, healthcare 4.341, school 0.4818, store 1.965, restaurant 1.744, gathering 1.68, church 1.654, recreation 2.138, car 2.862
- Sanilac, each place's risk per day together (draw 2, `calibrate_risk.py`): home 0.3777, care home 0.3777, work 0.2212, healthcare 4.574, school 0.463, store 1.994, restaurant 1.747, gathering 1.678, church 1.657, recreation 2.146, car 3.029
- Huron, each place's risk per day together (draw 1, `calibrate_risk.py`): home 0.3188, care home 0.3188, work 0.2272, healthcare 3.374, school 0.421, store 3.269, restaurant 1.762, gathering 1.619, church 1.503, recreation 2.046, car 2.093
- Huron, each place's risk per day together (draw 2, `calibrate_risk.py`): home 0.3255, care home 0.3255, work 0.2262, healthcare 2.966, school 0.4295, store 3.055, restaurant 1.756, gathering 1.635, church 1.591, recreation 2.035, car 1.799

## Checks

Each check changes one thing and keeps everything else as in the main run.

### Who and how many are infected at the start (only the multiplier refitted) (`src/check_start.py`)

```
Sanilac: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       2.671     22                  1525              1188        -13.9%     69
start 4                           4       2.378     29                  1096               817        -14.4%     90
start 8                           8       2.119     33                   575               404        -13.8%     99
start 16                         16       1.943     41                   377               268        -12.8%    100
start 32                         32       1.726     49                   252               242        -12.5%    100
from the data (main run)         36       1.629     51                   297               308        -10.5%    100
start 64                         64       1.451     61                   362               372         -8.0%    100
young adults (20-29)             36       1.538     53                   333               348        -10.4%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3211     21                  2859
start 4                           4      0.2922     26                  1918
start 8                           8      0.2640     32                  1077
start 16                         16      0.2363     40                   481
start 32                         32      0.2084     50                   270
from the data (main run)         36      0.2036     52                   279
start 64                         64      0.1792     63                   381
```

```
Huron: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       2.378     24                   662               502        -11.4%     73
start 4                           4       2.245     25                   505               369        -12.3%     90
start 8                           8       2.000     27                   276               203        -11.4%     96
start 16                         16       1.834     30                   211               196        -11.4%     99
start 32                         32       1.583     35                   287               306         -9.1%    100
from the data (main run)         36       1.538     36                   336               355        -10.1%    100
start 64                         64       1.370     42                   409               419         -7.7%    100
young adults (20-29)             36       1.494     37                   368               383         -9.1%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3064     23                  1682
start 4                           4      0.2779     24                   993
start 8                           8      0.2501     27                   461
start 16                         16      0.2227     31                   235
start 32                         32      0.1951     37                   336
from the data (main run)         36      0.1903     38                   358
start 64                         64      0.1657     46                   446
```

### SEIR with all four of its numbers fitted (`src/check_seir_params.py`)

```
Sanilac: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 6.6 days): fit 52.0, forecast 279
Sanilac: SEIR, all four fitted: fit 14.4 (72% better), latent 7.0 d, infectious 14.0 d, start 0.2, R0 6.03, forecast 5884   <- periods at the edge of the allowed range
```

```
Huron: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 6.8 days): fit 38.1, forecast 358
Huron: SEIR, all four fitted: fit 20.8 (45% better), latent 7.0 d, infectious 14.0 d, start 0.2, R0 5.97, forecast 4321   <- periods at the edge of the allowed range
```

### Separate risks for homes and for everywhere else (`src/check_place_split.py`)

```
Sanilac: fit error on the 7 fitted weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1.6291); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5       87     82     63    126   1031
  0.71       86     79     55    160   1268
   1.0       84     73     51    254   1496
  1.41       81     66     60    365   1854
   2.0       76     60    102    529   2383
best fit 51; splits within 25% of it:
   homes x1.0, everywhere else x1.0: fit 51, forecast with the Nov 18 schedules 308
   homes x0.71, everywhere else x1.0: fit 55, forecast with the Nov 18 schedules 381
   homes x2.0, everywhere else x0.71: fit 60, forecast with the Nov 18 schedules 423
   homes x1.41, everywhere else x1.0: fit 60, forecast with the Nov 18 schedules 205
   homes x0.5, everywhere else x1.0: fit 63, forecast with the Nov 18 schedules 435
```

```
Huron: fit error on the 7 fitted weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1.5376); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5       64     60     43    100    934
  0.71       63     58     39    136   1038
   1.0       61     55     36    189   1229
  1.41       58     50     41    268   1520
   2.0       55     44     60    384   1796
best fit 36; splits within 25% of it:
   homes x1.0, everywhere else x1.0: fit 36, forecast with the Nov 18 schedules 355
   homes x0.71, everywhere else x1.0: fit 39, forecast with the Nov 18 schedules 417
   homes x1.41, everywhere else x1.0: fit 41, forecast with the Nov 18 schedules 265
   homes x0.5, everywhere else x1.0: fit 43, forecast with the Nov 18 schedules 450
   homes x2.0, everywhere else x0.71: fit 44, forecast with the Nov 18 schedules 474
```

### Each place's attack rate at the fitted multiplier (`src/check_sar.py`)

```
Sanilac: SAR of each place at the fitted multiplier 1.6291
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    29.3%   above
work             1.9% (0.0%-3.9%)        1.9%     3.1%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     5.3%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     9.2%   above
restaurant       1.2% (0.3%-2.1%)        1.2%     1.9%   inside
store            1.2% (0.3%-2.1%)        1.2%     1.9%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.9%   inside
recreation       1.2% (0.3%-2.1%)        1.2%     1.9%   inside
car              5.0% (0.3%-9.8%)        5.0%     7.5%   inside
school           0.7% (0.3%-1.6%)        0.7%     1.1%   inside
```

```
Huron: SAR of each place at the fitted multiplier 1.5376
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    28.4%   above
work             1.9% (0.0%-3.9%)        1.9%     2.9%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     5.1%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     8.7%   above
restaurant       1.2% (0.3%-2.1%)        1.2%     1.8%   inside
store            1.2% (0.3%-2.1%)        1.2%     1.8%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.8%   inside
recreation       1.2% (0.3%-2.1%)        1.2%     1.8%   inside
car              5.0% (0.3%-9.8%)        5.0%     7.3%   inside
school           0.7% (0.3%-1.6%)        0.7%     1.1%   inside
```

### Fitting on a log scale instead of least squares on weekly infections (`src/check_fit_scale.py`)

```
Sanilac: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.2036    52       279
least squares   SEIR told the order       0.2036    52       304
least squares   agent model               1.6291    51       297               308        -10.5%   100
log scale       SEIR                      0.1733    68       466
log scale       SEIR told the order       0.1733    68       479
log scale       agent model               1.3309    70       479               482         -7.4%   100
```

```
Huron: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.1903    38       358
least squares   SEIR told the order       0.1903    38       396
least squares   agent model               1.5376    36       336               355        -10.1%   100
log scale       SEIR                      0.1723    44       460
log scale       SEIR told the order       0.1723    44       475
log scale       agent model               1.4513    40       412               423         -8.7%   100
```

