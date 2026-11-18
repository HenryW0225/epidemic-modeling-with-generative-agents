# Results

Written by `src/summarize.py` from the result files; `results/run_all.log` records when they were made, the code version and the checksums of the inputs.

Infections per week = reported cases (NYT) / detection rate (CDC Michigan serosurvey). Every model is fitted to the 9 weeks before Michigan's Nov 18, 2020 order (reported Sep 16 - Nov 17) and forecasts the 5 weeks after (Nov 18 - Dec 22). The agent model's forecast is the mean of its runs (100 per version, paired by seed; runs whose outbreak died out before the last fitted week are dropped).

## Forecast error (RMSE, infections per week)

| model | Sanilac, 9 fitted weeks | Sanilac, 5 predicted weeks | Huron, 9 fitted weeks | Huron, 5 predicted weeks |
|---|---|---|---|---|
| agent model, Nov 18 schedules | 77 | 261 | 77 | 234 |
| agent model, fall schedules throughout | 77 | 286 | 77 | 200 |
| SEIR | 68 | 406 | 66 | 252 |
| XGBoost | - | 158 | - | 258 |
| reference: SEIR told the order (18% cut) | 68 | 203 | 66 | 180 |

## From the data, fitted, and the order's effect

| | Sanilac | Huron |
|---|---|---|
| from the data, both models: share already immune | 0.99% | 1.98% |
| from the data, both models: infected at the start | 36 | 36 |
| SEIR, fitted: transmission rate per day (R0) | 0.2186 (1.45) | 0.2158 (1.46) |
| agent model, fitted: multiplier on every place's risk | 1.0000 | 1.1892 |
| agent model: runs kept (outbreak still going in the last fitted week) | 100 of 100 | 100 of 100 |
| effect of the order on infections over the 5 predicted weeks: agent model, Nov 18 schedules | -34.0% (lower in 100% of the kept runs) | -33.2% (lower in 100% of the kept runs) |
| the same for SEIR told an 18% cut in transmission | -29.1% | -28.2% |
| XGBoost: tree depth, trees (chosen by validation) | 4, 100 | 4, 100 |

## Weekly infections: real and forecast

Sanilac (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 8 | 15 | 12 | 26 | 81 | 222 | 391 | 351 | 562 | 731 | 787 | 398 | 329 |
| agent model, Nov 18 schedules | 38 | 51 | 76 | 104 | 130 | 164 | 202 | 252 | 312 | 386 | 374 | 363 | 370 | 370 |
| agent model, fall schedules throughout | 38 | 51 | 76 | 104 | 130 | 164 | 202 | 252 | 312 | 386 | 463 | 555 | 663 | 758 |
| SEIR | 41 | 54 | 71 | 95 | 125 | 165 | 217 | 283 | 366 | 469 | 593 | 737 | 898 | 1067 |
| XGBoost |  |  |  |  |  |  |  |  |  | 482 | 599 | 471 | 399 | 365 |
| SEIR told the order | 41 | 54 | 71 | 95 | 125 | 165 | 217 | 283 | 366 | 469 | 523 | 533 | 561 | 583 |

Huron (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 19 | 15 | 37 | 26 | 39 | 164 | 347 | 370 | 555 | 475 | 722 | 737 | 357 |
| agent model, Nov 18 schedules | 40 | 55 | 82 | 112 | 144 | 176 | 220 | 274 | 335 | 405 | 396 | 381 | 377 | 371 |
| agent model, fall schedules throughout | 40 | 55 | 82 | 112 | 144 | 176 | 220 | 274 | 335 | 405 | 490 | 580 | 668 | 747 |
| SEIR | 40 | 52 | 69 | 91 | 120 | 157 | 204 | 263 | 337 | 426 | 530 | 647 | 772 | 896 |
| XGBoost |  |  |  |  |  |  |  |  |  | 496 | 458 | 324 | 357 | 196 |
| SEIR told the order | 40 | 52 | 69 | 91 | 120 | 157 | 204 | 263 | 337 | 426 | 468 | 470 | 487 | 497 |

## Inside the agent model (no change unless stated; `diagnose.txt` has the full tables)

- Sanilac, where infections happen: gathering 65.8%, home 23.4%, shop 5.3%, work 2.4%, school 1.3%, healthcare 0.8%, care home 0.5%, car 0.2%, church 0.1%
- Sanilac, hours per day, healthy residents, fall 2020 -> after the order (school: high school and college students get their weekday without school): work 2.51 -> 2.49 (-1%), school 0.99 -> 0.69 (-30%), shops and errands 0.34 -> 0.33 (-3%), out with others 0.88 -> 0.55 (-37%)
- Huron, where infections happen: gathering 66.2%, home 22.2%, shop 5.7%, work 2.8%, school 1.3%, healthcare 0.9%, care home 0.6%, car 0.2%, church 0.1%
- Huron, hours per day, healthy residents, fall 2020 -> after the order (school: high school and college students get their weekday without school): work 2.47 -> 2.45 (-1%), school 0.86 -> 0.59 (-32%), shops and errands 0.34 -> 0.33 (-3%), out with others 0.89 -> 0.56 (-37%)

## Checks

Each check changes one thing and keeps everything else as in the main run.

### Who and how many are infected at the start (only the multiplier refitted) (`src/check_start.py`)

```
Sanilac: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       1.410     58                  1249               544        -36.2%     68
start 4                           4       1.331     53                   997               413        -35.8%     74
start 8                           8       1.256     56                   863               336        -36.1%     93
start 16                         16       1.155     60                   565               219        -35.3%    100
start 32                         32       1.029     72                   307               234        -34.2%    100
from the data (main run)         36       1.000     77                   286               261        -34.0%    100
start 64                         64       0.917     94                   271               327        -32.2%    100
young adults (20-29)             36       1.000     82                   288               233        -33.0%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3045     66                  2295
start 4                           4      0.2833     59                  1705
start 8                           8      0.2626     54                  1196
start 16                         16      0.2422     55                   775
start 32                         32      0.2220     65                   450
from the data (main run)         36      0.2186     68                   406
start 64                         64      0.2016     86                   266
```

```
Huron: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       1.583     42                   693               231        -36.4%     56
start 4                           4       1.583     42                   658               224        -34.8%     87
start 8                           8       1.494     47                   625               200        -35.5%     95
start 16                         16       1.331     56                   321               171        -34.9%     98
start 32                         32       1.189     72                   196               260        -33.6%    100
from the data (main run)         36       1.189     77                   200               234        -33.2%    100
start 64                         64       1.060     95                   247               349        -33.0%    100
young adults (20-29)             36       1.155     82                   191               267        -32.8%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3028     46                  1814
start 4                           4      0.2814     42                  1334
start 8                           8      0.2604     42                   910
start 16                         16      0.2398     48                   552
start 32                         32      0.2193     63                   284
from the data (main run)         36      0.2158     66                   252
start 64                         64      0.1986     85                   204
```

### SEIR with all four of its numbers fitted (`src/check_seir_params.py`)

```
Sanilac: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 6.6 days): fit 67.5, forecast 406
Sanilac: SEIR, all four fitted: fit 52.2 (23% better), latent 1.0 d, infectious 2.0 d, start 4.0, R0 1.21, forecast 620   <- periods at the edge of the allowed range
```

```
Huron: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 6.8 days): fit 66.1, forecast 252
Huron: SEIR, all four fitted: fit 40.3 (39% better), latent 1.0 d, infectious 2.0 d, start 2.1, R0 1.26, forecast 586   <- periods at the edge of the allowed range
```

### Separate risks for homes and for everywhere else (`src/check_place_split.py`)

```
Sanilac: fit error on the 9 weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5      189    176    116    399   2513
  0.71      187    171     98    537   2720
   1.0      185    165     77    766   3009
  1.41      180    148     94   1052   3265
   2.0      171    123    209   1501   3590
best fit 77; splits within 25% of it:
   homes x1.0, everywhere else x1.0: fit 77, forecast with the Nov 18 schedules 261
   homes x1.41, everywhere else x1.0: fit 94, forecast with the Nov 18 schedules 183
```

```
Huron: fit error on the 9 weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1.1892); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5      175    164    100    471   2160
  0.71      174    159     83    623   2295
   1.0      171    150     77    779   2471
  1.41      168    134    125   1038   2654
   2.0      161    115    219   1359   2862
best fit 77; splits within 25% of it:
   homes x1.0, everywhere else x1.0: fit 77, forecast with the Nov 18 schedules 234
   homes x0.71, everywhere else x1.0: fit 83, forecast with the Nov 18 schedules 347
```

### Each place's attack rate at the fitted multiplier (`src/check_sar.py`)

```
Sanilac: SAR of each place at the fitted multiplier 1
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    21.1%   inside
work             1.9% (0.0%-3.9%)        1.9%     1.9%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     3.6%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     5.9%   inside
shop             1.2% (0.3%-2.1%)        1.2%     1.2%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.2%   inside
car              5.0% (0.3%-9.8%)        5.0%     5.0%   inside
school           0.7% (0.3%-1.6%)        0.7%     0.7%   inside
```

```
Huron: SAR of each place at the fitted multiplier 1.1892
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    23.9%   inside
work             1.9% (0.0%-3.9%)        1.9%     2.3%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     4.3%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     6.9%   inside
shop             1.2% (0.3%-2.1%)        1.2%     1.4%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.4%   inside
car              5.0% (0.3%-9.8%)        5.0%     5.7%   inside
school           0.7% (0.3%-1.6%)        0.7%     0.8%   inside
```

### Fitting on a log scale instead of least squares on weekly infections (`src/check_fit_scale.py`)

```
Sanilac: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.2186    68       406
least squares   SEIR told the order       0.2186    68       203
least squares   agent model               1.0000    77       286               261        -34.0%   100
log scale       SEIR                      0.1962   118       369
log scale       SEIR told the order       0.1962   118       410
log scale       agent model               0.8909   123       405               451        -31.2%   100
```

```
Huron: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.2158    66       252
least squares   SEIR told the order       0.2158    66       180
least squares   agent model               1.1892    77       200               234        -33.2%   100
log scale       SEIR                      0.1949   107       352
log scale       SEIR told the order       0.1949   107       410
log scale       agent model               1.0000   121       437               485        -32.1%   100
```

