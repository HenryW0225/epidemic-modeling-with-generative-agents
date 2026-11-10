# Results

Written by `src/summarize.py` from the result files; `results/run_all.log` records when they were made, the code version and the checksums of the inputs.

Infections per week = reported cases (NYT) / detection rate (CDC Michigan serosurvey). Every model is fitted to the 9 weeks before Michigan's Nov 18, 2020 order (reported Sep 16 - Nov 17) and forecasts the 5 weeks after (Nov 18 - Dec 22). The agent model's forecast is the mean of its runs (100 per version, paired by seed; runs whose outbreak died out before the last fitted week are dropped).

## Forecast error (RMSE, infections per week)

| model | Sanilac, 9 fitted weeks | Sanilac, 5 predicted weeks | Huron, 9 fitted weeks | Huron, 5 predicted weeks |
|---|---|---|---|---|
| SEIR | 70 | 371 | 69 | 224 |
| XGBoost | - | 234 | - | 316 |
| agent model, no change | 65 | 544 | 69 | 311 |
| agent model, Nov 18 schedules | 65 | 408 | 69 | 177 |
| reference: SEIR told the order (18% cut) | 70 | 197 | 69 | 198 |
| reference: flat line (last fitted week) | 267 | 276 | 287 | 247 |

## From the data, fitted, and the order's effect

| | Sanilac | Huron |
|---|---|---|
| from the data, both models: share already immune | 0.99% | 1.98% |
| from the data, both models: infected at the start | 36 | 36 |
| SEIR, fitted: transmission rate per day (R0) | 0.2444 (1.39) | 0.2451 (1.39) |
| agent model, fitted: multiplier on every place's risk | 1.2968 | 1.5376 |
| agent model: runs kept (outbreak still going in the last fitted week) | 100 of 100 | 100 of 100 |
| effect of the order on infections over the 5 predicted weeks: agent model, Nov 18 schedules | -12.6% (lower in 98% of the kept runs) | -17.4% (lower in 99% of the kept runs) |
| the same for SEIR told an 18% cut in transmission | -29.9% | -29.1% |
| XGBoost: tree depth, trees (chosen by validation) | 4, 100 | 4, 100 |

## Weekly infections: real and forecast

Sanilac (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 8 | 15 | 12 | 26 | 81 | 222 | 391 | 351 | 562 | 731 | 787 | 398 | 329 |
| SEIR | 44 | 57 | 75 | 98 | 129 | 168 | 218 | 282 | 361 | 458 | 572 | 704 | 848 | 996 |
| XGBoost |  |  |  |  |  |  |  |  |  | 422 | 482 | 357 | 315 | 301 |
| agent model | 29 | 37 | 58 | 86 | 122 | 170 | 242 | 335 | 444 | 581 | 729 | 1062 | 1147 | 1249 |
| agent model, Nov 18 schedules | 29 | 37 | 58 | 86 | 122 | 170 | 242 | 335 | 444 | 581 | 693 | 893 | 967 | 1034 |

Huron (weeks by the date cases were reported):

| week | 09-16 | 09-23 | 09-30 | 10-07 | 10-14 | 10-21 | 10-28 | 11-04 | 11-11 | 11-18 | 11-25 | 12-02 | 12-09 | 12-16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| real | 36 | 19 | 15 | 37 | 26 | 39 | 164 | 347 | 370 | 555 | 475 | 722 | 737 | 357 |
| SEIR | 43 | 56 | 73 | 95 | 124 | 160 | 206 | 262 | 331 | 413 | 507 | 611 | 719 | 823 |
| XGBoost |  |  |  |  |  |  |  |  |  | 434 | 368 | 245 | 282 | 162 |
| agent model | 35 | 46 | 70 | 95 | 129 | 173 | 228 | 304 | 400 | 498 | 608 | 862 | 922 | 997 |
| agent model, Nov 18 schedules | 35 | 46 | 70 | 95 | 129 | 173 | 228 | 304 | 400 | 498 | 566 | 694 | 717 | 737 |

## Inside the agent model (no change unless stated; `diagnose.txt` has the full tables)

- Sanilac, where infections happen: gathering 32.0%, home 30.2%, shop 30.2%, work 2.0%, church 1.9%, school 1.7%, care home 1.0%, healthcare 0.6%, car 0.5%
- Sanilac, what the AI agents changed (hours per day, healthy residents): work 2.54 -> 2.58 (+1%), school 0.89 -> 0.64 (-28%), shops and errands 0.35 -> 0.38 (+7%), out with others 0.24 -> 0.21 (-16%)
- Huron, where infections happen: gathering 35.3%, home 32.6%, shop 23.5%, work 2.4%, school 1.9%, care home 1.6%, church 1.6%, healthcare 0.7%, car 0.3%
- Huron, what the AI agents changed (hours per day, healthy residents): work 2.55 -> 2.58 (+1%), school 0.88 -> 0.63 (-28%), shops and errands 0.35 -> 0.38 (+9%), out with others 0.28 -> 0.21 (-24%)

## Checks

Each check changes one thing and keeps everything else as in the main run.

### Who and how many are infected at the start (only the multiplier refitted) (`src/check_start.py`)

```
Sanilac: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       1.677     60                  1121               908        -11.8%     51
start 4                           4       1.677     80                  1366              1100        -12.6%     78
start 8                           8       1.538     63                  1097               868        -12.8%     91
start 16                         16       1.410     52                   673               510        -13.0%     98
start 32                         32       1.297     60                   495               373        -12.4%    100
from the data (main run)         36       1.297     65                   544               408        -12.6%    100
start 64                         64       1.189     78                   331               244        -13.5%    100
young adults (20-29)             36       1.189     69                   300               254        -13.1%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3342     65                  2194
start 4                           4      0.3121     58                  1621
start 8                           8      0.2905     54                  1127
start 16                         16      0.2692     55                   721
start 32                         32      0.2480     67                   411
from the data (main run)         36      0.2444     70                   371
start 64                         64      0.2265     89                   257
```

```
Huron: number infected at the start (main run: 36, from the data); only the transmission level refitted
agent model                   start  multiplier    fit   forecast, no change  forecast, Nov 18  order effect   runs
start 2                           2       2.000     64                   696               441        -19.2%     62
start 4                           4       2.000     49                   981               677        -17.6%     78
start 8                           8       1.834     45                   600               368        -18.6%     92
start 16                         16       1.677     49                   431               254        -18.0%    100
start 32                         32       1.538     63                   289               167        -17.6%    100
from the data (main run)         36       1.538     69                   311               177        -17.4%    100
start 64                         64       1.410     85                   173               165        -17.4%    100
young adults (20-29)             36       1.538     73                   316               176        -17.3%    100

SEIR                          start    rate/day    fit              forecast
start 2                           2      0.3365     45                  1712
start 4                           4      0.3141     42                  1248
start 8                           8      0.2921     42                   839
start 16                         16      0.2704     50                   496
start 32                         32      0.2488     65                   250
from the data (main run)         36      0.2451     69                   224
start 64                         64      0.2267     89                   216
```

### SEIR with all four of its numbers fitted (`src/check_seir_params.py`)

```
Sanilac: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 5.7 days): fit 69.5, forecast 371
Sanilac: SEIR, all four fitted: fit 52.2 (25% better), latent 1.0 d, infectious 2.0 d, start 4.0, R0 1.21, forecast 620   <- periods at the edge of the allowed range
```

```
Huron: SEIR, one number fitted (start 36 from the data, periods fixed at 3 and 5.7 days): fit 68.8, forecast 224
Huron: SEIR, all four fitted: fit 40.3 (41% better), latent 1.0 d, infectious 2.0 d, start 2.1, R0 1.26, forecast 586   <- periods at the edge of the allowed range
```

### Separate risks for homes and for everywhere else (`src/check_place_split.py`)

```
Sanilac: fit error on the 9 weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1.2968); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5      187    177    103    411   2040
  0.71      187    167     73    637   2355
   1.0      182    154     65    908   2686
  1.41      174    129    174   1292   3051
   2.0      165     92    380   1857   3455
best fit 65; splits within 25% of it:
   homes x1.0, everywhere else x1.0: fit 65, forecast with the Nov 18 schedules 408
   homes x0.71, everywhere else x1.0: fit 73, forecast with the Nov 18 schedules 256
```

```
Huron: fit error on the 9 weeks; rows: homes, columns: everywhere else (times the fitted multiplier 1.5376); start 36; the middle point is the main fit
            0.5   0.71    1.0   1.41    2.0
   0.5      173    164    102    304   1613
  0.71      172    156     76    503   1856
   1.0      168    142     69    763   2143
  1.41      161    119    157   1121   2440
   2.0      147     84    343   1521   2757
best fit 69; splits within 25% of it:
   homes x1.0, everywhere else x1.0: fit 69, forecast with the Nov 18 schedules 177
   homes x0.71, everywhere else x1.0: fit 76, forecast with the Nov 18 schedules 233
   homes x2.0, everywhere else x0.71: fit 84, forecast with the Nov 18 schedules 273
```

### Each place's attack rate at the fitted multiplier (`src/check_sar.py`)

```
Sanilac: SAR of each place at the fitted multiplier 1.2968
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    25.3%   above
work             1.9% (0.0%-3.9%)        1.9%     2.4%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     4.6%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     7.5%   inside
shop             1.2% (0.3%-2.1%)        1.2%     1.5%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.6%   inside
car              5.0% (0.3%-9.8%)        5.0%     6.3%   inside
school           0.7% (0.3%-1.6%)        0.7%     0.9%   inside
```

```
Huron: SAR of each place at the fitted multiplier 1.5376
place           measured (95% range)  multiplier 1   fitted
home            21.1% (17.4%-24.8%)       21.1%    28.3%   above
work             1.9% (0.0%-3.9%)        1.9%     2.9%   inside
healthcare       3.6% (1.0%-6.9%)        3.6%     5.4%   inside
gathering        5.9% (3.8%-8.1%)        5.9%     8.7%   above
shop             1.2% (0.3%-2.1%)        1.2%     1.8%   inside
church           1.2% (0.3%-2.1%)        1.2%     1.8%   inside
car              5.0% (0.3%-9.8%)        5.0%     7.2%   inside
school           0.7% (0.3%-1.6%)        0.7%     1.1%   inside
```

### Fitting on a log scale instead of least squares on weekly infections (`src/check_fit_scale.py`)

```
Sanilac: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.2444    70       371
least squares   SEIR told the order       0.2444    70       197
least squares   agent model               1.2968    65       544               408        -12.6%   100
log scale       SEIR                      0.2204   119       379
log scale       SEIR told the order       0.2204   119       422
log scale       agent model               1.0905   121       363               380        -13.3%    99
```

```
Huron: fitting criterion (start 36 from the data; fit and forecast errors on the usual scale)
criterion       model                     fitted   fit  forecast  forecast, Nov 18  order effect  runs
least squares   SEIR                      0.2451    69       224
least squares   SEIR told the order       0.2451    69       198
least squares   agent model               1.5376    69       311               177        -17.4%   100
log scale       SEIR                      0.2223   110       368
log scale       SEIR told the order       0.2223   110       425
log scale       agent model               1.2930   118       382               418        -19.1%   100
```

