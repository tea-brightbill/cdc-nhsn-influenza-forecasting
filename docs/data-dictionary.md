# Data dictionary

| File | Field | Definition |
|---|---|---|
| data/synthetic_weekly.csv | jurisdiction | Artificial label SYN-A or SYN-B |
| data/synthetic_weekly.csv | week_end | ISO date for a synthetic Saturday |
| data/synthetic_weekly.csv | admissions | Nonnegative integer generated for the demo |
| output/demo_scores.csv | split | Always SYNTHETIC |
| output/demo_scores.csv | lag, horizon | Availability delay and target lead in weeks |
| output/demo_scores.csv | model | persistence or mean4 |
| output/demo_scores.csv | planned, matched | Fixed planned count and count with complete shared support |
| output/demo_scores.csv | mae, rmse, bias | Errors in synthetic count units, rounded to six decimal places |

## Advanced fixture and outputs

- fixture.csv lists fictional jurisdiction, Saturday week end, and an integer synthetic admissions count.
- accuracy.csv adds the model, fixed planned and common matched counts, MAE, RMSE and signed bias for each lag and horizon.
- calibration.csv gives the nominal level, matched count, observed fraction within Bayesian bounds, and mean width in synthetic admissions.
- support.csv gives the development training count, evaluation planned and matched counts, and means of actual counts and Bayesian median forecasts on supported cases. “Actual” here means the generated synthetic outcome.
