# Methods

## Calendar and comparability

The baseline smoke fixture retains its original evaluator, inputs and tests. The advanced fixture uses 104 Saturdays starting in 2030 and four labels prefixed SYN-. Counts are deterministic integer combinations of group offset, a triangular seasonal pulse, long trend and bounded arithmetic variation. Three designated records are omitted. See fixture() for the exact formula and example fixture.csv for its generated output.

Development target weeks end at index 63. The evaluation origins are indices 67–97 inclusive. The config digest is pinned in the program before the first evaluation. No model selection or tuning uses synthetic evaluation outcomes. For availability lag L and horizon H, only exact same-jurisdiction observations at origin minus L through L+3 enter inputs. Outcomes at origin plus H are scored only when all four inputs and the outcome exist. The same cases serve all models. Earlier evaluation observations can enter features only at the stipulated dates. Fits use development targets exclusively. This is an assumed timing policy.

## Models

- Persistence uses the latest eligible count. Four-week mean averages the four eligible counts.
- Ridge fits log(1 + target) on an intercept and x = log(1 + latest) minus log(1 + oldest eligible count). It minimizes squared error plus slope squared, with the intercept unpenalized. Apply expm1 and floor at zero. This simple back-transform is a point forecast, with no lognormal bias correction.
- The Bayesian illustration models log(1 + target) minus log(1 + latest) as Normal with mean beta0 + beta1 x and variance sigma squared. Conditional on sigma squared, coefficients have zero-mean Normal prior with covariance sigma squared times diag(4,1). The variance has inverse-gamma prior with shape 2 and scale 0.1. The posterior uses two-by-two precision solves, updated shape 2 + n/2, and scale 0.1 plus half the residual sum of squares and prior quadratic penalty. The Student-t predictive has 2 times posterior shape degrees of freedom and scale equal to the square root of posterior scale/shape times one plus leverage. Report its median and equal-tailed 50%, 80% and 95% intervals, add back latest log count, apply expm1 and floor at zero. Numerical quantiles use Simpson integration and bisection with a finer-grid check of CDF error below 2e-8.

The models are fit independently for each horizon and lag, pooled over fictional groups. These are deliberately simplified illustrations. Coverage is descriptive, marginal and conditional on the model. The Gaussian growth assumption ignores serial and geographic dependence. Clipping can change coverage near zero. Error units are synthetic admissions. Bias is forecast minus observed.
