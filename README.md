# CDC NHSN influenza forecasting | synthetic portfolio demonstration

**All demonstration data and results are fictional.** This project illustrates how a surveillance forecasting workflow fixes evaluation rules, enforces assumed information delays, and compares forecasts on the same cases.

Download or clone the repository and open `examples/advanced/index.html` locally for the complete offline report, including matched forecast error, nominal versus observed interval coverage, and evaluation support. The report has no external assets. The two previews below are extracted directly from that synthetic report.

| Demonstration | What it shows |
|---|---|
| Baseline smoke test | Exact-week joins, common-support scoring and missingness with two simple baselines |
| Advanced illustration | Chronological evaluation, simple ridge and Bayesian log-growth fits, and marginal predictive intervals |

The motivating CDC NHSN project examines retrospective forecasts of weekly reported influenza admissions. Its private evaluator and records are separate from these demonstrations. The synthetic models illustrate a workflow and do not reproduce that analysis or establish empirical or live performance.

## Forecast evaluation showcase

![Synthetic forecast accuracy: mean absolute error by method and horizon](examples/advanced/previews/forecast-accuracy.svg)

![Synthetic Bayesian predictive interval coverage: observed versus nominal](examples/advanced/previews/interval-coverage.svg)

Lower MAE is better; nominal and observed interval coverage are compared descriptively on the same fictional cases. These examples are not empirical estimates.

## Reproduce

Use Python 3.10 or later. All commands run offline with the standard library.

~~~sh
python -B -m unittest discover -s tests -v
python -B src/demo.py --config config/sample.json --output output/demo_scores.csv
python -B src/demo.py --config config/sample.json --output output/demo_scores.csv --check
python -B src/advanced_demo.py --output output/advanced
python -B src/readme_previews.py --check
~~~

Open output/advanced/index.html locally. Choose a fresh output directory for each build. See [methods](docs/methods.md), [synthetic data](docs/data-dictionary.md), [reproduction and QA](docs/reproducibility.md), [limitations](docs/limitations.md) and [source attribution](CITATION.md).

## License

The demonstration software and associated authored documentation are provided under the [MIT license](LICENSE). The CDC dataset is not distributed with this repository.
