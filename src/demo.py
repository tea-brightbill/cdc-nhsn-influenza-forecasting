"""Deterministic offline baseline comparison for fictional weekly counts."""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
import io
import itertools
import json
import math
from pathlib import Path
import statistics

WEEK = timedelta(days=7)
ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("split", "lag", "horizon", "model", "planned", "matched", "mae", "rmse", "bias")


def saturday(text: str) -> date:
    day = date.fromisoformat(text)
    if day.weekday() != 5:
        raise ValueError(f"Expected a Saturday: {text}")
    return day


def load_fixture(path: Path) -> dict[tuple[str, date], int]:
    fixture = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["jurisdiction", "week_end", "admissions"]:
            raise ValueError("Unexpected synthetic fixture columns")
        for row in reader:
            group = row["jurisdiction"]
            if group not in ("SYN-A", "SYN-B"):
                raise ValueError("Only fictional demonstration jurisdictions are supported")
            key = group, saturday(row["week_end"])
            value = int(row["admissions"])
            if key in fixture or value < 0:
                raise ValueError("Duplicate key or negative synthetic count")
            fixture[key] = value
    return fixture


def score(fixture, origins, lags, horizons):
    """Emit fixed-grid, common-support descriptive error metrics."""
    output = []
    for lag, horizon in itertools.product(lags, horizons):
        errors = {"persistence": [], "mean4": []}
        planned = 2 * len(origins)
        for origin, group in itertools.product(origins, ("SYN-A", "SYN-B")):
            cutoff = origin - lag * WEEK
            inputs = [fixture.get((group, cutoff - i * WEEK)) for i in range(4)]
            observed = fixture.get((group, origin + horizon * WEEK))
            if observed is None or any(value is None for value in inputs):
                continue
            errors["persistence"].append(inputs[0] - observed)
            errors["mean4"].append(statistics.mean(inputs) - observed)
        for model, values in errors.items():
            metrics = (
                statistics.mean(map(abs, values)),
                math.sqrt(statistics.mean(e * e for e in values)),
                statistics.mean(values),
            ) if values else ()
            formatted = [f"{value:.6f}" for value in metrics] if values else [""] * 3
            output.append(("SYNTHETIC", lag, horizon, model, planned, len(values), *formatted))
    return output


def render(config_path: Path) -> bytes:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    fixture = (ROOT / config["dataset"]).resolve()
    if fixture != ROOT / "data" / "synthetic_weekly.csv":
        raise ValueError("Only the bundled synthetic fixture is supported")
    origins = [saturday(value) for value in config["origins"]]
    lags, horizons = config["lags"], config["horizons"]
    if not origins or origins != sorted(set(origins)) or lags != [1, 2] or horizons != [1, 2, 4]:
        raise ValueError("Expected unique ordered origins and the documented lag/horizon grid")
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows([FIELDS, *score(load_fixture(fixture), origins, lags, horizons)])
    return stream.getvalue().encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = render(args.config)
    if args.check:
        if args.output.read_bytes() != value:
            parser.error("Synthetic output differs from the deterministic reproduction")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            output.write(value)
    print("Synthetic output verified" if args.check else "Synthetic score file created")


if __name__ == "__main__":
    main()
