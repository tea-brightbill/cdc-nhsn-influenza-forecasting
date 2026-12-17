"""Reproducible, standard-library synthetic advanced-model demonstration."""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
from functools import lru_cache
import hashlib
from html import escape
import io
import itertools
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
WEEK = timedelta(days=7)
GROUPS = ("SYN-ALPHA", "SYN-BRAVO", "SYN-CHARLIE", "SYN-DELTA")
MODELS = ("Persistence", "Four-week mean", "Ridge", "Bayesian")
CONFIG_SHA = "0e102e318033fa5bc7e901f28d50689150fdc7019581eb5a417b5ae571722ce1"


def config():
    raw = (ROOT / "config/advanced.json").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError("Synthetic configuration differs from the registered freeze")
    return json.loads(raw)


def fixture(cfg):
    start = date.fromisoformat(cfg["first_week"])
    data = {}
    for j, group in enumerate(GROUPS):
        for i in range(cfg["weeks"]):
            if (j, i) in {(1, 35), (2, 77), (3, 91)}:
                continue
            triangle = max(0, 17 - abs((i + 7 * j) % 52 - 19))
            pulse = (i * i + 23 * j + 13 * i * j) % 19
            data[group, start + i * WEEK] = 8 + 13 * j + (j + 2) * triangle + i // 5 + pulse
    return data


def eligible(data, group, origin, lag):
    cutoff = origin - lag * WEEK
    values = [data.get((group, cutoff - j * WEEK)) for j in range(4)]
    return None if any(v is None for v in values) else values


def feature(values):
    return math.log1p(values[0]) - math.log1p(values[3])


def training(data, origin_days, lag, h, freeze):
    items = []
    for origin, group in itertools.product(origin_days, GROUPS):
        target_day = origin + h * WEEK
        if target_day > freeze:
            continue
        values = eligible(data, group, origin, lag)
        actual = data.get((group, target_day))
        if values is not None and actual is not None:
            items.append((feature(values), math.log1p(actual), math.log1p(values[0])))
    return items


def solve2(a, b, c, d, e):
    det = a * c - b * b
    if det <= 0:
        raise ValueError("Non-positive precision")
    return (c * d - b * e) / det, (a * e - b * d) / det


def fit(rows, cfg, bayesian):
    if not rows:
        raise ValueError("No synthetic development support")
    x = [r[0] for r in rows]
    y = [y - recent if bayesian else y for _, y, recent in rows]
    p, q = cfg["prior_precision"] if bayesian else (0, cfg["ridge_penalty"])
    a, b, c = len(rows) + p, sum(x), sum(v*v for v in x) + q
    beta = solve2(a,b,c,sum(y),sum(i*j for i,j in zip(x,y)))
    if not bayesian:
        return beta, None
    alpha = cfg["inverse_gamma_shape"] + len(rows)/2
    # Equivalent to the posterior quadratic form, evaluated as residuals plus penalty.
    residual = sum((j-beta[0]-beta[1]*i)**2 for i,j in zip(x,y))
    scale = cfg["inverse_gamma_scale"] + (residual+p*beta[0]**2+q*beta[1]**2)/2
    return beta, (a,b,c,alpha,scale)


def t_area(x, df, n=256):
    scale = math.exp(math.lgamma((df+1)/2)-math.lgamma(df/2))/math.sqrt(df*math.pi)
    step=x/n
    return scale*step/3*sum((1 if i in (0,n) else 4 if i%2 else 2) *
                            (1+(i*step)**2/df)**(-(df+1)/2) for i in range(n+1))


@lru_cache(maxsize=None)
def t_critical(df, level):
    lo,hi=0.,16.
    if t_area(hi,df)<=level/2:
        raise ValueError("Quantile outside the numerical bracket")
    for _ in range(44):
        mid=(lo+hi)/2
        if t_area(mid,df)<level/2:
            lo=mid
        else:
            hi=mid
    q=(lo+hi)/2
    if abs(t_area(q,df,512)-level/2)>2e-8:
        raise ValueError("Student-t integration refinement failed")
    return q


def forecasts(values, ridge, bayes, levels):
    x=feature(values)
    fitted=lambda beta: beta[0]+beta[1]*x
    transform=lambda m:max(0.,math.expm1(m))
    center=math.log1p(values[0])+fitted(bayes[0])
    a,b,c,alpha,scale=bayes[1]
    u,v=solve2(a,b,c,1,x)
    s=math.sqrt(scale/alpha*(1+u+x*v))
    intervals=[]
    for level in levels:
        radius=t_critical(2*alpha, level)*s
        intervals.append((transform(center-radius),transform(center+radius)))
    return [values[0],mean(values),transform(fitted(ridge[0])),transform(center)], intervals


def evaluate(cfg,data):
    start=date.fromisoformat(cfg["first_week"])
    freeze=start+cfg["development_last"]*WEEK
    days=[start+i*WEEK for i in range(cfg["development_last"]+1)]
    origins=[start+i*WEEK for i in range(cfg["first_origin"],cfg["last_origin"]+1)]
    if min(origins)<=freeze:
        raise ValueError("Evaluation origins must follow the development freeze")
    points, intervals, support = [], [], []
    for lag,h in itertools.product(cfg["lags"],cfg["horizons"]):
        rows=training(data,days,lag,h,freeze)
        ridge,bayes=fit(rows,cfg,False),fit(rows,cfg,True)
        errors=[[] for _ in MODELS]
        hits=[[] for _ in cfg["levels"]]
        actuals, selected=[],[]
        planned=len(origins)*len(GROUPS)
        for origin,group in itertools.product(origins,GROUPS):
            lags=eligible(data,group,origin,lag)
            if lags is None:
                continue
            point,bounds=forecasts(lags,ridge,bayes,cfg["levels"])
            y=data.get((group,origin+h*WEEK))
            if y is None:
                continue
            actuals.append(y)
            selected.append(point[-1])
            for bucket,p in zip(errors,point):
                bucket.append(p-y)
            for bucket,(lo,hi) in zip(hits,bounds):
                bucket.append((int(lo<=y<=hi),hi-lo))
        n=len(actuals)
        for name,err in zip(MODELS,errors):
            stats=[mean(map(abs,err)),math.sqrt(mean(e*e for e in err)),mean(err)] if n else [None]*3
            points.append([lag,h,name,planned,n,*stats])
        for level,hit in zip(cfg["levels"],hits):
            intervals.append([lag,h,level,n,mean(x[0] for x in hit) if n else None,mean(x[1] for x in hit) if n else None])
        support.append([lag,h,len(rows),planned,n,mean(actuals) if n else None,mean(selected) if n else None])
    return points,intervals,support


def csv_bytes(headers,rows):
    f=io.StringIO()
    csv.writer(f,lineterminator="\n").writerows([headers,*[
        [f"{x:.6f}" if isinstance(x,float) else x for x in row] for row in rows]])
    return f.getvalue().encode()


def chart(title, desc, rows, maximum, tick_format):
    # A shared zero-based scale, direct labels, and visible units support comparisons.
    width=960
    h=94+34*len(rows)
    parts=[f'<svg role="img" aria-label="{escape(desc)}" viewBox="0 0 {width} {h}" xmlns="http://www.w3.org/2000/svg">',
           '<rect width="960" height="100%" fill="#f5f8fa" rx="12"/>',
           f'<text x="22" y="30" font-size="18" font-weight="700">{escape(title)}</text>']
    for i in range(5):
        x=270+i*152
        parts.append(f'<path d="M{x} 53V{h-26}" stroke="#d8e2ea"/><text x="{x}" y="{h-8}" text-anchor="middle">{tick_format(maximum*i/4)}</text>')
    for i,(label,val,color) in enumerate(rows):
        y=55+i*34
        parts.append(f'<text x="22" y="{y+15}">{escape(label)}</text>')
        if val is not None:
            w=608*val/maximum
            parts.append(f'<rect x="270" y="{y}" width="{w:.2f}" height="20" rx="3" fill="{color}"/><text x="{min(917,279+w):.2f}" y="{y+15}">{tick_format(val)}</text>')
    return "".join(parts)+"</svg>"


def html_report(points,intervals,support):
    colors=["#51667e","#395e9a","#955724","#00746b"]
    primary=[r for r in points if r[0]==1]
    one=[r for r in intervals if r[0]==1]
    point_chart=chart("Matched MAE · one-week availability lag",
        "Mean absolute error in synthetic admissions by model and horizon.",
        [(f"{r[1]} wk · {r[2]}",r[5],colors[MODELS.index(r[2])]) for r in primary],
        max(5,5*math.ceil(max((r[5] or 0) for r in primary)/5)),lambda v:f"{v:.1f}")
    coverage_chart=chart("Bayesian prediction intervals · observed and nominal coverage",
        "Observed versus nominal percentage coverage on the synthetic fixture at a one-week availability lag.",
        [(f"{r[1]} wk · {r[2]:.0%} {label}",v,c) for r in one
         for label,v,c in [("observed",r[4],"#00746b"),("nominal",r[2],"#51667e")]],1,lambda v:f"{v:.1%}")
    def cells(r):
        return ''.join(f'<td>{x:.2f}</td>' if isinstance(x,float) else f'<td>{escape(str(x))}</td>' for x in r)
    table=''.join(f'<tr>{cells(r)}</tr>' for r in support)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Synthetic influenza forecast evaluation</title><style>
:root{{color:#192d40;background:#edf3f6;font:16px system-ui,sans-serif}}
body{{margin:0}}main{{max-width:960px;margin:auto;padding:28px 20px 55px}} h1{{font-size:clamp(26px,5vw,42px);margin:.4em 0}}
.badge{{display:inline-block;background:#174e54;color:white;padding:.4em .7em;font-weight:700;border-radius:5px}}
p{{line-height:1.5;max-width:78ch}}section{{background:white;padding:18px;margin:18px 0;border-radius:14px}}
svg{{display:block;width:100%;font:13px system-ui;fill:#192d40}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:.55em;text-align:right;border-bottom:1px solid #dce5eb}}thead{{background:#e5eef3}}.scroll{{overflow:auto}}
</style><main><span class="badge">FICTIONAL DATA · SYNTHETIC DEMONSTRATION</span>
<h1>Influenza forecast evaluation</h1><p>Four illustrative models, chronological development and matched evaluation. This offline report contains no CDC data or empirical forecasts.</p>
<section><h2>Accuracy</h2>{point_chart}<p>MAE in synthetic admissions. Compare models within the same horizon and matched cases. Both lags are available in the adjacent <a href="accuracy.csv">accuracy table</a>.</p></section>
<section><h2>Calibration</h2>{coverage_chart}<p>Nominal levels of 50%, 80% and 95%. The chart summarizes observed coverage for this fixture. It does not validate calibration. <a href="calibration.csv">Coverage and width for both lags</a>.</p></section>
<section><h2>Forecast support</h2><p>Counts cover four fictional jurisdictions. Mean outcome and Bayesian median forecast are shown on the same matched cases.</p>
<div class="scroll"><table><caption>Support and mean counts by lag and horizon</caption><thead><tr>
<th>Lag (wk)</th><th>Horizon (wk)</th><th>Training</th><th>Planned</th><th>Matched</th><th>Mean outcome</th><th>Mean forecast</th>
</tr></thead><tbody>{table}</tbody></table></div></section></main></html>"""


def outputs():
    cfg=config()
    data=fixture(cfg)
    points, intervals, support=evaluate(cfg,data)
    return {
        "fixture.csv":csv_bytes(["jurisdiction","week_end","synthetic_admissions"],[(g,d,v) for (g,d),v in data.items()]),
        "accuracy.csv":csv_bytes(["lag","horizon","model","planned","matched","mae","rmse","bias"],points),
        "calibration.csv":csv_bytes(["lag","horizon","nominal","matched","observed","mean_width"],intervals),
        "support.csv":csv_bytes(["lag","horizon","training","planned","matched","mean_observed","mean_bayesian_median"],support),
        "index.html":html_report(points,intervals,support).encode("utf8"),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    result=outputs()
    args.output.mkdir(parents=True,exist_ok=False)
    for name,body in result.items():
        (args.output/name).write_bytes(body)


if __name__=="__main__":
    main()
