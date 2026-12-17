from datetime import date, timedelta
import csv
import io
import math
import unittest

from src import advanced_demo as demo


class AdvancedSyntheticTests(unittest.TestCase):
    def setUp(self):
        self.cfg=demo.config()
        self.data=demo.fixture(self.cfg)

    def test_exact_calendar_and_mutation_before_scoring(self):
        origin=date(2031,6,7)
        group=demo.GROUPS[0]
        lag=2
        values=demo.eligible(self.data,group,origin,lag)
        self.assertIsNotNone(values)
        modified=dict(self.data)
        modified[group,origin-timedelta(weeks=1)]=999999
        self.assertEqual(demo.eligible(modified,group,origin,lag),values)
        del modified[group,origin-3*demo.WEEK]
        self.assertIsNone(demo.eligible(modified,group,origin,lag))

    def test_development_freeze(self):
        first=date.fromisoformat(self.cfg["first_week"])
        freeze=first+63*demo.WEEK
        days=[first+i*demo.WEEK for i in range(104)]
        changed={k:(v+500 if k[1]>freeze else v) for k,v in self.data.items()}
        train=demo.training(self.data,days,1,4,freeze)
        self.assertEqual(train,demo.training(changed,days,1,4,freeze))

    def test_ridge_and_conjugate_analytic_fixture(self):
        rows=[(-1,1,0),(1,3,0)]
        beta,_=demo.fit(rows,self.cfg,False)
        self.assertAlmostEqual(beta[0],2)
        self.assertAlmostEqual(beta[1],2/3)
        beta,info=demo.fit(rows,self.cfg,True)
        self.assertAlmostEqual(beta[0],4/2.25)
        self.assertAlmostEqual(beta[1],2/3)
        self.assertEqual(info[3],3)
        self.assertAlmostEqual(info[4],.1+(10-16/2.25-4/3)/2)

    def test_integration_against_cauchy_and_predictive_nesting(self):
        self.assertAlmostEqual(demo.t_area(1,1),.25,places=9)
        self.assertAlmostEqual(demo.t_critical(1,.5),1,places=8)
        rows=[(-1,1,0),(1,3,0)]
        point,intervals=demo.forecasts([2,3,4,5],demo.fit(rows,self.cfg,False),demo.fit(rows,self.cfg,True),self.cfg["levels"])
        for lo,hi in intervals:
            self.assertLessEqual(0,lo)
            self.assertLessEqual(lo,point[-1])
            self.assertGreaterEqual(hi,point[-1])
        self.assertEqual([lo for lo,_ in intervals],sorted((lo for lo,_ in intervals),reverse=True))
        self.assertEqual([hi for _,hi in intervals],sorted(hi for _,hi in intervals))

    def test_match_counts_from_independent_calendar_walk(self):
        points,intervals,support=demo.evaluate(self.cfg,self.data)
        start=date.fromisoformat(self.cfg["first_week"])
        for lag,h,_,planned,matched,_,_ in support:
            expected=sum(all((g,start+(i+j)*demo.WEEK) in self.data for j in [-lag,-lag-1,-lag-2,-lag-3,h])
                         for i in range(67,98) for g in demo.GROUPS)
            self.assertEqual((planned,matched),(124,expected))
            self.assertTrue(all(p[4]==expected for p in points if p[:2]==[lag,h]))
            self.assertTrue(all(r[3]==expected for r in intervals if r[:2]==[lag,h]))
            self.assertLess(matched,planned)

    def test_committed_example_reproducibility(self):
        # Authenticate the committed example against a new offline computation.
        # CSV labels and counts must match exactly; floating metrics use the
        # documented cross-platform absolute tolerance, not relative tolerances.
        generated = demo.outputs()
        example = demo.ROOT / "examples" / "advanced"
        self.assertEqual(generated["fixture.csv"], (example / "fixture.csv").read_bytes().replace(b"\r\n", b"\n"))
        floating = {
            "accuracy.csv": {"mae", "rmse", "bias"},
            "calibration.csv": {"nominal", "observed", "mean_width"},
            "support.csv": {"mean_observed", "mean_bayesian_median"},
        }
        for filename, numeric in floating.items():
            with self.subTest(filename=filename):
                actual = csv.DictReader(io.StringIO(generated[filename].decode("utf-8")))
                expected = csv.DictReader(io.StringIO((example / filename).read_text(encoding="utf-8")))
                self.assertEqual(actual.fieldnames, expected.fieldnames)
                a, b = list(actual), list(expected)
                self.assertEqual(len(a), len(b))
                for ar, br in zip(a, b):
                    for key in ar:
                        if key in numeric:
                            self.assertTrue(math.isfinite(float(ar[key])) and math.isfinite(float(br[key])))
                            self.assertLessEqual(abs(float(ar[key]) - float(br[key])), 1e-5)
                        else:
                            self.assertEqual(ar[key], br[key])

    def test_output_provenance_and_determinism(self):
        a=demo.outputs()
        self.assertEqual(a,demo.outputs())
        rows=list(csv.DictReader(io.StringIO(a['fixture.csv'].decode())))
        self.assertEqual(len(rows),413)
        self.assertEqual({r["jurisdiction"] for r in rows},set(demo.GROUPS))
        html=a["index.html"].decode()
        self.assertIn("FICTIONAL DATA",html)
        self.assertNotIn("<script",html)
        self.assertNotIn("https://",html)


if __name__=="__main__":
    unittest.main()
