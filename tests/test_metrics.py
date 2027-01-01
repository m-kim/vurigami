import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parents[1]/'tools/rank/report.py'
spec=importlib.util.spec_from_file_location('report',path)
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)
class MetricsTests(unittest.TestCase):
    def test_real_frequency_weighting_not_average_ratios(self):
        entries=[{'id':'a','frequency':100},{'id':'b','frequency':1}]
        self.assertAlmostEqual(report.weighted_ratio(entries,{'a':1,'b':100},{'a':2,'b':100}),2/3)
    def test_missing_coverage_cannot_be_implicitly_zero(self):
        with self.assertRaises(ValueError):report.weighted_ratio([{'id':'a','frequency':1}],{'a':1},{})
    def test_invalid_measurement_is_rejected(self):
        with self.assertRaises(ValueError):report.weighted_ratio([{'id':'a','frequency':1}],{'a':1},{'a':float('nan')})
if __name__=='__main__':unittest.main()
