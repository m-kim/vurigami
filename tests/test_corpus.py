import json
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
class CorpusTests(unittest.TestCase):
    def test_equivalent_signatures_cannot_cross_splits(self):
        records=[json.loads(x) for x in (ROOT/'workloads/canonical/problems.jsonl').read_text().splitlines()]
        keys=json.loads((ROOT/'workloads/canonical/summary.json').read_text())['signature_fields']
        split_by_signature={}
        for row in records:
            signature=tuple(row[k] for k in keys)
            if signature in split_by_signature:self.assertEqual(split_by_signature[signature],row['split'])
            split_by_signature[signature]=row['split']
        self.assertEqual(len(split_by_signature),17)
    def test_raw_projection_invocations_are_conserved(self):
        summary=json.loads((ROOT/'workloads/canonical/summary.json').read_text())
        self.assertEqual(summary['raw_operations'],summary['dense_projection_invocations']+summary['excluded_operations'])
        records=[json.loads(x) for x in (ROOT/'workloads/canonical/problems.jsonl').read_text().splitlines()]
        self.assertEqual(sum(r['frequency'] for r in records),summary['dense_projection_invocations'])
if __name__=='__main__':unittest.main()
