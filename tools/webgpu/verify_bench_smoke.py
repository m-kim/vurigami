#!/usr/bin/env python3
"""Check real GPU smoke outputs and the benchmark's complete timestamp window."""
import json
import math
from pathlib import Path
import sys

def verify(directory):
    directory=Path(directory)
    summary=json.loads((directory/'summary.json').read_text())
    assert summary['status']=='PASS' and summary['measured']==6
    rows=[json.loads(line) for line in (directory/'responses.jsonl').read_text().splitlines()]
    assert len(rows)==6 and len({r['id'] for r in rows})==6
    split=[]
    for row in rows:
        assert row['status']=='ok'
        result=row['result'];assert result['status']=='measured'
        ticks=result['timestamp_ticks_ns'];windows=result['window_ns'];samples=result['samples_us']
        assert len(ticks)==len(windows)==len(samples)>=3
        for tick,window,sample in zip(ticks,windows,samples):
            assert len(tick)==4 and window==tick[3]-tick[0] and window>0
            assert math.isclose(sample,window/(1000*result['repetitions']),rel_tol=1e-14)
        for check in ['correctness_before','correctness_after']:
            assert result[check]['guards_ok'] and result[check]['checked_elements']==2048
        split.append(result['split_tiles']>0)
    assert any(split) and not all(split)
    print('PASS six real GPU cases, whole/split scheduling, CPU samples, guards and outer timestamp windows')

if __name__=='__main__':verify(sys.argv[1])
