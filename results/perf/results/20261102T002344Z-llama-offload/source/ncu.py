#!/usr/bin/env python3
"""Require actual GB202 counter values; n/a cannot pass as measured traffic."""
import csv
import io
import json
from pathlib import Path
import sys

path=Path(sys.argv[1]);text=path.read_text();start=text.index('"ID",')
rows=list(csv.DictReader(io.StringIO(text[start:])))
metrics={r['Metric Name']:r['Metric Value'] for r in rows}
required=['dram__bytes_op_read.sum','dram__bytes_op_write.sum','gpu__time_duration.sum']
valid=all(metrics.get(k) not in (None,'n/a','N/A') for k in required)
result={'pass':valid,'metrics':metrics,'boundary':'one warmed BF16 eager forward at position 129, NCU range replay; not uninstrumented latency'}
if valid:
    result['dram_read_bytes']=float(metrics[required[0]].replace(',',''))
    result['dram_write_bytes']=float(metrics[required[1]].replace(',',''))
    result['range_ns']=float(metrics[required[2]].replace(',',''))
path.with_name('ncu-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
raise SystemExit(0 if valid else 1)
