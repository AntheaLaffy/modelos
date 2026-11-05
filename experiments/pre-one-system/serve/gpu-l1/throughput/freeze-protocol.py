#!/usr/bin/env python3
"""Freeze the live perf metric correction without editing the perf lane."""
import ast,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parents[3];out=Path(__file__).resolve().parent;parts=['# SPDX-License-Identifier: MIT\n# Frozen shared perf protocol; sources and transformations in protocol-source.json.\nimport asyncio,json,time,math\nMODEL="perf"\nBASE_URL="http://127.0.0.1:8000"\n'];provenance={}
for relative,names in [('serve/perf/metrics.py',{'percentile','request_metrics','contract_metrics'}),('serve/perf/bench.py',{'request'})]:
 source=(R/relative).read_text();provenance[relative]=hashlib.sha256(source.encode()).hexdigest()
 if relative.endswith('metrics.py'):parts.append('CONTRACT="submission-ttft-half-open-arrivals-v2"\n')
 for n in ast.parse(source).body:
  if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names:
   text=ast.get_source_segment(source,n)
   if n.name=='request':text=text.replace("'http://127.0.0.1:8000/v1/completions'","BASE_URL+'/v1/completions'").replace("'client_trace':trace}","'client_trace':trace,'output_ids':token_ids}")
   parts.append(text+'\n')
(out/'protocol.py').write_text('\n'.join(parts));(out/'protocol-source.json').write_text(json.dumps({'sources_sha256':provenance,'transformations':['configurable BASE_URL (only destination changes)','retain parsed token_ids in result for equality checking'],'contract':'submission-ttft-half-open-arrivals-v2'},indent=2)+'\n')
