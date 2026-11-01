#!/usr/bin/env python3
"""Independent dense float64 softmax oracle; kernel compares float encodings."""
import argparse,math,struct,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args()
scores=[sum(((d%3)-1)*.25*(((t+d)%11)-5)*.125 for d in range(32))/math.sqrt(32) for t in range(32)]
w=[math.exp(x-max(scores)) for x in scores];den=sum(w)
values=[sum(w[t]*((t%7-3)*.125+(d%5-2)*.0625) for t in range(32))/den for d in range(32)]
bits=lambda x:struct.unpack('<I',struct.pack('<f',x))[0]
a.output.write_text('static const NvU32 optim_expected[32]={'+','.join(str(bits(x)) for x in values)+'};\n')
