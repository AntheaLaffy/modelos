#!/usr/bin/env python3
"""Per-request uniform-bucket attention partition, from SGLang's metadata rule.

This plans metadata on the CPU; attention instructions are unchanged. Verify
against the unmodified get_num_kv_splits_triton in the stock reference guest.
"""
import math

def uniform(length,batch,cores=170,cap=8,heads=16,kv_heads=8):
    if length<1:return 1
    extended=int(cores*max(math.log2(length/64),1))
    group=heads//kv_heads
    grid=batch*(heads if group==1 else (heads+min(16,group)-1)//min(16,group))
    partitions=min((extended+grid-1)//grid,cap)
    chunk=(length+partitions-1)//partitions
    return (length+chunk-1)//chunk

if __name__=='__main__':
    import json,sys
    from pathlib import Path
    import torch
    from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
    run=Path(sys.argv[1]);cores=torch.cuda.get_device_properties(0).multi_processor_count
    lengths=torch.empty(16,device='cuda',dtype=torch.int32)
    splits=torch.empty_like(lengths);uneven=torch.empty(1,device='cuda',dtype=torch.int32);rows=[]
    for length in range(128,257):
        lengths.fill_(length)
        get_num_kv_splits_triton[(1,)](splits,lengths,16,1,16,8,8,cores,MAX_NUM_SEQ=16,uneven_batch_ptr=uneven)
        actual=splits.cpu().tolist();expected=uniform(length,16,cores)
        assert actual==[expected]*16,(length,actual,expected)
        rows.append(dict(length=length,splits=expected))
    (run/'result.json').write_text(json.dumps(dict(pass_=True,cores=cores,rows=rows),indent=2)+'\n')
    print('UNIFORM_SPLIT_GATE lengths=129 rows=2064 exact=1',flush=True)
