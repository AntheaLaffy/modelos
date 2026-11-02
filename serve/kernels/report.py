#!/usr/bin/env python3
"""Render witnessed production families without treating tuning probes as serving."""
import hashlib
import json
from pathlib import Path

from inventory import elf_sections
repo=Path(__file__).resolve().parents[2];out=repo/'docs/kernels'
d=json.loads((out/'inventory.json').read_text());sources=json.loads((out/'sources.json').read_text())
source_by_name={Path(x['installed_path']).name:x for x in sources}

def origin(row):
    name=row['name']
    triton=[t for t in d['triton'] if t['pid']==row['pid'] and t.get('function')==row.get('function')]
    if not triton:
        triton=[t for t in d['triton'] if t['name']==name and t['phase']==row['phase'] and t['grid']==row['grid']]
    if triton:
        paths=sorted(set(t['source'] for t in triton))
        return '; '.join(p.split('site-packages/')[-1] for p in paths)
    if 'fused_qknorm' in name:return 'sglang/kernels/jit/csrc/elementwise/qknorm.cuh'
    if 'fused_rope' in name:return 'sglang/kernels/jit/csrc/elementwise/rope.cuh'
    if 'store_kvcache' in name:return 'sglang/kernels/jit/csrc/elementwise/kvcache.cuh'
    if 'act_and_mul' in name:return 'sglang/kernels/jit/csrc/elementwise/activation.cuh'
    if 'FusedAddRMSNormKernel' in name:return 'flashinfer/norm/kernels/fused_add_rmsnorm.py'
    if 'RMSNormKernel' in name:return 'flashinfer/norm/kernels/rmsnorm.py'
    if 'ArgMaxOps' in name:return 'torch/include/ATen/native/cuda/Reduce.cuh; torch/include/ATen/native/SharedReduceOps.h (called by sglang/srt/layers/sampler.py)'
    if any(s in name for s in ('gemvx','cutlass','cublasLt')):return 'NVIDIA cuBLAS/cuBLASLt binary; sglang/srt/layers/quantization/unquant.py -> torch.nn.functional.linear'
    return 'PyTorch CUDA support kernel; precise translation unit unknown'

families=[]
for row in d['launches']:
    if row['phase'] not in ('128-128-b1','128-128-b4'):continue
    name=row['name']
    wanted=any(s in name for s in ('_fwd_','fused_qknorm','fused_rope','store_kvcache','act_and_mul','RMSNormKernel','ArgMaxOps','gemvx','cutlass_80','splitKreduce'))
    if not wanted:continue
    # CUDA-library choices are established only by live graphs replayed in this
    # phase. Attention prefill and sampling also execute outside those graphs.
    if any(s in name for s in ('gemvx','cutlass_80','splitKreduce','RMSNormKernel')) and not row['observation'].startswith('replayed'):continue
    key=(row['phase'],name)
    if key in {(x['phase'],x['name']) for x in families}:continue
    item={k:row[k] for k in ('phase','name','grid','block','dynamic_shared','static_shared','registers','identity','module_hashes','parameters','observation')}
    item['source']=origin(row)
    item['entry_payload_hashes']=row['entry_payload_hashes']
    item['text_sha256']=sorted(set(hashlib.sha256(elf_sections(Path(m['path']))[0]['.text.'+name]['data']).hexdigest() for m in row['modules']))
    families.append(item)
(out/'families.json').write_text(json.dumps(families,indent=2)+'\n')
lines=['# Executed production kernels','',
 'Capture: `20261102T054631Z-capture`. SGLang 0.5.23 BF16, `--attention-backend triton`, CUDA graphs enabled. All four VFIO devices were healthy and unchanged at exit. This capture is instrumented and is not the throughput baseline.','',
 f"The observer retained {d['module_count']} loaded CUDA ELF modules ({d['module_bytes']:,} bytes), {d['triton_launch_classes']} distinct Triton launch classes, and {d['replayed_graph_kernel_classes']} phase/geometry classes from templates actually replayed after startup. There are no module-dump gaps or graph-hook errors. {d['unresolved_launches']} direct-call identities remain ambiguous (small-copy/metadata helpers); they are marked explicitly in [inventory.json](inventory.json).",'',
 'The raw binaries/PTX remain under `/workspaces/kernels/20261102T054631Z-capture/`. Compiler PTX/cubins are in `triton/<compiler-key>/`; the actual driver-reported loaded ELF is `module-<pid>-<module-id>.cubin`. These are different identities: for 128-token prefill the compiler and driver text hashes differ. The exact loaded binary, rather than a similarly named compiler-cache entry, is bound by the native fixture. No NVIDIA proprietary binary is added to Git.','',
 'Triton module identity is linked by exactly one module-load callback during initialization of the corresponding function handle, plus ELF entry/parameter checks. Other CUDA entries are matched by symbol and parameter ABI; full-container ambiguity is retained even when entry payloads are identical. No CUDA API runs inside the CUPTI callback.','',
 'The table is one representative per symbol and traffic phase; [families.json](families.json) has full names, full hashes, sources, parameter bytes and text hashes. [inventory.json](inventory.json) contains every retained geometry and graph attribution, including candidates. Graph parameters are observed at instantiate time: graph-exec updates, device-buffer contents and DAG edges are not recorded. This is not a portable whole-model replay recipe.','',
 '| Phase | Exact entry (abbreviated) | Grid / block | Registers | Dynamic / API static shared bytes | Driver cubin SHA256 (prefix) |',
 '| --- | --- | --- | ---: | ---: | --- |']
for r in families:
    name=r['name'];short=name if len(name)<92 else name[:89]+'...'
    lines.append('| %s | `%s` | `%s` / `%s` | %s | %s / %s | %s |'%(r['phase'],short,r['grid'],r['block'],r['registers'],r['dynamic_shared'],r['static_shared'],', '.join('`'+h[:16]+'`' for h in r['module_hashes'])))
lines += ['', '## Backend and KV layout', '',
 'Attention prefill uses SGLang `extend_attention.py::_fwd_kernel`. Decode uses `decode_attention.py::_fwd_grouped_kernel_stage1` and `_fwd_kernel_stage2`. The captured shapes include prefill Q `[128,16,128]` and K/V `[128,8,128]`; Q stride is `[4096,128,1]`, K/V stride `[1024,128,1]`, and output stride `[2048,128,1]`. Runtime scalar/shape specializations are retained in the Triton records.', '',
 'Adopt the actual SGLang token-major separate K/V layout and page size **1**. Its attention inputs use CSR-style `qo_indptr` (int64), `kv_indptr` (int32), and `kv_indices` (int64), with sequence lengths and split metadata. A helper named `create_flashinfer_kv_indices_triton` does not change the selected attention backend. No attention source rewrite or block-table compatibility alias is introduced.', '',
 'The observed linear path is `torch.nn.functional.linear` into NVIDIA cuBLAS/cuBLASLt: GEMV at B1 decode and GEMM/split-K choices in replayed templates. No Triton GEMM is established by this run. Names containing `relu` are library implementation symbols and alone do not establish the configured epilogue. Full cuBLAS/cuBLASLt call logs are losslessly gzip-compressed in the raw capture directory.', '',
 'RMSNorm/fused-add-RMSNorm run FlashInfer CuTe norm kernels; RoPE, QK-norm, SiLU-and-mul and KV-store run SGLang JIT CUDA kernels. Greedy sampling calls PyTorch `torch.argmax` and its `ArgMaxOps` reduction, rather than an invented SGLang sampler kernel. Package-specific licenses and source commits are in [PROVENANCE.md](PROVENANCE.md).', '',
 '## Retention and qualification', '',
 'Duplicate modules across this lane\'s closed runs are hard-linked without changing paths or bytes. cuBLAS logs were compressed losslessly; original hashes are retained in `/workspaces/kernels/compression.json`. Capture failure logs, successful stock controls and native failures remain available. No other lane\'s files were cleaned.', '',
 'Binary extraction is verified independently from native execution. See [BASELINE.md](BASELINE.md) for the unchanged BF16 engine\'s failed strict short FP32 gate and [BREAKDOWN.md](BREAKDOWN.md) for the limits of six-layer attribution. Native Qwen verified tokens and native serving throughput remain unqualified.']
(out/'EXTRACTION.md').write_text(('\n'.join(lines)+'\n').replace('20261102T054631Z-capture',Path(d['run']).name))
print('KERNEL_REPORT_FAMILIES',len(families))
