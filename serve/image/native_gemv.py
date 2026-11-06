"""Admit one ordinary cuBLAS GEMV module from a qualified CUDA producer phase.

Only unmodified ELF bytes enter the semantic library. Launch arguments,
addresses, per-run records and whole programs are not copied into the Image.
"""
import json
from pathlib import Path
from serve.image.native_model import digest,read_json

ENTRY="_ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi6ELb0E18cublasGemvParamsExIi30cublasGemvTensorStridedBatchedIKS2_ES6_S4_IS2_EfEEENSt9enable_ifIXntT5_EvE4typeET11_"
SHA256="dc4d0f9a9a0ed68a6d9bd2e7abc19d7a8cf6de5609bcc71d0f56aaa7b9343b75"


def prepare(producer,output):
    producer,output=Path(producer),Path(output)
    receipt=producer/'done.json'
    meta=read_json(receipt.read_bytes())
    root=producer/'data/matmul-inventory'
    inventory=root/'inventory.json'
    if meta.get('pass_') is not True or meta.get('matmul_inventory',{}).get('receipt_sha256')!=digest(inventory):
        raise ValueError('Unqualified CUDA inventory producer phase')
    data=read_json(inventory.read_bytes())
    if (data.get('format')!='modelos-source-matmul-inventory-v1' or data.get('pass_') is not True
        or not any(n['name']==ENTRY and n['parameters'][0]['size']==152 for n in data['launches'])):
        raise ValueError('Missing actual GEMV entry/ABI evidence')
    matches=[root/name for name,pin in data['files'].items() if name.endswith('.cubin') and pin==SHA256]
    if len(matches)!=1 or not matches[0].is_file() or matches[0].is_symlink() or digest(matches[0])!=SHA256:
        raise ValueError('Missing or changed original GEMV cubin')
    payload=matches[0].read_bytes()
    if digest(matches[0])!=SHA256:
        raise ValueError('GEMV cubin changed while admitting')
    output.mkdir(parents=True,exist_ok=False)
    (output/'gemv.cubin').write_bytes(payload)
    if digest(output/'gemv.cubin')!=SHA256:
        raise ValueError('GEMV copy changed')
    result=dict(format='modelos-source-gemv-v1',pass_=True,entry=ENTRY,cubin_sha256=SHA256,
                producer_receipt_sha256=digest(receipt),inventory_sha256=digest(inventory),
                boundary='unmodified production ELF input; no native arithmetic or model pass')
    (output/'gemv.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
