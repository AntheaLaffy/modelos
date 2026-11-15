"""Admit one ordinary cuBLAS GEMV module from a qualified CUDA producer phase.

Only unmodified ELF bytes enter the semantic library. Launch arguments,
addresses, per-run records and whole programs are not copied into the Image.
"""

import json
from pathlib import Path
from kernels.capture.image.metadata import read_json
from kernels.capture.image.native_programs import select_module

ENTRY = "_ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi6ELb0E18cublasGemvParamsExIi30cublasGemvTensorStridedBatchedIKS2_ES6_S4_IS2_EfEEENSt9enable_ifIXntT5_EvE4typeET11_"


def prepare(producer, output):
    producer, output = Path(producer), Path(output)
    receipt = producer / "done.json"
    meta = read_json(receipt.read_bytes())
    root = producer / "data/matmul-inventory"
    inventory = root / "inventory.json"
    if meta.get("pass_") is not True:
        raise ValueError("Unqualified CUDA inventory producer phase")
    data = read_json(inventory.read_bytes())
    if (
        data.get("format") != "modelos-source-matmul-inventory-v1"
        or data.get("pass_") is not True
        or not any(
            n["name"] == ENTRY and n["parameters"][0]["size"] == 152
            for n in data["launches"]
        )
    ):
        raise ValueError("Missing actual GEMV entry/ABI evidence")
    source = select_module(root, data["files"], ENTRY)
    payload = source.read_bytes()
    output.mkdir(parents=True, exist_ok=False)
    (output / "gemv.cubin").write_bytes(payload)
    result = dict(
        format="modelos-source-gemv-v1",
        pass_=True,
        entry=ENTRY,
        source=str(source),
        producer_receipt=str(receipt),
        inventory=str(inventory),
        boundary="unmodified production ELF input; no native arithmetic or model pass",
    )
    (output / "gemv.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
