"""Immutable native kernel inputs; the OS chooses every launch and placement.

Production modules are pinned kernel binaries, without captured arguments,
QMDs or a model graph. Runtime ELF loading still validates the actual entries.
"""

import json
from pathlib import Path

from kernels.capture.image.metadata import producer_commit, read_json

ROOT = Path(__file__).resolve().parents[3]

# Common CUDA/SGLang kernel identities from the frozen production toolchain.
PRODUCTION = [
    (
        "embedding",
        "module-203-43.cubin",
        "_ZN2at6native44_GLOBAL__N__b23ef953_11_Indexing_cu_89862edb21indexSelectSmallIndexIN3c108BFloat16EljLi2ELi2ELin2EEEvNS_4cuda6detail10TensorInfoIT_T1_EENS7_IKS8_S9_EENS7_IKT0_S9_EEiiS9_l",
    ),
    (
        "rms_norm",
        "module-203-34.cubin",
        "kernel_cutlass_kernel_flashinfernormkernelsrmsnormRMSNormKernel_object_at__tensorptrbf16gmemalign128oi64102410241_tensorptrbf16gmemalign16o10241_tensorptrbf16gmemalign128oi64102410241___T_0",
    ),
    (
        "gemm",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8EEvNT_6ParamsE",
    ),
    (
        "qk_norm",
        "module-203-37.cubin",
        "_ZN6sglang22fused_qknorm_half_warpILb1E13__nv_bfloat16EEvNS_12QKNormParamsE",
    ),
    (
        "rope",
        "module-203-38.cubin",
        "_ZN6sglang17fused_rope_kernelILb1ELl128ELb1E13__nv_bfloat16S1_lLj16EEEvNS_15FusedRopeParamsE",
    ),
    (
        "kv_store",
        "module-203-39.cubin",
        "_ZN6sglang20store_kvcache_kernelILl2048ELl2048ELj128ELb1ElEEvNS_18StoreKVCacheParamsE",
    ),
    ("attention1", "module-203-49.cubin", "_fwd_grouped_kernel_stage1"),
    ("attention2", "module-203-50.cubin", "_fwd_kernel_stage2"),
    (
        "add_rms_norm",
        "module-203-41.cubin",
        "kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_at__tensorptrbf16gmemalign128oi64102410241_tensorptrbf16gmemalign128oi64102410241_tensorptrbf16gme_0",
    ),
    (
        "silu",
        "module-203-42.cubin",
        "_ZN6sglang18act_and_mul_kernelI13__nv_bfloat16LNS_14ActivationKindE0ELb1ELb0ELb0ELb0ELb0ELb0EEEvNS_16ActivationParamsE",
    ),
    (
        "splitk",
        "module-203-51.cubin",
        "_ZN8cublasLt19splitKreduce_kernelILi32ELi16Ei13__nv_bfloat16S1_fS1_Lb0ES1_S1_S1_Lb1ELb0ELb0ELb0EEEvNS_18cublasSplitKParamsIT4_EEPKT2_PKT8_PT7_PT3_PKS3_SG_PKT9_S7_PSH_PvlPS3_PiSM_SM_SG_SG_SG_SG_SG_",
    ),
    (
        "cast",
        "module-203-31.cubin",
        "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE5_clEvEUlfE_St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_",
    ),
    (
        "argmax",
        "module-203-32.cubin",
        "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_9ArgMaxOpsIfEEjlLi4ELi4EEEEEvT1_",
    ),
    ("prefill_attention", "module-203-40.cubin", "_fwd_kernel"),
    (
        "prefill_qkv_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align8EEvNT_6ParamsE",
    ),
    (
        "prefill_output_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x10_tn_align8EEvNT_6ParamsE",
    ),
    (
        "prefill_gate_up_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8EEvNT_6ParamsE",
    ),
    (
        "prefill_down_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemv",
        "gemv.cubin",
        "_ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi6ELb0E18cublasGemvParamsExIi30cublasGemvTensorStridedBatchedIKS2_ES6_S4_IS2_EfEEENSt9enable_ifIXntT5_EvE4typeET11_",
    ),
    (
        "gemm_w32_k128",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_w32_k64",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x2_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_w16_stage1",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_t64_k32_s6",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_t128x64_k64",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_t128x64_k32",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_32x6_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_t64x128_k64",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x3_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_t64x256_k32",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x256_32x4_tn_align8EEvNT_6ParamsE",
    ),
    (
        "gemm_t128x256_k32",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8EEvNT_6ParamsE",
    ),
]


# Original FlashInfer0.7.2 SM120 BF16 kernel/compiler identities.
FLASHINFER = {
    "fi_ragged16": "_ZN10flashinfer35BatchPrefillWithRaggedKVCacheKernelINS_12KernelTraitsILNS_8MaskModeE1ELj16ELj1ELj1ELj8ELj8ELj1ELj4ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE12RaggedParamsEEvT0_",
    "fi_ragged64": "_ZN10flashinfer35BatchPrefillWithRaggedKVCacheKernelINS_12KernelTraitsILNS_8MaskModeE1ELj64ELj1ELj4ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE12RaggedParamsEEvT0_",
    "fi_ragged128": "_ZN10flashinfer35BatchPrefillWithRaggedKVCacheKernelINS_12KernelTraitsILNS_8MaskModeE1ELj128ELj2ELj2ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE12RaggedParamsEEvT0_",
    "fi_paged16": "_ZN10flashinfer34BatchPrefillWithPagedKVCacheKernelILb1ENS_12KernelTraitsILNS_8MaskModeE0ELj16ELj1ELj1ELj8ELj8ELj1ELj4ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE11PagedParamsEEvT1_",
    "fi_paged64": "_ZN10flashinfer34BatchPrefillWithPagedKVCacheKernelILb1ENS_12KernelTraitsILNS_8MaskModeE0ELj64ELj1ELj4ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE11PagedParamsEEvT1_",
    "fi_paged128": "_ZN10flashinfer34BatchPrefillWithPagedKVCacheKernelILb1ENS_12KernelTraitsILNS_8MaskModeE0ELj128ELj2ELj2ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE11PagedParamsEEvT1_",
    "fi_decode": "_ZN10flashinfer33BatchDecodeWithPagedKVCacheKernelILNS_15PosEncodingModeE0ELj2ELj1ELj8ELj16ELj2ELj4ENS_16DefaultAttentionILb0ELb0ELb0ELb0EEE6ParamsEEvT7_",
    "fi_reduce": "_ZN10flashinfer41PersistentVariableLengthMergeStatesKernelILj8ELj16ELj8ELj4E13__nv_bfloat16S1_iEEvPT3_PfPT5_PT4_S4_jPjj",
    "fi_merge": "_ZN10flashinfer16MergeStateKernelILj8E13__nv_bfloat16S1_EEvPT0_PfS3_S4_PT1_S4_jj",
}


def select_module(directory, files, entry):
    """Resolve a producer's named ELF entry to its fixed module path."""
    directory = Path(directory)
    for name in sorted(files):
        path = directory / name
        if (
            path.parent != directory
            or path.suffix != ".cubin"
            or path.is_symlink()
            or not path.is_file()
            or not 0 < path.stat().st_size <= 128 << 20
        ):
            continue
        data = path.read_bytes()
        if data[:4] == b"\x7fELF" and entry.encode() + b"\0" in data:
            return path
    raise ValueError("Missing producer ELF entry: " + entry)


def collect(production, metadata, fault, gemv=None):
    if gemv is None:
        raise ValueError("Missing source GEMV producer input")
    gemv = Path(gemv)
    g = read_json((gemv / "gemv.json").read_bytes())
    expected_gemv = next(r for r in PRODUCTION if r[0] == "gemv")
    if (
        g.get("format") != "modelos-source-gemv-v1"
        or g.get("pass_") is not True
        or g.get("entry") != expected_gemv[2]
    ):
        raise ValueError("Different original GEMV input")
    entries = [
        dict(
            role=role,
            path=(gemv if role == "gemv" else Path(production)) / file,
            entry=entry,
            provenance="pinned production kernel; no captured parameters",
        )
        for role, file, entry in PRODUCTION
    ]
    for role, directory, name in [
        ("metadata", metadata, "metadata"),
        ("assertfail", fault, "fault"),
    ]:
        directory = Path(directory)
        receipt = read_json((directory / (name + ".json")).read_bytes())
        if not receipt.get("pass_"):
            raise ValueError("Unsuccessful native program compilation: " + role)
        entry = receipt.get("entry", receipt.get("symbol"))
        expected = dict(
            metadata="get_num_kv_splits_triton",
            assertfail="__assertfail",
        )[role]
        if entry != expected:
            raise ValueError("Unexpected native program symbol: " + role)
        extra = {}
        if role == "metadata":
            constants = receipt["constants"]
            maximum = constants["MAX_NUM_SEQ"]
            if (
                type(maximum) is not int
                or not 1 <= maximum <= 8192
                or maximum & (maximum - 1)
                or constants.get("num_group") != 1
                or receipt["block"] != [128, 1, 1]
                or receipt["grid"] != [1, 1, 1]
            ):
                raise ValueError("Unsupported engine metadata specialization")
            extra = dict(
                max_sequences=maximum, dynamic_shared=receipt["dynamic_shared"]
            )
        entries.append(
            dict(
                role=role,
                path=directory / (name + ".cubin"),
                entry=entry,
                provenance=dict(receipt=str(directory / (name + ".json"))),
                **extra,
            )
        )
        if role == "assertfail":
            # NVIDIA's __assertfail calls its syscall table, a second driver
            # module that the first is bound to at load.
            if receipt.get("asm_symbol") != "__cuda_syscall_asmFuncs":
                raise ValueError("Missing syscall table of the assertion function")
            entries.append(
                dict(
                    role="assertfail_asm",
                    path=directory / (name + "-asm.cubin"),
                    entry=receipt["asm_symbol"],
                    provenance=dict(receipt=str(directory / (name + ".json"))),
                )
            )
    return entries


def attention_entries(directory):
    """Admit original compiler images/resources, never launch/plan templates."""
    directory = Path(directory)
    receipt = directory / "inventory.json"
    inventory = read_json(receipt.read_bytes())
    if (
        inventory.get("format") != "modelos-source-attention-inventory-v1"
        or inventory.get("pass_") is not True
        or inventory["workload"].get("flashinfer") != "0.7.2"
    ):
        raise ValueError("Unqualified original attention producer")
    profiles = {}
    profile_path = directory / "driver-layouts.jsonl"
    for line in profile_path.read_text().splitlines():
        row = read_json(line.encode())
        name = row["name"]
        if name in profiles and any(
            profiles[name][k] != row[k]
            for k in (
                "layout",
                "registers",
                "shared",
                "max_active_blocks_per_sm",
                "threads",
                "dynamic_shared",
                "local_bytes",
            )
        ):
            raise ValueError("Conflicting attention resource admission")
        profiles[name] = row
    entries = []
    for role, entry in FLASHINFER.items():
        if not any(launch["name"] == entry for launch in inventory["launches"]):
            raise ValueError("Missing original attention kernel: " + role)
        row = profiles[entry]
        if (
            row["local_bytes"] != 0
            or row["shared"] != 0
            or row["threads"] != (256 if role == "fi_merge" else 128)
            or type(row["max_active_blocks_per_sm"]) is not int
            or not 1 <= row["max_active_blocks_per_sm"] <= 32
        ):
            raise ValueError("Unsupported original attention resources: " + role)
        candidate = select_module(directory, inventory["files"], entry)
        entries.append(
            dict(
                role=role,
                path=candidate,
                entry=entry,
                occupancy=row["max_active_blocks_per_sm"],
                dynamic_shared=row["dynamic_shared"],
                provenance=dict(
                    compiler="original FlashInfer0.7.2 CUDA13 SM120", input=str(receipt)
                ),
            )
        )
    return entries


def module_origin(row):
    """Producer-assigned original module/file name, never a content digest."""
    origin = row.get('origin')
    if origin is not None and (not isinstance(origin, str) or not 0 < len(origin) <= 512
            or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-/:' for c in origin)):
        raise ValueError('Invalid original native module origin')
    return origin


def pack(entries, output, *, family=None):
    """Stream one owned input pack. It has no addresses or launch descriptors."""
    if (
        not entries
        or len(entries) > 64
        or len({r["role"] for r in entries}) != len(entries)
    ):
        raise ValueError("Empty, duplicate or oversized native program catalogue")
    origins, paths = {}, {}
    for row in entries:
        origin = module_origin(row)
        if (
            not isinstance(row["entry"], str)
            or not 0 < len(row["entry"].encode()) <= 4096
            or "\0" in row["entry"]
        ):
            raise ValueError("Invalid native entry symbol")
        path = Path(row["path"])
        if origin is not None:
            identity = str(path.resolve())
            if origin in origins and origins[origin] != identity or identity in paths and paths[identity] != origin:
                raise ValueError('Conflicting original module/file origin')
            origins[origin] = identity
            paths[identity] = origin
        if not 0 < path.stat().st_size <= 128 << 20:
            raise ValueError("Missing or changed native cubin: " + row["role"])
        with path.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                raise ValueError("Native program is not an ELF input")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    partial = output / "programs.bin.next"
    objects = []
    try:
        shared = {}
        with partial.open("xb") as payload:
            for row in entries:
                identity = str(Path(row["path"]).resolve())
                if identity not in shared:
                    offset = (payload.tell() + 4095) & ~4095
                    payload.write(bytes(offset - payload.tell()))
                    size = 0
                    with Path(row["path"]).open("rb") as stream:
                        while data := stream.read(1 << 20):
                            payload.write(data)
                            size += len(data)
                    shared[identity] = (offset, size)
                offset, size = shared[identity]
                fields = (
                    "role",
                    "origin",
                    "source_group",
                    "source_file",
                    "entry",
                    "provenance",
                    "max_sequences",
                    "dynamic_shared",
                    "occupancy",
                    "parameter_bytes",
                    "shared_section_bytes",
                    "local_bytes",
                    "imports",
                    "function_only",
                )
                objects.append(
                    dict(
                        {k: v for k, v in row.items() if k in fields},
                        offset=offset,
                        bytes=size,
                    )
                )
        binary = output / "programs.bin"
        size = partial.stat().st_size
        partial.replace(binary)
        manifest = dict(
            format="modelos-native-programs-v1",
            producer_commit=producer_commit(),
            programs=objects,
            payload=dict(file=binary.name, bytes=size),
            boundary="immutable ELF inputs; runtime owns loading, launches, placement and fences",
        )
        if family is not None:
            manifest["family"] = family
        (output / "programs.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        partial.unlink(missing_ok=True)
        (output / "programs.bin").unlink(missing_ok=True)
        (output / "programs.json").unlink(missing_ok=True)
        raise


def prepare(production, metadata, fault, output, *, gemv):
    return pack(collect(production, metadata, fault, gemv), output)
