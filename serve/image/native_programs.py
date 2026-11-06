"""Immutable native kernel inputs; the OS chooses every launch and placement.

Production modules are pinned kernel binaries, without captured arguments,
QMDs or a model graph. Runtime ELF loading still validates the actual entries.
"""

import hashlib
import json
from pathlib import Path

from serve.image.native_model import digest, read_json

ROOT = Path(__file__).resolve().parents[2]

# Common CUDA/SGLang kernel identities from the frozen production toolchain.
PRODUCTION = [
    (
        "embedding",
        "module-203-43.cubin",
        "_ZN2at6native44_GLOBAL__N__b23ef953_11_Indexing_cu_89862edb21indexSelectSmallIndexIN3c108BFloat16EljLi2ELi2ELin2EEEvNS_4cuda6detail10TensorInfoIT_T1_EENS7_IKS8_S9_EENS7_IKT0_S9_EEiiS9_l",
        "bf022e58edf389b1e8cc1aa3d9097712a959fb62dd562eac974b100d0ae270d6",
    ),
    (
        "rms_norm",
        "module-203-34.cubin",
        "kernel_cutlass_kernel_flashinfernormkernelsrmsnormRMSNormKernel_object_at__tensorptrbf16gmemalign128oi64102410241_tensorptrbf16gmemalign16o10241_tensorptrbf16gmemalign128oi64102410241___T_0",
        "22a702f2aaa497a6962cea9e336c5b53fe4b28ceb45735f3f50a244227d74be2",
    ),
    (
        "gemm",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8EEvNT_6ParamsE",
        "6bdc5d10d01e5a6a75c5916d42f881d9b04ae720fe89c3481b73f44838aa1148",
    ),
    (
        "qk_norm",
        "module-203-37.cubin",
        "_ZN6sglang22fused_qknorm_half_warpILb1E13__nv_bfloat16EEvNS_12QKNormParamsE",
        "26b620d2083c4db31ed69c171a5eefea459ef46b3533c5f14894d6b09a17604c",
    ),
    (
        "rope",
        "module-203-38.cubin",
        "_ZN6sglang17fused_rope_kernelILb1ELl128ELb1E13__nv_bfloat16S1_lLj16EEEvNS_15FusedRopeParamsE",
        "98d7e3a2a56c4f2b2f6f4bfbaf2df74ea817f35fb168acb478ce4e85129a336b",
    ),
    (
        "kv_store",
        "module-203-39.cubin",
        "_ZN6sglang20store_kvcache_kernelILl2048ELl2048ELj128ELb1ElEEvNS_18StoreKVCacheParamsE",
        "0bbbed583c5d101cc984a6097ac8c029d8215743e60a77627c92bea4edc913d3",
    ),
    (
        "attention1",
        "module-203-49.cubin",
        "_fwd_grouped_kernel_stage1",
        "42a5e0f3da5c0cdf9878603be7bc36ec1d227b7673146a38c7806d20ac6c66db",
    ),
    (
        "attention2",
        "module-203-50.cubin",
        "_fwd_kernel_stage2",
        "49903a4167aed40a380ed9a4d06ff9472e5ce8389e96aa2c763283f5df49c84f",
    ),
    (
        "add_rms_norm",
        "module-203-41.cubin",
        "kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_at__tensorptrbf16gmemalign128oi64102410241_tensorptrbf16gmemalign128oi64102410241_tensorptrbf16gme_0",
        "71b65da4629a83461e17227f7b7b0e6be88d1fe788b31a9152bd778ca742e37f",
    ),
    (
        "silu",
        "module-203-42.cubin",
        "_ZN6sglang18act_and_mul_kernelI13__nv_bfloat16LNS_14ActivationKindE0ELb1ELb0ELb0ELb0ELb0ELb0EEEvNS_16ActivationParamsE",
        "4b066432c7a0802eac84bd5edab5c1ee572271f2486cc60f62c1741f62ccb0f9",
    ),
    (
        "splitk",
        "module-203-51.cubin",
        "_ZN8cublasLt19splitKreduce_kernelILi32ELi16Ei13__nv_bfloat16S1_fS1_Lb0ES1_S1_S1_Lb1ELb0ELb0ELb0EEEvNS_18cublasSplitKParamsIT4_EEPKT2_PKT8_PT7_PT3_PKS3_SG_PKT9_S7_PSH_PvlPS3_PiSM_SM_SG_SG_SG_SG_SG_",
        "cb7ede34ccb3a384d2b82284a93f0521b746ef3b0a9e05e76ec5ed5eefe72bb7",
    ),
    (
        "cast",
        "module-203-31.cubin",
        "_ZN2at6native27unrolled_elementwise_kernelIZZZNS0_23direct_copy_kernel_cudaERNS_18TensorIteratorBaseEENKUlvE1_clEvENKUlvE5_clEvEUlfE_St5arrayIPcLm2EELi4E23TrivialOffsetCalculatorILi1EjESB_NS0_6memory12LoadWithCastILi1EEENSC_13StoreWithCastILi1EEEEEviT_T0_T2_T3_T4_T5_",
        "56fb0d2b99f11b8fcdcd8e636897419a7cc1fec33a9ef3177e2d136333e2b668",
    ),
    (
        "argmax",
        "module-203-32.cubin",
        "_ZN2at6native13reduce_kernelILi512ELi1ENS0_8ReduceOpIfNS0_9ArgMaxOpsIfEEjlLi4ELi4EEEEEvT1_",
        "14cfcf9a79e7a415c138850f7e309d17b5c5e4944280366105236e788a7bec1f",
    ),
    (
        "prefill_attention",
        "module-203-40.cubin",
        "_fwd_kernel",
        "68c894d3ec1b674c7bc3b408084f6716334c26d7e4297dadb68f4a8cc2624d56",
    ),
    (
        "prefill_qkv_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_32x4_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "prefill_output_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x10_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "prefill_gate_up_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_256x128_32x3_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "prefill_down_gemm",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_64x6_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "gemv",
        "gemv.cubin",
        "_ZN8internal5gemvx6kernelIii13__nv_bfloat16S2_S2_fLb0ELb1ELb1ELb0ELi6ELb0E18cublasGemvParamsExIi30cublasGemvTensorStridedBatchedIKS2_ES6_S4_IS2_EfEEENSt9enable_ifIXntT5_EvE4typeET11_",
        "dc4d0f9a9a0ed68a6d9bd2e7abc19d7a8cf6de5609bcc71d0f56aaa7b9343b75",
    ),
    (
        "gemm_w32_k128",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_tn_align8EEvNT_6ParamsE",
        "6bdc5d10d01e5a6a75c5916d42f881d9b04ae720fe89c3481b73f44838aa1148",
    ),
    (
        "gemm_w32_k64",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_64x2_tn_align8EEvNT_6ParamsE",
        "6bdc5d10d01e5a6a75c5916d42f881d9b04ae720fe89c3481b73f44838aa1148",
    ),
    (
        "gemm_w16_stage1",
        "module-203-44.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8EEvNT_6ParamsE",
        "6bdc5d10d01e5a6a75c5916d42f881d9b04ae720fe89c3481b73f44838aa1148",
    ),
    (
        "gemm_t64_k32_s6",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I66cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x64_32x6_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "gemm_t128x64_k64",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "gemm_t128x64_k32",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_32x6_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "gemm_t64x128_k64",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I67cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_64x128_64x3_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
    (
        "gemm_t128x256_k32",
        "module-203-36.cubin",
        "_ZN7cutlass7Kernel2I68cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x256_32x3_tn_align8EEvNT_6ParamsE",
        "1c54dc88b4166bc8c73c55acdedfa9b8634caea3bd41c5735b433374564394a6",
    ),
]


# Original FlashInfer0.7.2 SM120 BF16 Qwen kernel/compiler identities.
FLASHINFER = {
    "fi_ragged16": (
        "_ZN10flashinfer35BatchPrefillWithRaggedKVCacheKernelINS_12KernelTraitsILNS_8MaskModeE1ELj16ELj1ELj1ELj8ELj8ELj1ELj4ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE12RaggedParamsEEvT0_",
        "c6494cc780e667d04dd464f5be1f6e546ed823216374fdf912943d12219620fb",
    ),
    "fi_ragged64": (
        "_ZN10flashinfer35BatchPrefillWithRaggedKVCacheKernelINS_12KernelTraitsILNS_8MaskModeE1ELj64ELj1ELj4ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE12RaggedParamsEEvT0_",
        "c6494cc780e667d04dd464f5be1f6e546ed823216374fdf912943d12219620fb",
    ),
    "fi_ragged128": (
        "_ZN10flashinfer35BatchPrefillWithRaggedKVCacheKernelINS_12KernelTraitsILNS_8MaskModeE1ELj128ELj2ELj2ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE12RaggedParamsEEvT0_",
        "c6494cc780e667d04dd464f5be1f6e546ed823216374fdf912943d12219620fb",
    ),
    "fi_paged16": (
        "_ZN10flashinfer34BatchPrefillWithPagedKVCacheKernelILb1ENS_12KernelTraitsILNS_8MaskModeE0ELj16ELj1ELj1ELj8ELj8ELj1ELj4ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE11PagedParamsEEvT1_",
        "1ab99b40213b12848f21e39dfdf9c3ef33e769f37f96d4373d577edf421f4365",
    ),
    "fi_paged64": (
        "_ZN10flashinfer34BatchPrefillWithPagedKVCacheKernelILb1ENS_12KernelTraitsILNS_8MaskModeE0ELj64ELj1ELj4ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE11PagedParamsEEvT1_",
        "1ab99b40213b12848f21e39dfdf9c3ef33e769f37f96d4373d577edf421f4365",
    ),
    "fi_paged128": (
        "_ZN10flashinfer34BatchPrefillWithPagedKVCacheKernelILb1ENS_12KernelTraitsILNS_8MaskModeE0ELj128ELj2ELj2ELj8ELj8ELj4ELj1ELNS_15PosEncodingModeE0E13__nv_bfloat16S4_S4_fiNS_16DefaultAttentionILb0ELb0ELb0ELb0EEELb1EEE11PagedParamsEEvT1_",
        "1ab99b40213b12848f21e39dfdf9c3ef33e769f37f96d4373d577edf421f4365",
    ),
    "fi_decode": (
        "_ZN10flashinfer33BatchDecodeWithPagedKVCacheKernelILNS_15PosEncodingModeE0ELj2ELj1ELj8ELj16ELj2ELj4ENS_16DefaultAttentionILb0ELb0ELb0ELb0EEE6ParamsEEvT7_",
        "4df81cb0f85a9ad881c7f71e96d89f3902d7ea8e4ca42c54b2b8e9d41a2ca001",
    ),
    "fi_reduce": (
        "_ZN10flashinfer41PersistentVariableLengthMergeStatesKernelILj8ELj16ELj8ELj4E13__nv_bfloat16S1_iEEvPT3_PfPT5_PT4_S4_jPjj",
        "1ab99b40213b12848f21e39dfdf9c3ef33e769f37f96d4373d577edf421f4365",
    ),
    "fi_merge": (
        "_ZN10flashinfer16MergeStateKernelILj8E13__nv_bfloat16S1_EEvPT0_PfS3_S4_PT1_S4_jj",
        "40374649ea0fdb735600c41f4d44495d5a2202580135b7150dbd52f42bf85ead",
    ),
}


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
        or g.get("cubin_sha256") != expected_gemv[3]
    ):
        raise ValueError("Different original GEMV input")
    entries = [
        dict(
            role=role,
            path=(gemv if role == "gemv" else Path(production)) / file,
            entry=entry,
            sha256=sha,
            provenance="pinned production kernel; no captured parameters",
        )
        for role, file, entry, sha in PRODUCTION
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
                or receipt["source_sha256"]
                != "8aa5db57763f5ecfb01a05beba74791d0bf3921952c789d8a8432abf25c231ca"
            ):
                raise ValueError("Unsupported engine metadata specialization")
            extra = dict(max_sequences=maximum, dynamic_shared=receipt["dynamic_shared"])
        else:
            source = ROOT / "serve/gpu-native/fault.ptx"
            if digest(source) != receipt["source_sha256"]:
                raise ValueError("Compiled native program source changed: " + role)
        entries.append(
            dict(
                role=role,
                path=directory / (name + ".cubin"),
                entry=entry,
                sha256=receipt["cubin_sha256"],
                provenance=dict(
                    receipt_sha256=digest(directory / (name + ".json")),
                    source_sha256=receipt["source_sha256"],
                ),
                **extra,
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
    if digest(profile_path) != inventory["files"][profile_path.name]:
        raise ValueError("Changed attention resources")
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
    for role, (entry, sha) in FLASHINFER.items():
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
        candidates = [
            directory / name
            for name, pin in inventory["files"].items()
            if name.endswith(".cubin") and pin == sha
        ]
        if not candidates or digest(candidates[0]) != sha:
            raise ValueError("Changed original attention compiler image: " + role)
        entries.append(
            dict(
                role=role,
                path=candidates[0],
                entry=entry,
                sha256=sha,
                occupancy=row["max_active_blocks_per_sm"],
                dynamic_shared=row["dynamic_shared"],
                provenance=dict(
                    compiler="original FlashInfer0.7.2 CUDA13 SM120", input_sha256=digest(receipt)
                ),
            )
        )
    return entries


def pack(entries, output):
    """Stream one owned input pack. It has no addresses or launch descriptors."""
    if not entries or len(entries) > 64 or len({r["role"] for r in entries}) != len(entries):
        raise ValueError("Empty, duplicate or oversized native program catalogue")
    for row in entries:
        if (
            not isinstance(row["entry"], str)
            or not 0 < len(row["entry"].encode()) <= 4096
            or "\0" in row["entry"]
        ):
            raise ValueError("Invalid native entry symbol")
        path = Path(row["path"])
        if not 0 < path.stat().st_size <= 128 << 20 or digest(path) != row["sha256"]:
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
                if row["sha256"] in shared:
                    offset, size = shared[row["sha256"]]
                    if digest(row["path"]) != row["sha256"]:
                        raise ValueError("Aliased cubin changed during packing")
                    objects.append(
                        dict(
                            {k: v for k, v in row.items() if k != "path"}, offset=offset, bytes=size
                        )
                    )
                    continue
                offset = (payload.tell() + 4095) & ~4095
                payload.write(bytes(offset - payload.tell()))
                observed, size = hashlib.sha256(), 0
                with Path(row["path"]).open("rb") as stream:
                    while data := stream.read(1 << 20):
                        payload.write(data)
                        observed.update(data)
                        size += len(data)
                if observed.hexdigest() != row["sha256"]:
                    raise ValueError("Native cubin changed during packing")
                shared[row["sha256"]] = (offset, size)
                objects.append(
                    dict({k: v for k, v in row.items() if k != "path"}, offset=offset, bytes=size)
                )
        binary = output / "programs.bin"
        sha, size = digest(partial), partial.stat().st_size
        partial.replace(binary)
        manifest = dict(
            format="modelos-native-programs-v1",
            programs=objects,
            payload=dict(file=binary.name, bytes=size, sha256=sha),
            boundary="immutable ELF inputs; runtime owns loading, launches, placement and fences",
        )
        (output / "programs.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        partial.unlink(missing_ok=True)
        (output / "programs.bin").unlink(missing_ok=True)
        (output / "programs.json").unlink(missing_ok=True)
        raise


def prepare(production, metadata, fault, output, *, gemv):
    return pack(collect(production, metadata, fault, gemv), output)
