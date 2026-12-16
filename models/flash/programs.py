"""Strata's prompt-path kernel modules for the Flash Image.

Prefill::run_impl (src/prefill/prefill.cpp) launches these kernels. They come
from the same Strata executable whose Programs the Image already holds, as its
fatbin carries them for this device: nothing is recompiled or generated. A
kernel is named by its namespace and by the identifier and template arguments
in its mangled name; the anonymous-namespace part that differs per build is
not part of the key. The runtime refers to a kernel by its row in STABLE_KERNELS.

The dense products Strata hands to cuBLAS come from cuBLASLt's own device
modules (the CUPTI capture of Strata's prefill saved them); an empty namespace
names such an unmangled kernel by its whole mangled name.
"""
import re
import struct
import subprocess
from pathlib import Path

from kernels.capture.image.nvidia_device import extract as nvidia_device
from tools.paths import paths

def mmq_table(directory, device, types):
    """Read ggml's own host configuration through the Rust offline bridge."""
    from kernels.capture.mmq import table
    return table(directory, device, types)

# (name, namespace, identifier, template arguments as mangled). The prompt
# path's operation vocabulary is consumed by the Rust Flash Program compiler.
KERNELS = [
    ('broadcast', '6strata7prefill', 'gr_broadcast_kernel', ''),
    ('norm_rs', '6strata7prefill', 'gr_norm_rs_kernel', ''),
    ('silu', '6strata7prefill', 'gr_silu_kernel', ''),
    ('mix_r', '6strata7prefill', 'gr_mix_r_kernel', ''),
    ('write', '6strata7prefill', 'gr_write_kernel', ''),
    ('write_norm_rs', '6strata7prefill', 'gr_write_norm_rs_kernel', ''),
    ('gdn_gates', '6strata7prefill', 'gdn_gates_kernel', ''),
    ('gdn_conv', '6strata7prefill', 'gdn_conv_kernel', ''),
    ('gdn_conv_tiled', '6strata7prefill', 'gdn_conv_tiled_kernel', ''),
    ('gdn_conv_hist', '6strata7prefill', 'gdn_conv_hist_kernel', ''),
    ('gdn_l2', '6strata7prefill', 'gdn_l2_kernel', ''),
    ('gdn_rec_kh3', '6strata7prefill', 'gdn_rec_kh3_kernel', ''),
    ('gdn_chunk_prep', '6strata7prefill', 'gdn_chunk_prep_kernel', ''),
    ('gdn_chunk_scan', '6strata7prefill', 'gdn_chunk_scan_kernel', ''),
    ('upmix', '6strata7prefill', 'gr_upmix_cuda_kernel', ''),
    ('gdn_rec_kh', '6strata7prefill', 'gdn_rec_kh_kernel', ''),
    ('gdn_out_norm', '6strata7prefill', 'gdn_out_norm_kernel', ''),
    ('to_f16', '6strata7prefill', 'to_f16_kernel', ''),
    ('to_bf16', '6strata7prefill', 'to_bf16_kernel', ''),
    ('route16', '6strata7prefill', 'route_kernel', 'ILi16EE'),
    ('swiglu_pair', '6strata7prefill', 'swiglu_pair_kernel', ''),
    ('moe_combine', '6strata7prefill', 'moe_combine_kernel', ''),
    ('moe_combine_write_norm_rs', '6strata7prefill', 'moe_combine_write_norm_rs_kernel', ''),
    ('moe_combine4', '6strata7prefill', 'moe_combine4_kernel', ''),
    ('dequant_q2_0', '6strata7kernels', 'dequant_kernel', 'ILi42ENS1_3H16ELb0EE'),
    ('dequant_iq4_xs_f32', '6strata7kernels', 'dequant_kernel', 'ILi23EfLb0EE'),
    ('ple_rms', '6strata7kernels', 'rms_rep_kernel', '', 'native_ple_postops_cu'),
    ('ple_gate', '6strata7kernels', 'gate_kernel', '', 'native_ple_postops_cu'),
    ('ple_broadcast', '6strata7kernels', 'broadcast_batch_kernel', '', 'native_ple_postops_cu'),
    ('ple_conv_residual', '6strata7kernels', 'conv_residual_batch_kernel', '', 'native_ple_postops_cu'),
    ('ple_history_rows', '6strata7kernels', 'history_batch_kernel', '', 'native_ple_postops_cu'),
    ('fwht256', '6strata7kernels', 'fwht256_kernel', ''),
    ('rope', '6strata7prefill', 'rope_kernel', 'ILb1E'),
    ('rms_rows', '6strata7prefill', 'rms_rows_kernel', ''),
    ('split_q', '6strata7prefill', 'split_q_kernel', ''),
    ('gate_attn', '6strata7prefill', 'gate_attn_kernel', ''),
    ('kv_append', '6strata7prefill', 'kv_append_kernel', ''),
    ('indexer_first', '6strata7kernels', 'append_first', 'ILb1E'),
    ('indexer_blocks', '6strata7kernels', 'append_blocks', 'ILb1E'),
    ('indexer_tail', '6strata7kernels', 'append_tail', ''),
    ('scores_tc', '6strata7kernels', 'block_scores_tc_kernel', ''),
    ('scores_tail', '6strata7kernels', 'block_scores_tail_kernel', ''),
    ('topk_reg', '6strata7kernels', 'block_topk_reg_kernel', 'ILi33E'),
    ('prompt_attn', '6strata7kernels', 'prompt_attn_i8v3_kernel', ''),
    ('cutlass_bf16_128x64', '', '_ZN7cutlass7Kernel2I57cutlass_80_tensorop_s16816gemm_bf16_128x64_64x3_tn_align8EEvNT_6ParamsE', ''),
    ('cutlass_f16_128x64', '', '_ZN7cutlass7Kernel2I56cutlass_80_tensorop_s16816gemm_f16_128x64_64x3_tn_align8EEvNT_6ParamsE', ''),
    ('cutlass_bf16_64x64', '', '_ZN7cutlass7Kernel2I56cutlass_80_tensorop_s16816gemm_bf16_64x64_64x6_tn_align8EEvNT_6ParamsE', ''),
    ('cutlass_f16_64x64', '', '_ZN7cutlass7Kernel2I55cutlass_80_tensorop_s16816gemm_f16_64x64_64x6_tn_align8EEvNT_6ParamsE', ''),
    ('group_gather', '6strata7prefill3mmq', 'copy16_group_kernel', ''),
    ('mmq_swiglu', '6strata7prefill3mmq', 'swiglu_kernel', ''),
    ('mmvf_32', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi32ELi8ELb0E'),
    ('mmvf_64', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi64ELi8ELb0E'),
    ('mmvf_96', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi96ELi8ELb0E'),
    ('mmvf_128', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi128ELi8ELb0E'),
    ('mmvf_160', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi160ELi8ELb0E'),
    ('mmvf_192', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi192ELi8ELb0E'),
    ('mmvf_224', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi224ELi8ELb0E'),
    ('mmvf_256', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel', 'ILi256ELi8ELb0E'),
    ('dequant_q4_k', '6strata7kernels', 'dequant_kernel', 'ILi12ENS1_3H16ELb0EE'),
    ('dequant_q5_k', '6strata7kernels', 'dequant_kernel', 'ILi13ENS1_3H16ELb0EE'),
    ('dequant_q8_0', '6strata7kernels', 'dequant_kernel', 'ILi8ENS1_3H16ELb0EE'),
    ('dequant_q6_k', '6strata7kernels', 'dequant_kernel', 'ILi14ENS1_3H16ELb0EE'),
    ('dequant_iq4_xs', '6strata7kernels', 'dequant_kernel', 'ILi23ENS1_3H16ELb0EE'),
    ('dequant_iq4_nl', '6strata7kernels', 'dequant_kernel', 'ILi20ENS1_3H16ELb0EE'),
    ('group_count', '6strata7prefill5fused', 'count_kernel', ''),
    ('group_place', '6strata7prefill5fused', 'place_kernel', ''),
    ('choice_scan', '6strata7prefill5fused', 'scan_kernel', ''),
    ('choice_map', '6strata7kernels', 'map_ids_kernel', ''),
    ('choice_patch', '6strata7kernels', 'res_patch_kernel', ''),
    ('choice_gather', '6strata7kernels', 'gather_rows_kernel', 'I5uint4E'),
    ('choice_diagonal', '6strata7kernels', 'copy_rows_strided_kernel', ''),
    ('choice_copy', '6strata7kernels', 'copy_i32_from_mapped_kernel', ''),
]

# Optional existing cuBLAS modules. Input presence determines the catalogue;
# old Images without a captured reducer retain their original dispatch ABI.
PARALLEL_REDUCER = '_ZN8cublasLt19splitKreduce_kernelILi32ELi16EiffffLb0EfffLb1ELb0ELb0ELb0EEEvNS_18cublasSplitKParamsIT4_EEPKT2_PKT8_PT7_PT3_PKS2_SF_PKT9_S6_PSG_PvlPS2_PiSL_SL_SF_SF_SF_SF_SF_'
PARALLEL_KERNELS = [
    ('cutlass_bf16_64x64_k32', '', '_ZN7cutlass7Kernel2I57cutlass_80_tensorop_s16816gemm_bf16_64x64_32x10_tn_align8EEvNT_6ParamsE', ''),
    ('cutlass_f16_64x64_k32', '', '_ZN7cutlass7Kernel2I56cutlass_80_tensorop_s16816gemm_f16_64x64_32x10_tn_align8EEvNT_6ParamsE', ''),
    ('cutlass_split_reduce', '', PARALLEL_REDUCER, ''),
]

# Additional native decode and E-9 entries. These keep slots after the existing
# stable prompt roles; an old recipe without the original IQ module stays valid.
DRAFT_KERNELS = [
    ('native_embedding', '6strata7kernels', 'embed_rows_kernel', '', 'iq_kernels_cu'),
    ('broadcast_streams', '6strata7kernels', 'broadcast_streams_kernel', ''),
    ('mtp_iota', '6strata7prefill3mmq', 'iota_kernel', ''),
    ('mtp_add_streams', '6strata7kernels', 'add_streams_broadcast_kernel', ''),
    ('mtp_grouped_norm', '6strata7kernels', 'norm_grouped', 'ILi1024EE', 'native_qsa_cu'),
]
# FusedGr's ordinary v4 variants compute the same values without PDL; the
# source's generic eight-row instantiation also accepts a seven-row tail.
NATIVE_HC_KERNELS = [
    (f'native_gr_{direction}_{rows}', '6strata7kernels', f'gr_{direction}_v4_kernel',
     f'ILi{rows}ELb{int(rows<=6)}ELb0E'+('Li2E' if direction=='down' else '')+'E', 'fused_gr_cu')
    for rows in (1,2,3,4,5,6,8) for direction in ('down','up')
]

# Original verifier GDN entries; keep prior stable roles in place.
NATIVE_GDN_KERNELS = [
    (f'native_gdn_ab_{rows}', '6strata7kernels', 'gdn_ab_multi_kernel',
     f'ILi{rows}ELb{int(rows<=6)}EE', 'verify_kernels_cu')
    for rows in (1,2,3,4,5,6,8)
] + [
    ('native_gdn_conv', '6strata7kernels', 'gdn_conv_l2_multi_kernel', '', 'verify_kernels_cu'),
] + [
    (f'native_gdn_step_{all_out}_{q8}', '6strata7kernels', 'gdn_step_norm_multi_kernel',
     f'ILb{all_out}ELb{q8}EE', 'verify_kernels_cu')
    for all_out in (0,1) for q8 in (0,1)
]

# Original accepted-prefix state Commit entries, with the source's batched
# layer operand ABI. Declarations only; the owner supplies views and verdicts.
NATIVE_COMMIT_KERNELS = [
    ('native_commit_conv', '6strata7kernels', 'gdn_conv_commit_layers_kernel', '', 'verify_kernels_cu'),
    ('native_commit_state', '6strata7kernels', 'gdn_step_commit_layers_kernel', '', 'verify_kernels_cu'),
    ('native_commit_ple', '6strata7kernels', 'copy_indexed_kernel', '', 'verify_kernels_cu'),
] + [
    (f'native_commit_index_{table}', '6strata7kernels', 'append_layers',
     f'ILb{table}EE', 'native_qsa_indexer_cu')
    for table in (0,1)
]

# The original unpacked GDN projection vocabulary, including plain
# fallback and interleaved entries. Wider IL calls instantiate R=1/2 only.
NATIVE_MMVQ_KERNELS = [
    ('native_quantize_q8_1', '6strata7kernels', 'native_quantize_q8_1_kernel', '', 'native_mmvq_cu'),
    ('native_q8_1_interleave', '6strata7kernels', 'native_q8_1_interleave_kernel', '', 'native_mmvq_cu'),
] + [
    (f'native_{kind}_{small}', '6strata7kernels', f'native_{kind}_mmvq_kernel',
     f'ILb{small}EE', 'native_mmvq_cu')
    for kind in ('q4_k','q6_k','q5_k','iq4_xs') for small in (0,1)
] + [
    (f'native_{kind}_multi_{columns}', '6strata7kernels', 'native_mmvq_multi_kernel',
     f'INS1_{len(kind)+6}{kind}TraitsELi{columns}ELi4ELi2ELb0ELb0EE', 'native_mmvq_cu')
    for kind in ('Q4K','Q6K','Q5K','IQ4XS') for columns in range(2,9)
] + [
    (f'native_{kind}_il_{columns}_{rows}', '6strata7kernels', 'native_mmvq_il_kernel',
     f'INS1_{len(kind)+2}Il{kind}ELi{columns}ELi{rows}EE', 'native_mmvq_cu')
    for kind in ('Q4K','Q6K','Q5K','IQ4XS') for columns in range(1,9)
    for rows in ((1,2,4) if columns<=4 else (1,2))
]

# Original native decode QSA operations. FWHT already has its stable role in
# KERNELS; the cache/pool format remains an Image fact, not a capture shape.
NATIVE_QSA_KERNELS = [
    (f'native_norm_rope_{tab}', '6strata7kernels', 'norm_rope_kernel',
     f'ILb{tab}EE', 'native_rope_cu') for tab in (0,1)
] + [
    (f'native_index_append_{tab}', '6strata7kernels', 'append',
     f'ILb{tab}EE', 'native_qsa_indexer_cu') for tab in (0,1)
] + [
    (f'native_kv_append_{multi}', '6strata7kernels', 'kv_append_q8_kernel',
     f'ILb{multi}EE', 'kv_q8_cu') for multi in (0,1)
] + [
    (f'native_attn_chunks_{mode}', '6strata7kernels', 'attn_chunk_kernel_pre75',
     f'ILi{mode}ELi2ELb0EE', 'qsa_decode_attn_cu') for mode in (0,1,2,3)
] + [
    ('native_attn_merge', '6strata7kernels', 'attn_merge_v2_kernel', 'ILi16EE', 'qsa_decode_attn_cu'),
    ('native_block_scores', '6strata7kernels', 'block_scores_multi_kernel', '', 'qsa_select_cu'),
    ('native_block_topk', '6strata7kernels', 'block_topk_cluster_kernel', '', 'qsa_select_cu'),
    ('native_qsa_gate', '6strata7kernels', 'gate', '', 'native_qsa_cu'),
    ('native_qsa_snapshot', '6strata7kernels', 'copy_from_mapped_kernel', '', ''),
] + [
    ('native_index_mmvf_single', '6strata7kernels', 'bf16_f32_mmvf_kernel', 'ILi256EE', 'native_bf16_cu'),
] + [
    (f'native_index_mmvf_{rows}', '6strata7kernels', 'bf16_f32_mmvf_multi_kernel',
     f'ILi256ELi{rows}ELb1EE', 'native_bf16_cu') for rows in range(2,7)
]


NATIVE_MOE_KERNELS = [
    ('native_router', '6strata7kernels', 'route', '', 'native_router_cu'),
    ('native_router_multi', '6strata7kernels', 'route_multi', '', 'native_router_cu'),
    ('native_shared_swiglu_q81', '6strata7kernels', 'native_swiglu_quantize_q8_1_kernel', '', 'native_mmvq_cu'),
    ('native_shared_sigmoid_scale', '6strata7kernels', 'sigmoid_scale_rows_vec4_kernel', '', 'shared_expert_cu'),
] + [
    (f'native_grouped_gu_{kind}_{staged}', '6strata7kernels', 'native_gu_swiglu_kernel',
     f'ILi{kind}ELb{staged}EE', 'iq_kernels_cu')
    for kind in (18,21,22) for staged in (0,1)
] + [
    ('native_grouped_gu_23_0', '6strata7kernels', 'native_gu_swiglu_kernel',
     'ILi23ELb0EE', 'iq_kernels_cu'),
] + [
    (f'native_grouped_down_{kind}_{sub16}', '6strata7kernels', 'native_down_multi_kernel',
     f'ILi{kind}ELb{sub16}EE', 'iq_kernels_cu')
    for kind in (20,42) for sub16 in (0,1)
] + [
    ('native_hit_add', '6strata7kernels', 'add_hits_kernel', '', 's2_expert_grouped_cu'),
    ('native_combine', '6strata7kernels', 'combine_k10_vec4', '', 'native_moe_cu'),
]

# Original small-block forms for the shared Expert's compiled 640-wide down
# input. These do not use the K-quant interleaved entry family.
NATIVE_MMVQ_KERNELS += [
    (f'native_small_{block}_{small}', '6strata7kernels', 'native_small_mmvq_kernel',
     f'INS1_{len(block)}{block}ELi{qi}ELb{small}EE', 'native_mmvq_cu')
    for block,qi in (('Q80Block',8),('IQ4NLBlock',4)) for small in (0,1)
] + [
    (f'native_small_{block}_multi_{columns}', '6strata7kernels', 'native_mmvq_multi_kernel',
     f'INS1_11SmallTraitsINS1_{len(block)}{block}ELi{qi}EEELi{columns}ELi4ELi2ELb0ELb0EE', 'native_mmvq_cu')
    for block,qi in (('Q80Block',8),('IQ4NLBlock',4)) for columns in range(2,9)
]



# The verifier and drafter share this original greedy picker. Cluster launch
# geometry is retained by the Rust recorder; no sampling math is generated.
NATIVE_HEAD_KERNELS = [
    ('native_greedy', '6strata7kernels', 'sampler_greedy_cluster_kernel', '', 'sampler_cu'),
]

# Boundary residual writes use the unchanged native four-stream injection ABI.
# Append after all earlier entries, including the optional head vocabulary.
NATIVE_POST_KERNELS = [
    ('native_gr_post', '6strata7kernels', 'post', '', 'native_gr_postops_cu'),
]

NATIVE_EXPERT_INPUT_KERNELS = [
    ('native_expert_quantize', '6strata7kernels', 'quantize_q8_1_kernel', '', 'iq_kernels_cu'),
]

# MTP's resident CPU-planar Experts use their original scaled-Q8_0/S2
# contract. Keep these after all earlier entries; main GGUF Experts differ.
NATIVE_MTP_EXPERT_KERNELS = [
    ('mtp_resident', '6strata7kernels', 'group_resident_kernel', '', 's2_expert_grouped_cu'),
    ('mtp_quantize_scaled', '6strata7kernels', 'quantize_q8_0_scaled_kernel', '', 'quantize_act_cu'),
    ('mtp_gu', '6strata7kernels', 'gu_grouped_t_kernel', '', 's2_expert_grouped_cu'),
    ('mtp_swiglu_scaled', '6strata7kernels', 'swiglu_quantize_q8_0_scaled_kernel', '', 's2_expert_grouped_cu'),
    ('mtp_down', '6strata7kernels', 'down_grouped_t_kernel', '', 's2_expert_grouped_cu'),
]


# Original per-row PLE history chain. Append after existing roles so no
# retained catalogue binding changes its identity.
NATIVE_PLE_KERNELS = [
    ('native_ple_norm', '6strata7kernels', 'weighted_rms_norm', 'ILi1024EE', 'native_gr_norm_cu'),
    ('native_ple_gate', '6strata7kernels', 'gate_kernel', '', 'native_ple_postops_cu'),
    ('native_ple_broadcast', '6strata7kernels', 'broadcast_kernel', '', 'native_ple_postops_cu'),
    ('native_ple_conv', '6strata7kernels', 'conv_residual_kernel', '', 'native_ple_postops_cu'),
    ('native_ple_history', '6strata7kernels', 'history_advance_kernel', '', '6_ple_cu'),
]

# Original greedy drafter tail. These roles follow the existing PLE suffix.
# The window's device plan of a layer whose routed Experts are all resident.
NATIVE_PLAN_KERNELS = [
    ('resident_plan', '6strata7kernels', 'resident_plan_kernel', '', 'verify_kernels_cu'),
]

# Qwen4-35B-A3B routed Experts (n=2048, n_ff=512) cannot use the fused
# native_gu_swiglu_kernel, which requires n=2560 (80 dots a row); its gate/up
# runs as the separate full-warp multi kernel. Not a stable row: it is added after
# the other dynamic entries so the recipe's baked MMQ role indices do not move.
NATIVE_WIDE_GU_KERNELS = [
    (f'native_gu_multi_23_{sub16}', '6strata7kernels', 'native_gu_multi_kernel',
     f'ILi23ELb0ELb{sub16}EE', 'iq_kernels_cu') for sub16 in (0,1)
]

# The kernels tools/qwen4_kernels.py builds for Qwen4-35B-A3B (Q4_K down, top_k=8
# combine, n_embd=2048 PLE post-ops). Dynamic roles, resolved only when the
# Image supplies those modules; the file name in the mangled name tells them
# from the retained n=2560 kernels.
NATIVE_QWEN4_KERNELS = [
    (f'native_down_multi_12_{sub16}', '6strata7kernels', 'native_down_multi_kernel',
     f'ILi12ELb{sub16}EE', 'qwen4_decode_cu') for sub16 in (0,1)
] + [
    ('native_combine_k8', '6strata7kernels', 'combine_k8_vec4', '', 'qwen4_decode_cu'),
] + [
    (f'native_ple_2048_{role}', '6strata7kernels', f'{kernel}_kernel', '', 'qwen4_ple_cu')
    for role, kernel in (('gate','gate'), ('broadcast','broadcast'), ('conv','conv_residual'), ('history','history_advance'))
]
# The prompt batch forms of the same post-ops (n=2048), appended after the
# decode roles so every earlier ordinal keeps its slot.
NATIVE_QWEN4_KERNELS += [
    (f'ple_2048_{role}', '6strata7kernels', f'{kernel}_kernel', '', 'qwen4_ple_cu')
    for role, kernel in (('rms','rms_rep'), ('broadcast','broadcast_batch'),
                         ('conv_residual','conv_residual_batch'), ('history_rows','history_batch'))
]

# The 256-expert, top-8 router the Qwen4 decode path dispatches (the retained route kernel picks ten).
NATIVE_QWEN4_KERNELS.append(('native_router_topk_256_8', '6strata7kernels', 'route_topk', 'ILi256ELi8EE', 'qwen4_router_cu'))

# A retained source file's Qwen4 build (tools/qwen4_kernels.py) is named differently in the mangled names.
QWEN4_SOURCES = {'qsa_decode_attn_cu': 'qwen4_qsa_decode_cu', 'qsa_prompt_attn_cu': 'qwen4_qsa_prompt_cu'}

NATIVE_MTP_HEAD_KERNELS = [
    ('mtp_top_probability', '6strata7kernels', 'row_top_prob_split_kernel', '', 'verify_kernels_cu'),
    ('mtp_map_ids', '6strata7kernels', 'map_ids_kernel', '', 'verify_kernels_cu'),
    ('mtp_select', '6strata7kernels', 'mtp_select_kernel', '', 'verify_kernels_cu'),
]


# Image ordinals shared with the Flash vocabulary; optional entries keep their slots.
STABLE_KERNELS = (KERNELS+PARALLEL_KERNELS+DRAFT_KERNELS+NATIVE_HC_KERNELS+NATIVE_GDN_KERNELS
                  +NATIVE_MMVQ_KERNELS+NATIVE_QSA_KERNELS+NATIVE_MOE_KERNELS+NATIVE_COMMIT_KERNELS
                  +NATIVE_HEAD_KERNELS+NATIVE_POST_KERNELS+NATIVE_EXPERT_INPUT_KERNELS
                  +NATIVE_MTP_EXPERT_KERNELS+NATIVE_PLE_KERNELS+NATIVE_MTP_HEAD_KERNELS+NATIVE_PLAN_KERNELS)


def sections(blob):
    if blob[:4] != b'\x7fELF' or blob[4] != 2:
        raise ValueError('Fatbin entry is not a 64-bit ELF module')
    shoff, = struct.unpack_from('<Q', blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', blob, 0x3a)
    rows = [struct.unpack_from('<IIQQQQIIQQ', blob, shoff + i * shentsize) for i in range(shnum)]
    names = rows[shstrndx][4]
    return [(blob[names + r[0]:blob.index(b'\0', names + r[0])].decode(), r) for r in rows]


def functions(blob):
    return [name[6:] for name, _ in sections(blob) if name.startswith('.text.')]


def modules(executable):
    """Every device ELF module in the executable's fatbin, in file order."""
    data = Path(executable).read_bytes()
    found = [r for name, r in sections(data) if name == '.nv_fatbin']
    if len(found) != 1:
        raise ValueError('Executable has no single .nv_fatbin section')
    at, end = found[0][4], found[0][4] + found[0][5]
    out = []
    while at < end:
        magic, _, header, size = struct.unpack_from('<IHHQ', data, at)
        if magic != 0xba55ed50:
            raise ValueError('Fatbin container header differs')
        entry, last = at + header, at + header + size
        while entry < last:
            kind, _, entry_header, payload = struct.unpack_from('<HHIQ', data, entry)
            body = data[entry + entry_header:entry + entry_header + payload]
            # zstd-compressed modules (the large decode GEMV families) hold no
            # prompt-path kernel; a kernel missing from the rest is reported below.
            if kind == 2 and body[:4] == b'\x7fELF':
                out.append(body)
            entry += entry_header + payload
        at = last
    return out


def prepare(executable, directory, expert_types, gemm_modules=(), *, chunk, weights, kernel_modules=(),
            native_mmvq_device_class=None, native_mmvq_shapes=()):
    """Write one runtime catalogue of the original prompt modules.

    gemm_modules are cuBLASLt's own device modules (the CUPTI capture of Strata's
    prefill saved them), carrying the CUTLASS GEMM kernels its dense products launch."""
    found = modules(executable)
    found.extend(Path(m).read_bytes() for m in gemm_modules)
    found.extend(Path(m).read_bytes() for m in kernel_modules)
    native_mmvq = any('27native_quantize_q8_1_kernelE' in name
                      for module in found for name in functions(module))
    # The device: Strata's modules carry its SM version in the ELF flags.
    device = (struct.unpack_from('<I', found[0], 0x30)[0] >> 8) & 0xff
    table = mmq_table(directory, device, sorted(set(expert_types) | ({8} if kernel_modules else set())))
    kernels = list(KERNELS)
    if any('qwen4_prefill_cu' in name for module in found for name in functions(module)):
        # Qwen4-35B-A3B's 256 experts fill eight registers a lane: route_kernel<8> is the prompt router.
        kernels = [(*row[:3], 'ILi8EE') if row[0] == 'route16' else row for row in kernels]
    if kernel_modules:
        kernels += DRAFT_KERNELS+NATIVE_HC_KERNELS+NATIVE_GDN_KERNELS
    if native_mmvq:
        kernels += NATIVE_MMVQ_KERNELS
    if kernel_modules:
        kernels += NATIVE_QSA_KERNELS+NATIVE_MOE_KERNELS+NATIVE_COMMIT_KERNELS
    for row in table:
        t, fallback, j = row[:3]
        ident = f'_Z9mul_mat_qIL9ggml_type{t}ELi{j}ELb{fallback}EE'
        # Context::run's dense Q8_0 uses upstream's pointer ABI. The same
        # executable also has an xptr-table overload for other product paths.
        if t == 8:
            ident += 'vPKcPKiS4_S4_PfS5_PKf5uint3iiiiiS8_S8_iiiS8_S8_iiiS8_'
        kernels.append((f'mmq_{t}_{j}_{fallback}', '', ident, ''))
        kernels.append((f'fixup_{t}_{j}_{fallback}', '', f'_Z24mul_mat_q_stream_k_fixupIL9ggml_type{t}ELi{j}ELb{fallback}EE', ''))
    for layout in sorted({row[8] for row in table}):
        for scatter in (0, 1):
            kernels.append((f'quantize_{layout}_{scatter}', '',
                            f'_Z17quantize_mmq_q8_1IL18mmq_q8_1_ds_layout{layout}ELb{scatter}EE', ''))
    if kernel_modules:
        found.append((paths['build']/'speculation/greedy.cubin').read_bytes())
    # NVIDIA's vprintf and __assertfail, with the syscall table they call, from libcuda.
    found.extend(nvidia_device(device))
    names = [functions(m) for m in found]
    parallel = any(PARALLEL_REDUCER in fs for fs in names)
    if parallel:
        kernels += PARALLEL_KERNELS
    if kernel_modules:
        kernels += NATIVE_HEAD_KERNELS+NATIVE_POST_KERNELS+NATIVE_EXPERT_INPUT_KERNELS+NATIVE_MTP_EXPERT_KERNELS+NATIVE_PLE_KERNELS+NATIVE_MTP_HEAD_KERNELS+NATIVE_PLAN_KERNELS
        kernels.append(('native_accept', '', '_ZN6sglang11speculative16VerifyTreeGreedyIliEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj', ''))
        kernels += NATIVE_WIDE_GU_KERNELS
        if any('qwen4_decode_cu' in name for names_ in names for name in names_):
            kernels += NATIVE_QWEN4_KERNELS
    chosen, entries = [], []
    for kernel, space, ident, targs, *source in kernels:
        # A namespaced kernel by its identifier (and its source file where
        # two files define one); a global template by its mangled prefix; an
        # unmangled one exactly.
        pattern = re.compile(('^_ZN' + re.escape(space) + '.*?' + re.escape(f'{len(ident)}{ident}{targs}') + 'E')
                             if space else '^' + re.escape(ident) +
                             ('' if ident.startswith('_Z') and ident.endswith('EE') else '$'))
        hits = sorted({(m, f) for m, fs in enumerate(names) for f in fs
                       if pattern.search(f) and (not source or source[0] in f or QWEN4_SOURCES.get(source[0], '\0') in f)})
        # A Qwen4 build of a retained kernel (tools/qwen4_kernels.py) replaces the retained one.
        if len({f for _, f in hits}) > 1 and any('_qwen4_' in f for _, f in hits):
            hits = [h for h in hits if '_qwen4_' in h[1]]
        # A global template instantiated in several modules is one kernel:
        # take it from a module already loaded, else the first.
        if len({f for _, f in hits}) == 1 and len(hits) > 1:
            hits = [next((h for h in hits if h[0] in chosen), hits[0])]
        if len(hits) != 1:
            raise ValueError(f'Prompt kernel {kernel} matches {len(hits)} functions')
        m, f = hits[0]
        if m not in chosen:
            chosen.append(m)
        entries.append((kernel, chosen.index(m), f))
    chosen.extend([len(found) - 2, len(found) - 1])   # NVIDIA's device functions and their syscall table
    # Stable operation roles precede variable MMQ/quantize entries. Optional
    # roles keep their slot when this Image has no parallel GEMM modules.
    by_role = {role:(module,name) for role,module,name in entries}
    stable = [row[0] for row in STABLE_KERNELS]
    dynamic = [role for role,_,_ in entries if role not in stable]
    roles = stable+dynamic
    index = {role:n for n,role in enumerate(roles)}
    bindings = [by_role.get(role,(0xffffffff,None)) for role in roles]
    mmq = [(t,fb,j,i,threads,sk,shared,layout,index[f'mmq_{t}_{j}_{fb}'],
            index[f'fixup_{t}_{j}_{fb}'])
           for t,fb,j,i,threads,occupancy,sk,shared,layout in table]
    quantize = [(index.get(f'quantize_{layout}_0',len(roles)),
                 index.get(f'quantize_{layout}_1',len(roles)))
                for layout in range(max(row[8] for row in table)+1)]
    from models.flash.prompt import encode
    native = None
    if native_mmvq_device_class is not None:
        from kernels.capture.mmq import native_rows
        native = dict(device_class=native_mmvq_device_class,
                      rows=native_rows(directory,native_mmvq_device_class,native_mmvq_shapes))
    data = encode([found[m] for m in chosen],bindings,mmq,quantize,
                  nv_module=len(chosen)-2,nv_asm=len(chosen)-1,chunk=chunk,parallel=parallel,weights=weights,
                  native_mmvq=native)
    payload = Path(directory)/'flash-prompt-modules.bin'
    if not (payload.is_file() and payload.read_bytes()==data):
        payload.write_bytes(data)
    return payload, [], dict(executable=str(executable),modules=len(chosen),kernels=len(roles),
                             bytes=len(data),mmq_rows=len(table),parallel_gemm=parallel,
                             native_mmvq=native)
