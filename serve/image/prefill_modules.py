"""Strata's prompt-path kernel modules for the Flash Image.

Prefill::run_impl (src/prefill/prefill.cpp) launches these kernels. They come
from the same Strata executable whose Programs the Image already holds, as its
fatbin carries them for this device: nothing is recompiled or generated. A
kernel is named by its namespace and by the identifier and template arguments
in its mangled name; the anonymous-namespace part that differs per build is
not part of the key. The runtime refers to a kernel by its row in KERNELS.

The dense products Strata hands to cuBLAS come from cuBLASLt's own device
modules (the CUPTI capture of Strata's prefill saved them); an empty namespace
names such an unmangled kernel by its whole mangled name.
"""
import re
import struct
import subprocess
from pathlib import Path

from serve.image.nvidia_device import extract as nvidia_device
from tools.paths import paths

SOURCES = []   # nothing of ours: every prompt kernel is Strata's or NVIDIA's own
# The expert products are ggml's MMQ kernels as Strata's build instantiated
# them; tools/offload/mmq_table.cu prints ggml's launch table for them, built
# against the same overlay headers Strata's MMQ target used.
MMQ_TABLE = Path(__file__).resolve().parents[2] / 'tools/offload/mmq_table.cu'


def mmq_table(directory, device, types):
    """Rows (type, fallback, J, I, threads, occupancy, stream_k, shared, layout) from ggml's own config."""
    overlay = paths['offload_legacy_state'] / 'annotated-build/ggml-tq-overlay'
    ggml = paths['llama_source'] / 'ggml'
    tool = Path(directory) / 'mmq_table'
    includes = [overlay, overlay / 'include', ggml / 'include', ggml / 'src', ggml / 'src/ggml-cuda',
                paths['offload_legacy_state'] / 'annotated-source/include']
    subprocess.run([str(paths['cuda'] / 'bin/nvcc'), '-O1', '-std=c++20',
                    f'--generate-code=arch=compute_{device},code=[compute_{device},sm_{device}]',
                    '-DSTRATA_MMQ_TQ=1', '-DSTRATA_Q6K_EXPERTS=1', *[f'-I{i}' for i in includes],
                    '-o', str(tool), str(MMQ_TABLE)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = subprocess.run([str(tool), str(device * 10), *map(str, types)], check=True, capture_output=True, text=True)
    return [tuple(map(int, line.split())) for line in out.stdout.splitlines()]

# (name, namespace, identifier, template arguments as mangled). The prompt
# path's operation for each is in serve/offload/prefill.c.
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
]

# Optional existing cuBLAS modules. Input presence determines the catalogue;
# old Images without a captured reducer retain their original dispatch ABI.
PARALLEL_REDUCER = '_ZN8cublasLt19splitKreduce_kernelILi32ELi16EiffffLb0EfffLb1ELb0ELb0ELb0EEEvNS_18cublasSplitKParamsIT4_EEPKT2_PKT8_PT7_PT3_PKS2_SF_PKT9_S6_PSG_PvlPS2_PiSL_SL_SF_SF_SF_SF_SF_'
PARALLEL_KERNELS = [
    ('cutlass_bf16_64x64_k32', '', '_ZN7cutlass7Kernel2I57cutlass_80_tensorop_s16816gemm_bf16_64x64_32x10_tn_align8EEvNT_6ParamsE', ''),
    ('cutlass_f16_64x64_k32', '', '_ZN7cutlass7Kernel2I56cutlass_80_tensorop_s16816gemm_f16_64x64_32x10_tn_align8EEvNT_6ParamsE', ''),
    ('cutlass_split_reduce', '', PARALLEL_REDUCER, ''),
]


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


def prepare(executable, directory, expert_types, gemm_modules=()):
    """Write the modules the prompt path launches; return them and C lines.

    gemm_modules are cuBLASLt's own device modules (the CUPTI capture of Strata's
    prefill saved them), carrying the CUTLASS GEMM kernels its dense products launch."""
    found = modules(executable)
    found.extend(Path(m).read_bytes() for m in gemm_modules)
    # The device: Strata's modules carry its SM version in the ELF flags.
    device = (struct.unpack_from('<I', found[0], 0x30)[0] >> 8) & 0xff
    table = mmq_table(directory, device, sorted(expert_types))
    kernels = list(KERNELS)
    for row in table:
        t, fallback, j = row[:3]
        kernels.append((f'mmq_{t}_{j}_{fallback}', '', f'_Z9mul_mat_qIL9ggml_type{t}ELi{j}ELb{fallback}EE', ''))
        kernels.append((f'fixup_{t}_{j}_{fallback}', '', f'_Z24mul_mat_q_stream_k_fixupIL9ggml_type{t}ELi{j}ELb{fallback}EE', ''))
    for layout in sorted({row[8] for row in table}):
        for scatter in (0, 1):
            kernels.append((f'quantize_{layout}_{scatter}', '',
                            f'_Z17quantize_mmq_q8_1IL18mmq_q8_1_ds_layout{layout}ELb{scatter}EE', ''))
    for source in SOURCES:
        cubin = Path(directory) / (source.stem + '.cubin')
        subprocess.run([str(paths['cuda'] / 'bin/nvcc'), '-cubin', f'-arch=sm_{device}', '-O3', '-o', str(cubin),
                        str(source)], check=True)
        found.append(cubin.read_bytes())
    # NVIDIA's vprintf and __assertfail, with the syscall table they call, from libcuda.
    found.extend(nvidia_device(device))
    names = [functions(m) for m in found]
    parallel = any(PARALLEL_REDUCER in fs for fs in names)
    if parallel:
        kernels += PARALLEL_KERNELS
    chosen, entries = [], []
    for kernel, space, ident, targs, *source in kernels:
        # A namespaced kernel by its identifier (and its source file where
        # two files define one); a global template by its mangled prefix; an
        # unmangled one exactly.
        pattern = re.compile(('^_ZN' + re.escape(space) + '.*?' + re.escape(f'{len(ident)}{ident}{targs}') + 'E')
                             if space else '^' + re.escape(ident) + ('' if ident.startswith('_Z') else '$'))
        hits = sorted({(m, f) for m, fs in enumerate(names) for f in fs
                       if pattern.search(f) and (not source or source[0] in f)})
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
    payload = Path(directory) / 'flash-prompt-modules.bin'
    rows, cursor, parts = [], 0, []
    for m in chosen:
        blob = found[m] + bytes(-len(found[m]) % 8)
        rows.append((cursor, len(found[m])))
        parts.append(blob)
        cursor += len(blob)
    data = b''.join(parts)
    if not (payload.is_file() and payload.stat().st_size == len(data) and payload.read_bytes() == data):
        payload.write_bytes(data)
    lines = [f'#define MOS_PREFILL_PARALLEL_GEMM {int(parallel)}U', f'#define MOS_PREFILL_MODULES {len(rows)}U', f'#define MOS_PREFILL_NV_MODULE {len(rows) - 2}U', f'#define MOS_PREFILL_NV_ASM_MODULE {len(rows) - 1}U', f'#define MOS_PREFILL_BYTES {cursor}ULL',
             'struct mos_prefill_module {mos_u64 offset,bytes;};',
             'static const struct mos_prefill_module mos_prefill_modules[MOS_PREFILL_MODULES]={']
    lines += ['{%dULL,%dULL},' % r for r in rows]
    lines += ['};', 'enum mos_prefill_kernel {']
    lines += [f'MOS_PREFILL_{kernel.upper()},' for kernel, _, _ in entries]
    lines += ['MOS_PREFILL_KERNELS};', 'struct mos_prefill_entry {mos_u32 module;const char *name;};',
              'static const struct mos_prefill_entry mos_prefill_entries[MOS_PREFILL_KERNELS]={']
    lines += ['{%dU,"%s"},' % (m, f) for _, m, f in entries]
    lines += ['};']
    # ggml's MMQ launch table for the expert formats: each row's kernel and
    # its stream-k fixup, by their rows in the kernel table.
    index = {kernel: n for n, (kernel, _, _) in enumerate(entries)}
    lines += ['struct mos_prefill_mmq {mos_u32 type,fallback,j,i,threads,stream_k,shared,layout,kernel,fixup;};',
              f'#define MOS_PREFILL_MMQ_ROWS {len(table)}U',
              'static const struct mos_prefill_mmq mos_prefill_mmq[MOS_PREFILL_MMQ_ROWS]={']
    lines += ['{%dU,%dU,%dU,%dU,%dU,%dU,%dU,%dU,%dU,%dU},' % (t, fb, j, i, threads, sk, shared, layout,
              index[f'mmq_{t}_{j}_{fb}'], index[f'fixup_{t}_{j}_{fb}'])
              for t, fb, j, i, threads, occupancy, sk, shared, layout in table]
    lines += ['};', 'static const mos_u32 mos_prefill_quantize[][2]={']
    lines += ['{%dU,%dU},' % (index.get(f'quantize_{layout}_0', len(entries)), index.get(f'quantize_{layout}_1', len(entries)))
              for layout in range(max(row[8] for row in table) + 1)]
    lines += ['};']
    return payload, lines, dict(executable=str(executable), modules=len(rows), kernels=len(entries), bytes=cursor,
                                mmq_rows=len(table), parallel_gemm=parallel)
