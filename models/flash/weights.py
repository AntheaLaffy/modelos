"""The prompt path's weights: where each tensor Strata's Prefill reads sits in the Image.

Strata keeps two forms of a dense tensor. Its pack (pack/index.txt in the
model disk) places float and BF16 tensors in one pool loaded from dense.bin;
quantized ones keep their GGUF blocks (WeightRef::native_data), uploaded
verbatim. Both are model data in the Image: the data manifest maps the
pack's logical bytes to the allocations, and so to their GPU addresses.
Layer count, roles present per layer, shapes and types all come from the
model; the roles the prompt path reads are listed once, in ROLES.
"""
import bisect
import json
import mmap
import os
import re
import struct
from pathlib import Path

from serve.image.ext4 import Ext4
from serve.offload.catalog import GEOMETRY as BLOCKS

# Per-layer tensors Prefill::run_impl reads, by their name after "blk.N.".
ROLES = [
    'hc_attn_norm.weight', 'hc_attn_down.weight', 'hc_attn_up.weight', 'hc_attn_inject.weight',
    'hc_ffn_norm.weight', 'hc_ffn_down.weight', 'hc_ffn_up.weight', 'hc_ffn_inject.weight',
    'attn_qkv.weight', 'attn_gate.weight', 'ssm_out.weight', 'ssm_alpha.weight', 'ssm_beta.weight',
    'ssm_conv1d.weight', 'ssm_norm.weight', 'ssm_dt.bias', 'ssm_a',
    'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'attn_output.weight', 'attn_q_norm.weight',
    'attn_k_norm.weight', 'indexer.k_proj.weight', 'indexer.q_proj.weight', 'indexer.k_norm.weight',
    'indexer.q_norm.weight',
    'ffn_gate_inp.weight', 'ffn_gate_inp_shexp.weight', 'ffn_gate_shexp.weight', 'ffn_up_shexp.weight',
    'ffn_down_shexp.weight',
    'ple_key.weight', 'ple_value.weight', 'ple_norm_key.weight', 'ple_norm_query.weight', 'ple_norm_conv.weight',
]
# Whole-model tensors the prompt path reads.
GLOBALS = ['token_embd.weight', 'output_hc_norm.weight', 'output_hc_down.weight', 'output_hc_up.weight']
POOL_FILE = 0   # index.txt file id of dense.bin, the pool's source
# The model facts the prompt path computes with, by their GGUF metadata key
# after the architecture prefix.
GEOMETRY = [
    ('layers', 'block_count'), ('n', 'embedding_length'), ('hc', 'hyper_connection.count'),
    ('lr', 'hyper_connection.low_rank'), ('s', 'ssm.state_size'), ('hk', 'ssm.group_count'),
    ('hv', 'ssm.time_step_rank'), ('zv', 'ssm.inner_size'), ('conv', 'ssm.conv_kernel'),
    ('experts', 'expert_count'), ('top_k', 'expert_used_count'), ('ff', 'expert_feed_forward_length'),
    ('heads', 'attention.head_count'), ('kv_heads', 'attention.head_count_kv'), ('head_dim', 'attention.key_length'),
    ('idx_heads', 'attention.indexer.head_count'), ('idx_dim', 'attention.indexer.key_length'),
    ('idx_top_k', 'attention.indexer.top_k'), ('attention_interval', 'full_attention_interval'),
    ('rope_dims', 'rope.dimension_count'),
]
FLOATS = [('eps', 'attention.layer_norm_rms_epsilon'), ('rope_base', 'rope.freq_base')]


def metadata(pack, path):
    """The scalar key/value pairs of a GGUF file's header, read in pieces."""
    at, buf, base = 0, b'', 0

    def take(n):
        nonlocal at, buf, base
        while at + n > base + len(buf):
            buf, base = buf[at - base:] + pack.file_range(path, base + len(buf), 1 << 22), at
        v = buf[at - base:at - base + n]
        at += n
        return v
    sizes = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}

    def value(kind):
        if kind == 8:
            return take(struct.unpack('<Q', take(8))[0]).decode(errors='replace')
        if kind == 9:
            inner, n = struct.unpack('<IQ', take(12))
            return [value(inner) for _ in range(n)] if inner in (8, 9) else take(struct.calcsize(sizes[inner]) * n) and None
        return struct.unpack('<' + sizes[kind], take(struct.calcsize(sizes[kind])))[0]
    magic, _, _, count = struct.unpack('<4sIQQ', take(24))
    if magic != b'GGUF':
        raise ValueError(f'{path} is not a GGUF file')
    out = {}
    for _ in range(count):
        key = take(struct.unpack('<Q', take(8))[0]).decode()
        out[key] = value(struct.unpack('<I', take(4))[0])
    return out


class Placement:
    """Model bytes to GPU addresses, through the data manifest's spans.

    A tensor was uploaded whole into one allocation, so any of its bytes the
    manifest matched in the pack names its place, by logical offset. A tensor
    with none there is found in the engine's own copy (raw) by content, at the
    256-byte alignment of a device allocation.
    """

    def __init__(self, manifest):
        va = {b['allocation']: b['aliases'][0]['va'] for b in manifest['banks']}
        self.pack = sorted((s['logical'], s['bytes'], va[s['allocation']] + s['offset'])
                           for s in manifest['spans'] if s['kind'] == 'pack')
        self.keys = [s[0] for s in self.pack]
        self.raw = [(s['source'], s['bytes'], va[s['allocation']] + s['offset'])
                    for s in manifest['spans'] if s['kind'] == 'raw']
        raw = Path(manifest['raw'])
        self.raw_bytes = mmap.mmap(os.open(raw, os.O_RDONLY), 0, access=mmap.ACCESS_READ)

    def logical(self, at, n=1):
        """Address of logical byte at, from the first matched pack bytes of [at, at+n)."""
        i = max(bisect.bisect_right(self.keys, at) - 1, 0)
        while i < len(self.pack) and self.pack[i][0] < at + n:
            start, size, base = self.pack[i]
            if start + size > at:
                return base + at - start
            i += 1
        return 0

    def contents(self, heads, width=64):
        """GPU address of each named tensor's unique place in the raw copy.

        heads maps a name to (window, offset): bytes of the tensor at a
        256-byte multiple offset, varied enough to name one place."""
        want = {}
        for name, (window, offset) in heads.items():
            want.setdefault(window[:width], []).append((name, offset))
        found = {}
        for source, n, base in self.raw:
            for at in range((-base) % 256, n - width + 1, 256):
                names = want.get(self.raw_bytes[source + at:source + at + width])
                if names is not None and len(names) == 1:
                    found.setdefault(names[0][0], set()).add(base + at - names[0][1])
        return {name: places.pop() for name, places in found.items() if len(places) == 1}


def prepare(pack_disk, catalog, manifest):
    pack = Ext4(pack_disk)
    rows = {}
    for line in pack.lookup('pack/index.txt').decode().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        f = line.split()
        rows[f[0]] = dict(file=int(f[1]), dst=int(f[5]), dst_bytes=int(f[6]))
    objects = json.loads(Path(catalog).read_text())['objects']
    place = Placement(manifest)
    files = {o['source']: (n[len('source/'):], o['logical']) for n, o in objects.items() if n.startswith('source/')}
    # The pool is one allocation whose first bytes are dense.bin's; a tensor
    # sits at its pool offset, whether loaded verbatim or converted.
    pool = place.logical(objects['source/pack/dense.bin']['logical'])
    if not pool:
        raise ValueError('The dense pool is not placed in the Image')

    def tensors(name):
        return objects.get('tensor/' + name), rows.get(name)

    layers = 1 + max(int(m.group(1)) for n in rows for m in [re.match(r'blk\.(\d+)\.', n)] if m)
    names = [f'blk.{l}.{role}' for l in range(layers) for role in ROLES] + GLOBALS
    native = {}
    for name in names:
        o, _ = tensors(name)
        if o is not None and o['dtype'] not in (0, 1, 30):
            native[name] = place.logical(o['logical'], o['bytes'])
    heads = {}
    for name in [n for n, va in native.items() if not va]:
        # Leading blocks repeat across tensors (zero or uniform scales);
        # the first 256-aligned window of varied bytes names the tensor.
        o, _ = tensors(name)
        path, base = files[o['source']]
        lead = pack.file_range(path, o['logical'] - base, min(o['bytes'], 1 << 16))
        for offset in range(0, len(lead) - 64 + 1, 256):
            if len(set(lead[offset:offset + 64])) >= 32:
                heads[name] = (lead[offset:offset + 64], offset)
                break
    native.update(place.contents(heads))
    unplaced = sorted(n for n, va in native.items() if not va)

    def weight(name):
        o, r = tensors(name)
        if o is None and r is None:
            return None
        data = pool + r['dst'] if r is not None and r['dst_bytes'] and r['file'] == POOL_FILE else 0
        shape = (o['shape'] if o is not None else []) + [0, 0]
        return data, native.get(name, 0), shape[0], shape[1], o['dtype'] if o is not None else 0

    table = [[weight(f'blk.{l}.{role}') for role in ROLES] for l in range(layers)]
    globals_ = [weight(name) for name in GLOBALS]
    if any(g is None for g in globals_):
        raise ValueError('A whole-model prompt tensor is missing')
    empty = (0, 0, 0, 0, 0)
    lines = [f'#define MOS_PREFILL_LAYERS {layers}U',
             'struct mos_prefill_weight {mos_u64 data,native;mos_u32 ne0,ne1,type;};', 'enum mos_prefill_role {']
    lines += ['MOS_PREFILL_W_' + re.sub(r'\W', '_', r.replace('.weight', '')).upper() + ',' for r in ROLES]
    lines += ['MOS_PREFILL_ROLES};', 'enum mos_prefill_global {']
    lines += ['MOS_PREFILL_G_' + re.sub(r'\W', '_', g.replace('.weight', '')).upper() + ',' for g in GLOBALS]
    lines += ['MOS_PREFILL_GLOBALS};',
              'static const struct mos_prefill_weight mos_prefill_weights[MOS_PREFILL_LAYERS][MOS_PREFILL_ROLES]={']
    for row in table:
        lines.append('{' + ','.join('{%dULL,%dULL,%dU,%dU,%dU}' % (w or empty) for w in row) + '},')
    lines += ['};', 'static const struct mos_prefill_weight mos_prefill_globals[MOS_PREFILL_GLOBALS]={']
    lines += ['{%dULL,%dULL,%dU,%dU,%dU},' % g for g in globals_]
    lines += ['};']
    # Quantized tensors whose GGUF blocks the Image does not place are read
    # from the model disk at bind, by catalog key (layer MOS_PREFILL_LAYERS
    # names a whole-model tensor, role its row in GLOBALS).
    where = {f'blk.{l}.{role}': (l, r) for l in range(layers) for r, role in enumerate(ROLES)}
    where.update({g: (layers, r) for r, g in enumerate(GLOBALS)})
    lines += ['struct mos_prefill_source {mos_u32 layer,role;unsigned char key[16];};',
              f'#define MOS_PREFILL_SOURCES {len(unplaced)}U',
              'static const struct mos_prefill_source mos_prefill_sources[MOS_PREFILL_SOURCES+1]={']
    lines += ['{%dU,%dU,{%s}},' % (*where[n], ','.join(map(str, objects['tensor/' + n]['key'].to_bytes(16, 'big'))))
              for n in unplaced]
    lines += ['{0}};']
    # Geometry from the GGUF header of the file holding the layer tensors.
    path = files[objects['tensor/blk.0.hc_attn_norm.weight']['source']][0]
    meta = metadata(pack, path)
    arch = meta['general.architecture']
    lines += ['struct mos_prefill_geometry {' + ''.join(f'mos_u32 {f};' for f, _ in GEOMETRY) +
              ''.join(f'float {f};' for f, _ in FLOATS) + '};',
              'static const struct mos_prefill_geometry mos_prefill_geometry={' +
              ','.join(f"{int(meta[arch + '.' + k])}U" for _, k in GEOMETRY) + ',' +
              ','.join(f"{float(meta[arch + '.' + k])!r}f" for _, k in FLOATS) + '};']
    # The PLE gate's scale, 1/sqrt(n) rounded as Strata's float expression
    # (native_ple_postops: 1.0f / std::sqrt(float(N))), as its bits.
    f32 = lambda x: struct.unpack('<f', struct.pack('<f', x))[0]
    n = int(meta[arch + '.embedding_length'])
    scale = struct.unpack('<I', struct.pack('<f', f32(1.0 / f32(n ** 0.5))))[0]
    lines += [f'#define MOS_PREFILL_PLE_SCALE_BITS {scale}U']
    # The prompt attention's log2 softmax scale, 1.4426950408889634f / sqrtf(head_dim), as its bits.
    head = int(meta[arch + '.attention.key_length'])
    attn = struct.unpack('<I', struct.pack('<f', f32(f32(1.4426950408889634) / f32(head ** 0.5))))[0]
    lines += [f'#define MOS_PREFILL_ATTN_SCALE_BITS {attn}U']
    # GGUF block geometry (elements, bytes) of each format.
    lines += ['static const struct {mos_u32 type,elements,bytes;} mos_prefill_blocks[]={']
    lines += ['{%dU,%dU,%dU},' % (t, e, n) for t, (e, n) in sorted(BLOCKS.items())]
    lines += ['};']
    present = sum(w is not None for row in table for w in row)
    return lines, dict(layers=layers, roles=len(ROLES), tensors=present + len(globals_), from_disk=unplaced,
                       geometry={field:int(meta[arch+'.'+key]) for field,key in GEOMETRY})
