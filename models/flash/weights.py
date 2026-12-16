"""Flash's immutable weights, shapes and source views in the Image.

Strata keeps two forms of a dense tensor. Its pack (pack/index.txt in the
model disk) places float and BF16 tensors in one pool loaded from dense.bin;
quantized ones keep their GGUF blocks (WeightRef::native_data), uploaded
verbatim. Native Images declare compact banks of original source extents;
captured inputs retain their original allocation layout. Both producers
encode typed alias/offset references for the activation's actual Mappings.
Layer count, roles present per layer, shapes and types all come from the
model; the roles the prompt path reads are listed once, in ROLES.
"""
import argparse
import bisect
from dataclasses import dataclass
from itertools import groupby
import json
import mmap
import os
import re
import shlex
import struct
from pathlib import Path

from kernels.capture.image.ext4 import Ext4
from kernels.capture.image.catalog import GEOMETRY as BLOCKS
from kernels.capture.image.catalog import tensor_bytes
from kernels.capture.image.native_image import align
from models.flash import bf16
from models.flash.state import gdn_layout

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
# Prefill::draft_kv's tensor roles, following the four main-model globals.
DRAFT = ['pre_fc_norm_embedding.weight', 'fc_embedding.weight', 'pre_fc_norm_hidden.weight',
         'fc_hidden.weight', 'attn_hyper_connection.hc_norm.weight',
         'attn_hyper_connection.input_mix_weight_down.weight',
         'attn_hyper_connection.input_mix_weight_up.weight', 'self_attn.k_proj.weight',
         'self_attn.v_proj.weight', 'self_attn.k_norm.weight']
# Appended after the unchanged globals/E-9 prefix. Vocabulary is ggml's I32.
HEAD_ROLES = ('full', 'draft', 'vocabulary')
# The rest of MtpDrafter's dense.txt, after the stable E-9/head prefix.
DRAFT_REST = [
    'hyper_connection_mixer.hc_norm.weight',
    'hyper_connection_mixer.input_mix_weight_down.weight',
    'hyper_connection_mixer.input_mix_weight_up.weight',
    'attn_hyper_connection.block_inject_weight.weight', 'mlp.gate.weight',
    'mlp.shared_expert.down_proj.weight', 'mlp.shared_expert.gate_proj.weight',
    'mlp.shared_expert.up_proj.weight', 'mlp.shared_expert_gate.weight',
    'mlp_hyper_connection.block_inject_weight.weight',
    'mlp_hyper_connection.hc_norm.weight',
    'mlp_hyper_connection.input_mix_weight_down.weight',
    'mlp_hyper_connection.input_mix_weight_up.weight',
    'self_attn.indexer.index_qk_proj.weight', 'self_attn.indexer.k_layernorm.weight',
    'self_attn.indexer.q_layernorm.weight', 'self_attn.o_proj.weight',
    'self_attn.q_norm.weight', 'self_attn.q_proj.weight',
]
# Roles both Flash GPU stages read through WeightRef::data as row-major BF16,
# whatever type the source file stores them in.
BF16_ROLES = frozenset([
    'hc_attn_down.weight', 'hc_attn_up.weight', 'hc_attn_inject.weight',
    'hc_ffn_down.weight', 'hc_ffn_up.weight', 'hc_ffn_inject.weight',
    'ssm_alpha.weight', 'ssm_beta.weight', 'indexer.k_proj.weight', 'indexer.q_proj.weight',
    'ffn_gate_inp.weight', 'ffn_gate_inp_shexp.weight', 'ple_key.weight', 'ple_value.weight'])
BF16_GLOBALS = frozenset(['output_hc_down.weight', 'output_hc_up.weight'])
BF16_KIND = 30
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

# GGUF tensors that fuse two roles along their output rows. Rows are
# quantized along the first axis, so each part is one contiguous byte extent.
FUSED = {
    'attn_qkv_gate.weight': (('attn_qkv.weight', lambda g: 2 * g['hk'] * g['s'] + g['zv']),
                             ('attn_gate.weight', lambda g: g['zv'])),
    'ssm_beta_alpha.weight': (('ssm_beta.weight', lambda g: g['hv']), ('ssm_alpha.weight', lambda g: g['hv'])),
    **{f'hc_{part}_down_inject.weight': ((f'hc_{part}_down.weight', lambda g: g['lr']),
                                         (f'hc_{part}_inject.weight', lambda g: g['hc']))
       for part in ('attn', 'ffn')},
}
# PLE hashing the engine implements: n-gram size, heads per n-gram, EOS, multipliers.
PLE_HASH = {'ngram_size': 3, 'heads_per_ngram': 8, 'eos_token_id': 248044,
            'layer_multipliers': [23703573157769, 20109073645365, 8052911324071]}
PLE_HEADS = 16


def split_fused(objects, geometry):
    """Add each fused tensor's parts as tensors of their own roles."""
    for name, o in list(objects.items()):
        m = re.fullmatch(r'tensor/(blk\.\d+)\.(.+)', name)
        if not m or m.group(2) not in FUSED:
            continue
        ne0, rows = o['shape'][0], 0
        row = tensor_bytes(o['dtype'], [ne0, 1])
        parts = [(role, rows_of(geometry)) for role, rows_of in FUSED[m.group(2)]]
        if len(o['shape']) != 2 or o['shape'][1] != sum(n for _, n in parts) or o['bytes'] != row * o['shape'][1]:
            raise ValueError(f'{name} does not hold {[r for r, _ in parts]} rows for this geometry')
        for role, count in parts:
            # A part has no key of its own: only a placed part is addressable.
            objects[f'tensor/{m.group(1)}.{role}'] = {
                **{k: v for k, v in o.items() if k != 'key'},
                'logical': o['logical'] + rows * row, 'bytes': count * row, 'shape': [ne0, count]}
            rows += count


def model_geometry(meta, arch):
    """GEOMETRY facts of a GGUF header. block_count also counts the trailing
    next-token-prediction blocks (blk.40 of Qwen4 is the draft layer), so the
    main model's layers are the ones before them."""
    geometry = {field: int(meta[arch + '.' + key]) for field, key in GEOMETRY}
    geometry['layers'] -= int(meta.get(arch + '.nextn_predict_layers', 0))
    return geometry


def ple_vocab(meta, arch, n):
    """The PLE head vocabularies the Image carries, or None for the original table."""
    sizes = meta.get(arch + '.ple.head_vocab_sizes')
    if sizes is None:
        return None
    for key, want in PLE_HASH.items():
        if meta.get(f'{arch}.ple.{key}') != want:
            raise ValueError(f'PLE {key} differs from the hash the engine implements')
    dim = n // PLE_HEADS
    if (len(sizes) != PLE_HEADS or n % PLE_HEADS or dim % 32 or dim > 160
            or meta.get(arch + '.embedding_length_per_layer_input', dim) != dim
            or meta.get(arch + '.ple.head_offsets') != [sum(sizes[:i]) for i in range(PLE_HEADS)]):
        raise ValueError('PLE head table differs from the model width')
    return sizes



def metadata(pack, path, tensors=None):
    """The scalar key/value pairs of a GGUF file's header, read in pieces.

    A list passed as tensors receives each tensor's name, type, dims and
    absolute file offset."""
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
            if inner in (8, 9):
                return [value(inner) for _ in range(n)]
            return list(struct.unpack('<%d%s' % (n, sizes[inner]), take(struct.calcsize(sizes[inner]) * n)))
        return struct.unpack('<' + sizes[kind], take(struct.calcsize(sizes[kind])))[0]
    magic, _, count, pairs = struct.unpack('<4sIQQ', take(24))
    if magic != b'GGUF':
        raise ValueError(f'{path} is not a GGUF file')
    out = {}
    for _ in range(pairs):
        key = take(struct.unpack('<Q', take(8))[0]).decode()
        out[key] = value(struct.unpack('<I', take(4))[0])
    if tensors is not None:
        for _ in range(count):
            name = take(struct.unpack('<Q', take(8))[0]).decode()
            ndim, = struct.unpack('<I', take(4))
            dims = list(struct.unpack('<%dQ' % ndim, take(8 * ndim)))
            kind, offset = struct.unpack('<IQ', take(12))
            tensors.append(dict(name=name, type=kind, dims=dims, file_offset=offset))
        align = out.get('general.alignment', 32)
        data = -(-at // align) * align
        for row in tensors:
            row['file_offset'] += data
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

    def asset(self, data):
        """A complete immutable asset's unique raw view, using mmap's search.

        Integer tables can share regular short prefixes with other tables;
        their complete original file identifies the view instead.
        """
        if not data:
            return 0
        found = set()
        for source, n, base in self.raw:
            at = self.raw_bytes.find(data, source, source + n)
            while at >= 0:
                found.add(base + at - source)
                at = self.raw_bytes.find(data, at + 1, source + n)
        return found.pop() if len(found) == 1 else 0


@dataclass(frozen=True)
class Reference:
    """An immutable Tensor alias and byte offset, never a device address."""
    alias: int
    offset: int = 0

    def __add__(self, offset):
        return Reference(self.alias, self.offset + offset)


class Source:
    """Compact immutable banks filled by the existing SourceLogical Move path."""

    def __init__(self, capacity, payload=None):
        self.capacity = capacity
        self.payload = payload
        self.payload_bytes = 0
        self.groups = {}
        self.views = {}

    def add(self, logical, size, group):
        key = (logical, size)
        if key in self.views:
            return self.views[key]
        if logical < 0 or size <= 0 or logical + size > self.capacity:
            raise ValueError('Immutable tensor outside original source')
        bank = self.groups.setdefault(group, dict(alias=len(self.groups), bytes=0, spans=[]))
        offset = align(bank['bytes'])
        bank['spans'].append((offset, size, logical, 2))
        bank['bytes'] = offset + size
        result = Reference(bank['alias'], offset)
        self.views[key] = result
        return result

    def logical(self, at, n=1):
        return self.add(at, n, ('asset', at))

    def add_payload(self, key, size, group, write):
        """Place `size` bytes made by write() in the payload; not called without one."""
        if key in self.views:
            return self.views[key]
        bank = self.groups.setdefault(group, dict(alias=len(self.groups), bytes=0, spans=[]))
        if self.payload is not None:
            start = align(self.payload.tell())
            self.payload.write(bytes(start-self.payload.tell()))
            data = write()
            if len(data) != size:
                raise ValueError('Payload tensor size mismatch')
            self.payload.write(data)
        else:
            start = align(self.payload_bytes)
            self.payload_bytes = start + size
        offset = align(bank['bytes'])
        bank['spans'].append((offset, size, start, 1))
        bank['bytes'] = offset + size
        self.views[key] = Reference(bank['alias'], offset)
        return self.views[key]

    def gather(self, tensor, ids, read=None):
        """Copy original quantized head rows; contiguous IDs share one Move."""
        row_bytes = tensor_bytes(tensor['dtype'], tensor['shape'][:1])
        rows = [row for row, in struct.iter_unpack('<i', ids)]
        if any(row < 0 or row >= tensor['shape'][1] for row in rows):
            raise ValueError('Draft vocabulary outside full output head')
        bank = dict(alias=len(self.groups), bytes=len(rows)*row_bytes, spans=[])
        self.groups[('draft-head', tensor['logical'])] = bank
        if self.payload is not None:
            start = align(self.payload.tell())
            self.payload.write(bytes(start-self.payload.tell()))
        for _, run in groupby(enumerate(rows), lambda item: item[1] - item[0]):
            run = list(run)
            offset, first = run[0]
            logical = tensor['logical'] + first*row_bytes
            size = len(run)*row_bytes
            if self.payload is None:
                bank['spans'].append((offset*row_bytes, size, logical, 2))
            else:
                self.payload.write(read(logical, size))
        if self.payload is not None:
            bank['spans'].append((0, bank['bytes'], start, 1))
        return Reference(bank['alias'])

    def description(self):
        from kernels.capture.image.initializers import data_source
        banks, spans, aliases = [], [], []
        for bank in self.groups.values():
            size = align(bank['bytes'])
            banks.append((size, len(spans), len(bank['spans']), len(aliases), 1, 1))
            aliases.append((len(banks)-1, 0, size))
            spans.extend(bank['spans'])
        return data_source(banks, spans, aliases, self.capacity,
                           sum(s[1] for s in spans), self.payload.tell() if self.payload is not None else self.payload_bytes)


def head_weights(pack, objects, place, arguments):
    """NativeHead/MtpDrafter::bind views of existing immutable source bytes."""
    full = objects.get('tensor/output.weight')
    if full is None:
        return None
    inputs, outputs = full['shape']
    kind = full['dtype']
    result = [(0, place.logical(full['logical'], full['bytes']), inputs, outputs, kind), None, None]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--mtp')
    parser.add_argument('--mtp-draft-vocab')
    args, _ = parser.parse_known_args(arguments)
    if args.mtp is None:
        return result
    directory = Path(args.mtp).relative_to('/model')
    vocabulary = Path(args.mtp_draft_vocab) if args.mtp_draft_vocab else directory/'draft_vocab.bin'
    if vocabulary.is_absolute():
        vocabulary = vocabulary.relative_to('/model')
    source = objects.get('source/' + str(vocabulary))
    if source is None:
        return result
    ids = pack.lookup(str(vocabulary))
    # bind() keeps the full head unless the optional file contains int32 IDs.
    if len(ids) < 4 or len(ids) % 4:
        return result
    count = len(ids) // 4
    first, = struct.unpack_from('<i', ids)
    elements, block_bytes = BLOCKS[kind]
    row_bytes = inputs // elements * block_bytes
    files = {o['source']: (name[len('source/'):], o['logical'])
             for name, o in objects.items() if name.startswith('source/')}
    path, base = files[full['source']]
    # Strata gathers the subset's rows verbatim from the native full head.
    if isinstance(place, Source):
        draft = place.gather(full, ids, lambda at,n: pack.file_range(path,at-base,n))
    else:
        window = pack.file_range(path, full['logical'] - base + first * row_bytes, 64)
        draft = place.contents({'draft_head': (window, 0)}).get('draft_head', 0)
    mapping = place.logical(source['logical'], source['bytes']) or place.asset(ids)
    result[1] = (0, draft, inputs, count, kind)
    result[2] = (mapping, 0, count, 1, 26)
    return result


def draft_weights(pack, objects, place, arguments, profile, *, remaining=False):
    """Original MTP dense.txt views and recorded drafter options, not CB0 pointers."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--mtp')
    parser.add_argument('--mtp-hnorm', default='flat')
    args, _ = parser.parse_known_args(arguments)
    if args.mtp is None:
        return [], None
    directory = Path(args.mtp).relative_to('/model')
    source = objects['source/' + str(directory/'dense.bin')]
    pool = place.logical(source['logical'], source['bytes'])
    if not pool:
        raise ValueError('The MTP dense pool is not placed in the Image')
    rows = {}
    for line in pack.lookup(str(directory/'dense.txt')).decode().splitlines():
        row = shlex.split(line, comments=True)
        if not row:
            continue
        name, kind, height, width, offset, size = row
        height, width, offset, size = map(int, (height, width, offset, size))
        if offset < 0 or size <= 0 or offset + size > source['bytes']:
            raise ValueError('MTP tensor outside original dense.bin: ' + name)
        dtype = {'f32': 0, 'bf16': 30, 'q8_0': 8}[kind]
        rows[name] = (pool + offset if dtype != 8 else 0,
                      pool + offset if dtype == 8 else 0, width, height, dtype)
    flags = int(args.mtp_hnorm == 'stream') | (bool(profile['key_transforms']) << 1)
    return [rows[name] for name in DRAFT + (DRAFT_REST if remaining else [])], flags


def draft_experts(objects, place, arguments):
    """Opaque resident CPU-planar blobs, NOT native GGUF expert matrices.

    MtpDrafter calls moe_group_resident/moe_grouped_s2 on this unchanged
    asset. The I8 view records bytes only; expert.hpp owns the code/scale
    planes, interleaved gate/up layout and per-expert stride.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--mtp')
    args, _ = parser.parse_known_args(arguments)
    if args.mtp is None:
        return None
    directory = Path(args.mtp).relative_to('/model')
    source = objects.get('source/' + str(directory/'experts.bin'))
    if source is None:
        return None
    return place.logical(source['logical'], source['bytes']), 0, source['bytes'], 1, 24


def prepare(pack_disk, catalog, manifest=None, *, execution, arguments=(), draft_profile=None, native_rotary=False, payload=None):
    pack = Ext4(pack_disk)
    rows = {}
    for line in (() if manifest is None else pack.lookup('pack/index.txt').decode().splitlines()):
        if line.startswith('#') or not line.strip():
            continue
        f = shlex.split(line, comments=True)
        if not f:
            continue
        rows[f[0]] = dict(file=int(f[1]), kind=int(f[2]), dst=int(f[5]), dst_bytes=int(f[6]),
                          elements=int(f[7])*max(int(f[8]),1),code_bits=int(f[9]))
    catalogue = json.loads(Path(catalog).read_text())
    objects = catalogue['objects']
    direct = manifest is None
    if direct and not native_rotary:
        raise ValueError('Source-defined weights require native rotary initialization')
    place = Source(catalogue['logical_bytes'],payload) if direct else Placement(manifest)
    files = {o['source']: (n[len('source/'):], o['logical']) for n, o in objects.items() if n.startswith('source/')}
    path=files[objects['tensor/blk.0.hc_attn_norm.weight']['source']][0]
    meta=metadata(pack,path);arch=meta['general.architecture']
    geometry=model_geometry(meta,arch)
    split_fused(objects,geometry)
    # The pool is one allocation whose first bytes are dense.bin's; a tensor
    # sits at its pool offset, whether loaded verbatim or converted.
    pool = None if direct else place.logical(objects['source/pack/dense.bin']['logical'])
    if not direct and not pool:
        raise ValueError('The dense pool is not placed in the Image')

    def tensors(name):
        return objects.get('tensor/' + name), rows.get(name)

    layers = geometry['layers']
    names = [f'blk.{l}.{role}' for l in range(layers) for role in ROLES] + GLOBALS
    native = {}
    is_bf16 = lambda name: name.split('.', 2)[-1] in BF16_ROLES if name.startswith('blk.') else name in BF16_GLOBALS
    for name in names:
        o, _ = tensors(name)
        if o is not None and o['dtype'] not in (0, 1, 30) and not (direct and is_bf16(name)):
            group = name.split('.', 2)[:2] if name.startswith('blk.') else ['globals']
            native[name] = (place.add(o['logical'], o['bytes'], tuple(group)) if direct else
                            place.logical(o['logical'], o['bytes']))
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
    if not direct:
        native.update(place.contents(heads))
    unplaced = sorted(n for n, va in native.items() if not va)

    def weight(name):
        o, r = tensors(name)
        if o is None and r is None:
            return None
        if direct:
            group = tuple(name.split('.', 2)[:2]) if name.startswith('blk.') else ('globals',)
            if is_bf16(name) and o['dtype'] != BF16_KIND:
                if o['dtype'] not in bf16.BLOCK:
                    raise ValueError(f"{name}: unsupported BF16 source dtype {o['dtype']}")
                shape = o['shape'] + [0, 0]
                elements = shape[0] * max(shape[1], 1)
                path, base = files[o['source']]
                data = place.add_payload(('bf16', o['logical'], o['bytes']), elements * 2, group,
                    lambda: bf16.to_bf16(o['dtype'], pack.file_range(path, o['logical'] - base, o['bytes']), elements))
                return data, 0, shape[0], shape[1], BF16_KIND
            if o['dtype'] in (0, 1, 30):
                data = place.add(o['logical'], o['bytes'], group)
            else:
                data = 0
            shape = o['shape'] + [0, 0]
            return data, native.get(name, 0), shape[0], shape[1], o['dtype']
        data = pool + r['dst'] if r is not None and r['dst_bytes'] and r['file'] == POOL_FILE else 0
        shape = (o['shape'] if o is not None else []) + [0, 0]
        return data, native.get(name, 0), shape[0], shape[1], o['dtype'] if o is not None else 0

    table = [[weight(f'blk.{l}.{role}') for role in ROLES] for l in range(layers)]
    globals_ = [weight(name) for name in GLOBALS]
    if any(g is None for g in globals_):
        raise ValueError('A whole-model prompt tensor is missing')
    draft, draft_flags = draft_weights(pack, objects, place, arguments, draft_profile, remaining=True)
    globals_ += draft[:len(DRAFT)]
    heads = head_weights(pack, objects, place, arguments)
    rest = (draft[len(DRAFT):] + [draft_experts(objects, place, arguments)]
            if draft_flags is not None else None)
    # Facts remain in the model Image; no generated C table or scalar.
    where = {f'blk.{l}.{role}':(l,r) for l in range(layers) for r,role in enumerate(ROLES)}
    where.update({name:(layers,r) for r,name in enumerate(GLOBALS)})
    sources=[(*where[name],objects['tensor/'+name]['key'].to_bytes(16,'big')) for name in unplaced]
    # generate.cpp binds this immutable F16 view from WeightTable, not from
    # session state. Index kind 5 is raw F16, 3 is F16InF32, and verbatim 0
    # must be unquantized and two bytes per element. Any conversion already
    # belongs to the declared dense pool; raw F32/BF16 is never reinterpreted.
    if direct:
        conv = objects.get('tensor/blk.1.ple_conv1d.weight')
        if conv is None or conv['dtype'] != 1 or conv['bytes'] != tensor_bytes(1, conv['shape']):
            raise ValueError('PLE convolution requires its original F16 source view')
        ple_conv = place.add(conv['logical'], conv['bytes'], ('blk', '1'))
    else:
        conv=rows.get('blk.1.ple_conv1d.weight')
        if (conv is None or conv['dst']<0 or conv['kind'] not in (0,3,5)
            or (conv['kind']==0 and conv['code_bits']!=0)
            or conv['elements']<=0 or conv['dst_bytes']!=conv['elements']*2):
            raise ValueError('PLE convolution requires its original F16 dense pool view')
        ple_conv=pool+conv['dst']
    rotary_table=None
    if native_rotary:
        from kernels.capture.rotary import tables
        rotary,rotary_table=tables(arguments,meta,geometry['rope_dims'])
        execution=dict(execution,rotary=rotary)
    execution=dict(execution,ple_conv=ple_conv,
                   gdn_conv_offset=gdn_layout(geometry)['conv_offset'])
    f32=lambda value:struct.unpack('<f',struct.pack('<f',value))[0]
    n=geometry['n'];head=geometry['head_dim']
    scale=struct.unpack('<I',struct.pack('<f',f32(1.0/f32(n**0.5))))[0]
    attn=struct.unpack('<I',struct.pack('<f',f32(f32(1.4426950408889634)/f32(head**0.5))))[0]
    binding=encode(table,globals_,sources,geometry,
        execution=execution,eps=float(meta[arch+'.'+FLOATS[0][1]]),rope_base=float(meta[arch+'.'+FLOATS[1][1]]),
        ple_scale=scale,attn_scale=attn,ple_vocab=ple_vocab(meta,arch,n),blocks=[(t,e,size) for t,(e,size) in sorted(BLOCKS.items())],
        draft_flags=draft_flags, heads=heads, draft_rest=rest,rotary_table=rotary_table,
        aliases=[] if direct else [(a['va'],b['backing_bytes'])
            for b in manifest['banks'] if b['allocation'] not in manifest.get('excluded_expert_allocations',())
            for a in b['aliases']])
    present=sum(w is not None for row in table for w in row)
    all_globals = globals_ + (heads or []) + (rest or [])
    report=dict(layers=layers,roles=len(ROLES),tensors=present+sum(w is not None for w in all_globals),
                        from_disk=unplaced,geometry=geometry,binding_bytes=len(binding),
                        head_bindings=heads,execution=execution,
                        native_mmvq_shapes=sorted({(w[4],w[2],columns,w[3])
                            for row in [*table,all_globals] for w in row
                            if w is not None and w[1] and w[3] and w[4] not in (0,1,30)
                            for columns in range(1,9)}))
    if direct:
        # Producer reports contain offsets too; no Reference escapes as a VA.
        def description(value):
            if isinstance(value, Reference):return dict(alias=value.alias,offset=value.offset)
            if isinstance(value, dict):return {k:description(v) for k,v in value.items()}
            if isinstance(value, (list, tuple)):return [description(v) for v in value]
            return value
        report=description(report)
        report['source']=place.description()
    return binding,report

BINDING_HEADER = struct.Struct('<8sIIQ12I')
BINDING_WEIGHT = struct.Struct('<QQIIII')
BINDING_SOURCE = struct.Struct('<II16s')
BINDING_BLOCK = struct.Struct('<III')
ROTARY_FIELDS = ('theta_scale','freq_scale','corr_low','corr_high','ext_factor','attn_factor','max_pos')
BINDING_ROTARY = struct.Struct('<8I3Q')
BINDING_GEOMETRY = struct.Struct('<'+'I'*len(GEOMETRY)+'ffII')

def encode(table, globals_, sources, geometry, *, eps, rope_base, ple_scale, attn_scale, blocks, execution,
           draft_flags=None, heads=None, draft_rest=None, rotary_table=None, aliases=(), ple_vocab=None):
    """Original tensor views and scalar bits, independent of kernel compilation."""
    if (not table or len(globals_) != len(GLOBALS)+(len(DRAFT) if draft_flags is not None else 0)
        or not blocks or (draft_flags is not None and draft_flags & ~3)):
        raise ValueError('Incomplete Flash weight binding')
    if geometry['layers'] != len(table) or any(len(row)!=len(ROLES) for row in table):
        raise ValueError('Weight role table differs from architecture geometry')
    if draft_rest is not None:
        if draft_flags is None or len(draft_rest) != len(DRAFT_REST) + 1:
            raise ValueError('Incomplete native MTP binding')
        # Reserve the three head slots even if no optional head is placed.
        heads = heads if heads is not None else [None] * len(HEAD_ROLES)
    if heads is not None:
        if len(heads) != len(HEAD_ROLES):
            raise ValueError('Incomplete native head binding')
        globals_ = [*globals_, *heads]
    if draft_rest is not None:
        globals_ = [*globals_, *draft_rest]
    ga=BINDING_HEADER.size
    vocab=struct.pack('<16Q',*ple_vocab) if ple_vocab else b''
    ta=ga+BINDING_GEOMETRY.size+len(vocab)
    wa=ta+len(table)*len(ROLES)*BINDING_WEIGHT.size
    sa=wa+len(globals_)*BINDING_WEIGHT.size
    ba=sa+len(sources)*BINDING_SOURCE.size
    empty=(0,0,0,0,0)
    def reference(value):
        if not value:return 0,0
        if not isinstance(value,Reference):
            matches=[Reference(i,value-base) for i,(base,size) in enumerate(aliases) if base<=value<base+size]
            if len(matches)!=1:raise ValueError('Immutable weight has no unique Tensor view')
            value=matches[0]
        if not 0<=value.alias<0xffff or value.offset<0:
            raise ValueError('Expected typed immutable Tensor reference')
        return value.offset,value.alias+1
    def weight(w):
        data,native,ne0,ne1,kind=w or empty
        data,dt=reference(data);native,nt=reference(native)
        return BINDING_WEIGHT.pack(data,native,ne0,ne1,kind,dt|(nt<<16))
    blob=(BINDING_GEOMETRY.pack(*(geometry[field] for field,_ in GEOMETRY),eps,rope_base,ple_scale,attn_scale)+vocab+
          b''.join(weight(w) for row in table for w in row)+
          b''.join(weight(w) for w in globals_)+
          b''.join(BINDING_SOURCE.pack(layer,role,key) for layer,role,key in sources)+
          b''.join(BINDING_BLOCK.pack(*b) for b in blocks))
    blob+=bytes(-len(blob)%8)
    ra=BINDING_HEADER.size+len(blob)
    rotary=execution['rotary']
    views=[rotary[k] for k in ('mrope','cos','sin')]+[execution['ple_conv']]
    values,tags=zip(*(reference(v) for v in views))
    blob+=BINDING_ROTARY.pack(*(rotary[k] for k in ROTARY_FIELDS),0,
                             *values[:3])
    blob+=struct.pack('<QQ',execution['gdn_conv_offset'],values[3])
    if rotary_table is not None:
        expected=rotary['max_pos']*(geometry['rope_dims']//2)*4*2
        if len(rotary_table)!=expected or any(rotary[k] for k in ('cos','sin','mrope')):
            raise ValueError('Native rotary table differs from its declared text geometry')
        blob+=rotary_table
    blob+=struct.pack('<4H',*tags)
    flags=(draft_flags or 0)|(4 if draft_flags is not None else 0)|(8 if rotary_table is not None else 0)
    return BINDING_HEADER.pack(b'MOSWGT01',7 if ple_vocab else 6,
        BINDING_HEADER.size,BINDING_HEADER.size+len(blob),
        len(table),len(ROLES),len(globals_),len(sources),len(blocks),flags,ga,ta,wa,sa,ba,ra)+blob
