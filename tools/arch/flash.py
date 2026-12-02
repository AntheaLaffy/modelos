# SPDX-License-Identifier: MIT
"""Flash MOSARC01 records: buffers, stage ports and layer/segment selectors.

These records are published in the Image directory. E-9 replaces only its
capacity/unit facts at recording; its operations and ports stay in the Image.
"""
import struct


def constant(value):
    return (0, value)


def fact(index):
    return (2, index)


ROWS = (1, 0)
ONE = constant(1)


def buffer(index):
    return (0, index)


def weight(index):
    return (1, index)


def live(index):
    return (3, index)


def scalar(value):
    return (5, value)


def value(index):
    return (4, index)


def encode(facts, buffers, stages, name_order=None):
    """Serialize the existing graph wire format, including repeated names."""
    names = bytearray()

    def name(text):
        at = len(names)
        names.extend(text.encode() + b'\0')
        return at

    offsets = {'buffer': [0] * len(buffers), 'stage': [0] * len(stages)}
    if name_order is None:
        name_order = [('buffer', i) for i in range(len(buffers))]
        name_order += [('stage', i) for i in range(len(stages))]
    for kind, index in name_order:
        offsets[kind][index] = name((buffers if kind == 'buffer' else stages)[index][0])
    dimensions = b''.join(struct.pack('<8I', offsets['buffer'][index], size,
                         *(word for term in dims for word in term))
                          for index, (label, size, dims) in enumerate(buffers))
    operations = bytearray()
    for index, (op, first, last, every, residues, segment, operands) in enumerate(stages):
        operations.extend(struct.pack('<39I', offsets['stage'][index], first, last, every,
                          residues, segment, len(operands),
                          *(word for operand in operands for word in operand),
                          *([0] * (2 * (16 - len(operands))))))
    names.extend(bytes(-len(names) % 4))
    return (struct.pack('<8s6I', b'MOSARC01', 1, len(facts), len(buffers),
                        len(stages), len(names), 0)
            + struct.pack('<%dI' % len(facts), *facts)
            + dimensions + operations + names)


def prompt(g, pooled):
    n, hc, lr = (g[k] for k in ('n', 'hc', 'lr'))
    query = g['heads'] * g['head_dim']
    facts = [g['layers'], n, hc, lr, n * hc, g['zv'],
             2 * g['hk'] * g['s'] + g['zv'], g['hv'], 2 * g['hv'],
             query, 2 * query, g['kv_heads'] * g['head_dim'], g['idx_dim'],
             g['idx_heads'] * g['idx_dim'], pooled, g['idx_top_k'] + 3,
             g['experts'], g['top_k'], g['ff']]
    # Buffer order is the public arch::buffer order.
    row_buffers = [
        ('residual', 4, 4), ('scales', 4, 2), ('normalized', 2, 4),
        ('low_rank', 4, 3), ('low_rank_bf16', 2, 3), ('gated', 4, 4),
        ('mixed', 4, 1), ('mixed_bf16', 2, 1), ('mixed_f16', 2, 1),
        ('mixed_low', 2, 1),
    ]
    buffers = [(label, size, [ROWS, fact(width), ONE])
               for label, size, width in row_buffers]
    buffers += [('injection', 4, [ROWS, constant(8), ONE])]
    buffers += [(label, 4 if label != 'value_f16' else 2, [ROWS, fact(width), ONE])
                for label, width in [('qkv', 6), ('z', 5), ('ab', 8), ('gate', 7),
                ('beta', 7), ('convolved', 6), ('value', 5), ('value_f16', 5), ('output', 1)]]
    buffers += [('scratch', 64 << 20, [ONE, ONE, ONE]),
                ('chunks', 4, [(3, 32), fact(7), constant(2 * 32 * 32 + 32)])]
    buffers += [(label, 4, [ROWS, fact(width), ONE]) for label, width in [
        ('keys', 11), ('values', 11), ('query_gate', 10), ('query', 9),
        ('index_key', 12), ('index_query', 13)]]
    buffers += [('scores', 4, [constant(256), fact(14), ONE]),
                ('ids', 4, [ROWS, fact(15), ONE]),
                ('attention', 4, [ROWS, fact(9), ONE]),
                ('attention_f16', 2, [ROWS, fact(9), ONE])]
    buffers += [(label, size, [ROWS, fact(width), ONE]) for label, size, width in [
        ('logits', 4, 16), ('route_ids', 4, 17), ('route_weights', 4, 17),
        ('shared_gate', 4, 18), ('shared_up', 4, 18), ('shared_hidden', 2, 18),
        ('shared_output', 4, 1)]]
    buffers += [('shared_scalar', 4, [ROWS, ONE, ONE])]
    buffers += [(label, 4, [ROWS, fact(width), ONE]) for label, width in [
        ('embeddings', 1), ('ple_key', 4), ('ple_query', 4)]]
    buffers += [('expert_q81', 36, [ROWS, constant(n // 32), ONE])]

    b, c, l = buffer, scalar, live
    last, every = g['layers'] - 1, g['attention_interval']
    qsa = 1 << (every - 1)
    gdn = ((1 << every) - 1) & ~qsa
    read = lambda half, normalized: [c(half), c(normalized), *map(b, range(11))]
    combine = lambda next_norm: [l(4), l(5), b(34), b(38), b(39), b(0), b(10),
                                b(19), c(next_norm), b(1), b(2)]
    once = lambda op, layer, segment, ports: (op, layer, layer, 0, 0, segment, ports)
    each = lambda op, segment, ports: (op, 0, last, 1, 1, segment, ports)
    stages = [
        once('embedding', 0, 4, [b(40), b(0), l(72)]),
        once('ple', 1, 0, [l(1), b(0), b(7), b(9), b(41), b(42), b(6), b(1), b(5)]),
        once('hc_read', 0, 0, read(0, 0)),
        *([once('hc_read', 1, 0, read(0, 0))] if last > 0 else []),
        *([('hc_read', 2, last, 1, 1, 0, read(0, 1))] if last > 1 else []),
        ('gdn', 0, last, every, gdn, 0, [*map(b, [7, 9, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21])]),
        ('qsa', 0, last, every, qsa, 0, [*map(b, [8, 7, 9, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 19, 20]), l(73)]),
        each('hc_write', 0, [c(0), b(0), b(19), b(10), c(1), c(0), c(1), b(1), b(2)]),
        each('hc_read', 1, read(1, 1)),
        each('router', 1, [*map(b, [7, 9, 32, 33, 34])]),
        each('route_readback', 1, [b(33), l(6)]),
        each('expert_input_readback', 8, [b(6), l(7)]),
        each('shared', 2, [*map(b, [6, 8, 35, 36, 37, 38, 39, 20])]),
        each('native_expert_quantize', 2, [b(6), b(43), c(n)]),
        each('expert_groups', 7, [l(0), l(8), l(9)]),
        once('combine', 0, 3, combine(0)),
        *([('combine', 1, last - 1, 1, 1, 3, combine(1))] if last > 1 else []),
        *([once('combine', last, 3, combine(0))] if last > 0 else []),
        once('hc_output', last, 5, read(0, 0)[2:]),
        each('join', 9, [c(0), l(6), l(8), l(9), value(17), value(16)]),
        each('join', 11, [c(0), l(21), l(8), l(9), value(17), value(16)]),
    ]
    return encode(facts, buffers, stages)


def draft(g, per_stream, cache):
    n, hc, lr = (g[k] for k in ('n', 'hc', 'lr'))
    kv = g['kv_heads'] * g['head_dim']
    # Capacity, widths, quantized bytes, stream rows and unit count. The last
    # three dynamic values are supplied beside the batch's Work and bounds.
    facts = [1, n, hc, n * hc, lr, kv, 0, hc, 1]
    buffers = [(label, size, [fact(0), fact(width), ONE]) for label, size, width in [
        ('tokens', 4, 0), ('embeddings', 4, 1), ('embedded', 4, 1),
        ('hidden', 4, 3), ('projected', 4, 3), ('residual', 4, 3), ('gated', 4, 3),
        ('normalized', 2, 3), ('low', 4, 4), ('low_bf16', 2, 4), ('scales', 4, 2),
        ('mixed', 4, 1), ('mixed_f16', 2, 1), ('key', 4, 5), ('value', 4, 5)]]
    buffers[0] = ('tokens', 4, [fact(0), ONE, ONE])
    buffers += [('quantized', 1, [fact(6), ONE, ONE]),
                ('identity', 4, [fact(0), fact(2), ONE]),
                ('bounds', 4, [constant(4), ONE, ONE])]
    b, c, l, w = buffer, scalar, live, weight
    projection = lambda factor, columns, tensor, source, dest: [
        c(factor), c(columns), value(8), w(tensor), b(source), b(dest),
        b(15), b(17), b(16), l(28)]
    rms = lambda source, tensor, columns, factor, groups: [
        b(source), w(tensor), c(columns), c(factor), c(groups)]
    columns, factor, groups = (n, hc, hc) if per_stream else (n * hc, 1, 1)
    operations = [
        ('mtp_inputs', [l(25), l(27), b(0), b(17)]),
        ('native_embedding', [b(0), b(1)]),
        ('mtp_rms', rms(1, 0, n, 1, 1)),
        ('mtp_projection', projection(1, n, 1, 1, 2)),
        ('mtp_hidden', [l(26), b(3)]),
        ('mtp_rms', rms(3, 2, columns, factor, groups)),
        ('mtp_projection', projection(hc, n, 3, 3, 4)),
        ('mtp_add', [b(4), b(2), b(5)]),
    ]
    if cache:
        operations += [
            ('mtp_hc', [b(5), w(4), w(5), w(6), *map(b, [10, 7, 8, 9, 6, 11, 12])]),
            ('mtp_projection', projection(1, kv, 7, 11, 13)),
            ('mtp_projection', projection(1, kv, 8, 11, 14)),
            ('native_mtp_cache', [b(13), b(14), l(54), l(53)]),
        ]
    stages = [('mtp_identity', 0, 0, 0, 0, 12, [value(7), b(16)])]
    stages += [(op, 0, 0, 0, 0, 6, ports) for op, ports in operations]
    return encode(facts, buffers, stages)


def native(g, layer, kind, pooled, block=4, head=None):
    is_layer = kind in ('gdn', 'gdn-keep', 'qsa')
    b = (lambda index: buffer(index + 5)) if is_layer else buffer
    c = scalar
    l = lambda index: buffer(3) if is_layer and index == 29 else live(index)
    n, hc, lr = (g[k] for k in ('n', 'hc', 'lr'))
    q, kv = g['heads'] * g['head_dim'], g['kv_heads'] * g['head_dim']
    row = lambda label, width: (label, 4, [ROWS, fact(width), ONE])
    quant = lambda label, width: (label, 36, [ROWS, constant(width // 32), ONE])
    inter = lambda label, width: (label, 68, [constant(width // 32), constant(8), ONE])
    quantize = lambda source, pair, width: [
        ('native_quantize', [source, b(pair), c(width)]),
        ('native_interleave', [b(pair), b(pair + 1), c(width)]),
    ]
    mmvq = lambda pair, output, role, flag=0: ('native_mmvq', [
        b(pair), b(pair + 1), b(output), c(role), c(flag)])
    segment = 0
    if kind == 'prelude':
        facts = [1, g['heads'] + g['kv_heads'] + g['idx_heads'], n, hc]
        buffers = [('tokens', 4, [ROWS, ONE, ONE]),
                   ('steps', 4, [ROWS, constant(4), ONE]),
                   ('positions', 4, [fact(0), fact(1), ONE]),
                   row('embeddings', 2),
                   ('residual', 4, [ROWS, fact(2), fact(3)])]
        operations = [('mapped_i32', [l(port), b(dest)])
                      for dest, port in enumerate([52, 53, 54])]
        operations += [('native_embedding', [b(0), b(3)]),
                       ('broadcast_streams', [b(3), b(4)])]
        segment = 4
    elif kind.startswith('gdn'):
        facts = [n, 2 * g['hk'] * g['s'] + g['zv'], g['hv'], g['zv']]
        buffers = [quant('mixed_q81', n), inter('mixed_il', n), row('qkv', 1),
                   row('z', 3), row('convolved', 1), row('gate', 2), row('beta', 2),
                   row('value', 3), quant('value_q81', g['zv']),
                   inter('value_il', g['zv']), row('output', 0)]
        keep = l(32) if kind == 'gdn-keep' else c(0)
        phase = lambda step: ('native_gdn_phase', [l(29), b(2), b(3), keep,
                              b(4), b(5), b(6), b(7), c(step)])
        operations = [*quantize(l(29), 0, n), mmvq(0, 2, 8), phase(0), phase(1),
                      mmvq(0, 3, 9), phase(2), *quantize(b(7), 8, g['zv']), mmvq(8, 10, 10)]
    elif kind == 'qsa':
        cap = g['idx_top_k'] + 3
        scratch = ((cap + 63) // 64) * g['heads'] * (g['head_dim'] + 2) + 64
        facts = [n, g['idx_dim'], g['idx_heads'] * g['idx_dim'], kv, 2 * q, q,
                 (block - 1) * g['idx_dim'], pooled, cap, scratch]
        buffers = [quant('mixed_q81', n), inter('mixed_il', n)]
        buffers += [row(label, width) for label, width in [
            ('index_key', 1), ('index_query', 2), ('key', 3), ('value', 3),
            ('query_gate', 4), ('query', 5), ('index_tail_snapshot', 6),
            ('scores', 7), ('ids', 8), ('partials', 9), ('attention', 5), ('gated', 5)]]
        buffers += [quant('gated_q81', q), inter('gated_il', q), row('output', 0)]
        operations = [
            *quantize(l(29), 0, n),
            ('native_qsa_index_projection', [l(29), b(2), c(23)]),
            ('native_qsa_index_projection', [l(29), b(3), c(24)]),
            mmvq(0, 4, 18), mmvq(0, 5, 19),
            ('native_qsa_kv', [b(4), b(5), l(35), l(40)]), mmvq(0, 6, 17),
            ('native_qsa_query', [b(6), l(41), b(7)]),
            ('native_qsa_index', [b(2), b(3), l(35), l(36), b(8), b(9), b(10)]),
            ('native_qsa_attention', [b(7), b(6), l(35), b(10), b(11), b(12), b(13)]),
            *quantize(b(13), 14, q), mmvq(14, 16, 20),
        ]
    else:
        if head is None:
            return b''
        vocab, role = head
        facts = [lr, hc, n, hc * (2 * (lr + hc) + 1), vocab]
        buffers = [row('head_low', 0), row('head_scales', 1), row('head_mixed', 2),
                   row('head_partials', 3), quant('head_q81', n), inter('head_interleaved', n),
                   row('head_logits', 4), ('head_ids', 4, [ROWS, ONE, ONE])]
        operations = [('native_head_mix', [l(26), b(0), b(1), b(2), b(3)]),
                      *quantize(b(2), 4, n), mmvq(4, 6, role, 1),
                      ('native_greedy', [b(6), b(7), c(vocab)]),
                      ('mapped_i32', [b(7), l(71)])]
        segment = 5
    names = ([('buffer', i) for i in range(3)] + [('stage', i) for i in range(3)]
             + [('buffer', i) for i in range(3, 5)] + [('stage', i) for i in range(3, 5)]
             if kind == 'prelude' else None)
    stages = [(op, layer, layer, 0, 0, segment, ports) for op, ports in operations]
    if is_layer:
        # Resolve immutable dimensions and ports while declaring the Image,
        # not when the runtime binds a window to the OS composer.
        buffers = [(label, size, [constant(facts[t[1]]) if t[0] == 2 else t for t in dims])
                   for label, size, dims in buffers]
        ffn = 5 + len(buffers)
        owner_ports = [ffn + i for i in (15, 2, 14, 6, 7)]
        owner_ports += [5 + i for i in ((2, 8) if kind == 'qsa' else (2, 4, 5, 6, 3, 7))]
        rows = [('attn_low', g['lr']), ('attn_scales', g['hc']), ('attn_injection', g['hc']),
                ('attn_mixed', g['n']), ('attn_partials', g['hc'] * (2 * (g['lr'] + g['hc']) + 1))]
        ports = [scalar(0), scalar(int(layer > 1)), live(49), *map(buffer, range(5))]
        if layer > 1:
            ports += [live(50), live(51)]
        hc_buffers = [(name, 4, [ROWS, constant(width), ONE]) for name, width in rows]
        hc_stages = [('native_hc', layer, layer, 0, 0, 0, ports)]
        b = lambda index: buffer(ffn + index)
        c = scalar
        l = lambda index: buffer(ffn - 1) if index == 50 else buffer(2) if index == 51 else live(index)
        ff = g['ff']
        rows = [('ffn_low', lr, 4), ('ffn_scales', hc, 4), ('ffn_injection', hc, 4),
                ('ffn_mixed', n, 4), ('ffn_partials', hc * (2 * (lr + hc) + 1), 4),
                ('router_logits', g['experts'], 4), ('route_ids', g['top_k'], 4),
                ('route_weights', g['top_k'], 4), ('shared_q81', n // 32, 36),
                ('shared_gate', ff, 4), ('shared_up', ff, 4), ('shared_hidden_q81', ff // 32, 36),
                ('shared', n, 4), ('shared_scalar', 1, 4), ('expert_q81', n // 32, 36),
                ('combined', n, 4)]
        operations = [
            ('native_hc', 1, [c(1), c(1), l(49), *map(b, range(5)), l(50), l(51)]),
            ('native_mmvf', 1, [b(3), b(5), c(27), c(0)]),
            ('native_router', 1, [b(5), b(6), b(7)]),
            ('resident_plan', 1, [b(6)]), ('route_readback', 1, [b(6), l(6)]),
            ('join', 9, [c(0), l(6), l(8), l(9), c(g['top_k']), c(g['experts'])]),
            ('native_expert_input', 2, [b(3)]), ('native_quantize', 2, [b(3), b(8), c(n)]),
            ('native_mmvq', 2, [b(8), c(0), b(9), c(29), c(0)]),
            ('native_mmvq', 2, [b(8), c(0), b(10), c(30), c(0)]),
            ('native_shared_swiglu', 2, [b(9), b(10), b(11)]),
            ('native_mmvq', 2, [b(11), c(0), b(12), c(31), c(0)]),
            ('native_mmvf', 2, [b(3), b(13), c(28), c(0)]),
            ('native_shared_scale', 2, [b(13), b(12)]),
            ('native_expert_quantize', 2, [b(3), b(14), c(n)]),
            ('expert_groups', 7, [l(0), l(8), l(9)]),
            ('native_combine', 3, [l(4), b(7), b(12), b(15)])]
        if layer == 0 or layer + 1 == g['layers']:
            operations += [('native_hc_write', 3, [l(49), b(15), b(2)])]
        ffn_buffers = [(name, size, [ROWS, constant(width), ONE]) for name, width, size in rows]
        ffn_stages = [(op, layer, layer, 0, 0, segment, ports) for op, segment, ports in operations]
        return encode(owner_ports, hc_buffers + buffers + ffn_buffers, hc_stages + stages + ffn_stages)
    return encode(facts, buffers, stages, names)


def ple(g):
    rows = [('ple_input', ROWS, 0), ('ple_key', ROWS, 1), ('ple_value', ROWS, 0),
            ('ple_key_norm', ONE, 1), ('ple_normalized', ONE, 1), ('ple_gate', ONE, 2),
            ('ple_gated', ONE, 1), ('ple_conv', ONE, 1), ('ple_history_snapshots', ROWS, 3)]
    wide = g['n'] * g['hc']
    return encode([g['n'], wide, g['hc'], wide * 9],
                  [(name, 4, [count, fact(width), ONE]) for name, count, width in rows],
                  [('mapped_i32', 1, 1, 0, 0, 0, [live(1), buffer(0)]),
                   ('native_ple', 1, 1, 0, 0, 0, [buffer(0), live(49), *map(buffer, range(1, 9))])])


def commit(g):
    operations = [('mapped_i32', 0, [live(62), live(63)])]
    for layer in range(g['layers']):
        qsa = layer % g['attention_interval'] == g['attention_interval'] - 1
        op, ports = ('native_qsa_commit', [63, 68, 69]) if qsa else ('native_gdn_commit', [63, 64, 65, 66, 67])
        operations.append((op, layer, list(map(live, ports))))
    operations.append(('native_ple_commit', g['layers'] - 1, [live(63), live(70)]))
    return encode([], [], [(op, layer, layer, 0, 0, 13, ports) for op, layer, ports in operations])


def records(geometry, pooled, *, block=4, head=None):
    graphs = [prompt(geometry, pooled),
              *(draft(geometry, per_stream, cache)
                for per_stream in (False, True) for cache in (False, True)),
              native(geometry, 0, 'prelude', pooled),
              native(geometry, 0, 'head', pooled, head=head)]
    for layer in range(geometry['layers']):
        qsa = layer % geometry['attention_interval'] == geometry['attention_interval'] - 1
        graphs += [native(geometry, layer, 'qsa' if qsa else 'gdn', pooled, block),
                   b'' if qsa else native(geometry, layer, 'gdn-keep', pooled)]
    return graphs + [ple(geometry), commit(geometry)]


def from_weights(data, pooled, block):
    """Use the same immutable geometry and head roles as the prompt reader."""
    from models.flash.weights import GEOMETRY
    geometry_at = struct.unpack_from('<I', data, 48)[0]
    geometry = dict(zip((field for field, _ in GEOMETRY),
                        struct.unpack_from('<20I', data, geometry_at)))
    version = struct.unpack_from('<I', data, 8)[0]
    globals_count, flags = struct.unpack_from('<I8xI', data, 32)
    has_draft = version == 4 or version >= 5 and flags & 4
    head_role = 14 if has_draft else 4
    globals_at = struct.unpack_from('<I', data, 56)[0]
    head = (struct.unpack_from('<I', data, globals_at + head_role * 32 + 20)[0], head_role) if globals_count >= head_role + 3 else None
    return records(geometry, pooled, block=block, head=head)


def catalogue(graphs, origin):
    """Directory-relative extents followed by the immutable graph records."""
    cursor = origin + 4 + 8 * len(graphs)
    table = bytearray(struct.pack('<I', len(graphs)))
    for graph in graphs:
        table += struct.pack('<II', cursor, len(graph))
        cursor += len(graph)
    table += b''.join(graphs)
    table += bytes(-len(table) % 8)
    return table
