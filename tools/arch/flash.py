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
    project = lambda role, k, n, source, low, output, offset=0: (
        'projection', 0, last, every, gdn, 0,
        [c(role), c(k), c(n), b(source), b(low) if low else c(0), b(output), c(offset), b(20)])
    channels = 2 * g['hk'] * g['s'] + g['zv']
    stages = [
        once('embedding', 0, 4, [b(40), b(0), l(72)]),
        once('ple', 1, 0, [l(1), b(0), b(7), b(9), b(41), b(42), b(6), b(1), b(5)]),
        once('hc_read', 0, 0, read(0, 0)),
        *([once('hc_read', 1, 0, read(0, 0))] if last > 0 else []),
        *([('hc_read', 2, last, 1, 1, 0, read(0, 1))] if last > 1 else []),
        project(8, n, channels, 8, 0, 11),
        project(9, n, g['zv'], 8, 0, 12),
        project(11, n, 2 * g['hv'], 7, 9, 13),
        project(12, n, 2 * g['hv'], 7, 9, 13, g['hv'] * 4),
        ('gdn', 0, last, every, gdn, 0, [*map(b, [13, 14, 15, 16, 17, 18, 12, 21, 11])]),
        project(10, g['zv'], n, 18, 0, 19),
        ('qsa', 0, last, every, qsa, 0, [*map(b, [8, 7, 9, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 19, 20]), l(73)]),
        each('hc_write', 0, [c(0), b(0), b(19), b(10), c(1), c(0), c(1), b(1), b(2)]),
        each('hc_read', 1, read(1, 1)),
        each('router', 1, [*map(b, [7, 9, 32, 33, 34])]),
        each('route_readback', 1, [b(33), l(6)]),
        each('expert_input_readback', 8, [b(6), l(7)]),
        each('native_expert_input', 2, [b(6)]),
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


def draft(g, per_stream, cache, *, encoded=True):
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
    return encode(facts, buffers, stages) if encoded else (facts, buffers, stages)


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
                   row('head_logits', 4)]
        operations = [('native_head_mix', [l(26), b(0), b(1), b(2), b(3)]),
                      *quantize(b(2), 4, n), mmvq(4, 6, role, 1),
                      ('native_greedy', [b(6), l(71), c(vocab)])]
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


def native_mtp(g, per_stream, head):
    """Final one-row MTP graphs, including their shared workspace wiring.

    Facts 0..3 are units, dense capacity, attention scratch and output slot;
    the remaining facts name buffer ports used by the charged owner/tests.
    """
    n, hc, lr, ff, top = (g[k] for k in ('n', 'hc', 'lr', 'ff', 'top_k'))
    q, kv = g['heads'] * g['head_dim'], g['kv_heads'] * g['head_dim']
    partials = hc * (2 * (lr + hc) + 1)
    b, c, l = buffer, scalar, live
    global_role = lambda role: c(4 + role + (3 if role >= 10 else 0))
    rows = lambda entries: [(name, size, [ROWS, constant(width), ONE])
                           for name, width, size in entries]
    stages = lambda entries: [(op, 0, 0, 0, 0, segment, ports)
                              for op, segment, ports in entries]
    facts = [1, 8192, ((8192 + 63) // 64) * g['heads'] * (g['head_dim'] + 2) + 64, 0]
    # The original grouped S2 kernels stage ten hits, 640 hidden columns.
    scratch = 10 * (2 * 640 * 4 + (640 // 32) * (34 + 4))
    ffn_buffers = rows([
        ('mtp_router_logits', g['experts'], 4), ('mtp_ids', top, 4),
        ('mtp_weights', top, 4), ('mtp_shared_q81', n // 32, 36),
        ('mtp_gate', ff, 4), ('mtp_up', ff, 4), ('mtp_hidden_q81', ff // 32, 36),
        ('mtp_shared', n, 4), ('mtp_scalar', 1, 4), ('mtp_group_pointers', top, 8),
        ('mtp_group_starts', top + 1, 4), ('mtp_group_counts', 2, 4),
        ('mtp_group_tokens', top, 4), ('mtp_group_dst', top, 4),
        ('mtp_routed_q80', n // 32, 34), ('mtp_routed_scales', n // 32, 4),
        ('mtp_s2_scratch', scratch, 1), ('mtp_parts', n * top, 4), ('mtp_combined', n, 4)])
    mixed = l(29)
    ffn_stages = stages([
        ('native_quantize', 2, [mixed, b(3), c(n)]),
        ('native_mmvq', 2, [b(3), c(0), b(4), global_role(16), c(1)]),
        ('native_mmvq', 2, [b(3), c(0), b(5), global_role(17), c(1)]),
        ('native_shared_swiglu', 2, [b(4), b(5), b(6)]),
        ('native_mmvq', 2, [b(6), c(0), b(7), global_role(15), c(1)]),
        ('native_mmvf', 2, [mixed, b(8), global_role(18), c(1)]),
        ('native_shared_scale', 2, [b(8), b(7)]),
        ('native_mmvf', 1, [mixed, b(0), global_role(14), c(1)]),
        ('native_router', 1, [b(0), b(1), b(2)]),
        ('native_mtp_experts', 7, [mixed, b(1), *map(b, range(9, 18))]),
        ('native_combine', 3, [b(17), b(2), b(7), b(18)])])
    vocab, head_role = head
    rest_buffers = rows([
        ('mtp_query_gate', q * 2, 4), ('mtp_query', q, 4), ('mtp_attn_scratch', 1, 4),
        ('mtp_attention', q, 4), ('mtp_gated', q, 4), ('mtp_gated_q81', q // 32, 36),
        ('mtp_attention_output', n, 4), ('mtp_hc_low', lr, 4), ('mtp_hc_scales', hc, 4),
        ('mtp_ffn_injection', hc, 4), ('mtp_hc_mixed', n, 4),
        ('mtp_hc_scratch', partials, 4), ('mtp_head_logits', vocab, 4),
        ('mtp_head_ids', 1, 4), ('mtp_head_probabilities', 1, 4),
        ('mtp_top_scratch', 144, 1), ('mtp_head_q81', n // 32, 36)])
    rest_buffers[2] = ('mtp_attn_scratch', 4, [ROWS, fact(2), ONE])
    residual = l(49)
    rest_stages = stages([
        ('native_mmvq', 0, [l(61), c(0), b(0), global_role(28), c(1)]),
        ('native_mtp_attention', 0, [value(1), b(0), l(54), b(1), l(53), l(55), b(2), b(3), b(4)]),
        ('native_quantize', 0, [b(4), b(5), c(q)]),
        ('native_mmvq', 0, [b(5), c(0), b(6), global_role(26), c(1)]),
        ('native_mtp_hc', 0, [c(1), c(1), residual, b(7), b(8), b(9), b(10), b(11), b(6), l(51)])])

    def bind(source, buffers, bindings):
        mapped = []
        for index, spec in enumerate(buffers):
            mapped.append(bindings.get(b(index), b(len(source))))
            if b(index) not in bindings:
                source.append(spec)
        return mapped

    def wire(operations, mapped, bindings):
        return [(*stage[:6], [mapped[p[1]] if p[0] == 0 else bindings.get(p, p)
                             for p in stage[6]]) for stage in operations]

    mapped = bind(rest_buffers, ffn_buffers, {})
    rest_stages += wire(ffn_stages, mapped, {l(29): b(10)})
    combined = mapped[18][1]
    rest_stages += stages([
        ('native_hc_write', 3, [residual, b(combined), b(9)]),
        ('native_mtp_hc', 5, [c(2), c(0), residual, b(7), b(8), c(0), b(10), b(11)]),
        ('native_quantize', 5, [b(10), b(16), c(n)]),
        ('native_mmvq', 5, [b(16), c(0), b(12), c(head_role), c(1)]),
        ('native_greedy', 5, [b(12), b(13), c(vocab)]),
        ('native_mtp_head_tail', 5, [value(3), b(12), b(13), b(14), b(15), residual,
                                      l(56), l(57), l(58), l(59), l(60)])])
    # The E-9 prefix's buffer map after removing its unused HC/cache suffix.
    pfacts, prefix_buffers, prefix_stages = draft(g, per_stream, False, encoded=False)
    pfacts[6] = hc * (((n + 511) // 512) * 512 // 128) * 144 + 128 * 144
    front_buffers, pmap = [], []
    for index, (name, size, terms) in enumerate(prefix_buffers):
        terms = [constant(pfacts[t[1]]) if t[0] == 2 else t for t in terms]
        pmap.append(c(0) if 6 <= index <= 14 else b(len(front_buffers)))
        if not 6 <= index <= 14:
            front_buffers.append((name, size, terms))
    front_stages = wire(prefix_stages, pmap,
                        {value(i): value(0) if i == 8 else c(v) for i, v in enumerate(pfacts)})
    front_buffers += rows([
        ('mtp_front_low', lr, 4), ('mtp_front_scales', hc, 4), ('mtp_front_injection', hc, 4),
        ('mtp_front_mixed', n, 4), ('mtp_front_partials', partials, 4),
        ('mtp_front_q81', n // 32, 36), ('mtp_front_key', kv, 4), ('mtp_front_value', kv, 4)])
    front_stages += stages([
        ('native_mtp_hc', 6, [c(0), c(0), b(5), b(9), b(10), b(11), b(12), b(13)]),
        ('native_quantize', 6, [b(12), b(14), c(n)]),
        ('native_mmvq', 6, [b(14), c(0), b(15), global_role(7), c(1)]),
        ('native_mmvq', 6, [b(14), c(0), b(16), global_role(8), c(1)]),
        ('native_mtp_cache', 6, [b(15), b(16), l(54), l(53)])])
    full_buffers = list(front_buffers)
    bindings = {l(49): b(5), l(51): b(11), l(61): b(14),
                b(7): b(9), b(8): b(10), b(10): b(12), b(11): b(13)}
    mapped = bind(full_buffers, rest_buffers, bindings)
    full_stages = front_stages + wire(rest_stages, mapped, bindings)
    ports = [mapped[15][1], mapped[combined][1], 5, 11, 14, 9, 10, 12, 13, 15, 16]
    setup = stages([('mtp_identity', 12, [value(1), l(55)])])
    return [encode(facts, ffn_buffers, ffn_stages),
            encode(facts + [15, combined], rest_buffers, rest_stages),
            encode(facts + ports, front_buffers, front_stages),
            encode(facts + ports, full_buffers, full_stages),
            encode(facts + ports, full_buffers, setup + full_stages)]


def program(g, window):
    """Complete fragment order; segment is the fragment's selection mask.

    Repeated front/tail/draft records consume the owner's existing bindings.
    Address bindings never choose the order or insert another fragment.
    """
    body = sum(1 << s for s in (0, 1, 2, 3, 7))
    entries = [('prompt', 0, g['layers'] - 1, body | (1 << 4)),
               ('draft_setup', 0, 0, 1 << 12), ('draft', 0, 0, 1 << 6)]
    if window:
        entries = [('inputs', 0, 0, 1 << 4)]
        for layer in range(g['layers']):
            entries.append(('layer', layer, layer, body))
            if layer == 0:
                entries.append(('ple', 1, 1, 1 << 0))
        entries += [('head', 0, 0, 1 << 5), ('acceptance', 0, 0, 0),
                    ('commit', 0, g['layers'] - 1, 1 << 13),
                    ('front', 0, 0, (1 << 12) | (1 << 6)),
                    ('tail', 0, 0, 0xffff_ffff)]
    return encode([], [], [(name, first, last, 0, 0, mask, [])
                           for name, first, last, mask in entries])



def launch_recipe(g, chunk, scale):
    """Original Flash parameter frames and launch geometry as Image data."""
    n, hc = g['n'], g['hc']
    d = n * hc
    frames, entries, launches = [], [], []

    def text(data):
        return [len(data), *struct.unpack('<%dI' % ((len(data) + 3) // 4),
                                        data + bytes(-len(data) % 4))]

    def frame(role, size, fields, pointers, grid, block=256, seed=b'', shared=0, state=0, args=('rows',), name=None):
        constants, ops = [], []
        def collect(value):
            if isinstance(value, tuple):
                for child in value[1:]:
                    collect(child)
            elif value not in args and value not in constants:
                constants.append(value)
        for value in [*(v for _, _, v in fields), *grid, *(block if isinstance(block, list) else [block]), shared, 1, 0]:
            collect(value)
        def reg(value):
            if value in args:
                return args.index(value)
            if not isinstance(value, tuple):
                return len(args) + constants.index(value)
            a, b = reg(value[1]), reg(value[2])
            result = len(args) + len(constants) + len(ops)
            ops.append([{'add': 0, 'mul': 2, 'ceil': 3, 'min': 6}[value[0]], result, a, b, a])
            return result
        fields = [(at, width, reg(v)) for at, width, v in fields]
        grids = [reg(v) for v in grid]
        blocks = [reg(v) for v in (block if isinstance(block, list) else [block, 1, 1])]
        shared_reg = reg(shared)
        w = [0, size, len(args), 0, len(constants), len(ops), len(fields), len(pointers), 0,
             *grids, *blocks, shared_reg, 0xffffffff, 0xffffffff]
        for value in constants:
            w.extend(struct.unpack('<2I', struct.pack('<q', value)))
        w += [v for instruction in ops for v in instruction]
        w += [v for field in fields for v in field]
        w += [v for field in pointers for v in field]
        w += list(struct.unpack('<%dI' % (len(seed) // 4), seed))
        w[0] = len(w)
        frames.append(w)
        # Role data: original entry ordinal, then state-pointer offset + 1 (0 means none).
        entry = [0, 0, len(frames) - 1, 0, *text(name.encode() if name else struct.pack('<2I', role, state))[1:]]
        entry[0], entry[1] = len(entry), len(name) if name else 8
        entries.append(entry)
        return len(entries) - 1

    linear = lambda factor: ('mul', 'rows', factor)
    grid = lambda factor: [('ceil', linear(factor), 256), 1, 1]
    convert = frame(18, 32, [(24, 8, linear(n))], [(0, 0), (1, 8), (2, 16)], grid(n))
    def matrix_frame(columns, depth, stride=None, accumulate=False):
        stride = columns if stride is None else stride
        narrow = columns % 128 != 0
        tile, bsteps, shared = (64, 24, 98304) if narrow else (128, 56, 73728)
        seed = bytearray(360)
        tiles = (columns + tile - 1) // tile
        log = 3 if tiles >= 6 else 2 if tiles >= 3 else 1 if tiles >= 2 else 0
        swizzle = 1 << log
        for at, value in [(4, columns), (8, depth), (16, tiles), (20, 1), (24, log),
                          (32, 1), (36, (depth + 63) // 64 * 64), (248, 0x3f800000),
                          (252, 0x3f800000 if accumulate else 0), (256, 0xffffffff)]:
            struct.pack_into('<I', seed, at, value)
        for at, value in [(56, depth), (64, 8*depth), (72, 128-24*depth), (80, 128),
                          (88, depth), (96, 8*depth), (104, 128-bsteps*depth), (112, 128)]:
            struct.pack_into('<q', seed, at, value)
        for i, factor in enumerate((4, 8, -4, -4, 32, 128, 256, 64)):
            for at in (120 + 8*i, 184 + 8*i):
                struct.pack_into('<q', seed, at, factor * stride)
        return frame(46 if narrow else 44, 360,
            [(0, 4, 'rows'), (12, 4, ('ceil', 'rows', 64))],
            [(0, 280), (1, 288), (2, 296), (2, 304)],
            [('mul', ('ceil', 'rows', 64), swizzle), (tiles + swizzle - 1)//swizzle, 1], 128, seed, shared)
    matrices = {(columns, accumulate): matrix_frame(columns, n, accumulate=accumulate)
                for columns in (d, n) for accumulate in (False, True)}
    norm = frame(26, 24, [], [(0, 0), (1, 8), (2, 16)], [linear(hc), 1, 1], 1024)
    gate = frame(27, 28, [], [(0, 0), (1, 8), (2, 16)], [linear(hc), 1, 1], 512,
                 struct.pack('<7I', *([0]*6), scale))
    broadcast = frame(28, 28, [(24, 4, 'rows')], [(0, 0), (1, 8), (2, 16)], grid(d))
    conv = frame(29, 44, [(40, 4, 'rows')], [(i, i*8) for i in range(5)], grid(d), state=1)
    advance = frame(30, 20, [(16, 4, 'rows')], [(0, 0), (1, 8)], [(d + 255)//256, 1, 1], state=1)

    # Stage input: rows. Operands: input/residual, seven scratch buffers,
    # three norms, conv/history, then the two BF16 projection weights.
    constants = [0, 128, 128*n*4, 128*d*4]
    def k(value):
        if value not in constants:
            constants.append(value)
        return 17 + constants.index(value)
    for index in range(len(entries)):
        k(index)
    t, emb, hidden = range(17 + len(constants), 20 + len(constants))
    initial = [[0, emb, 1, k(0), 0], [0, hidden, 2, k(0), 0]]
    def launch(index, addresses, instructions=()):
        w = [0, 0, t, k(index), 0, 1, len(addresses), len(instructions),
             *(v for op in instructions for v in op), t, *addresses, 0]
        w[0] = len(w)
        launches.append(w)
    for _ in range(0, chunk, 128):
        ops = [[7, t, 0, k(0), 0], [6, t, t, k(128), 0]]
        launch(convert, [emb, 3, 4], ops)
        for columns, output, weight in ((d, 5, 15), (n, 7, 16)):
            launch(matrices[columns, False], [3, weight, output])
            launch(matrices[columns, True], [4, weight, output])
        for source, gamma, output in ((5, 10, 5), (hidden, 11, 6)):
            launch(norm, [source, gamma, output])
        launch(gate, [5, 6, 8])
        launch(broadcast, [7, 8, 9])
        launch(norm, [9, 12, 6])
        launch(conv, [14, 6, 13, hidden, 9])
        launch(advance, [14, 6], [[1, 0, 0, k(128), 0],
            [0, emb, emb, k(128*n*4), 0], [0, hidden, hidden, k(128*d*4), 0]])
    stage = [0, 3, 1, 16, len(constants), len(initial), len(launches)]
    for value in constants:
        stage.extend(struct.unpack('<2I', struct.pack('<q', value)))
    stage += [v for instruction in initial for v in instruction]
    stage += [v for launch in launches for v in launch]
    stage += text(b'rows') + text(b'ple')[1:]
    stage[0] = len(stage)
    stages = [stage]
    # GDN operands: AB/gate/beta/convolved/value/value_f16/Z/chunks/QKV,
    # conv/norm/dt/A weights, then recurrent state and convolution history.
    s, hk, hv, zv = (g[k] for k in ('s', 'hk', 'hv', 'zv'))
    channels, heads = 2 * hk * s + zv, hv // hk
    constants, launches = [], []
    def k(value):
        if value not in constants:
            constants.append(value)
        return 17 + constants.index(value)
    gates = frame(6, 48, [(40, 8, 'rows')], [(i, 8*i) for i in range(5)],
                   grid(hv), args=('rows', 'offset', 'count', 'eps'))
    conv = [frame(role, 40, [(32, 8, 'rows')], [(i, i*8) for i in range(4)],
                  [channels // 128, 1 if role == 7 else ('ceil', 'rows', 64), 1],
                  128, state=1, args=('rows', 'offset', 'count', 'eps')) for role in (7, 8)]
    advance = frame(9, 24, [(16, 8, 'rows')], [(0, 0), (1, 8)],
                    [channels // 128, 1, 1], 128, state=1, args=('rows', 'offset', 'count', 'eps'))
    norm = frame(10, 12, [(8, 4, 'eps')], [(0, 0)], [2*hk, 'rows', 1], s,
                 args=('rows', 'offset', 'count', 'eps'))
    recur = frame(11, 48, [(40, 8, 'rows')], [(i, i*8) for i in range(5)],
                  [hk*(s//32), 1, 1], [32, 4, heads], state=1, args=('rows', 'offset', 'count', 'eps'))
    prep = frame(12, 64, [(48, 8, 'offset'), (56, 8, 'rows')], [(i, i*8) for i in range(6)],
                 ['count', hk, 1], 256, shared=4*(2*32*(s+1)+2*32*33), args=('rows', 'offset', 'count', 'eps'))
    scan = frame(13, 80, [(56, 8, 'offset'), (64, 4, 'count'), (72, 8, 'rows')],
                 [(i, i*8) for i in range(7)], [hk, s//16, 1], 128*heads,
                 shared=4*(3*32*(s+4)+heads*(s*16+3*32*16)), state=1, args=('rows', 'offset', 'count', 'eps'))
    gated = frame(16, 48, [(16, 4, 'eps'), (40, 8, zv)], [(0, 0), (1, 8), (2, 24), (3, 32)],
                  ['rows', hv, 1], s, args=('rows', 'offset', 'count', 'eps'))
    # Registers after constants hold predicates, chunk offset/count and plane addresses.
    for value in [0, 1, 64, 128, 2048, 32, hv*32*32*4, gates, *conv, advance, norm, recur, prep, scan, gated, *range(0, chunk, 2048)]:
        k(value)
    small, large, recurrent, chunked, offset, count, plane, second, third = range(17+len(constants), 26+len(constants))
    initial = [[13, small, 0, k(64), 0], [12, large, k(64), 0, 0],
               [12, recurrent, 0, k(128), 0], [13, chunked, k(128), 0, 0],
               [6, plane, 0, k(2048), 0], [3, plane, plane, k(32), 0],
               [2, plane, plane, k(hv*32*32*4), 0], [0, second, 9, plane, 0], [0, third, second, plane, 0]]
    def launch(index, addresses, when=None, instructions=()):
        w = [0, 0, k(1) if when is None else when, k(index), 0, 4, len(addresses), len(instructions),
             *(v for op in instructions for v in op), 0, offset, count, 1, *addresses, 0]
        w[0] = len(w)
        launches.append(w)
    launch(gates, [2, 13, 14, 3, 4])
    launch(conv[0], [16, 10, 11, 5], small)
    launch(conv[1], [16, 10, 11, 5], large)
    launch(advance, [16, 10], large)
    launch(norm, [5])
    for t0 in range(0, chunk, 2048):
        ops = [[0, offset, k(t0), k(0), 0], [1, count, 0, offset, 0],
               [6, count, count, k(2048), 0], [3, count, count, k(32), 0],
               [12, chunked, offset, 0, 0], [13, plane, k(128), 0, 0], [2, chunked, chunked, plane, 0]]
        launch(prep, [5, 3, 4, 9, second, third], chunked, ops)
        launch(scan, [15, 5, 4, 9, second, third, 6], chunked)
    launch(recur, [15, 5, 3, 4, 6], recurrent)
    launch(gated, [8, 12, 6, 7])
    stage = [0, 3, 2, 15, len(constants), len(initial), len(launches)]
    for value in constants:
        stage.extend(struct.unpack('<2I', struct.pack('<q', value)))
    stage += [v for instruction in initial for v in instruction]
    stage += [v for launch in launches for v in launch]
    stage += text(b'rows') + text(b'eps') + text(b'gdn')[1:]
    stage[0] = len(stage)
    stages.append(stage)
    def ordinary(name, inputs, operands, calls):
        # Stage registers: named scalar inputs, operands, constants, arithmetic.
        constants, ops = [], []
        def collect(v):
            if isinstance(v, tuple):
                if v[0] != 'o':
                    for child in v[1:]: collect(child)
            elif v not in inputs and v not in constants:
                constants.append(v)
        for index, args, addresses, when in calls:
            for v in [1, index, when, *args, *addresses]: collect(v)
        base = len(inputs) + operands
        def reg(v):
            if v in inputs: return inputs.index(v)
            if not isinstance(v, tuple): return base + constants.index(v)
            if v[0] == 'o': return len(inputs) + v[1]
            a, b = reg(v[1]), reg(v[2])
            dst = base + len(constants) + len(ops)
            ops.append([{'add': 0, 'mul': 2, 'ceil': 3, 'lt': 12, 'eq': 14}[v[0]], dst, a, b, a])
            return dst
        launches = []
        for index, args, addresses, when in calls:
            body = [0, 0, reg(when), reg(index), 0, len(args), len(addresses), 0,
                    *map(reg, args), *map(reg, addresses), 0]
            body[0] = len(body)
            launches.append(body)
        stage = [0, len(name), len(inputs), operands, len(constants), len(ops), len(launches)]
        for v in constants: stage.extend(struct.unpack('<2I', struct.pack('<q', v)))
        stage += [v for op in ops for v in op]
        stage += [v for launch in launches for v in launch]
        for v in inputs: stage += text(v.encode())
        stage += text(name.encode())[1:]
        stage[0] = len(stage)
        stages.append(stage)

    o = lambda i: ('o', i)
    embed = frame(75, 48, [(0, 4, 'kind'), (16, 8, 'row_bytes'), (32, 8, n)],
                  [(0, 8), (1, 24), (2, 40)], [n//256, 'rows', 1], 32,
                  args=('rows', 'kind', 'row_bytes'))
    broadcast = frame(76, 28, [(16, 8, n), (24, 4, hc)], [(0, 0), (1, 8)],
                      [(d+255)//256, 'rows', 1])
    for name in ('native_embedding', 'embedding'):
        ordinary(name, ('rows', 'kind', 'row_bytes'), 4,
                 [(embed, ['rows', 'kind', 'row_bytes'], [o(0), o(1), o(2)], 1)] +
                 ([(broadcast, ['rows'], [o(2), o(3)], 1)] if name == 'embedding' else []))
    ordinary('broadcast_streams', ('rows',), 2, [(broadcast, ['rows'], [o(0), o(1)], 1)])
    for name, role, size, fields, pointers, launch_grid, block, inputs in [
        ('mapped_i32', 71, 20, [(16, 4, 'elements')], [(0, 8), (1, 0)], [1,1,1], 128, ('rows','elements')),
        ('mtp_identity', 77, 16, [(8, 8, 'count')], [(0, 0)], [('ceil','count',256),1,1], 256, ('rows','count')),
        ('mtp_add', 78, 36, [(24,8,n),(32,4,hc)], [(0,0),(1,8),(2,16)], [(d+255)//256,'rows',1], 256, ('rows',)),
        ('native_hc_write', 286, 44, [(32,4,n),(36,4,hc),(40,4,0x3e800000)], [(0,0),(1,8),(2,16),(0,24)], [(d+255)//256,'rows',1], 256, ('rows',)),
    ]:
        index = frame(role, size, fields, pointers, launch_grid, block, args=inputs)
        ordinary(name, inputs, max(i for i, _ in pointers) + 1,
                 [(index, list(inputs), [o(i) for i in range(max(i for i, _ in pointers) + 1)], 1)])

    inputs = ('rows', 'columns', 'factor', 'groups', 'eps')
    rms = frame(33, 36, [(16,8,'columns'),(24,8,'columns'),(32,4,'eps')],
                [(0,0),(1,8)], [('mul','rows','factor'),1,1], args=inputs)
    grouped = frame(79, 36, [(24,4,'columns'),(28,4,'groups'),(32,4,'eps')],
                    [(0,0),(1,8),(0,16)], [('mul','rows','factor'),1,1], 1024, args=inputs)
    ordinary('mtp_rms', inputs, 2, [
        (rms, list(inputs), [o(0),o(1)], ('eq',('lt',1,'groups'),0)),
        (grouped, list(inputs), [o(0),o(1)], ('lt',1,'groups'))])

    # Prompt and E-9 HC share norm/down/activation/mix; wide rows fuse up/mix.
    inputs = ('rows', 'eps', 'normalized', 'injected', 'separate')
    norm = frame(1, 60, [(16,4,'eps'),(48,8,d)], [(0,0),(1,8),(2,24),(3,32)],
                 [linear(hc),1,1], args=inputs)
    silu = frame(2, 32, [(24,8,linear(g['lr']))], [(0,0),(1,8)], grid(g['lr']), args=inputs)
    mix = frame(3, 72, [(48,8,'rows')],
                [(0,0),(1,8),(2,16),(3,24),(4,32),(5,40),(6,56),(7,64)], grid(n), args=inputs)
    fused = frame(14, 80, [(72,8,'rows')], [(i,8*i) for i in range(9)],
                  [n//32,('ceil','rows',128),1], args=inputs)
    down = matrix_frame(g['lr'], d)
    up = matrix_frame(d, g['lr'])
    inject = matrix_frame(hc, d, 8)
    small = ('add',('lt','rows',33),'separate')
    ordinary('hc_read', inputs, 15, [
        (norm, list(inputs), [o(0),o(11),o(1),o(2)], ('eq','normalized',0)),
        (down, ['rows'], [o(2),o(12),o(3)], 1),
        (silu, list(inputs), [o(3),o(4)], 1),
        (up, ['rows'], [o(4),o(13),o(5)], small),
        (mix, list(inputs), [o(i) for i in (0,1,11,5,6,7,8,9)], small),
        (fused, list(inputs), [o(i) for i in (4,13,0,1,11,6,7,8,9)], ('eq',small,0)),
        (inject, ['rows'], [o(2),o(14),o(10)], 'injected')])

    # Original GrMulti is eight padded 168-byte rows and its 32-byte tail.
    args = ('rows', 'previous', 'residual', 'low', 'scales', 'injection',
            'mixed', 'scratch', 'previous_output', 'previous_injection',
            'norm', 'down', 'up', 'inject')
    calls = []
    for rows in range(1, 9):
        fields = []
        for row in range(rows):
            add = lambda name, stride: ('add', name, row * stride)
            fields += [(168*row+at, width, v) for at, width, v in [
                (0,8,add('residual',d*4)), (8,8,add('residual',d*4)), (16,1,'previous'),
                (24,8,('mul', 'previous', add('previous_output',n*4))),
                (32,8,('mul', 'previous', add('previous_injection',hc*4))),
                (40,8,'norm'), (48,8,'down'), (56,8,'up'), (64,8,'inject'),
                (72,4,'eps'), (80,8,add('low',g['lr']*4)), (88,8,add('scales',hc*4)),
                (96,8,('mul','injected',add('injection',hc*4))), (104,8,add('mixed',n*4)),
            ]]
        partial = rows * hc * 2 * (g['lr'] + hc) * 4
        fields += [(1344,8,'scratch'),(1352,4,'rows'),(1360,8,'scratch'),
                   (1368,8,('add','scratch',partial))]
        for up in (0, 1):
            index = frame(80 + (min(rows,7)-1)*2 + up, 1376, fields, [],
                          [n//16,1,1] if up else [g['lr']//16+1,hc,1],
                          shared=0 if up else rows*n*4, args=(*args,'eps','injected'))
            calls.append((index, list(args)+['eps','injected'], [], ('eq','rows',rows)))
    ordinary('native_hc', ('rows','previous','eps','injected'), 12,
             [(index, ['rows','previous',*[o(i) for i in range(12)],'eps','injected'], [], when)
              for index, _, _, when in calls])
    # Native PLE projects the batch once, then consumes each banked row in order.
    calls = []
    for rows in range(1, 8):
        single = rows == 1
        role = 256 + rows if rows < 7 else 57
        fields = [(24, 4, n)] if single else [(8, 8, n), (32, 8, 'columns'), (40, 4, n), (44, 4, 'rows')]
        pointers = [(0, 0), (1, 8), (2, 16)] if single else [(0, 0), (1, 16), (2, 24)]
        index = frame(role, 28 if single else 48, fields, pointers,
                      ['columns', 1, 1], args=('rows', 'columns'))
        when = ('mul', ('eq', 'row', 0), ('eq', 'rows', rows) if rows < 7 else ('lt', 6, 'rows'))
        for columns, weight, output in [(d, 15, 17), (n, 16, 18)]:
            calls.append((index, ['rows', columns], [o(14), o(weight), o(output)], when))
    norm = frame(293, 32, [(24, 4, n), (28, 4, g['eps'])],
                 [(0, 0), (1, 8), (2, 16)], [hc, 1, 1], 1024, args=())
    gate = frame(294, 28, [(24, 4, scale)], [(0, 0), (1, 8), (2, 16)], [hc, 1, 1], 512, args=())
    broadcast = frame(295, 24, [], [(0, 0), (1, 8), (2, 16)], [d//256, 1, 1], args=())
    conv = frame(296, 56, [], [(i, i*8) for i in range(7)], [d//256, 1, 1], state=1, args=())
    advance = frame(297, 16, [], [(0, 0), (1, 8)], [d//256, 1, 1], state=1, args=())
    snapshot = frame(256, 24, [(16, 8, d*9//4)], [(0, 0), (1, 8)],
                     [min((d*9//4+255)//256, 64), 1, 1], state=9, args=())
    calls += [(index, [], [o(i) for i in ports], 1) for index, ports in [
        (norm, [0, 9, 3]), (norm, [1, 10, 4]), (gate, [3, 4, 5]),
        (broadcast, [2, 5, 6]), (norm, [6, 11, 4]),
        (conv, [13, 4, 12, 1, 6, 7, 1]), (advance, [13, 4]), (snapshot, [8, 13])]]
    ordinary('native_ple', ('rows', 'row'), 19, calls)
    # QSA frames retain state relocations and the TopK cluster at their call sites.
    frame(256, 24, [(16, 8, 'vectors')], [(0, 0), (1, 8)],
          [('min', ('ceil', 'vectors', 256), 64), 1, 1], args=('vectors',), name='qsa_snapshot')
    frame(254, 40, [(16, 8, 'blocks'), (24, 8, 'capacity')], [(0, 0), (1, 8), (2, 32)],
          [8, 'rows', 1], 1024, shared=('mul', ('ceil', 'blocks', 8), 4),
          args=('rows', 'blocks', 'capacity'), name='qsa_topk')
    frame(31, 28, [(16, 8, 'rows'), (24, 4, 0x3d800000)], [(0, 0), (1, 8)],
          [('ceil', 'rows', 4), 1, 1], [32, 4, 1], name='qsa_fwht')
    frame(255, 32, [(24, 4, 'vectors'), (28, 4, g['head_dim'])], [(0, 0), (1, 8), (2, 16)],
          ['vectors', 1, 1], args=('vectors',), name='qsa_gate')
    frame(252, 56, [(24, 4, 'chunks'), (48, 8, 'stride')],
          [(0, 0), (1, 8), (2, 16), (3, 32), (4, 40)], [g['heads'], 'rows', 1],
          args=('rows', 'chunks', 'stride'), name='qsa_merge')
    frame(247, 152, [(64, 4, g['kv_heads']), (68, 4, g['head_dim']), (72, 4, 'page_size'),
                      (144, 4, 4), (148, 4, g['kv_heads'] * g['head_dim'])],
          [(i, 8*i) for i in range(8)], [g['kv_heads'], g['head_dim']//64, ('mul', 'rows', 2)],
          64, args=('rows', 'page_size'), name='qsa_kv')
    frame(249, 152, [(96, 4, g['kv_heads']), (100, 4, 'page_size'), (104, 4, 0x3d800000),
                      (136, 4, 'chunks'), (140, 4, 'capacity'), (144, 8, 'stride')],
          list(enumerate([0, 24, 32, 40, 48, 72, 80, 88, 112, 120, 128])),
          ['chunks', g['kv_heads'], 'rows'], args=('rows', 'page_size', 'chunks', 'capacity', 'stride'), name='qsa_chunks')
    rotary = ('theta', 'frequency', 'corr_low', 'corr_high', 'extrapolation', 'magnitude', 'max_pos')
    frame(243, 112, [(8, 4, 'stride'), (32, 4, 'columns'), (36, 4, g['rope_dims']), (40, 4, g['eps']),
                        *[(44 + i*4, 4, v) for i, v in enumerate(rotary[:6])], (104, 4, 'max_pos')],
          list(enumerate([0, 16, 24, 72, 88, 96])), ['vectors', 1, 1],
          args=('vectors', 'stride', 'columns', *rotary), name='qsa_norm')
    frame(245, 144, [(16, 4, 4), (20, 4, 'rows'), (40, 4, g['eps']), (80, 4, 'max_cells'),
                        *[(84 + i*4, 4, v) for i, v in enumerate(rotary[:6])], (136, 4, 'max_pos')],
          list(enumerate([0, 8, 32, 48, 56, 64, 72, 120, 128])), [1, 1, 1],
          args=('rows', 'max_cells', *rotary), name='qsa_index')
    frame(253, 200, [(32, 4, 'rows'), (40, 8, 'blocks'), (56, 1, 'early'), (192, 4, 'count')],
          list(enumerate([0, 8, 16, 24, 48, *range(64, 192, 8)])), [256, 1, 1],
          args=('rows', 'blocks', 'early', 'count'), name='qsa_scores')
    out = [0x52534f4d, 0x31305043, len(frames), len(entries), 0, 0, 0]
    out += [v for frame in frames for v in frame]
    out[5] = len(out)
    out += [v for entry in entries for v in entry]
    out[6] = len(out)
    out += [len(stages), *(v for stage in stages for v in stage)]
    return struct.pack('<%dI' % len(out), *out)

def records(geometry, pooled, *, chunk, ple_scale, block=4, head=None, draft_head=None, per_stream=False):
    graphs = [prompt(geometry, pooled),
              *(draft(geometry, per_stream, cache)
                for per_stream in (False, True) for cache in (False, True)),
              native(geometry, 0, 'prelude', pooled),
              native(geometry, 0, 'head', pooled, head=head)]
    for layer in range(geometry['layers']):
        qsa = layer % geometry['attention_interval'] == geometry['attention_interval'] - 1
        graphs += [native(geometry, layer, 'qsa' if qsa else 'gdn', pooled, block),
                   b'' if qsa else native(geometry, layer, 'gdn-keep', pooled)]
    return (graphs + [ple(geometry), commit(geometry)]
            + (native_mtp(geometry, per_stream, draft_head) if draft_head else [b''] * 5)
            + [program(geometry, False), program(geometry, True), launch_recipe(geometry, chunk, ple_scale)])


def from_weights(data, pooled, block, *, chunk, live, captured):
    """Use the same immutable geometry and head roles as the prompt reader."""
    from models.flash.weights import GEOMETRY
    geometry_at = struct.unpack_from('<I', data, 48)[0]
    geometry = dict(zip((field for field, _ in GEOMETRY),
                        struct.unpack_from('<20I', data, geometry_at)))
    geometry['eps'] = struct.unpack_from('<I', data, geometry_at + 80)[0]
    globals_count, flags = struct.unpack_from('<I8xI', data, 32)
    has_draft = flags & 4
    head_role = 14 if has_draft else 4
    globals_at = struct.unpack_from('<I', data, 56)[0]
    head = (struct.unpack_from('<I', data, globals_at + head_role * 32 + 20)[0], head_role) if globals_count >= head_role + 3 else None
    draft_head = (struct.unpack_from('<I', data, globals_at + 15 * 32 + 20)[0], 15) if has_draft and globals_count >= 37 else None
    graphs = records(geometry, pooled, block=block, head=head, draft_head=draft_head, per_stream=bool(flags & 1), chunk=chunk,
                     ple_scale=struct.unpack_from('<I', data, geometry_at + 88)[0])
    configured = struct.unpack_from('<I', live, 24)[0]
    physical = min(configured, 8) if captured else 8
    window = min(configured, physical)
    slots = struct.unpack_from('<I', live, 720)[0]
    extension = struct.unpack_from('<I', live, 744)[0]
    # These envelopes are published beside the graph, not reconstructed by
    # the runtime. CB0 stride is added by Code; QMDs occupy 512 bytes each.
    kernels = (max(chunk, 8) + 64) * geometry['layers']
    copies = max(geometry['experts'] * 3, max(chunk, 8) * 4, 512)
    staging = (kernels * 512, (copies + 2) * 23 + kernels * 14 + 13 + 44, kernels)
    mtp = bool(draft_head) and struct.unpack_from('<Q', live, extension + 16)[0] != 0
    shape_start = len(graphs[0])
    for cls, rows, batch in ((1, window, slots), (2, chunk, 1), (3, physical, slots)):
        passes = [(0, rows, 0xffffffff)]
        if mtp:
            passes += [(1, chunk if cls == 2 else 16, 0xffffffff)]
        graphs[0] += struct.pack('<7I', cls, batch, 1 if cls == 2 else 8, *staging, len(passes))
        graphs[0] += b''.join(struct.pack('<3I', *p) for p in passes)
    graph = bytearray(graphs[0])
    struct.pack_into('<I', graph, 28, (len(graph) - shape_start) // 4 << 8)
    graphs[0] = bytes(graph)
    return graphs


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


def directory_footer(parts):
    """Current graph/State suffix over the original unchanged tensor/program payload.

    Return its retained prefix length followed by the original producer's
    suffix. Publication and host fixtures consume this same declaration.
    """
    from kernels.capture.image.flash_descriptor import ROOT, LOCATOR, CONTEXT_FIELDS, encode
    from tools.arch.flash import catalogue, from_weights
    with open(parts, 'rb') as stream:
        header = stream.read(512)
        if header.startswith(b'MOSFLC01'):
            base, size = struct.unpack_from('<QQ', header, 48)
        else:
            base, size = 0, stream.seek(0, 2)
        stream.seek(base + size - LOCATOR.size)
        magic, origin, extent, version, reserved = LOCATOR.unpack(stream.read(LOCATOR.size))
        if magic != b'MOSFLEND' or version != 1 or reserved or origin + extent > size - LOCATOR.size:
            raise ValueError('Missing Flash Image directory')
        stream.seek(base + origin)
        directory = bytearray(stream.read(extent))
        root = list(ROOT.unpack_from(directory))
        if root[:3] != [b'MOSFLS01', 11, ROOT.size]:
            raise ValueError('Unsupported Flash Image directory')
        prompt_at, prompt_bytes = struct.unpack_from('<QQ', directory, root[18])
        if prompt_at + prompt_bytes > origin:
            raise ValueError('Flash prompt exceeds original payload')
        stream.seek(base + prompt_at)
        prompt_header = stream.read(96)
        weights_at, weights_size = struct.unpack_from('<QQ', prompt_header, 80)
        if weights_at + weights_size > prompt_bytes:
            raise ValueError('Flash weights record exceeds prompt')
        stream.seek(base + prompt_at + weights_at)
        weights = stream.read(weights_size)
        block = struct.unpack_from('<Q', directory, root[20] + 32 + 6 * 8)[0]
        templates = struct.unpack_from('<I', directory, root[15])[0]
        pooled = root[5] // block + 2
        if templates:
            state_at, _ = struct.unpack_from('<QQ', directory, root[16])
            stream.seek(base + state_at + 96 + 36)
            pooled = struct.unpack('<I', stream.read(4))[0]
    if not templates:
        # Composition's State is the last payload, appended by the same encoder.
        # Replace it at its own offset so every refresh keeps one declaration.
        if root[16]:
            origin = struct.unpack_from('<Q', directory, root[16])[0]
        def source(at):
            _,pack,initialized,nb,ns,na,ba,sa,aa=struct.unpack_from('<QQQIIIIII',directory,at)
            banks=[]
            for i in range(nb):
                size,first,count,alias,aliases,tier,keep=struct.unpack_from('<QIIIIII',directory,ba+i*32)
                banks.append(dict(bytes=size,first=first,count=count,alias=alias,aliases=aliases,tier=tier,keep_staging=keep))
            spans=[dict(zip(('offset','bytes','source','kind','reserved'),struct.unpack_from('<QQQII',directory,sa+i*32))) for i in range(ns)]
            aliases=[dict(bank=struct.unpack_from('<I',directory,aa+i*16)[0],va=struct.unpack_from('<Q',directory,aa+i*16+8)[0]) for i in range(na)]
            return dict(pack_bytes=pack,initialized_bytes=initialized,banks=banks,spans=spans,aliases=aliases)
        def part(at):
            offset,size=struct.unpack_from('<QQ',directory,at)
            return dict(offset=offset,bytes=size)
        context=dict(zip(CONTEXT_FIELDS,struct.unpack_from('<5Q8I',directory,struct.unpack_from('<I',directory,root[15]+8)[0])))
        footer=encode(payload_bytes=origin,key=root[4],context=root[5],vocab=root[6],
            name=directory[root[7]:].split(b'\0',1)[0].decode(),programs=None,
            data=source(root[13]),controls=source(root[14]),graphs=dict(context=context,templates=[]),
            text=part(root[17]),prompt=part(root[18]),catalog=part(root[19]),
            live=directory[root[20]:root[21]],experts=directory[root[21]:root[7]],
            architecture_weights=weights,architecture_chunk=struct.unpack_from('<I',prompt_header,72)[0])
        return struct.pack('<Q',origin)+footer
    insertion = root[22] or root[20]
    live = directory[root[20]:root[21]]
    graphs = from_weights(weights, pooled, block, chunk=struct.unpack_from('<I', prompt_header, 72)[0], live=live, captured=struct.unpack_from('<I', directory, root[15] + 12)[0] == 1)
    table = catalogue(graphs, insertion)
    delta = len(table) - (root[20] - insertion)
    directory = directory[:insertion] + table + directory[root[20]:]
    for key in (7, 20, 21):
        if root[key]:
            root[key] += delta
    root[22] = insertion
    ROOT.pack_into(directory, 0, *root)
    total = (origin + len(directory) + LOCATOR.size + 511) & ~511
    for offset in (root[13], root[14]):
        struct.pack_into('<Q', directory, offset, total)
    return (struct.pack('<Q', origin) + directory
            + bytes(total - origin - len(directory) - LOCATOR.size)
            + LOCATOR.pack(b'MOSFLEND', origin, len(directory), 1, 0))


def refresh(parts, manifest):
    """Refresh the original graph/State records at the sole cold-parts path.

    The caller holds the canonical builder's exclusive Image leases.
    Original programs and tensors stay at their offsets.
    """
    import json
    import zlib
    import fcntl
    from tools.paths import paths
    from pathlib import Path

    path = Path(parts["path"])
    base = parts["parts"]["8"]["offset"]
    footer = directory_footer(path)
    offset = struct.unpack_from('<Q', footer)[0]
    footer = footer[8:]
    total = offset + len(footer)
    with path.open("r+b") as stream:
        stream.seek(base + offset)
        if stream.read() == footer:
            return parts
        with paths['gpu_lock'].open('a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX)
            stream.seek(base + offset)
            stream.write(footer)
            stream.truncate(base + total)
            stream.flush()
            stream.seek(base)
            crc, left = 0, total
            while left:
                data = stream.read(min(left, 4 << 20))
                crc = zlib.crc32(data, crc)
                left -= len(data)
            stream.seek(0)
            header = bytearray(stream.read(512))
            struct.pack_into("<Q", header, 16, base + total)
            struct.pack_into("<Q", header, 56, total)
            struct.pack_into("<II", header, 68, crc, 0)
            struct.pack_into("<I", header, 72, zlib.crc32(header))
            stream.seek(0)
            stream.write(header)
            updated = dict(parts, bytes=base + total,
                           parts={**parts["parts"], "8": dict(offset=base, bytes=total, crc32=crc)})
            stream.flush()
            target = Path(manifest)
            pending = target.with_suffix('.next')
            pending.write_text(json.dumps(updated, indent=2)+'\n')
            pending.replace(target)
    return updated
