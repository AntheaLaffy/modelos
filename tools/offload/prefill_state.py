"""Name the session state Strata's prompt path writes, from the captured decode window.

The prompt path must leave each layer's state where the decode Programs read
it: the GDN recurrent state and convolution history, every QSA layer's INT8
K/V pools and page table, the PLE history and the FP16 copy of the PLE
convolution weights the engine made. The window Program's own
launches name these buffers: each launch's kernel is found by its code in the
executable's modules, and its parameters are read from its constant bank in
the captured driver controls. Writes a small JSON input for the Image.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.image.prefill_modules import modules, sections


def kernels(executable):
    """Code head -> (name, code, parameter layout, relocated bytes) of every kernel in the executable's modules.

    The loader patches 64-bit addresses into code at its relocations; those
    bytes are compared masked, the rest exactly."""
    out = {}
    for blob in modules(executable):
        rows = sections(blob)
        info = {n[9:]: blob[r[4]:r[4] + r[5]] for n, r in rows if n.startswith('.nv.info.')}
        patched = {}
        for n, r in rows:
            if n.startswith('.rela.text.') or n.startswith('.rel.text.'):
                width = 24 if n.startswith('.rela') else 16
                fn = n.split('.text.', 1)[1]
                patched[fn] = [struct.unpack_from('<Q', blob, r[4] + i * width)[0] for i in range(r[5] // width)]
        for n, r in rows:
            if not n.startswith('.text.'):
                continue
            name, code, params, at = n[6:], blob[r[4]:r[4] + r[5]], [], 0
            data = info.get(name, b'')
            while at + 1 < len(data):
                fmt, attr = data[at], data[at + 1]
                if fmt == 4:
                    size, = struct.unpack_from('<H', data, at + 2)
                    if attr == 0x17:
                        _, ordinal, offset, flags = struct.unpack_from('<IHHI', data, at + 4)
                        params.append((ordinal, offset, (flags >> 18) & 0x3fff))
                    at += 4 + size
                else:
                    at += {3: 4, 2: 3}.get(fmt, 2)
            near = [at for at in patched.get(name, []) if at < 256]
            out.setdefault(None if near else code[:256], []).append((name, code, sorted(params), near))
    return out


def similar(found, head, need=10):
    """The kernels whose first instructions best match a loaded head.

    The loader also patches bytes the relocation tables do not list (constant
    bank offsets), so a head can differ from its module's code in a few of
    its 16-byte instructions. The kernels sharing the most instructions, at
    least `need` of 16, are the candidates."""
    words = [head[i:i + 16] for i in range(0, 256, 16)]
    best, names = need - 1, []
    for k, rows in found.items():
        for row in rows:
            code = row[1][:256]
            score = sum(code[i:i + 16] == w for i, w in zip(range(0, 256, 16), words))
            if score > best:
                best, names = score, [row]
            elif score == best:
                names.append(row)
    return {r[0]: r for r in names}.values()


def regions(directory, payload_key='payload'):
    m = json.loads((directory / 'image.json').read_text())
    blob = (directory / m[payload_key]).read_bytes()
    return m, blob


def q8_cache(launches):
    """The original append ABI names the positional payload; no pool contents.

    Keep the actual paging/format and pre-append transform provenance. Rotary
    capacity alone is not the size of any K/V allocation. The admitted Image
    must separately bound each payload and supply its authoritative page map.
    """
    rows=[v for n,v in launches if '19kv_append_q8_kernel' in n]
    if len(rows)!=1 or len(rows[0])<11:
        raise ValueError('draft Program must name exactly one original Q8 append')
    v=rows[0]
    if any(not x for x in v[:5]) or any(x<=0 for x in v[8:11]) or v[9]%64:
        raise ValueError('invalid original Q8 cache geometry')
    transforms=[dict(kernel=n,parameters=a) for n,a in launches
                if '14fwht256_kernel' in n and len(a)>=2 and a[1]==v[6]]
    return dict(k=v[0],v=v[1],k_scale=v[2],v_scale=v[3],page_table=v[4],
                kv_heads=v[8],head_dim=v[9],page_size=v[10],
                format='int8-group64-fp16-scale',key_transforms=transforms,
                boundary='Original append pointers/geometry and named pre-append key transforms; '
                         'no allocation extent, identity page map, consumed position or payload values inferred')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--executable', type=Path, required=True)
    p.add_argument('--qmds', type=Path, required=True, help='captured Program publications (image.json, programs.bin)')
    p.add_argument('--banks', type=Path, required=True, help='the family\'s program banks')
    p.add_argument('--controls', type=Path, required=True, help='the family\'s driver controls')
    p.add_argument('--program', default='window-8')
    p.add_argument('--draft-program', help='also describe the original MTP prefill positional cache')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--list', action='store_true', help='print every named launch and its parameters')
    a = p.parse_args()
    found = kernels(a.executable)
    banks, code = regions(a.banks)
    chunks = [(al['va'], o['bytes'], o['source_offset']) for o in banks['objects'] for al in o['aliases']]
    controls, params = regions(a.controls)
    first = {}
    for t in controls['templates']:
        for v in t['versions']:
            first.setdefault(v['allocation'], v['source_offset'])
    windows = [(al['va'], o['bytes'], first[o['allocation']]) for o in controls['objects'] for al in o['aliases']]

    def read(table, blob, va, n):
        for base, size, off in table:
            if base <= va and va + n <= base + size:
                return blob[off + va - base:off + va - base + n]
        return None

    programs = json.loads((a.qmds / 'image.json').read_text())
    qmds = (a.qmds / 'programs.bin').read_bytes()
    def read_launches(program_name):
        program = [x for x in programs['programs'] if x['name'].rsplit('-', 1)[0] == program_name]
        if len(program) != 1:
            raise SystemExit(f'{program_name}: {len(program)} captured Programs')
        launches = []
        for i in range(program[0]['qmds']):
            q = int.from_bytes(qmds[program[0]['qmd_offset'] + i * 392 + 8:program[0]['qmd_offset'] + i * 392 + 392], 'little')
            bits = lambda hi, lo: (q >> lo) & ((1 << (hi - lo + 1)) - 1)
            va = bits(1055, 1024) << 4 | bits(1076, 1056) << 36
            bank = bits(1375, 1344) << 6 | bits(1394, 1376) << 38
            head = read(chunks, code, va, 256)
            # Code past the head may differ where the loader relocated it; the
            # head names one kernel or the launch stays unnamed.
            def same(k):
                if head is None:
                    return False
                a, b = bytearray(head), bytearray(k[1][:256])
                for at in k[3]:
                    a[at:at + 8] = b[at:at + 8] = bytes(8)
                return a == b
            names = list({k[0]: k for k in found.get(head, []) + [k for k in found.get(None, []) if same(k)]}.values())
            if not names and head is not None:
                names = list(similar(found, head))
            if len(names) != 1:
                continue
            name, _, layout, _ = names[0]
            values = [int.from_bytes(read(windows, params, bank + 0x380 + off, size) or b'', 'little') for _, off, size in layout]
            launches.append((name, values))
        return launches
    launches=read_launches(a.program)

    if a.list:
        for i, (name, values) in enumerate(launches):
            print(i, name, ' '.join(hex(v) for v in values))
        return

    def named(ident):
        return [v for n, v in launches if f'{len(ident)}{ident}' in n]
    step, conv, append, history, residual, indexer = (named(k) for k in (
        'gdn_step_commit_layers_kernel', 'gdn_conv_commit_layers_kernel', 'kv_append_q8_kernel',
        'history_advance_kernel', 'conv_residual_kernel', 'append'))
    if len(step) != 1 or len(conv) != 1 or not append or not history or not residual or len(indexer) != len(append):
        raise SystemExit('The window Program does not name every prompt-path state buffer')
    # The indexer's per-layer state and the rotary constants it was launched with
    # (the angle table is the engine's, the same for every layer).
    table = indexer[0][19].to_bytes(24, 'little')
    state = dict(
        gdn_state=step[0][0], gdn_layer_floats=step[0][1], gdn_conv=conv[0][0],
        qsa=[dict(k=v[0], v=v[1], k_scale=v[2], v_scale=v[3], page_table=v[4], idx_tail=i[7], idx_dead=i[8],
                  idx_pooled=i[9], idx_block_pos=i[10], max_cells=i[11],kv_heads=v[8],head_dim=v[9],page_size=v[10]) for v, i in zip(append, indexer)],
        rope=dict(theta_scale=indexer[0][12], freq_scale=indexer[0][13], corr_low=indexer[0][14],
                  corr_high=indexer[0][15], ext_factor=indexer[0][16], attn_factor=indexer[0][17],
                  mrope=indexer[0][18], cos=int.from_bytes(table[:8], 'little'),
                  sin=int.from_bytes(table[8:16], 'little'), max_pos=int.from_bytes(table[16:20], 'little')),
        ple_history=history[0][0], ple_conv=residual[0][2],
        source=dict(executable=str(a.executable), qmds=str(a.qmds), banks=str(a.banks), controls=str(a.controls),
                    program=a.program),
        boundary='Buffer addresses read from the captured decode window launches; no values of the buffers')
    if a.draft_program:
        state['draft_qsa']=q8_cache(read_launches(a.draft_program))
        state['draft_qsa']['source_program']=a.draft_program
    a.output.write_text(json.dumps(state, indent=1) + '\n')
    print(json.dumps({k: v for k, v in state.items() if k not in ('qsa', 'source', 'rope')}), len(state['qsa']), 'QSA layers')


if __name__ == '__main__':
    main()
