"""GDB-side calls into the sole kernel; no guest code or decoder is injected."""
import json
from pathlib import Path
import struct
import gdb


def check(directory):
    root = Path(directory)
    config = json.loads((root / 'inputs.json').read_text())
    inferior = gdb.selected_inferior()
    gdb.execute('thread 1')
    gdb.execute('set scheduler-locking on')
    gdb.execute('set language c')
    saved_sp = int(gdb.parse_and_eval('$rsp'))
    gdb.execute('set $rsp = ' + str(saved_sp - 4096))
    layouts = config['layouts']
    results = []
    receipt = dict(pass_=False, actual_build_commit=config['actual_build_commit'],
        boundary=config['boundary'], cases=results, ring0=(int(gdb.parse_and_eval('$cs')) & 3) == 0)

    def read(address, count):
        return bytes(inferior.read_memory(address, count))

    def call(address, args, returns='unsigned long'):
        signature = ','.join(['unsigned long'] * len(args)) or 'void'
        expression = '((' + returns + ' (*)(' + signature + '))' + hex(address) + 'UL)('
        expression += ','.join(str(arg) + 'UL' for arg in args) + ')'
        return int(gdb.parse_and_eval(expression))

    def method(name, args, returns='unsigned long'):
        return call(config['calls'][name]['address'], args, returns)

    def field(name, key):
        return layouts[name]['fields'][key]['offset']

    def scalar(data, name, key):
        info = layouts[name]['fields'][key]
        return int.from_bytes(data[info['offset']:info['offset'] + info['bytes']], 'little')

    def packed(name, values):
        data = bytearray(layouts[name]['bytes'])
        for key, value in values.items():
            info = layouts[name]['fields'][key]
            data[info['offset']:info['offset'] + info['bytes']] = value.to_bytes(info['bytes'], 'little')
        return data

    def allocate(count):
        id_at = saved_sp - 128
        # The existing public platform ports own and charge the original object.
        status = int(gdb.parse_and_eval('((int (*)(unsigned int,unsigned long,unsigned long,void *))'
            'mos_role_ram_alloc)(0,' + str(count) + ',64,(void *)' + str(id_at) + ')'))
        assert status == 0, ('RAM Object allocation', status)
        namespace, slot, generation = struct.unpack('<QII', read(id_at, 16))
        physical = int(gdb.parse_and_eval('((unsigned long (*)(unsigned long,unsigned long,unsigned long))'
            'mos_owner_ram_address)(' + ','.join(map(str, (namespace, generation << 32 | slot, count))) + ')'))
        assert physical, 'Original Object did not resolve'
        return physical + 0xffff888000000000, dict(namespace=namespace, slot=slot,
            generation=generation, physical=physical, bytes=count)

    try:
        for case in config['cases']:
            path = Path(case['directory'])
            output_dir = root / path.name
            output_dir.mkdir()
            n, h, nt, k = (case[key] for key in ('input_width', 'hidden_width', 'tokens', 'top_k'))
            pair_count = nt * k
            inputs = (path / 'input.bin').read_bytes()
            ids_raw = (path / 'ids.bin').read_bytes()
            ids = struct.unpack('<' + 'I' * pair_count, ids_raw)
            weights = (path / 'weights.bin').read_bytes()
            reference = (path / 'reference.bin').read_bytes()
            # Actual kernel Format::layout supplies scratch strides and alignment.
            format_at, layout_at = saved_sp - 1024, saved_sp - 768
            inferior.write_memory(format_at, packed('format', dict(input=n, hidden=h,
                gate_up=case['gate_up_type'], down=case['down_type'])))
            inferior.write_memory(layout_at, bytes(8 + layouts['layout']['bytes']))
            method('format_layout', [layout_at, format_at])
            assert read(layout_at, 1) == b'\0', 'Actual Format::layout refused'
            layout = read(layout_at + 8, layouts['layout']['bytes'])
            act = scalar(layout, 'layout', 'activation_bytes')
            hidden_q = scalar(layout, 'layout', 'hidden_bytes')
            blobs = [(blob['expert'], (path / blob['path']).read_bytes()) for blob in case['blobs']]
            spans = {}
            used = 0

            def reserve(name, count):
                nonlocal used
                used = (used + 63) & ~63
                spans[name] = (used, count)
                used += count

            reserve('input', len(inputs)); reserve('ids', len(ids_raw)); reserve('weights', len(weights))
            reserve('placements', case['experts'])
            reserve('bindings', len(blobs) * layouts['binding']['bytes'])
            reserve('experts', len(blobs) * layouts['expert']['bytes'])
            reserve('layer', layouts['layer']['bytes'])
            for expert, blob in blobs:
                assert len(blob) == scalar(layout, 'layout', 'blob_bytes')
                for role, count in [('blob', len(blob)), ('output', nt * n * 4),
                        ('activation', nt * act), ('hidden_quantized', nt * hidden_q), ('hidden', nt * h * 4)]:
                    reserve((expert, role), count)
            base, ram_object = allocate(used)
            inferior.write_memory(base, bytes(used))

            def address(name):
                return base + spans[name][0]

            def write(name, data):
                assert len(data) == spans[name][1]
                inferior.write_memory(address(name), data)

            write('input', inputs); write('ids', ids_raw); write('weights', weights)
            placement = bytearray([1] * case['experts'])
            bindings = bytearray(spans['bindings'][1])
            for index, (expert, blob) in enumerate(blobs):
                placement[expert] = 0
                at = index * layouts['binding']['bytes']
                bindings[at:at + layouts['binding']['bytes']] = packed('binding', dict(expert=expert, argument=index))
                write((expert, 'blob'), blob)
                write((expert, 'output'), struct.pack('<I', 0x7fc00000) * (nt * n))
                write((expert, 'hidden'), struct.pack('<I', 0x7fc00000) * (nt * h))
                at = address('experts') + index * layouts['expert']['bytes']
                method('expert_new', [at, format_at, address((expert, 'blob')), len(blob),
                    address('input'), nt * n, address((expert, 'output')), nt * n,
                    address((expert, 'activation')), nt * act,
                    address((expert, 'hidden_quantized')), nt * hidden_q,
                    address((expert, 'hidden')), nt * h])
                # Read checked constructor fields, rather than assuming a Result niche.
                registered = read(at, layouts['expert']['bytes'])
                assert struct.unpack_from('<QQ', registered, field('expert', 'blob')) == (address((expert, 'blob')), len(blob))
                assert scalar(registered, 'expert', 'tokens') == nt
            write('placements', placement); write('bindings', bindings)
            method('layer_new', [address('layer'), nt, k, address('ids'), pair_count,
                address('weights'), pair_count, address('placements'), case['experts'],
                address('bindings'), len(blobs)])
            layer = read(address('layer'), layouts['layer']['bytes'])
            assert struct.unpack_from('<QQ', layer, field('layer', 'ids')) == (address('ids'), pair_count)
            status = method('layer_run', [address('layer'), address('experts'), len(blobs)], 'unsigned char')
            # Result<(), Error> is returned in AL: actual retained call disassembly
            # has Ok=255, while Error has the declared six enum discriminants.
            outputs = {expert: read(address((expert, 'output')), nt * n * 4) for expert, _ in blobs}
            actual = bytearray(struct.pack('<I', 0x7fc00000) * (pair_count * n))
            mismatches = 0
            compared = 0
            for pair in case['cpu_rows']:
                expert = ids[pair]
                token = pair // k
                values = outputs[expert][token * n * 4:(token + 1) * n * 4]
                actual[pair * n * 4:(pair + 1) * n * 4] = values
                expected = reference[pair * n * 4:(pair + 1) * n * 4]
                mismatches += sum(values[i:i + 4] != expected[i:i + 4] for i in range(0, len(values), 4))
                compared += n
            untouched = True
            for expert, values in outputs.items():
                scheduled = {pair // k for pair in case['cpu_rows'] if ids[pair] == expert}
                for token in range(nt):
                    if token not in scheduled:
                        untouched &= values[token * n * 4:(token + 1) * n * 4] == struct.pack('<I', 0x7fc00000) * n
            (output_dir / 'output.bin').write_bytes(actual)
            (output_dir / 'expert-table.bin').write_bytes(read(address('experts'), spans['experts'][1]))
            row = dict(case=path.name, tokens=nt, cpu_pairs=len(case['cpu_rows']), compared_floats=compared,
                mismatches=mismatches, status=status, unscheduled_unchanged=untouched,
                ram_object=ram_object, ring0=(int(gdb.parse_and_eval('$cs')) & 3) == 0,
                pass_=status == 255 and mismatches == 0 and untouched)
            (output_dir / 'result.json').write_text(json.dumps(row, indent=2) + '\n')
            results.append(row)
            (root / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')
        receipt['pass_'] = receipt['ring0'] and bool(results) and all(row['pass_'] and row['ring0'] for row in results)
    finally:
        (root / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')
        gdb.execute('set $rsp = ' + str(saved_sp))
        gdb.execute('detach')
    assert receipt['pass_'], receipt
