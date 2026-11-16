"""GDB-side calls into the sole kernel; no guest code or decoder is injected."""
import json
from pathlib import Path
import struct
import time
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
    worker_count = 0
    observed_workers = set()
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
        if name != 'assignment_stopped':
            print('CPU_CALL', name, [hex(arg) for arg in args], flush=True)
            (root / 'progress.json').write_text(json.dumps(dict(method=name, args=args)) + '\n')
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

    def run_workers(case, blobs, address, spans, write, output_dir, format_at, n, h, nt, act, hidden_q):
        count = worker_count
        device_size = layouts['device']['bytes']
        assignment_size = layouts['assignment']['bytes']
        roles = []
        for worker in range(count):
            table = address(('worker-experts', worker))
            for index, (expert, blob) in enumerate(blobs):
                for role, floats in [('output', nt*n), ('hidden', nt*h)]:
                    write((worker, expert, role), struct.pack('<I', 0x7fc00000) * floats)
                at = table + index*layouts['expert']['bytes']
                method('expert_new', [at, format_at, address((expert, 'blob')), len(blob),
                    address('input'), nt*n, address((worker, expert, 'output')), nt*n,
                    address((worker, expert, 'activation')), nt*act,
                    address((worker, expert, 'hidden_quantized')), nt*hidden_q,
                    address((worker, expert, 'hidden')), nt*h])
                registered = read(at, layouts['expert']['bytes'])
                assert struct.unpack_from('<QQ', registered, field('expert', 'blob')) == (address((expert, 'blob')), len(blob))
                assert scalar(registered, 'expert', 'tokens') == nt
            assert method('layer_prepare', [address('layer'), table, len(blobs)], 'unsigned char') == 255
            queue = address(('worker-queue', worker))
            result = address('provision')
            method('assignment_new', [result, queue, table, len(blobs)])
            # The retained actual constructor places the owner port first,
            # followed by Assignment; verify every reference before publication.
            pair = read(result, layouts['provision']['bytes'])
            device = pair[:device_size]
            assignment = pair[device_size:device_size+assignment_size]
            assert len(assignment) == assignment_size
            assert scalar(device, 'device', 'queue') == queue
            context_at = field('assignment', 'context')
            body = assignment[context_at:context_at+layouts['context']['bytes']]
            worker_at = field('context', 'worker')
            assert scalar(body[worker_at:], 'worker', 'queue') == queue
            kernels_at = field('context', 'kernels')
            assert struct.unpack_from('<QQ', body, kernels_at) == (table, len(blobs))
            assert scalar(assignment, 'assignment', 'state') == 0
            assert scalar(assignment, 'assignment', 'completed') == 0
            inferior.write_memory(address('devices') + worker*device_size, device)
            role = address('assignments') + worker*assignment_size
            inferior.write_memory(role, assignment)
            roles.append(role)
        # Other vCPUs must run while the owner makes its ordinary function calls.
        gdb.execute('set scheduler-locking off')
        for core, role in enumerate(roles, 1):
            assert method('assignment_publish', [role, core], 'unsigned char') == 255
        # The actual fence reaches AL=255 after all topology acknowledgements;
        # AL=0 is resources::Error::Invalid, including an unavailable TSC clock.
        wake_status = method('wake_workers', [], 'unsigned char')
        receipt.setdefault('wake_results', []).append(wake_status)
        assert wake_status == 255, ('AP wake fence result', wake_status)
        status = method('layer_workers', [address('layer'), address('devices'), count], 'unsigned char')
        # Retain all registrations on error/uncertainty; the framework tears down
        # this guest rather than reusing objects whose completion is unknown.
        assert status == 255, ('AP owner result', status)
        for role in roles:
            assert method('assignment_stop', [role], 'unsigned char') == 255
        until = time.monotonic() + 60
        while not all(method('assignment_stopped', [role], 'unsigned char') == 1 for role in roles):
            assert time.monotonic() < until, 'AP stop acknowledgement absent'
        gdb.execute('set scheduler-locking on')
        metrics = []
        private = []
        for core, role in enumerate(roles, 1):
            body = read(role, assignment_size)
            completed = scalar(body, 'assignment', 'completed')
            observed = scalar(body, 'assignment', 'observed_core')
            metrics.append(dict(requested_core=core, observed_core=observed, completed=completed, stopped=True))
            if completed:
                assert observed == core, 'a different core ran the assigned queue'
                observed_workers.add(core)
            worker_dir = output_dir / ('worker-' + str(core))
            worker_dir.mkdir()
            (worker_dir / 'assignment.bin').write_bytes(body)
            table = address(('worker-experts', core-1))
            (worker_dir / 'expert-table.bin').write_bytes(read(table, spans[('worker-experts', core-1)][1]))
            values = {}
            for expert, _ in blobs:
                raw = read(address((core-1, expert, 'output')), nt*n*4)
                (worker_dir / ('expert-' + str(expert) + '.bin')).write_bytes(raw)
                values[expert] = raw
            private.append(values)
        ids = struct.unpack('<'+'I'*(nt*case['top_k']), (Path(case['directory'])/'ids.bin').read_bytes())
        nan = struct.pack('<I', 0x7fc00000)*n
        combined = {expert:bytearray(nan*nt) for expert, _ in blobs}
        unique = True
        untouched = True
        for expert, _ in blobs:
            scheduled = {pair//case['top_k'] for pair in case['cpu_rows'] if ids[pair] == expert}
            for token in range(nt):
                rows = [p[expert][token*n*4:(token+1)*n*4] for p in private]
                written = [row for row in rows if row != nan]
                if token in scheduled:
                    unique &= len(written) == 1
                    if written: combined[expert][token*n*4:(token+1)*n*4] = written[0]
                else:
                    untouched &= not written
        assert sum(row['completed'] for row in metrics) == len(case['cpu_rows'])
        if len(case['cpu_rows']) >= count: assert all(row['completed'] for row in metrics)
        return status, combined, dict(worker_receipts=metrics, exactly_one_writer=unique,
            private_unscheduled_unchanged=untouched)

    try:
        if config.get('execution') == 'workers':
            worker_count = method('online_workers', [])
            assert worker_count > 0, 'no online AP workers'
            receipt['online_workers'] = worker_count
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
            if worker_count:
                reserve('devices', worker_count*layouts['device']['bytes'])
                reserve('assignments', worker_count*layouts['assignment']['bytes'])
                reserve('provision', layouts['provision']['bytes'])
                for worker in range(worker_count):
                    reserve(('worker-queue', worker), layouts['queue']['bytes'])
                    reserve(('worker-experts', worker), len(blobs)*layouts['expert']['bytes'])
                    for expert, _ in blobs:
                        for role, count in [('output', nt*n*4), ('activation', nt*act),
                                ('hidden_quantized', nt*hidden_q), ('hidden', nt*h*4)]:
                            reserve((worker, expert, role), count)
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
            extra = {}
            if worker_count:
                status, outputs, extra = run_workers(case, blobs, address, spans, write,
                    output_dir, format_at, n, h, nt, act, hidden_q)
            else:
                status = method('layer_run', [address('layer'), address('experts'), len(blobs)], 'unsigned char')
                outputs = {expert: read(address((expert, 'output')), nt*n*4) for expert, _ in blobs}
            # The retained actual call disassembly returns Result<(),Error> Ok=255 in AL.
            actual = bytearray(struct.pack('<I', 0x7fc00000) * (pair_count * n))
            mismatches = 0
            compared = 0
            serial_mismatches = 0
            serial = Path(case['serial_output']).read_bytes() if worker_count else None
            for pair in case['cpu_rows']:
                expert = ids[pair]
                token = pair // k
                values = outputs[expert][token * n * 4:(token + 1) * n * 4]
                actual[pair * n * 4:(pair + 1) * n * 4] = values
                expected = reference[pair * n * 4:(pair + 1) * n * 4]
                mismatches += sum(values[i:i + 4] != expected[i:i + 4] for i in range(0, len(values), 4))
                if serial is not None:
                    previous = serial[pair*n*4:(pair+1)*n*4]
                    serial_mismatches += sum(values[i:i+4] != previous[i:i+4] for i in range(0,len(values),4))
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
                mismatches=mismatches, serial_mismatches=serial_mismatches, status=status, unscheduled_unchanged=untouched, **extra,
                ram_object=ram_object, ring0=(int(gdb.parse_and_eval('$cs')) & 3) == 0,
                pass_=status == 255 and mismatches == 0 and serial_mismatches == 0 and untouched
                    and extra.get('exactly_one_writer', True) and extra.get('private_unscheduled_unchanged', True))
            (output_dir / 'result.json').write_text(json.dumps(row, indent=2) + '\n')
            results.append(row)
            (root / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')
        receipt['observed_workers'] = sorted(observed_workers)
        receipt['pass_'] = (not worker_count or observed_workers == set(range(1,worker_count+1))) and receipt['ring0'] and bool(results) and all(row['pass_'] and row['ring0'] for row in results)
    finally:
        (root / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')
        gdb.execute('set $rsp = ' + str(saved_sp))
        gdb.execute('detach')
    assert receipt['pass_'], receipt
