# SPDX-License-Identifier: MIT
"""Read original retained native metadata after failure, inside the same GDB.

Only existing CPU/direct-map aliases are read. No inferior call, breakpoint,
PRAMIN selector, MMU write, resource release or request retry is performed.
"""
import json
from pathlib import Path
import struct
import sys
import gdb

DIRECT = 0xffff888000000000


def runtime_type(method):
    """Resolve the actual Runtime implementation before casting its data.

    Runtime's first method is activation_id. Its original Rust vtable has
    drop/size/alignment before that method; GDB resolves the retained method
    address and its concrete self parameter through this artifact's DWARF.
    No inferior method is called and
    an unknown implementation never falls back to interpreting Qwen bytes.
    """
    block = gdb.block_for_pc(method)
    while block is not None and block.function is None:
        block = block.superblock
    if block is None:
        raise ValueError('Runtime activation_id has no retained debug symbol')
    name = block.function.print_name
    receiver = block.function.type.fields()[0].type.strip_typedefs()
    if receiver.code not in (gdb.TYPE_CODE_PTR, gdb.TYPE_CODE_REF):
        raise ValueError('Runtime activation_id has no concrete self parameter')
    concrete = receiver.target().strip_typedefs().name
    for kind, typename in (
            ('qwen', 'modelos_models::qwen3::execution::runtime::RuntimeSlot'),
            ('flash', 'modelos_models::flash::runtime::FlashSlot')):
        if concrete == typename:
            slot_type = gdb.lookup_type(typename)
            return kind, slot_type, dict(kind=kind, implementation=name,
                concrete=concrete, activation_method=method)
    raise ValueError('Unsupported retained Runtime implementation: '+name)


def runtime_slot(port):
    method = int(port['vtable'].dereference()[3])
    kind, slot_type, identity = runtime_type(method)
    slot = port['pointer'].cast(slot_type.pointer()).dereference()
    identity.update(vtable=int(port['vtable']), cpu=int(slot.address))
    return kind, slot, identity


def vector(value, element_type=None):
    """Read Vec metadata; RawVec's allocator pointer can be byte-typed."""
    def pointer(part, depth=8):
        kind = part.type.strip_typedefs()
        if kind.code == gdb.TYPE_CODE_PTR:
            return part
        if kind.code not in (gdb.TYPE_CODE_STRUCT, gdb.TYPE_CODE_UNION):
            return None
        if depth:
            for field in kind.fields():
                if field.name:
                    found = pointer(part[field.name], depth-1)
                    if found is not None:
                        return found
        return None
    count = int(value['len'])
    data = pointer(value['buf'])
    if data is None:
        raise ValueError('Original Vec has no allocator pointer')
    if element_type is not None:
        data = data.cast(element_type.pointer())
    return count, data


def observe(directory):
    root = Path(directory)
    config = json.loads((root/'inputs.json').read_text())
    sys.path.insert(0, config['repository'])
    from tests.support.gpu_observation import fault_values
    inferior = gdb.selected_inferior()
    receipt = dict(observed=False, boundary=__doc__)
    gdb.execute('set language c')

    def read(address, count):
        return bytes(inferior.read_memory(address, count)) if count else b''

    def save_bytes(name, address, count):
        (root/name).write_bytes(read(address, count))
        return dict(path=name, cpu=address, bytes=count)

    def attempt(name, run):
        try:
            receipt[name] = run()
        except Exception as error:
            receipt[name+'_error'] = repr(error)

    def symbol(name):
        return (gdb.lookup_global_symbol(name) or gdb.lookup_static_symbol(name)).value()

    def view(value, depth=3):
        """Bounded metadata only; pointers name ownership, never follow it here."""
        kind = value.type.strip_typedefs()
        if kind.code in (gdb.TYPE_CODE_PTR, gdb.TYPE_CODE_REF):
            return dict(type=str(kind), address=int(value))
        if kind.code in (gdb.TYPE_CODE_INT, gdb.TYPE_CODE_BOOL, gdb.TYPE_CODE_ENUM):
            return dict(value=int(value), name=str(value))
        result = dict(type=str(kind))
        if kind.code == gdb.TYPE_CODE_ARRAY:
            first, last = kind.range()
            result['count'] = last-first+1
            if depth:
                result['items'] = [view(value[i], depth-1)
                                   for i in range(first, min(last+1, first+16))]
            return result
        if depth:
            for field in kind.fields():
                if field.name:
                    try:
                        result[field.name] = view(value[field.name], depth-1)
                    except Exception as error:
                        result[field.name+'_error'] = repr(error)
        return result

    def fields(value, names, depth=3):
        result = {}
        for name in names:
            try:
                result[name] = view(value[name], depth)
            except Exception as error:
                result[name+'_error'] = repr(error)
        return result

    def table(value):
        count = int(value['length'])
        return dict(count=count, items=[view(value['address'][i], 5)
                    for i in range(min(count, 512))],
                    boundary='At most 512 original slots; count records any truncation')

    def flash_metadata(slot):
        result = fields(slot, ('activation_id', 'serial', 'planned', 'longest_prompt',
            'request_capacity', 'walk_round', 'uploaded', 'output_address',
            'program', 'prepared', 'native', 'round', 'native_execution',
            'restore_needed', 'restore_step', 'lookup', 'draft_outcome'), 3)
        result['requests'] = []
        requests = slot['requests']
        first, last = requests.type.strip_typedefs().range()
        result['request_capacity_observed'] = last-first+1
        for index in range(first, min(last+1, first+16)):
            try:
                request = requests[index]['Some']['__0']
            except gdb.error:
                continue
            result['requests'].append(dict(slot=index, **fields(request,
                ('work', 'count', 'budget', 'frontier', 'bank', 'draft_count',
                 'drafts_at', 'packet_cursor', 'checkpoints'), 3)))
        # Read metadata even if preparation refused before a Program existed.
        # Token buffers, kernel bytes and opaque model tensors are not walked.
        try:
            slot['program']['Some']['__0']
            result['program_present'] = True
        except gdb.error:
            result['program_present'] = False
        return result

    def model_owner():
        entry = symbol('modelos_core::engine::owner::registry::HEAD')
        seen, result = set(), []
        receipt['owners'] = result
        while int(entry):
            if int(entry) in seen:
                raise ValueError('Original registry contains a cycle')
            seen.add(int(entry))
            current = entry.dereference()
            row = dict(id=int(current['id']), image=int(current['image']), ready=bool(current['ready']))
            result.append(row)
            if row['ready']:
                kind = gdb.lookup_type('modelos_core::engine::objects::Instance<modelos_core::engine::step::Gpu>')
                instance = current['instance'].address.cast(kind.pointer()).dereference()
                row['instance'] = fields(instance, ('state','request_slots','admission_cursor','cursor',
                    'accounting','pending_state_tokens','flight','budget'))
                row['bounds'] = view(instance['image']['bounds'])
                row['requests'] = table(instance['requests'])
                row['generations'] = table(instance['generations'])
                row['engine'] = fields(instance['engine'], ('serial','count','capacity','task','prefix'), 2)
                # This must not depend on a current Program: an idle model
                # can still refuse a waiter because of a retained reservation.
                try:
                    port = instance['engine']['native']['Some']['__0']['port']
                    runtime, slot, identity = runtime_slot(port)
                    row['runtime'] = identity
                    if runtime == 'flash':
                        row['flash'] = flash_metadata(slot)
                        entry = current['next']
                        continue
                    model = slot['state']['Native']['__0']
                    row['model'] = fields(model, ('queue_id','current','in_place_failed'), 1)
                    inputs = model['compiler']['inputs']
                    row['inputs'] = fields(inputs, ('layout','assigned','source'))
                    input_type = gdb.lookup_type('modelos_models::qwen3::execution::inputs::InputSlot')
                    address = int(inputs['cpu'])+int(inputs['layout']['slots'])
                    pointer = gdb.Value(address).cast(input_type.pointer())
                    count = int(inputs['layout']['count'])
                    row['input_slots'] = dict(count=count, items=[view(pointer[i], 5)
                                               for i in range(min(count, 512))])
                    try:
                        source_type = gdb.lookup_type('modelos_core::image::activation::resources::Source')
                        source = inputs['source']['pointer'].cast(source_type.pointer()).dereference()
                        pool = source['pool'].dereference()
                        row['pool'] = fields(pool, ('object','bytes','tokens','granule'))
                        ranges = pool['ranges']['ranges']
                        row['pool']['range_counts'] = fields(ranges, ('region_count','live_count'))
                        row['pool']['live'] = [view(ranges['live'][i])
                            for i in range(min(int(ranges['live_count']), 512))]
                    except Exception as error:
                        row['pool_error'] = repr(error)
                except Exception as error:
                    row['model_error'] = repr(error)
            entry = current['next']
        return result

    def server_owner():
        frame = gdb.newest_frame()
        while frame:
            if frame.name() == 'modelos_core::server::stage::pass_once':
                live = frame.read_var('live').dereference()
                kind = gdb.lookup_type('modelos_core::server::stage::Connection')
                count, data = vector(live['connections'], kind)
                result = dict(count=count, session=int(live['session']), connections=[])
                receipt['server'] = result
                result['raw'] = save_bytes('connections.bin', int(data), count*int(kind.sizeof))
                result['layout'] = dict(bytes=int(kind.sizeof), fields=[
                    dict(name=f.name, bitpos=f.bitpos, type=str(f.type), bytes=int(f.type.sizeof))
                    for f in kind.fields() if f.name])
                # Keep a bounded prefix of each original socket's retained input.
                prefix = bytearray()
                for index in range(min(count, 1024)):
                    connection = data[index]
                    if not bool(connection['used']):
                        continue
                    size, address = vector(connection['input'])
                    size = min(size, int(connection['have']))
                    kept = min(size, 2048)
                    offset = len(prefix)
                    if kept:
                        prefix.extend(read(int(address), kept))
                    pending, _ = vector(connection['unsent'])
                    result['connections'].append(dict(index=index,
                        input_prefix=dict(offset=offset, bytes=kept, buffered=size),
                        pending_output=pending, **fields(connection,
                            ('session','phase','route','arrival','deadline','instance','have','length','body','wire','state_tokens',
                             'count','live','admitted_rows','ended','head_sent','read_eof','text_id'), 2)))
                path = 'connection-input-prefixes.bin'
                (root/path).write_bytes(prefix)
                result['input_prefixes'] = dict(path=path, bytes=len(prefix), count=len(result['connections']))
                return result
            frame = frame.older()
        raise ValueError('Original server Live is unavailable in the stopped stack')

    def transport_owner():
        kind = gdb.lookup_type('modelos_core::net::stack::Stack')
        stack = symbol('modelos_core::net::stack::STACK').address.cast(kind.pointer()).dereference()
        result = fields(stack, ('listener','empty','now','nic','full_snapshots'))
        receipt['transport'] = result
        count, phase = vector(stack['phase'])
        result['phases'] = save_bytes('tcp-owner-phases.bin', int(phase), count)
        try:
            handle_kind = gdb.lookup_type('core::option::Option<smoltcp::iface::socket_set::SocketHandle>')
            count, handles = vector(stack['handles'], handle_kind)
            result['handles'] = [view(handles[i], 3) for i in range(min(count, 1024))]
        except Exception as error:
            result['handles_error'] = repr(error)
        storage = stack['sockets']['sockets']['Owned']['__0']
        kind = gdb.lookup_type('smoltcp::iface::socket_set::SocketStorage')
        count, slots = vector(storage, kind)
        result['count'] = count
        result['raw'] = save_bytes('tcp-sockets.bin', int(slots), count*int(kind.sizeof))
        result['sockets'] = []
        for index in range(min(count, 1024)):
            row = dict(index=index)
            result['sockets'].append(row)
            try:
                item = slots[index]['inner']['Some']['__0']
                tcp = item['socket']['Tcp']['__0']
                row.update(fields(tcp, ('state','tuple','local_seq_no','remote_seq_no',
                    'remote_last_seq','remote_last_ack','rx_buffer','tx_buffer','assembler'), 4))
            except Exception as error:
                row['error'] = repr(error)
        return result

    def ring():
        data = symbol('modelos_core::log::ring::DATA')
        head = symbol('modelos_core::log::ring::HEAD')
        count = struct.unpack('<Q', read(int(head.address), 8))[0]
        if count > int(data.type.sizeof):
            raise ValueError('Original ring HEAD exceeds its actual backing')
        return save_bytes('native-ring.log', int(data.address), count)

    def channels():
        contexts = config['build']['bringup_component']['native_context']
        contexts = [contexts, *contexts.get('channels', [])]
        result = []
        for index, context in enumerate(contexts):
            result.append(dict(token=context['token'], error=save_bytes(
                'channel-'+str(index)+'-error.bin', DIRECT+context['error_physical'], context['error_bytes'])))
        return result

    def mmio():
        bar = config['bar0']
        # The original driver's VF replayable MMU fault-ring registers. Reads
        # retain their raw values and neither acknowledge nor clear a fault.
        return {hex(offset): struct.unpack('<I', read(DIRECT+bar+offset, 4))[0]
                for offset in (0xb8300c, 0xb83020, 0xb83024, 0xb83028, 0xb8302c, 0xb83030)}

    def faults():
        bar = DIRECT+config['bar0']
        return fault_values(lambda offset:struct.unpack('<I',read(bar+offset,4))[0],
            lambda physical,count:read(DIRECT+physical,count))

    def native():
        target = config['image_key']
        entry = symbol('modelos_core::engine::owner::registry::HEAD')
        seen = set()
        while int(entry) != 0:
            if int(entry) in seen:
                raise ValueError('Original registry contains a cycle')
            seen.add(int(entry))
            current = entry.dereference()
            if int(current['image']) == target and bool(current['ready']):
                kind = gdb.lookup_type('modelos_core::engine::objects::Instance<modelos_core::engine::step::Gpu>')
                instance = current['instance'].address.cast(kind.pointer()).dereference()
                engine = instance['engine']
                port = engine['native']['Some']['__0']['port']
                runtime, slot, identity = runtime_slot(port)
                if runtime == 'flash':
                    return dict(instance=int(current['id']), image=target,
                        runtime=identity, **flash_metadata(slot))
                model = slot['state']['Native']['__0']
                # Keep an idle runtime as evidence rather than losing every
                # owner fact by assuming Some. Other observers run separately.
                try:
                    program = model['current']['Some']['__0']
                except gdb.error:
                    return dict(instance=int(current['id']), image=target,
                        runtime_cpu=int(slot.address), native_cpu=int(model.address),
                        program_present=False, current=view(model['current'], 1))
                storage, encoding = program['storage'], program['encoding']
                result = dict(instance=int(current['id']), image=target, runtime_cpu=int(slot.address),
                    native_cpu=int(model.address), queue=int(model['queue_id']),
                    encoding={name:int(encoding[name]) for name in ('root','used','words','kernels','roots','copies')})
                # Preserve already read metadata even if one later optional
                # view is unavailable in this optimized artifact.
                receipt['native'] = result
                result['signal'] = dict(cpu=int(storage['signal_cpu']), expected=int(storage['value']),
                    actual=struct.unpack('<I', read(int(storage['signal_cpu']), 4))[0])
                # The optional bring-up trace is gone from normal builds.
                # Only classify the tail as progress when this actual final
                # QMD has release1 explicitly targeting that retained word.
                tail=int(storage['push_words']['length'])-1
                progress_cpu=int(storage['push_words']['data_ptr'])+tail*4
                push_region=storage['push']
                progress_va=int(push_region['mapping'].dereference()['va'])+int(push_region['offset'])+tail*4
                last=read(int(storage['descriptor_bytes']['data_ptr'])+int(encoding['used'])-384,384)
                q=struct.unpack('<96I',last)
                traced=bool(q[9]>>16&1) and (q[24]|((q[25]&0x1ffffff)<<32))==progress_va
                result['progress_tail'] = dict(enabled=traced,
                    boundary='Only an actual QMD release1 to the reserved tail is a diagnostic trace; never a Step fence or completed output')
                if traced:
                    result['progress_tail'].update(cpu=progress_cpu,actual=struct.unpack('<I',read(progress_cpu,4))[0])
                result['descriptors'] = save_bytes('descriptors.bin', int(storage['descriptor_bytes']['data_ptr']), int(encoding['used']))
                result['push'] = save_bytes('push.bin', int(storage['push_words']['data_ptr']), int(encoding['words'])*4)
                region = storage['descriptors']
                result['descriptor_va'] = int(region['mapping'].dereference()['va'])+int(region['offset'])
                batch = program['batch']
                result['work'] = [{field:int(batch['data_ptr'][i][field]) for field in
                    ('request','position','count','token')} for i in range(int(batch['length']))]
                device = model['device']
                result['channel'] = dict(put=int(device['channel']['put']), next=int(device['channel']['next']),
                    quarantined=bool(device['quarantined']))
                aliases = device['channel']['aliases']
                result['userd'] = save_bytes('userd.bin', int(aliases['userd']), int(aliases['userd_bytes']))
                result['fifo'] = save_bytes('fifo.bin', int(aliases['fifo']), int(aliases['entries'])*8)
                # Retained VA/root/Object metadata lets the original fault
                # address join to this Program's mappings offline. No page
                # table is changed or inferred from a physical address.
                try:
                    operands = encoding['operands']
                    result['mappings'] = []
                    for i in range(int(operands['length'])):
                        mapping = operands['data_ptr'][i].dereference()
                        result['mappings'].append(dict(
                            **{name:int(mapping[name]) for name in ('va','bytes','granule','offset')},
                            root_tier=int(mapping['root']['tier']),root_address=int(mapping['root']['address']),
                            object={name:int(mapping['id'][name]) for name in ('namespace','slot','generation')}))
                except Exception as error:
                    result['mapping_observation_error'] = repr(error)
                entries = encoding['registry']['entries']
                result['entries'] = []
                for i in range(int(entries['length'])):
                    kernel = entries['data_ptr'][i]['kernel']
                    name = kernel['_name']
                    result['entries'].append(dict(name=read(int(name['data_ptr']),int(name['length'])).decode(),
                        resources={field:int(kernel['resources'][field]) for field in
                            ('program','code_bytes','registers','barriers','shared_section_bytes','local_bytes','parameter_base','parameter_bytes')}))
                return result
            entry = current['next']
        raise ValueError('Requested Image has no original ready registry entry')

    attempt('owners', model_owner)
    attempt('server', server_owner)
    attempt('transport', transport_owner)
    attempt('ring', ring)
    attempt('channels', channels)
    attempt('mmio', mmio)
    attempt('faults', faults)
    attempt('native', native)
    receipt['observed'] = 'native' in receipt
    (root/'native.json').write_text(json.dumps(receipt, indent=2)+'\n')
