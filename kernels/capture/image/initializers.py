"""Bind Tensor initialization sources, excluding live state."""
import json
from pathlib import Path
from kernels.capture.image.metadata import source_arguments
import shutil
import struct
from contextlib import nullcontext
from models.flash.programs import prepare as prefill_modules
from models.flash.weights import prepare as prefill_weights
from models.flash.state import prepare as prefill_state


def prompt_chunk(arguments, graphs):
    """Keep the configured budget, independently of optional opaque templates."""
    selected = arguments[arguments.index('--prefill')+1]
    if selected != 'auto':
        return int(selected)
    if 'chunk' in graphs:
        return int(graphs['chunk'])
    return max(t['rows'] for t in graphs['templates'] if t['kind'] == 4)




def data_source(banks, spans, aliases, pack_bytes, initialized, raw_bytes):
    """Typed, pointer-free metadata for the runtime Image directory."""
    return dict(raw_bytes=raw_bytes,pack_bytes=pack_bytes,initialized_bytes=initialized,
        banks=[dict(bytes=n,first=first,count=count,alias=alias,aliases=maps,tier=tier)
               for n,first,count,alias,maps,tier in banks],
        spans=[dict(offset=at,bytes=n,source=source,kind=kind) for at,n,source,kind in spans],
        aliases=[dict(bank=bank,va=va) for bank,va,n in aliases])

def slot_map(m, config, slots):
    """Return original source/destination views for the declared slot count.

    Group equal-size initialized state banks with equal span layouts. Their
    first allocation is the original solo session and the capture includes
    its declared per-session banks. The driver controls must name that first
    member. Runtime slot zero keeps it; later slots relocate to the following
    members without changing captured source contents.
    """
    directory = config.get('control_directory')
    if directory is None:
        return []
    import struct
    controls_bin = (Path(directory)/'controls.bin').read_bytes()
    spans, raw_source = {}, {}
    for x in m['spans']:
        spans.setdefault(x['allocation'], []).append((x['offset'], x['bytes'], x['kind']))
        raw_source.setdefault(x['allocation'], []).append(x['source'] if x['kind'] == 'raw' else 0)
    families = {}
    for b in m['banks']:
        if b['host_bank'] is None and len(b['aliases']) == 1:
            families.setdefault((b['backing_bytes'], tuple(spans.get(b['allocation'], ()))), []).append(b)
    words = set(struct.unpack_from('<Q', controls_bin, o)[0] for o in range(0, len(controls_bin)-7, 8))
    rows = []
    for members in families.values():
        members.sort(key=lambda b: b['allocation'])
        if len(members) < slots + 1:
            continue
        if any(kind == 'pack' for _, _, kind in spans[members[0]['allocation']]):
            continue
        first = members[0]['aliases'][0]
        # Members start identical: every raw span holds the same bytes (the weights' tables).
        raw = Path(m['raw'])
        with raw.open('rb') as f:
            def content(b):
                out = []
                for (offset, n, kind), source in zip(spans[b['allocation']], raw_source[b['allocation']]):
                    if kind == 'raw':
                        f.seek(source); out.append(f.read(n))
                return out
            if any(content(b) != content(members[0]) for b in members[1:]):
                continue
        if not any(first['va'] <= w < first['va']+first['bytes'] for w in words):
            continue
        rows.append((first['va'], first['bytes'], [members[i]['aliases'][0]['va'] for i in range(1, slots)]))
    return sorted(rows)


def main_expert_types(objects, layers):
    """Expert dtypes of the main layers; the draft block (blk.LAYERS) is not packed without --mtp."""
    return {o['dtype'] for name, o in objects.items()
            if name.endswith('_exps.weight') and int(name.split('.')[1]) < layers}


def prepare(config, header, *, programs=None, graphs=None):
    header = Path(header)
    if config is None:
        header.write_text('/* No Flash model input selected. */\n')
        return None, None
    native_rotary = graphs is not None and graphs.get('templates') == []
    direct = config.get('manifest') is None
    if direct:
        # Original immutable inputs, with no captured allocation inventory.
        catalog_path = Path(config['source_catalog'])
        catalogue = json.loads(catalog_path.with_name('catalog.json').read_text())
        m = dict(source_pack=config['source_pack'], source_catalog=str(catalog_path),
                 source_logical_bytes=catalogue['logical_bytes'],
                 producer_commit=catalogue.get('producer_commit'), raw_bytes=0)
        manifest = None
        raw = header.parent/'strata-initialization.bin'
        banks, spans, aliases, initialized = [], [], [], 0
    else:
        manifest = Path(config['manifest'])
        m = json.loads(manifest.read_text())
        if m.get('format') != 'modelos-strata-initial-sources-v1':
            raise ValueError('Unsupported Tensor source format')
        raw = Path(m['raw'])
        if not raw.is_absolute():
            raw = manifest.parent / raw
        if raw.is_symlink() or raw.stat().st_size != m['raw_bytes']:
            raise ValueError('Changed fresh raw source size')
        # The immutable catalog has already translated physical file provenance
        # into this source1 view. It stays a fixed input, not another data copy.
        if not Path(m['source_catalog']).is_file() or not Path(m['source_pack']).is_file():
            raise ValueError('Missing admitted source1 inputs')
        _spans_per_bank = {}
        for _s in m['spans']:
            _spans_per_bank[_s['allocation']] = _spans_per_bank.get(_s['allocation'], 0) + 1
        banks, spans, aliases, seen, host_banks = [], [], [], set(), set()
        solid_banks = {a: c == 1 for a, c in _spans_per_bank.items()}
        initialized = 0
        for b in m['banks']:
            allocation, size = b['allocation'], b['backing_bytes']
            if allocation in seen or allocation in m['excluded_expert_allocations'] or size <= 0 or size & 4095:
                raise ValueError('Invalid/duplicate/expert Tensor backing')
            seen.add(allocation)
            if b['host_bank'] is not None:
                if b['host_bank'] in host_banks:
                    raise ValueError('Shared host bank needs a coalesced backing descriptor')
                host_banks.add(b['host_bank'])
            first, end, coverage = len(spans), 0, []
            for s in (s for s in m['spans'] if s['allocation'] == allocation):
                offset, n, kind = s['offset'], s['bytes'], s['kind']
                if n <= 0 or offset < end or offset > size or n > size-offset or kind not in ('zero', 'raw', 'pack'):
                    raise ValueError('Invalid fresh initialized interval')
                source = s['logical'] if kind == 'pack' else s['source']
                capacity = m['raw_bytes'] if kind == 'raw' else m['source_logical_bytes']
                if source < 0 or (kind == 'zero' and source != 0) or (kind != 'zero' and source+n > capacity):
                    raise ValueError('Invalid fresh span source')
                # A ZERO run is a compression extent, not a token-major state region: even one solid span
                # divisible by the window can hold several layer/head planes, so a byte prefix misses later
                # planes (measured: 5 of 5 prompts identical before a prefix bound, 1 of 5 after, diverging at
                # token 0-1). A count therefore needs real region geometry from the producer, and it must NOT
                # ride in `reserved`: both loaders reject a nonzero reserved as EINVAL
                # (serve/offload/data-image.c:21, data-input.c:26), which failed activation outright with
                # ROLE_FLASH_HTTP_LOAD_ERROR status=-22. Reserved stays 0 until a named ABI carries the layout.
                # The version-3 native descriptor directory (kernels/capture/image/native_descriptor.py) carries family
                # geometry and per-tensor extents, but no per-ZERO-span region count, so it does not close this
                # yet; a caller that needs the count must get it from the producer, not derive it from `bytes`.
                spans.append((offset, n, source, {'zero': 0, 'raw': 1, 'pack': 2}[kind]))
                if coverage and coverage[-1][1] == offset:
                    coverage[-1][1] += n
                else:
                    coverage.append([offset, offset+n])
                end = offset+n; initialized += n
            if len(spans) == first or coverage != b['initial_spans']:
                raise ValueError('Initialized intervals differ from initial ownership')
            alias = len(aliases)
            for a in b['aliases']:
                if a['offset'] != 0 or a['bytes'] != size or a['va'] <= 0 or a['va'] & 4095 or a['va']+size > 1 << 47:
                    raise ValueError('Partial/invalid Tensor view requires a view contract')
                aliases.append((len(banks), a['va'], size))
            if len(aliases) == alias:
                raise ValueError('Tensor has no GPU alias')
            # Preserve the producer's device tier. Live CPU ports remain RAM
            # when the Instance binds them. Request state uses typed checkpoints.
            tier = int(b['host_bank'] is None)
            banks.append((size, first, len(spans)-first, alias, len(aliases)-alias, tier))
        ordered = sorted(aliases, key=lambda a: a[1])
        if not banks or any(a[1]+a[2] > b[1] for a, b in zip(ordered, ordered[1:])):
            raise ValueError('Overlapping fresh Tensor aliases')
        if initialized != m['bytes'] or len(spans) != len(m['spans']):
            raise ValueError('Fresh source coverage differs')
    text_directory = config.get('tokenizer_directory')
    catalog_blob=None
    catalog_source=None
    text_source = text_meta = None
    text_bytes = 0
    if text_directory is not None:
        text_directory = Path(text_directory)
        text_meta = json.loads((text_directory/'image.json').read_text())
        text_source = text_directory/text_meta['tokenizer']
        text_bytes = text_source.stat().st_size
        catalog_path=Path(m['source_catalog'])
        catalog_blob=catalog_path.read_bytes()
        if catalog_path.is_symlink() or len(catalog_blob)<128:
            raise ValueError('Changed source catalogue')
        magic,version,head,size,capacity,logical=struct.unpack_from('<8sII3Q',catalog_blob)
        if (magic!=b'MOSCAT02' or version!=2 or head!=128 or size!=len(catalog_blob)
            or capacity!=Path(m['source_pack']).stat().st_size or logical!=m['source_logical_bytes']):
            raise ValueError('Source catalogue differs from the same initialized model input')
    # Strata's prompt-path kernel modules, from the executable that recorded
    # the Programs, follow the vocabulary in the same source.
    prefill_source, prefill_lines, prefill_report = None, [], None
    checkpoint_bytes=b''
    if config.get('prefill_executable') is not None:
        catalog = json.loads(Path(m['source_catalog']).with_name('catalog.json').read_text())['objects']
        if native_rotary:
            arguments=config.get('arguments',m.get('source_args'))
            if arguments is None:arguments=source_arguments(m['source_run'])
        else:
            arguments=source_arguments(m['source_run'])
            if m.get('source_args',arguments)!=arguments:raise ValueError('Changed source run arguments')
        if native_rotary:
            state_lines,state_report=[],dict(execution={})
        else:
            state_lines,state_report=prefill_state(config['prefill_state'])
        draft_profile = config.get('draft_qsa')
        if not direct and draft_profile is None and config.get('prefill_state'):
            draft_profile = json.loads(Path(config['prefill_state']).read_text()).get('draft_qsa')
        # Gather unchanged optional head rows into this same initializer,
        # rather than making every row run a separate activation Step node.
        with (raw.open('wb') if direct else nullcontext()) as payload:
            weight_data,weight_report=prefill_weights(
                m['source_pack'],Path(m['source_catalog']).with_name('catalog.json'),None if direct else m,execution=state_report['execution'],
                arguments=arguments,draft_profile=draft_profile,native_rotary=native_rotary,payload=payload)
        expert_types=main_expert_types(catalog,weight_report['geometry']['layers'])
        prefill_source,prefill_lines,prefill_report=prefill_modules(
            config['prefill_executable'],header.parent,expert_types,config.get('prefill_gemm_modules',()),
            chunk=prompt_chunk(arguments,graphs),weights=weight_data,
            kernel_modules=config.get('prefill_kernel_modules',()),
            native_mmvq_device_class=config.get('native_mmvq_device_class'),
            native_mmvq_shapes=weight_report['native_mmvq_shapes'])
        if native_rotary:
            state_report['execution']=weight_report['execution']
        prefill_report['weights']=weight_report
        prefill_report['state'] = state_report
        prefill_lines += state_lines
        if config.get('checkpoint_state'):
            prefill_report['state']['checkpoint_layout']=str(Path(config['checkpoint_state']).resolve())
        from kernels.capture.image.checkpoint import initial as initial_checkpoint
        if not native_rotary:
            count=int(arguments[arguments.index('--batch')+1]) if '--batch' in arguments else 1
            checkpoint_bytes=initial_checkpoint(json.loads(Path(config['prefill_state']).read_text()),
                prefill_report['weights']['geometry'],int(arguments[arguments.index('--max-context')+1]),
                layout=config.get('checkpoint_state'),source=m,banks=slot_map(m,config,count))
    prefill_bytes = prefill_source.stat().st_size if prefill_source is not None else 0
    if native_rotary:
        # Registered entries own fresh constant banks in the argument Object.
        payload, control_lines, control_report = raw, [], None
    else:
        payload, control_lines, control_report = controls(config.get('control_directory'), m, raw, header, aliases, text_bytes+prefill_bytes)
    text_offset = payload.stat().st_size if payload is not None else 0
    prompt_offset=(text_offset+text_bytes+7)&~7
    parts = [part for part in (text_source, prefill_source) if part is not None]
    checkpoint_source=None
    if checkpoint_bytes:
        checkpoint_offset=(prompt_offset+prefill_bytes+7)&~7
        checkpoint_source=dict(offset=checkpoint_offset,bytes=len(checkpoint_bytes))
    if catalog_blob is not None:
        catalog_offset=((checkpoint_offset+len(checkpoint_bytes) if checkpoint_bytes
                         else prompt_offset+prefill_bytes)+7)&~7
        catalog_source=dict(offset=catalog_offset,bytes=len(catalog_blob))
    if parts or checkpoint_bytes or catalog_blob is not None:
        # Keep the model's vocabulary and prompt modules in the existing kind8
        # Image source. Never mutate a producer input or create another boot segment.
        combined = header.parent/'strata-initialization-text.bin'
        temporary = combined.with_suffix('.next')
        try:
            with temporary.open('wb') as output:
                for part in (p for p in (payload, *parts) if p is not None):
                    if part == prefill_source:
                        output.write(bytes(prompt_offset-output.tell()))
                    with part.open('rb') as source:
                        shutil.copyfileobj(source, output, 4 << 20)
                if checkpoint_bytes:
                    output.write(bytes(checkpoint_offset-output.tell()))
                    output.write(checkpoint_bytes)
                if catalog_blob is not None:
                    output.write(bytes(catalog_offset-output.tell()))
                    output.write(catalog_blob)
            temporary.replace(combined)
        finally:
            temporary.unlink(missing_ok=True)
        payload = combined
    if direct:
        tensor_source = weight_report['source']
        tensor_source['raw_bytes'] = payload.stat().st_size
    else:
        tensor_source = data_source(banks,spans,aliases,m['source_logical_bytes'],initialized,payload.stat().st_size)
    if native_rotary:
        for alias in tensor_source['aliases']:alias['va']=0
    description = None
    live_binding = live_report = expert_binding = None
    if prefill_source is not None:
        geometry=weight_report['geometry']
        from models.flash.tier import encode as encode_experts, HEADER as EXPERT_HEADER, FORMAT as EXPERT_FORMAT
        expert_binding=encode_experts(m,geometry,catalog,arguments=arguments,native=native_rotary)
        if native_rotary:
            from models.flash.live import native as native_live
            h=EXPERT_HEADER.unpack_from(expert_binding)
            blob=max(EXPERT_FORMAT.unpack_from(expert_binding,h[6]+layer*EXPERT_FORMAT.size)[9]
                     for layer in range(geometry['layers']))
            live_binding=native_live(geometry,arguments,cache_blob=blob)
            live_report=dict(declaration=True,arguments=list(arguments))
        else:
            live_report = live_roles(m,aliases)
            residency=graphs['residency']
            from models.flash.live import encode as encode_live
            r=residency
            matches=[b for b in m['banks'] if b['allocation']==r['allocation']]
            if len(matches)!=1:
                raise ValueError('Live GPU routing must use a fresh model Tensor')
            bank=matches[0]
            if (r['offset']<0 or r['bytes']>bank['backing_bytes']-r['offset'] or
                not any(a['va']+r['offset']==r['va'] for a in bank['aliases'])):
                raise ValueError('Live GPU routing view differs from actual Tensor backing')
            geometry=weight_report['geometry']
            if r['layers']!=geometry['layers'] or r['experts']!=geometry['experts']:
                raise ValueError('Live routing geometry differs from selected model weights')
            live_report['residency']=residency
            live_report['draft']=graphs.get('draft')
            # Strata's default solo path has no --batch option and never calls
            # init_slots (or allocates the batch-commit port).
            ports=control_report['slot_ports']
            slot_views=dict(count=count,
                            port_va=live_report['roles']['commit']['va']+ports['offset'] if ports else 0,port_bytes=ports['bytes'] if ports else 0)
            if slot_views['port_bytes']:
                va,size=slot_views['port_va'],slot_views['port_bytes']
                views=[(bank,base) for bank,base,capacity in aliases if base<=va and va+size<=base+capacity]
                if len(views)!=1:
                    raise ValueError('Slot commit port lacks its own admitted Tensor view')
            live_report['slots']=slot_views
            live_binding=encode_live(live_report['roles'],live_report['shape'],live_report['max_t'],live_report['plan'],residency,graphs.get('draft'),slot_views,
                                     templates=graphs['templates'])
    if text_meta is not None:
        from kernels.capture.image.flash_descriptor import encode as flash_descriptor, ROOT, TEXT, LOCATOR
        if prefill_source is None or not native_rotary:
            arguments=source_arguments(m['source_run'])
            if m.get('source_args',arguments)!=arguments:raise ValueError('Changed source run arguments')
        import argparse
        parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
        parser.add_argument('--max-context',type=int,required=True)
        context=parser.parse_known_args(arguments)[0].max_context
        description = dict(key=2, name=text_meta['model'], context=context, vocab=text_meta['vocab'])
        pooled = None if not prefill_bytes or not graphs['templates'] else struct.unpack_from('<I', checkpoint_bytes, 96 + 36)[0]
        from models.flash.prompt import mmq_rows, program_roles
        with payload.open('rb') as stream:
            architecture_mmq = mmq_rows(stream, prompt_offset) if prefill_bytes else ()
            architecture_roles = program_roles(stream, prompt_offset) if prefill_bytes else ()
        footer = flash_descriptor(payload_bytes=payload.stat().st_size, programs=programs,
            data=tensor_source,catalog=catalog_source,live=live_binding,experts=expert_binding,controls=control_report['source'] if control_report else None,graphs=graphs,
            prompt=dict(offset=prompt_offset,bytes=prefill_bytes) if prefill_bytes else None,
            text=dict(offset=text_offset,bytes=text_bytes),state=checkpoint_source,initialization=payload,
            architecture_weights=weight_data if prefill_bytes else None,architecture_mmq=architecture_mmq,architecture_roles=architecture_roles,pooled_rows=pooled,
            architecture_chunk=prompt_chunk(arguments,graphs) if prefill_bytes else 64,**description)
        if checkpoint_source is None and prefill_bytes:
            root_at=LOCATOR.unpack_from(footer,len(footer)-LOCATOR.size)[1]-payload.stat().st_size
            root=ROOT.unpack_from(footer,root_at)
            offset,size=TEXT.unpack_from(footer,root_at+root[16])
            checkpoint_source=dict(offset=offset,bytes=size)
        combined = header.parent/'strata-model-initialization.bin'
        temporary = combined.with_suffix('.next')
        try:
            with temporary.open('wb') as output:
                with payload.open('rb') as source:
                    shutil.copyfileobj(source, output, 4 << 20)
                output.write(footer)
            temporary.replace(combined)
        finally:
            temporary.unlink(missing_ok=True)
        payload = combined
    tensor_source['raw_bytes']=payload.stat().st_size
    if control_report:control_report['source']['raw_bytes']=payload.stat().st_size
    lines = ['#include "data-image.h"']
    lines += control_lines
    lines += prefill_lines
    header.write_text('\n'.join(lines)+'\n')
    return payload, dict(manifest=str(manifest) if manifest is not None else None, **(dict(live_roles=live_report) if live_report else {}), controls=control_report, description=description,source=tensor_source,
                     checkpoint=checkpoint_source,catalog=catalog_source,
                     tokenizer=dict(directory=str(text_directory), bytes=text_bytes, offset=text_offset,
                                    producer_commit=text_meta.get('producer_commit')) if text_meta else None,
                     prefill=prefill_report, model_raw_bytes=m['raw_bytes'], producer_commit=m['producer_commit'],
                     objects=len(tensor_source['banks']), aliases=len(tensor_source['aliases']), spans=len(tensor_source['spans']), initialized_bytes=tensor_source['initialized_bytes'],
                     backing_bytes=sum(b['bytes'] for b in tensor_source['banks']), raw_bytes=payload.stat().st_size, source_catalog=m['source_catalog'],
                     boundary=('Original immutable source extents and unplaced Tensor views declared; no GPU execution or full model forward'
                               if direct else 'Fresh initial sources and exact GPU views admitted; no GPU execution or full model forward'))


def controls(directory, model, raw, header, model_aliases, extra_raw_bytes=0):
    """Append observed driver templates to the same cold kind8 source.

    Keep fresh model initialization and template driver metadata as distinct
    descriptors. No live model activation, routing, or KV is imported here.
    """
    if directory is None:
        return raw, [], None
    directory = Path(directory)
    m = json.loads((directory/'image.json').read_text())
    if m.get('format') != 'modelos-strata-driver-control-objects-v1':
        raise ValueError('Driver control source differs from model inputs')
    source = directory/m['payload']
    if m['payload'] != 'controls.bin' or source.is_symlink() or source.stat().st_size != m['payload_bytes']:
        raise ValueError('Changed driver-control payload')
    banks, aliases, known = [], [], {}
    for b in m['objects']:
        allocation, size = b['allocation'], b['bytes']
        if b['kind'] != 'driver-control' or allocation in known or not size or size & 4095:
            raise ValueError('Invalid driver-control backing')
        known[allocation] = len(banks); first = len(aliases)
        for a in b['aliases']:
            if a['offset'] or a['bytes'] != size or not a['va'] or a['va'] & 4095 or a['va']+size > 1 << 47:
                raise ValueError('Invalid driver-control alias')
            aliases.append((len(banks), a['va'], size))
        if len(aliases) == first:
            raise ValueError('Unmapped driver control backing')
        # The producer's placement: video-memory controls move to VRAM after loading.
        if b['tier'] not in (0, 1):
            raise ValueError('Invalid driver-control tier')
        banks.append((size, len(banks), 1, first, len(aliases)-first, b['tier']))
    ordered = sorted(aliases+model_aliases, key=lambda a: a[1])
    if not banks or any(a[1]+a[2] > b[1] for a,b in zip(ordered, ordered[1:])):
        raise ValueError('Overlapping model/control aliases')
    ports = m.get('slot_ports')
    lines = ['#define MOS_STRATA_SLOT_PORTS %dU' % bool(ports)]
    # Every template's parameter blocks live in disjoint regions of the same
    # objects. The first observed version serves all Programs: later versions
    # only add the regions of Programs instantiated after it.
    end = 0; names = set(); counts = {}
    for t in m['templates']:
        name = t['name']
        if name in names:
            raise ValueError('Duplicate driver template')
        names.add(name);versions = t['versions']
        if [v['allocation'] for v in versions] != [b['allocation'] for b in m['objects']]:
            raise ValueError('Incomplete driver-control template')
        if not end:
            initial=[(0,v['bytes'],model['raw_bytes']+v['source_offset'],1) for v in versions]
        for v,b in zip(versions,banks):
            if v['bytes'] != b[0] or v['source_offset'] != end:
                raise ValueError('Invalid driver source coverage')
            end += v['bytes']
        for r in t['constant_buffers']:
            index = known.get(r['allocation']);n = r['bytes'];offset = r['offset']
            if index is None or not 0 <= r['cb'] < 8 or n <= 0 or offset < 0 or offset+n > banks[index][0] or not any(va+offset == r['va'] for bank,va,size in aliases if bank == index):
                raise ValueError('Unbound driver constant buffer')
        counts[name] = len(t['constant_buffers'])
    if not names or end != m['payload_bytes']:
        raise ValueError('Incomplete driver-control payload')
    # Deterministic bounded concatenation; build paths are outside the repo.
    payload = header.parent/'strata-initialization.bin';temporary=payload.with_suffix('.next')
    try:
        with temporary.open('wb') as output:
            for part in (raw,source):
                with part.open('rb') as input:
                    shutil.copyfileobj(input,output,4 << 20)
        if temporary.stat().st_size != model['raw_bytes']+m['payload_bytes']:
            raise ValueError('Initialization source changed during copy')
        temporary.replace(payload)
    finally:
        temporary.unlink(missing_ok=True)
    return payload, lines, dict(directory=str(directory),slot_ports=ports,producer_commit=m['producer_commit'],
        source=data_source(banks,initial,aliases,model['source_logical_bytes'],sum(b[0] for b in banks),
                           model['raw_bytes']+m['payload_bytes']+extra_raw_bytes),
        objects=len(banks),aliases=len(aliases),payload_bytes=m['payload_bytes'],bindings=counts,boundary=m['boundary'])


def live_roles(model, aliases):
    """Bind named production CPU roles to fresh backings, never role contents."""
    source = Path(model.get('source_state') or Path(model['source_run'])/'capture/image.json')
    image = json.loads(source.read_text())
    from models.flash.live import NAMES as names
    roles = {}
    prefix = 'src/core/verify.cpp:h_'
    for r in image['host_roles']:
        if not r['name'].startswith(prefix):
            continue
        name = r['name'][len(prefix):-1]
        if r['name'] != prefix+name+'_' or name not in names or name in roles:
            raise ValueError('Unrecognized or ambiguous live Verifier role')
        va, size = r['cpu'], r['bytes']
        matches = [(bank, va-base) for bank,base,capacity in aliases
                   if base <= va < base+capacity and 0 < size <= base+capacity-va]
        if len(matches) != 1:
            raise ValueError('Live role lacks a unique admitted Tensor view')
        bank, offset = matches[0]
        roles[name] = dict(va=va, bytes=size, bank=bank, offset=offset)
    # Verifier::init_slots alone allocates h_commitb_. A solo capture never
    # calls it. Preserve that absence rather than inventing an allocation;
    # the Live consumer requires the port when the Image has several slots.
    if set(roles) - {'commitb'} != set(names) - {'commitb'}:
        raise ValueError('Incomplete production live Verifier roles')
    ordered = sorted((r['va'],r['bytes']) for r in roles.values())
    if any(a+n > b for (a,n),(b,_) in zip(ordered,ordered[1:])):
        raise ValueError('Overlapping live CPU roles')
    roles.setdefault('commitb', dict(va=0, bytes=0))
    bindings = [p for p in image['plan_bindings'] if p['info'][0] == roles['x']['va'] and p['info'][1] == roles['ids']['va'] and p['info'][2] == roles['ymiss']['va']]
    owners = {p['info'][16] for p in bindings}
    if len(owners) != 1 or {p['layer'] for p in bindings} != {p['layer'] for p in image['plan_bindings']}:
        raise ValueError('Live role/CPU plan owner or layer geometry differs')
    contexts = [c for c in image['window_contexts'] if c['owner'] in owners]
    shapes = {tuple(c['info'][4:13]) for c in contexts if c['info'][0] == 1 and len(c['info']) == 16}
    if len(shapes) != 1 or not contexts:
        raise ValueError('Ambiguous live QSA shape')
    shape = next(iter(shapes));max_t = roles['tok']['bytes']//4
    if (not 0 < max_t or roles['tok']['bytes'] != max_t*4 or
            roles['step']['bytes'] != max_t*4*4 or roles['pos']['bytes'] != max_t*(shape[0]+shape[1]+shape[4])*4 or
            roles['commit']['bytes'] < (2+max_t)*4):
        raise ValueError('Live token/position/commit role geometry differs')
    plans={tuple(p['info'][4:16]+p['info'][17:]) for p in bindings}
    if len(plans)!=1:raise ValueError('Live CPU plan requires distinct per-layer descriptors')
    plan=next(iter(plans));cap,staging_cap=plan[10],plan[9]
    if staging_cap<=0 or staging_cap>64 or plan[11] not in (1,2):
        raise ValueError('Unsupported live CPU plan geometry')
    sizes=(16,(cap+1)*4,cap*4,cap*4,cap*8,cap*8,(cap+1)*4,staging_cap*8)
    for va,size in zip(plan[:8],sizes):
        if not (roles['plan']['va']<=va and va+size<=roles['plan']['va']+roles['plan']['bytes']):
            raise ValueError('CPU plan array outside its actual live role')
    return dict(source=str(source), roles=roles, shape=shape, max_t=max_t, plan=plan,

        boundary='Named original CPU role intervals bound to actual fresh Tensor GPU views; no captured token, position, routing, activation or completion values admitted')
