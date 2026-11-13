"""Bind Tensor initialization sources, excluding live state."""
import json
from pathlib import Path
import shutil
from serve.image.prefill_modules import prepare as prefill_modules
from serve.image.prefill_weights import prepare as prefill_weights
from serve.image.prefill_state import prepare as prefill_state


SLOTS = 4  # concurrent slots: the solo session and the first three slot sessions; the fifth member is shared


def slot_map(m, config):
    """Per-slot state banks. The capture ran Strata with --batch 4, so every per-session buffer exists
    five times: banks of identical size and span layout (family), the lowest allocation id being the solo
    session the captured Programs name, the next ones the slot sessions. A family counts when the
    captured driver controls name its first member. Slot s (0..SLOTS-1) uses member s; the parameter
    blocks of slot 0 relocate to slot s by moving every word inside a first member to the same offset
    in member s. Returns rows (source va, bytes, [destination va for slots 1..SLOTS-1])."""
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
        if len(members) < SLOTS + 1:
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
        rows.append((first['va'], first['bytes'], [members[i]['aliases'][0]['va'] for i in range(1, SLOTS)]))
    return sorted(rows)


def prepare(config, header):
    header = Path(header)
    if config is None:
        header.write_text('#define MOS_STRATA_DATA_BANKS 0U\n')
        return None, None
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
    # Sequence state: what the engine's own session reset clears (its recurrent state, conv history, QSA
    # caches and the PLE history) is named by the prompt-path state input. A large (128 MiB or more) ZERO bank that holds
    # none of those addresses is another session or scratch: the per-request reset leaves it alone
    # (g60/g61: five banks skipped, 0.7 GB less to zero, every output id unchanged).
    named = []
    window_cells = 0
    if config.get('prefill_state'):
        ps = json.loads(Path(config['prefill_state']).read_text())
        # The sequence window every state bank is sized for. A ZERO span inside one of these banks covers
        # `window_cells` cells; the reset needs the count to clear only the cells a prompt uses.
        window_cells = max((q['max_cells'] for q in ps['qsa']), default=0)
        named = [ps['gdn_state'], ps['gdn_conv'], ps['ple_history'], ps['ple_conv']]
        named += [v for q in ps['qsa'] for k, v in q.items() if k != 'max_cells' and isinstance(v, int)]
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
            # `cells` = 0, "clear the whole span". A bounded clear was tried and REVERTED: taking
            # tokens/window_cells of a span's BYTES assumes cell n begins at n*stride, and the stride here is
            # inferred (span->bytes/window_cells: 31200 and 15846) rather than taken from the real cell
            # layout, so a 158-token clear left later cells dirty. Measured on `flash-sharegpt-c1-cpu-share-off`:
            # two runs before the bound were identical on 5 of 5 prompts, the run after it on 1 of 5, diverging
            # at token 0-1. Set a nonzero count only when the producer can state the real stride.
            # A span is boundable when its bank is ONE solid ZERO span whose bytes divide exactly by the
            # window: then cell n begins at n*(bytes/window), so a prefix clear of
            # reset_length*(bytes/window) bytes covers exactly cells [0, reset_length). A bank that mixes
            # regions (a 12288-byte raw header between zero runs, as several do) is not addressable this
            # way -- dividing such a span by the window is what made the first attempt under-clear. 0 means
            # "clear the whole span", and a wrong choice here can only clear too much.
            cells = window_cells if (kind == 'zero' and window_cells and solid_banks.get(allocation)
                                     and n % window_cells == 0) else 0
            spans.append((offset, n, source, {'zero': 0, 'raw': 1, 'pack': 2}[kind], cells))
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
        # when the Instance binds them; sequence ZERO spans reset on device.
        tier = int(b['host_bank'] is None)
        zero_bytes = sum(x[1] for x in spans[first:] if x[3] == 0)
        holds_state = any(any(a['va'] <= v < a['va']+size for a in b['aliases']) for v in named)
        no_reset = int(bool(named) and tier and zero_bytes >= 128 << 20 and not holds_state)
        banks.append((size, first, len(spans)-first, alias, len(aliases)-alias, tier, no_reset))
    ordered = sorted(aliases, key=lambda a: a[1])
    if not banks or any(a[1]+a[2] > b[1] for a, b in zip(ordered, ordered[1:])):
        raise ValueError('Overlapping fresh Tensor aliases')
    if initialized != m['bytes'] or len(spans) != len(m['spans']):
        raise ValueError('Fresh source coverage differs')
    text_directory = config.get('tokenizer_directory')
    text_source = text_meta = None
    text_bytes = 0
    if text_directory is not None:
        text_directory = Path(text_directory)
        text_meta = json.loads((text_directory/'image.json').read_text())
        text_source = text_directory/text_meta['tokenizer']
        text_bytes = text_source.stat().st_size
    # Strata's prompt-path kernel modules, from the executable that recorded
    # the Programs, follow the vocabulary in the same source.
    prefill_source, prefill_lines, prefill_report = None, ['#define MOS_PREFILL_MODULES 0U'], None
    if config.get('prefill_executable') is not None:
        catalog = json.loads(Path(m['source_catalog']).with_name('catalog.json').read_text())['objects']
        expert_types = {o['dtype'] for name, o in catalog.items() if name.endswith('_exps.weight')}
        prefill_source, prefill_lines, prefill_report = prefill_modules(config['prefill_executable'], header.parent,
                                                                        expert_types, config.get('prefill_gemm_modules', ()))
        weight_lines, prefill_report['weights'] = prefill_weights(
            m['source_pack'], Path(m['source_catalog']).with_name('catalog.json'), m)
        prefill_lines += weight_lines
        state_lines, prefill_report['state'] = prefill_state(config['prefill_state'])
        prefill_lines += state_lines
        # The prompt chunk the source engine ran with (its --prefill).
        arguments = json.loads((Path(m['source_run'])/'config.json').read_text())['args']
        prefill_lines.append(f"#define MOS_PREFILL_CHUNK {int(arguments[arguments.index('--prefill')+1])}U")
    prefill_bytes = prefill_source.stat().st_size if prefill_source is not None else 0
    payload, control_lines, control_report = controls(config.get('control_directory'), m, raw, header, aliases, text_bytes+prefill_bytes)
    text_offset = payload.stat().st_size
    prefill_lines.append(f'#define MOS_PREFILL_OFFSET {text_offset+text_bytes}ULL')
    parts = [part for part in (text_source, prefill_source) if part is not None]
    if parts:
        # Keep the model's vocabulary and prompt modules in the existing kind8
        # Image source. Never mutate a producer input or create another boot segment.
        combined = header.parent/'strata-initialization-text.bin'
        temporary = combined.with_suffix('.next')
        try:
            with temporary.open('wb') as output:
                for part in (payload, *parts):
                    with part.open('rb') as source:
                        shutil.copyfileobj(source, output, 4 << 20)
            temporary.replace(combined)
        finally:
            temporary.unlink(missing_ok=True)
        payload = combined
    lines = ['#include "data-image.h"', f'#define MOS_STRATA_DATA_BANKS {len(banks)}U',
             f'#define MOS_STRATA_DATA_MAPS {len(aliases)}U', 'static const struct mos_data_bank strata_data_banks[]={']
    lines += ['{%dULL,%dU,%dU,%dU,%dU,%dU,%dU},' % row for row in banks]
    lines += ['};', 'static const struct mos_data_span strata_data_spans[]={']
    lines += ['{%dULL,%dULL,%dULL,%dU,%dU},' % row for row in spans]
    lines += ['};', 'static const struct mos_program_alias strata_data_aliases[]={']
    lines += ['{%dU,0,%dULL},' % (bank, va) for bank, va, size in aliases]
    lines += ['};', 'static const struct mos_data_source strata_data_source={strata_data_banks,strata_data_spans,strata_data_aliases,%dULL,%dULL,%dULL,%dU,%dU,%dU};' %
              (payload.stat().st_size, m['source_logical_bytes'], initialized, len(banks), len(spans), len(aliases))]
    lines += control_lines
    rows = slot_map(m, config)
    lines += [f'#define MOS_STRATA_SLOTS {SLOTS}U', f'#define MOS_STRATA_SLOT_RANGES {len(rows)}U',
              'static const struct {mos_u64 source,bytes,destination[MOS_STRATA_SLOTS-1];} strata_slot_ranges[]={']
    lines += ['{%dULL,%dULL,{%s}},' % (src, size, ','.join('%dULL' % d for d in dst)) for src, size, dst in rows]
    if not rows:
        lines += ['{0,0,{0}}']
    lines += ['};']
    lines += prefill_lines
    lines += [f'#define MOS_STRATA_TEXT_BYTES {text_bytes}ULL',
              f'#define MOS_STRATA_TEXT_OFFSET {text_offset}ULL']
    if text_meta is not None:
        settings = json.loads((Path(m['source_run'])/'config.json').read_text())
        arguments = settings['args']
        context = int(arguments[arguments.index('--max-context')+1])
        lines += ['#define MOS_MODEL_DESCRIPTION 1',
                  '#include "../core/core.h"',
                  'static const struct mos_model_description offload_image_description={' +
                  json.dumps(text_meta['model']) + ',%dULL,%dU};' % (context,text_meta['vocab'])]
    header.write_text('\n'.join(lines)+'\n')
    return payload, dict(manifest=str(manifest), controls=control_report,
                     tokenizer=dict(directory=str(text_directory), bytes=text_bytes, offset=text_offset,
                                    producer_commit=text_meta.get('producer_commit')) if text_meta else None,
                     prefill=prefill_report, model_raw_bytes=m['raw_bytes'], producer_commit=m['producer_commit'],
                     objects=len(banks), aliases=len(aliases), spans=len(spans), initialized_bytes=initialized,
                     backing_bytes=sum(b[0] for b in banks), raw_bytes=payload.stat().st_size, source_catalog=m['source_catalog'],
                     boundary='Fresh initial sources and exact GPU views admitted; no GPU execution or full model forward')


def controls(directory, model, raw, header, model_aliases, extra_raw_bytes=0):
    """Append observed driver templates to the same cold kind8 source.

    Keep fresh model initialization and template driver metadata as distinct
    descriptors. No live model activation, routing, or KV is imported here.
    """
    if directory is None:
        return raw, ['#define MOS_STRATA_CONTROL_BANKS 0U'], None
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
    lines = [f'#define MOS_STRATA_SLOT_PORTS {ports["offset"]}ULL' if ports else '#define MOS_STRATA_SLOT_PORTS 0ULL',
             f'#define MOS_STRATA_SLOT_PORTS_BYTES {ports["bytes"]}ULL' if ports else '#define MOS_STRATA_SLOT_PORTS_BYTES 0ULL',
             f'#define MOS_STRATA_CONTROL_BANKS {len(banks)}U',
             f'#define MOS_STRATA_CONTROL_MAPS {len(aliases)}U',
             'static const struct mos_data_bank strata_control_banks[]={']
    lines += ['{%dULL,%dU,%dU,%dU,%dU,%dU},' % b for b in banks]
    lines += ['};', 'static const struct mos_program_alias strata_control_aliases[]={']
    lines += ['{%dU,0,%dULL},' % (b,va) for b,va,size in aliases]
    lines += ['};']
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
            lines += ['static const struct mos_data_span strata_control_spans[]={']
            lines += ['{0,%dULL,%dULL,MOS_DATA_RAW,0},' % (v['bytes'], model['raw_bytes']+v['source_offset']) for v in versions]
            lines += ['};', 'static const struct mos_data_source strata_control_source={strata_control_banks,strata_control_spans,strata_control_aliases,%dULL,%dULL,%dULL,%dU,%dU,%dU};' %
                      (model['raw_bytes']+m['payload_bytes']+extra_raw_bytes,model['source_logical_bytes'],sum(b[0] for b in banks),len(banks),len(banks),len(aliases))]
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
    return payload, lines, dict(directory=str(directory),producer_commit=m['producer_commit'],objects=len(banks),aliases=len(aliases),payload_bytes=m['payload_bytes'],bindings=counts,boundary=m['boundary'])


def live_roles(model, aliases):
    """Bind named production CPU roles to fresh backings, never role contents."""
    source = Path(model.get('source_state') or Path(model['source_run'])/'capture/image.json')
    image = json.loads(source.read_text())
    names = ('tok', 'step', 'pos', 'commit', 'ple', 'out', 'nf', 'x', 'ids',
             'w', 'seq', 'flag', 'flagA', 'flagB', 'plan_err', 'ymiss', 'plan', 'commitb')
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
    if set(roles) != set(names):
        raise ValueError('Incomplete production live Verifier roles')
    ordered = sorted((r['va'],r['bytes']) for r in roles.values())
    if any(a+n > b for (a,n),(b,_) in zip(ordered,ordered[1:])):
        raise ValueError('Overlapping live CPU roles')
    bindings = [p for p in image['plan_bindings'] if p['info'][0] == roles['x']['va'] and p['info'][1] == roles['ids']['va'] and p['info'][2] == roles['ymiss']['va']]
    owners = {p['info'][16] for p in bindings}
    if len(owners) != 1 or {p['layer'] for p in bindings} != {p['layer'] for p in image['plan_bindings']}:
        raise ValueError('Live role/CPU plan owner or layer geometry differs')
    contexts = [c for c in image['window_contexts'] if c['owner'] in owners]
    shapes = {tuple(c['info'][4:13]) for c in contexts if c['info'][0] == 1 and len(c['info']) == 16}
    if len(shapes) != 1 or not contexts:
        raise ValueError('Ambiguous live QSA shape')
    shape = next(iter(shapes));max_t = roles['tok']['bytes']//4
    if (not 0 < max_t <= 8 or roles['tok']['bytes'] != max_t*4 or
            roles['step']['bytes'] != max_t*4*4 or roles['pos']['bytes'] != max_t*(shape[0]+shape[1]+shape[4])*4 or
            roles['commit']['bytes'] < (2+max_t)*4):
        raise ValueError('Live token/position/commit role geometry differs')
    top_k = roles['ids']['bytes']//(max_t*4)
    lines = ['#define MOS_STRATA_LIVE_MAX_T %dU' % max_t,
             '#define MOS_IMAGE_EXPERT_CAPACITY %dU' % (roles['ids']['bytes']//4),
             '#define MOS_IMAGE_ROUTE_TOP_K %dU' % top_k,
             'static const mos_u64 strata_live_shape[9]={'+','.join('%dULL'%n for n in shape)+'};',
             'enum strata_live_role {']
    lines += ['MOS_STRATA_ROLE_'+name.upper()+',' for name in names]
    lines += ['MOS_STRATA_LIVE_ROLES};',
              'struct strata_live_binding {mos_u64 va,bytes,offset;mos_u32 bank;};',
              'static const struct strata_live_binding strata_live_roles[MOS_STRATA_LIVE_ROLES]={']
    lines += ['{%dULL,%dULL,%dULL,%dU},' % (roles[name]['va'],roles[name]['bytes'],roles[name]['offset'],roles[name]['bank']) for name in names]
    lines += ['};']
    plans={tuple(p['info'][4:16]+p['info'][17:]) for p in bindings}
    if len(plans)!=1:raise ValueError('Live CPU plan requires distinct per-layer descriptors')
    plan=next(iter(plans));cap,staging_cap=plan[10],plan[9]
    if staging_cap<=0 or staging_cap>64 or plan[11] not in (1,2):
        raise ValueError('Unsupported live CPU plan geometry')
    sizes=(16,(cap+1)*4,cap*4,cap*4,cap*8,cap*8,(cap+1)*4,staging_cap*8)
    for va,size in zip(plan[:8],sizes):
        if not (roles['plan']['va']<=va and va+size<=roles['plan']['va']+roles['plan']['bytes']):
            raise ValueError('CPU plan array outside its actual live role')
    lines += ['struct strata_live_plan_binding {mos_u64 arrays[8],sizes[8],staging,cache_base,cache_blob;mos_u32 staging_cap,cap,pcie_mode,pcie_num;};',
              'static const struct strata_live_plan_binding strata_live_plan={{'+','.join('%dULL'%n for n in plan[:8])+'},{'+','.join('%dULL'%n for n in sizes)+'},%dULL,%dULL,%dULL,%dU,%dU,%dU,%dU};' % (plan[8],plan[12],plan[13],staging_cap,cap,plan[11],plan[14])]
    return lines, dict(source=str(source), roles=roles, shape=shape, max_t=max_t, plan=plan,

        boundary='Named original CPU role intervals bound to actual fresh Tensor GPU views; no captured token, position, routing, activation or completion values admitted')
