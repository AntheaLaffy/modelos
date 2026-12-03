"""Bind one capture's Program templates with explicit driver context adoption.

Opaque bytes and patch metadata enter the Image directory, never C arrays.
Every template keeps its kind (window, draft-prompt, draft) and row count, so
the runtime chooses a Program by the rows a Step needs, not by a fixed shape.
"""
import json
from pathlib import Path
import struct

KINDS = ('window', 'window-slots', 'draft-prompt', 'draft', 'prefill')


def prepare(config, header, programs=None, state=None):
    header = Path(header)
    if config is None:
        header.write_text('#define MOS_STRATA_DRAFT_HEAD 0U\n#define MOS_STRATA_LIVE_RESIDENCY 0U\n')
        return None
    if config.get('templates') == []:
        # The activation leases windows and builds entry constants when no
        # captured Context is retained. No recording is needed for this path.
        source = dict(templates=[],
                      **(dict(context=config['context']) if 'context' in config else {}),
                      **(dict(chunk=config['chunk']) if 'chunk' in config else {}))
        header.write_text('#define MOS_STRATA_DRAFT_HEAD 0U\n#define MOS_STRATA_LIVE_RESIDENCY 0U\n')
        return dict(directory=None, producer_commit=None, templates=[], source=source,
                    live_bindings=None, source_run=None, source_pack=None,
                    context=config.get('context'), draft_head=None,
                    boundary='Registered graph with optional replay Context; no captured Programs or live bindings')
    directory = Path(config['directory'])
    m = json.loads((directory/'image.json').read_text())
    if m.get('format') != 'modelos-strata-program-templates-v1':
        raise ValueError('Unsupported Program template identity')
    payload = directory/m['payload']
    if payload.is_symlink() or payload.stat().st_size != m['payload_bytes']:
        raise ValueError('Changed Program template size')
    live = json.loads(Path(config['live_bindings']).read_text()) if config.get('live_bindings') else None
    temporary = header.with_suffix('.next')
    from kernels.capture.image.semaphores import heads, classify, topology
    plain_heads = heads(programs)
    rows, graph_sources = [], []
    # The Image holds one template per (kind, rows); a capture may record the same shape twice with
    # different routing (r7 has two 57-row and two 6-row chunk Programs). The first in capture order is
    # the one the Image keeps, so every shape stays reachable by rows.
    unique = {}
    for t in m['templates']:
        unique.setdefault((KINDS.index(t['kind']), t['rows']), t)
    templates = sorted(unique.values(), key=lambda t: (KINDS.index(t['kind']), t['rows']))
    appends, original = [], None
    profile = json.loads(Path(state).read_text()) if state is not None else {}
    if profile:
        from kernels.capture.offload.prefill_state import OriginalPrograms
        source = profile['source']
        original = OriginalPrograms(source['executable'], source['qmds'], source['banks'], source['controls'])
    try:
        with payload.open('rb') as source, temporary.open('w') as out:

            def read(at, n):
                if at < 0 or n <= 0 or n > m['payload_bytes'] - at:
                    raise ValueError('Invalid Program source extent')
                source.seek(at)
                return source.read(n)
            for index, t in enumerate(templates):
                count = t['qmds']
                if count <= 0 or t['qmd_stride'] != 392 or t['qmd_offset'] & 7 or t['rows'] <= 0:
                    raise ValueError('Invalid Program template')
                previous, counter_sizes = 0, {}
                qmd_rows = []
                for i in range(count):
                    va, *words = struct.unpack('<Q96I', read(t['qmd_offset']+i*392, 392))
                    if va <= previous or va & 255 or (words[14] >> 20) & 15 != 5:
                        raise ValueError('Invalid/unsorted Program QMD')
                    for k, low in enumerate((15, 24, 28)):
                        control = words[9+k//2] >> (16*(k % 2))
                        if control & 1:
                            span = {0: 16, 1: 4, 2: 8}.get((control >> 1) & 3)
                            address = words[low] | ((words[low+1] & 0x1ffffff) << 32)
                            if not span or not address or address & 3 or address+span > 1 << 57:
                                raise ValueError('Invalid MODEL release extent')
                            counter_sizes[address] = max(counter_sizes.get(address, 0), span)
                    previous = va
                    qmd_rows.append((va, words))
                # One fence record per enabled release address, one `fence_of` per publication: a chunk's
                # publications each release the same MODEL counter set at the same values (r7: all 8, one
                # value per address), so the value is the address's and the publication names its own.
                fences = {}
                for f in t['model_fences']:
                    prior = fences.setdefault(f['va'], dict(f))
                    if prior['value'] != f['value'] or prior['width'] != f['width']:
                        raise ValueError('MODEL fence value changes inside one template')
                if not counter_sizes or set(fences) != set(counter_sizes):
                    raise ValueError('MODEL fences differ from enabled QMD releases')
                for address, size in sorted(counter_sizes.items()):
                    f = fences[address]
                    if f['width'] not in (4, 8) or f['width'] > size or f['value'] < 0 or f['value'] >= 1 << (8*f['width']):
                        raise ValueError('Invalid observed MODEL fence payload')
                publications = [p for p in t['publications'] if p['work']]
                if not publications or len({p['channel'] for p in publications}) != 1:
                    raise ValueError('Program template needs a single explicitly bound context')
                descriptors, command_bytes = [], 0
                publication_bytes = []
                for i, p in enumerate(publications):
                    size = sum(e['bytes'] for e in p['push'])
                    if size < 20 or size & 3 or size//4 >= 1 << 21:
                        raise ValueError('Invalid native work publication size')
                    block = b''.join(read(e['source_offset'], e['bytes']) for e in p['push'])
                    h, hi, lo, value, flags = struct.unpack_from('<5I', block, len(block)-20)
                    tail = p['completion']
                    if h != 0x200426c0 or hi & ~0x1ffffff or (hi << 32 | lo) != tail['va'] or value != tail['expected'] or flags not in (0, 4) or tail['va'] & 15:
                        raise ValueError('Invalid four-word work completion')
                    descriptors.append((i, tail['va'], size, value))
                    publication_bytes.append(block)
                    command_bytes += size
                # Publication n completes when MODEL fence fence_of[n] reaches its value; the fence record
                # is per address, so the publication names the address, not a private copy of the record.
                if any(p['fence'] not in fences for p in publications):
                    raise ValueError('Each publication needs its own MODEL fence')
                order = sorted(counter_sizes)
                waits = classify(qmd_rows, publication_bytes, plain_heads) if t['kind'] in ('window', 'window-slots') else []
                if t['kind'] in ('window', 'window-slots'):
                    required = sum((((w[33] & 0x1fffff) << 32 | w[32]) << 4) in plain_heads
                                   for _, w in qmd_rows)
                    if not required or len(waits) != required:
                        raise ValueError('Every window wait must lower to a device semaphore')
                try:
                    _, ranks = topology(qmd_rows)
                    rank_order = 'dependency'
                except ValueError as error:
                    # A chunk's QMD ring is genuinely cyclic: its slots hand work round the ring, so the
                    # wave's first group waits on its last group, which waits back on the first (r7
                    # prefill-6: 0x200 -> 0x2400 -> {0x200, 0x400}). The captured order is then the
                    # engine's own issue order, and the only rank certificate the chunk has.
                    if 'Cyclic' not in str(error):
                        raise
                    ranks, rank_order = list(range(count)), 'capture'
                patch_before = 0xffffffff
                inputs = []
                calls = original.invocations(t['source']) if original is not None and (
                    t['kind'] == 'window' or t['kind'] == 'draft-prompt' and 'draft_qsa' in profile) else []
                if t['kind'] == 'draft-prompt' and 'draft_qsa' in profile:
                    pointers = [profile['draft_qsa'][k] for k in ('k','v','k_scale','v_scale','page_table')]
                    for call in calls:
                        if not any(f'{len(n)}{n}' in call['name'] for n in
                                   ('kv_append_q8_kernel','kv_append_q8_steps_kernel')):
                            continue
                        if (call['layout'][:5] != [(i,i*8,8) for i in range(5)]
                                or call['values'][:5] != pointers or not call['constants']):
                            raise ValueError('Original MTP append ABI differs from its draft cache')
                        appends.append(dict(template=index,qmd=call['qmd'],parameters=0x380,
                                            constants=call['constants'].hex()))
                if t['kind'] == 'window':
                    for role, name in enumerate(('tok', 'step', 'pos')):
                        matches = [call for call in calls if '27copy_i32_from_mapped_kernel' in call['name']
                                   and call['values'][1] == live['host_roles'][name]['va']]
                        if len(matches) != 1 or matches[0]['layout'] != [(0, 0, 8), (1, 8, 8), (2, 16, 4)] or not matches[0]['constants']:
                            raise ValueError(f"{t['source']}: missing original {name} input ABI")
                        call = matches[0]
                        inputs.append(dict(qmd=call['qmd'], role=52+role, parameter=0x388, parameters=20,
                                           constants=call['constants'].hex()))
                    if t['rows'] == 1:
                        patch_before = count
                    else:
                        # The original named Commit kernels consume the inserted
                        # acceptance record. Select their first dependency, not a
                        # pointer-shaped word in an opaque constant bank.
                        patch_before = min((call['qmd'] for call in calls
                            if any(f'{len(n)}{n}' in call['name'] for n in
                                ('gdn_conv_commit_layers_kernel', 'gdn_step_commit_layers_kernel',
                                 'append_layers', 'copy_indexed_kernel'))), key=ranks.__getitem__)
                graph_sources.append(dict(kind=KINDS.index(t['kind']), rows=t['rows'],
                    qmd_offset=t['qmd_offset'], qmds=count, patch_before=patch_before, inputs=inputs,
                    counters=[(address, 0, counter_sizes[address], 0) for address in order],
                    fences=[(0, fences[address]['value'], fences[address]['width'], 0) for address in order],
                    fence_of=[order.index(p['fence']) for p in publications],
                    waits=waits, ranks=ranks, publications=publications))
                rows.append(dict(name=t['name'], kind=t['kind'], rows=t['rows'], qmds=count, publications=len(descriptors), rank_order=rank_order,
                                 command_bytes=command_bytes, model_fences=len(t['model_fences']),
                                 direct_waits=sum(w[4] == 0 for w in waits), counter_waits=sum(w[4] == 1 for w in waits), device_waits=len(waits)))
            head = m.get('draft_head')
            if head is not None:
                if appends:
                    head = dict(head,appends=appends)
                ports = ('tokens', 'steps', 'positions', 'row', 'drafts', 'probabilities')
                out.write('#define MOS_STRATA_DRAFT_HEAD 1U\n')
            else:
                out.write('#define MOS_STRATA_DRAFT_HEAD 0U\n')
            if live is not None:
                if live.get('format') != 'modelos-strata-live-bindings-v1':
                    raise ValueError('Live routing input differs from admitted Programs')
                r = live['residency']
                if r['layers'] <= 0 or r['experts'] <= 0 or r['bytes'] != r['layers']*r['experts']*4 or not r['va'] or r['va'] & 3 or r['va']+r['bytes'] > 1 << 47:
                    raise ValueError('Invalid live residency table extent')
                out.write('#define MOS_STRATA_LIVE_RESIDENCY 1U\n')
            else:
                out.write('#define MOS_STRATA_LIVE_RESIDENCY 0U\n')
        temporary.replace(header)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(directory=str(directory), producer_commit=m['producer_commit'], templates=rows,
                source=dict(payload=str(payload), payload_bytes=m['payload_bytes'], context=m['context'], templates=graph_sources,
                            producer=config.get('producer', 'composition'),
                            **(dict(chunk=max(t['rows'] for t in graph_sources if t['kind']==4)) if any(t['kind']==4 for t in graph_sources) else {}),
                            residency=live['residency'] if live is not None else None,draft=head),
                live_bindings=dict(manifest=str(config['live_bindings']), residency=live['residency']) if live is not None else None,
                source_run=m['source_run'], source_pack=m['source_pack'], context=m['context'], draft_head=m.get('draft_head'),
                boundary='Actual Program QMDs/PBs and native tail descriptors of one capture; context/window bindings, '
                         'model inputs and execution remain caller obligations')
