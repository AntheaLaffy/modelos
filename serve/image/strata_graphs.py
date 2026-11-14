"""Bind one capture's Program templates with explicit driver context adoption.

Every template keeps its kind (window, draft-prompt, draft) and row count, so
the runtime chooses a Program by the rows a Step needs, not by a fixed shape.
"""
import json
from pathlib import Path
import struct

KINDS = ('window', 'window-slots', 'draft-prompt', 'draft')


def prepare(config, header, programs=None):
    header = Path(header)
    if config is None:
        header.write_text('#define MOS_STRATA_GRAPH_TEMPLATES 0U\n')
        return None
    directory = Path(config['directory'])
    m = json.loads((directory/'image.json').read_text())
    if m.get('format') != 'modelos-strata-program-templates-v1':
        raise ValueError('Unsupported Program template identity')
    payload = directory/m['payload']
    if payload.is_symlink() or payload.stat().st_size != m['payload_bytes']:
        raise ValueError('Changed Program template size')
    live = json.loads(Path(config['live_bindings']).read_text()) if config.get('live_bindings') else None
    temporary = header.with_suffix('.next')
    from serve.image.strata_waits import heads, classify, topology
    plain_heads = heads(programs)
    rows, table = [], []
    maximum_waits = 0
    templates = sorted(m['templates'], key=lambda t: (KINDS.index(t['kind']), t['rows']))
    try:
        with payload.open('rb') as source, temporary.open('w') as out:
            out.write('#include "graph.h"\n')
            out.write('struct strata_wait_source {mos_u32 producer,consumer,publication,mode;mos_u64 parameters;};\n')

            def read(at, n):
                if at < 0 or n <= 0 or n > m['payload_bytes'] - at:
                    raise ValueError('Invalid Program source extent')
                source.seek(at)
                return source.read(n)
            for t in templates:
                name = '%s_%d' % (t['kind'].replace('-', '_'), t['rows'])
                count = t['qmds']
                if count <= 0 or t['qmd_stride'] != 392 or t['qmd_offset'] & 7 or t['rows'] <= 0:
                    raise ValueError('Invalid Program template')
                previous, counter_sizes = 0, {}
                qmd_rows = []
                out.write(f'static const struct mos_strata_qmd_source strata_graph_{name}_qmds[]={{\n')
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
                    out.write('{%dULL,{' % va+','.join('0x%xU' % w for w in words)+'}},\n')
                out.write('};\n')
                fences = {f['va']: f for f in t['model_fences']}
                if not counter_sizes or set(fences) != set(counter_sizes) or len(fences) != len(t['model_fences']):
                    raise ValueError('MODEL fences differ from enabled QMD releases')
                out.write(f'static const struct mos_strata_counter_binding strata_graph_{name}_counters[]={{\n')
                for address, size in sorted(counter_sizes.items()):
                    f = fences[address]
                    if f['width'] not in (4, 8) or f['width'] > size or f['value'] < 0 or f['value'] >= 1 << (8*f['width']):
                        raise ValueError('Invalid observed MODEL fence payload')
                    out.write('{%dULL,0,%dU,0},\n' % (address, size))
                out.write('};\n')
                out.write(f'static const struct mos_strata_graph_fence strata_graph_{name}_fences[]={{\n')
                for address in sorted(counter_sizes):
                    out.write('{0,%dULL,%dU},\n' % (fences[address]['value'], fences[address]['width']))
                out.write('};\n')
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
                    out.write(f'static const unsigned char strata_graph_{name}_push_{i}[]={{'+','.join(str(b) for b in block)+'};\n')
                    descriptors.append((i, tail['va'], size, value))
                    publication_bytes.append(block)
                    command_bytes += size
                out.write(f'static const struct mos_strata_push_source strata_graph_{name}_publications[]={{\n')
                for i, va, size, value in descriptors:
                    out.write(f'{{strata_graph_{name}_push_{i},{va}ULL,{size}U,{value}U}},\n')
                out.write('};\nstatic const struct mos_strata_frame_source strata_graph_%s_source={strata_graph_%s_qmds,strata_graph_%s_publications,%dU,%dU};\n' % (name, name, name, count, len(descriptors)))
                # Publication n completes when MODEL fence fence_of[n] reaches its value.
                if len(t['model_fences']) != len(descriptors):
                    raise ValueError('Each publication needs its own MODEL fence')
                order = sorted(counter_sizes)
                out.write(f'static const mos_u32 strata_graph_{name}_fence_of[]={{' +
                          ','.join('%dU' % order.index(f['va']) for f in t['model_fences']) + '};\n')
                waits = classify(qmd_rows, publication_bytes, plain_heads) if t['kind'] in ('window', 'window-slots') else []
                if t['kind'] in ('window', 'window-slots'):
                    required = sum((((w[33] & 0x1fffff) << 32 | w[32]) << 4) in plain_heads
                                   for _, w in qmd_rows)
                    if not required or len(waits) != required:
                        raise ValueError('Every window wait must lower to a device semaphore')
                _, ranks = topology(qmd_rows)
                out.write(f'static const mos_u32 strata_graph_{name}_ranks[]={{' + ','.join('%dU' % r for r in ranks) + '};\n')
                out.write(f'static const struct strata_wait_source strata_graph_{name}_waits[]={{\n')
                for producer, consumer, publication, parameters, mode in waits:
                    out.write('{%dU,%dU,%dU,%dU,%dULL},\n' % (producer, consumer, publication, mode, parameters))
                out.write('};\n')
                maximum_waits = max(maximum_waits, len(waits))
                table.append('{STRATA_PROGRAM_%s,%dU,%dU,&strata_graph_%s_source,strata_graph_%s_counters,strata_graph_%s_fences,strata_graph_%s_fence_of,strata_graph_%s_waits,%dU,strata_graph_%s_ranks},' %
                             (t['kind'].replace('-', '_').upper(), t['rows'], len(counter_sizes), name, name, name, name, name, len(waits), name))
                rows.append(dict(name=t['name'], kind=t['kind'], rows=t['rows'], qmds=count, publications=len(descriptors),
                                 command_bytes=command_bytes, model_fences=len(t['model_fences']),
                                 direct_waits=sum(w[4] == 0 for w in waits), counter_waits=sum(w[4] == 1 for w in waits), device_waits=len(waits)))
            out.write('enum strata_program_kind {'+','.join('STRATA_PROGRAM_'+k.replace('-', '_').upper() for k in KINDS)+'};\n')
            out.write('struct strata_graph_template {mos_u32 kind,rows,counters;const struct mos_strata_frame_source *source;'
                      'const struct mos_strata_counter_binding *counter;const struct mos_strata_graph_fence *fence;const mos_u32 *fence_of;'
                      'const struct strata_wait_source *waits;mos_u32 wait_count;const mos_u32 *ranks;};\n')
            out.write('static const struct strata_graph_template strata_graph_templates[]={\n'+'\n'.join(table)+'\n};\n')
            ctx = m['context']
            out.write('struct strata_graph_context_binding {mos_u64 local_window,shared_window,local_bytes,valid_bytes,pool_bytes;mos_u32 local_size_hi,local_size_lo,local_count,qmd_version,spa_version,texture_version,header_limit,sampler_limit;};\n')
            out.write('static const struct strata_graph_context_binding strata_graph_context={'+','.join('%dULL' % ctx[k] for k in ('local_window', 'shared_window', 'local_bytes', 'valid_bytes', 'pool_bytes'))+','+','.join('%dU' % ctx[k] for k in ('local_size_hi', 'local_size_lo', 'local_count', 'qmd_version', 'spa_version', 'texture_version', 'header_limit', 'sampler_limit'))+'};\n')
            head = m.get('draft_head')
            if head is not None:
                ports = ('tokens', 'steps', 'positions', 'row', 'drafts', 'probabilities')
                out.write('#define MOS_STRATA_DRAFT_HEAD 1U\n#define MOS_STRATA_DRAFT_ROWS %dU\n' % head['max_rows'])
                out.write('struct strata_draft_port {mos_u64 va,bytes;};\n')
                # min_p as float32 bits: probabilities are >= 0, so their bits order as the floats do.
                out.write('struct strata_draft_head_binding {struct strata_draft_port tokens,steps,positions,row,drafts,probabilities;mos_u64 context,window;mos_u32 heads,max_rows,max_drafts,min_p_bits,hc,embedding;};\n')
                out.write('static const struct strata_draft_head_binding strata_draft_head={' +
                          ','.join('{%dULL,%dULL}' % (head[p], head['bytes'][p]) for p in ports) +
                          ',%dULL,%dULL,%dU,%dU,%dU,%dU,%dU,%dU};\n' % (head['context'], head['window'], head['heads'], head['max_rows'], head['max_drafts'],
                                                         struct.unpack('<I', struct.pack('<f', head['min_p']))[0], head['hc'], head['embedding']))
            else:
                out.write('#define MOS_STRATA_DRAFT_HEAD 0U\n')
            if live is not None:
                if live.get('format') != 'modelos-strata-live-bindings-v1':
                    raise ValueError('Live routing input differs from admitted Programs')
                r = live['residency']
                if r['layers'] <= 0 or r['experts'] <= 0 or r['bytes'] != r['layers']*r['experts']*4 or not r['va'] or r['va'] & 3 or r['va']+r['bytes'] > 1 << 47:
                    raise ValueError('Invalid live residency table extent')
                out.write('#define MOS_STRATA_LIVE_RESIDENCY 1U\n')
                out.write('struct strata_residency_binding {mos_u64 va,bytes;mos_u32 layers,experts;};\n')
                out.write('static const struct strata_residency_binding strata_live_residency={%dULL,%dULL,%dU,%dU};\n' % (r['va'], r['bytes'], r['layers'], r['experts']))
            else:
                out.write('#define MOS_STRATA_LIVE_RESIDENCY 0U\n')
            out.write('#define MOS_STRATA_GRAPH_TEMPLATES %dU\n' % len(rows))
            out.write('#define MOS_STRATA_GRAPH_PUBLICATIONS_MAX %dU\n' % max(r['publications'] for r in rows))
            out.write('#define MOS_STRATA_GRAPH_COUNTERS_MAX %dU\n' % max(r['model_fences'] for r in rows))
            out.write('#define MOS_STRATA_WAIT_MAX %dU\n' % maximum_waits)
        temporary.replace(header)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(directory=str(directory), producer_commit=m['producer_commit'], templates=rows,
                live_bindings=dict(manifest=str(config['live_bindings']), residency=live['residency']) if live is not None else None,
                source_run=m['source_run'], source_pack=m['source_pack'], context=m['context'], draft_head=m.get('draft_head'),
                boundary='Actual Program QMDs/PBs and native tail descriptors of one capture; context/window bindings, '
                         'model inputs and execution remain caller obligations')
