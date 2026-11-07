"""Admit exact fresh Flash Tensor initialization sources, never live state."""
import json
from pathlib import Path
import re


def prepare(config, header):
    header = Path(header)
    if config is None:
        header.write_text('#define MOS_STRATA_DATA_BANKS 0U\n')
        return None, None
    manifest = Path(config['manifest'])
    m = json.loads(manifest.read_text())
    if (m.get('format') != 'modelos-strata-initial-sources-v1' or
            m.get('model') != 'Qwen3.8-Flash-Next IQ3_S' or
            not re.fullmatch('[0-9a-f]{40}', m.get('producer_commit', '')) or
            m.get('source_view') != 1 or m.get('initial') != 'strata-model-initial-2'):
        raise ValueError('Unsupported fresh Tensor source identity')
    raw = Path(m['raw'])
    if not raw.is_absolute():
        raw = manifest.parent / raw
    if raw.is_symlink() or raw.stat().st_size != m['raw_bytes']:
        raise ValueError('Changed fresh raw source size')
    # The immutable catalog has already translated physical file provenance
    # into this source1 view. It stays a fixed input, not another data copy.
    if not Path(m['source_catalog']).is_file() or not Path(m['source_pack']).is_file():
        raise ValueError('Missing admitted source1 inputs')
    banks, spans, aliases, seen, host_banks = [], [], [], set(), set()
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
        banks.append((size, first, len(spans)-first, alias, len(aliases)-alias))
    ordered = sorted(aliases, key=lambda a: a[1])
    if not banks or any(a[1]+a[2] > b[1] for a, b in zip(ordered, ordered[1:])):
        raise ValueError('Overlapping fresh Tensor aliases')
    if initialized != m['bytes'] or len(spans) != len(m['spans']):
        raise ValueError('Fresh source coverage differs')
    lines = ['#include "data-image.h"', f'#define MOS_STRATA_DATA_BANKS {len(banks)}U',
             f'#define MOS_STRATA_DATA_MAPS {len(aliases)}U', 'static const struct mos_data_bank strata_data_banks[]={']
    lines += ['{%dULL,%dU,%dU,%dU,%dU},' % row for row in banks]
    lines += ['};', 'static const struct mos_data_span strata_data_spans[]={']
    lines += ['{%dULL,%dULL,%dULL,%dU,0},' % row for row in spans]
    lines += ['};', 'static const struct mos_program_alias strata_data_aliases[]={']
    lines += ['{%dU,0,%dULL},' % (bank, va) for bank, va, size in aliases]
    lines += ['};', 'static const struct mos_data_source strata_data_source={strata_data_banks,strata_data_spans,strata_data_aliases,%dULL,%dULL,%dULL,%dU,%dU,%dU};' %
              (m['raw_bytes'], m['source_logical_bytes'], initialized, len(banks), len(spans), len(aliases))]
    header.write_text('\n'.join(lines)+'\n')
    return raw, dict(manifest=str(manifest), producer_commit=m['producer_commit'],
                     objects=len(banks), aliases=len(aliases), spans=len(spans), initialized_bytes=initialized,
                     backing_bytes=sum(b[0] for b in banks), raw_bytes=m['raw_bytes'], source_catalog=m['source_catalog'],
                     boundary='Fresh initial sources and exact GPU views admitted; no GPU execution or full model forward')
