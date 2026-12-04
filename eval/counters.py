"""Named interpretation of the owner's counters, shared by perf and comparisons.

Durations are elapsed intervals, not task-clock CPU seconds. Emit is nested in
compose; busy polling, owner work and device execution overlap. Missing fields
stay null. Historical wire layouts remain readable without changing their data.
"""
import json
import re

STAGES = ('submit', 'copy', 'map', 'fence', 'ready')
LIFECYCLE_BOUNDARY = ('Guest-clock owner start through Ready/Retained; submit is CPU post time, '
    'copy is summed data Op occupancy, map is summed MMU Op wall time including fences, '
    'fence is the overlapping invalidate-to-completion subset, ready is publication bookkeeping. '
    'Parallel Ops and these intervals overlap; they are not an additive partition. initial marks first activation.')


def stages(job, requests=True, offset=0):
    """Join explicit owner/client identities; missing observations remain null."""
    log = job/'guest/eval-boot.log'
    samples, admitted, live = [], {}, {}
    for match in re.finditer(r'ROLE_(LIFECYCLE|REQUEST_ADMITTED|REQUEST_STARTED|REQUEST_OUTPUT) ([^\r\n]+)',
                             log.read_bytes()[offset:].decode(errors='replace') if log.is_file() else ''):
        kind = match[1]
        row = {k: int(v, 16) for k, v in re.findall(r'(\w+)=([0-9a-f]+)', match[2])}
        if kind == 'LIFECYCLE':
            action = 'park' if row['park'] else 'wake'
            row[action+'_profile'] = {action+'_'+s+'_ns': row[s+'_ns'] for s in STAGES}
            row[action+'_profile'][action+'_ns'] = row['end_ns']-row['start_ns']
            samples.append(row)
        else:
            key = (row['session'], row['request'])
            if kind == 'REQUEST_ADMITTED':
                live[key] = row
                if row.get('trace_id'): admitted[row['trace_id']] = row
            elif key in live:
                if kind == 'REQUEST_STARTED': live[key].update(row)
                elif row['sequence'] == 1: live[key]['first_ns'] = row['now_ns']
                if kind == 'REQUEST_OUTPUT': live[key].update(last_ns=row['now_ns'], last_sequence=row['sequence'])
    wakes, breakdown = {}, []
    for sample in sorted(samples, key=lambda s: s['start_ns']):
        if not sample['park']: wakes.setdefault(sample['instance'], []).append(sample)
    for path in sorted(job.glob('*observed.jsonl')) if requests else ():
        for raw in path.read_text().split('\n'):
            if not raw.strip(): continue
            source = json.loads(raw)
            owner = admitted.get(source.get('trace_id'), {})
            row = dict(case_id=source['case_id'], request_index=source.get('request_index'),
                source=str(path), trace_id=source.get('trace_id'), instance=owner.get('instance'), cached_input_tokens=owner.get('cached_input_tokens'),
                **dict.fromkeys(('queue_ns', 'activation_ns', 'prefill_ns', 'decode_ns')))
            start, first, last = (owner.get(k) for k in ('start_ns', 'first_ns', 'last_ns'))
            if start is not None:
                cursor = owner['received_ns']; active = 0
                for sample in wakes.get(owner['instance'], []):
                    begin, end = max(cursor, sample['start_ns']), min(start, sample['end_ns'])
                    if end > begin: active += end-begin; cursor = end
                row.update(queue_ns=start-owner['received_ns']-active, activation_ns=active)
                if first is not None: row['prefill_ns'] = first-start
            if first is not None and last is not None and source.get('complete') and owner.get('last_sequence') == source.get('output_tokens'):
                row['decode_ns'] = last-first
            breakdown.append(row)
    return dict(activation=dict(samples=[s for s in samples if not s['park']],
        parks=[s for s in samples if s['park']], boundary=LIFECYCLE_BOUNDARY), request_breakdown=breakdown,
        request_phase_boundary='Guest parsed head to first submit, minus overlapping activation of the same Instance; prefill is first submit to first output, decode first to last output. Client transport and response drain are separate.')

OWNER = ('core_poll', 'core_post', 'text_poll', 'network_poll', 'send', 'event',
         'receive', 'flush', 'active_loop', 'idle_wait')
NATIVE = ('step_elapsed_ns', 'steps', 'metadata_ns', 'compose_ns', 'emit_ns', 'submit_ns',
          'poll_ns', 'move_ns', 'move_bytes', 'kernels', 'dma_bytes', 'acquires',
          'device_intervals', 'device_ns', 'invalid_device_intervals')

# os/platform/profile.h is the common producer wire contract.
FIELDS = ('steps', 'step_elapsed_ns', 'metadata_ns', 'compose_ns', 'emit_ns',
          'submit_ns', 'poll_ns', 'move_ns', 'move_bytes', 'kernels', 'dma_bytes',
          'acquires', 'device_intervals', 'device_ns', 'invalid_device_intervals',
          'prefill_device_ns', 'decode_device_ns', 'input_copy_ns', 'output_copy_ns',
          'index_copy_bytes', 'reused_input_bytes', 'copy_ranges',
          'prefill_steps', 'decode_steps', 'router_wait_ns', 'expert_input_ns',
          'expert_cpu_ns', 'ple_ns', 'commit_ns', 'policy_ns',
          'prefill_step_ns', 'decode_step_ns',
          'parks', 'wakes', 'park_ns', 'wake_ns', 'park_bytes', 'wake_bytes', 'park_submit_ns', 'park_copy_ns', 'park_map_ns', 'park_fence_ns', 'park_ready_ns', 'wake_submit_ns', 'wake_copy_ns', 'wake_map_ns', 'wake_fence_ns', 'wake_ready_ns',
          'routed_expert_rows_total', 'cpu_expert_rows_total')

def decode(stats):
    """Read the actual wire version; never invent an additive time partition."""
    raw = stats.get('engine_profile', [])
    version = raw[0] if raw else None
    engine = dict.fromkeys(FIELDS)
    engine.update(step_elapsed_ns=None, input_copy_ns=None, output_copy_ns=None,
                  prefill_device_ns=None, decode_device_ns=None)
    value = lambda i: raw[i] if i < len(raw) else None
    scope = None
    if version in (8, 9, 10, 11):
        engine = {name: value(i) if raw[1] & (1 << i) else None
                  for i, name in enumerate(FIELDS, 2)}
        scope = 'prefill and decode'
    elif version in (6, 7):
        engine.update(zip(NATIVE, raw[1:]))
        scope = 'prefill and decode' if version == 7 else 'decode only'
    elif version in (3, 4):
        engine.update(steps=value(1) + value(2),
                      step_elapsed_ns=value(3) + value(4),
                      input_copy_ns=value(5), output_copy_ns=value(6),
                      submit_ns=value(7), device_ns=value(8),
                      device_intervals=value(9), prefill_steps=value(1), decode_steps=value(2),
                      prefill_device_ns=value(14),
                      decode_device_ns=value(15))
        if version == 4:
            engine['index_copy_bytes'] = value(10)
            engine['reused_input_bytes'] = value(11)
            engine['copy_ranges'] = value(12)
        scope = 'prefill and decode'
    return dict(wire_version=version, scope=scope, engine=engine,
                owner_ns=dict(zip(OWNER, stats.get('owner_ns', []))),
                text_handoff=dict(zip(('calls', 'dispatch_ns', 'service_ns',
                                       'return_ns', 'role_change_ns'),
                                      stats.get('text_profile', [])[:5])) if stats.get('text_profile_available', True) else None,
                boundary='elapsed counters; emit nested in compose; poll/owner/device overlap; device includes fences and copies; not additive CPU seconds')


def decode_instances(before, after):
    """Keep scoped wires and difference existing lifetime routes over traffic."""
    starts = {row['instance']: decode(row)['engine'] for row in before}
    result = []
    for row in after:
        counters = decode(dict(row, text_profile_available=False))
        start = starts.get(row['instance'], {})
        totals = counters['engine']
        deltas = [totals.get(key) - start[key]
                  if totals.get(key) is not None and start.get(key) is not None else None
                  for key in ('routed_expert_rows_total', 'cpu_expert_rows_total')]
        routed, cpu = deltas
        resident = routed - cpu if routed is not None and cpu is not None else None
        routes = dict(routed_rows=routed, cpu_rows=cpu, resident_gpu_rows=resident,
                      resident_gpu_fraction=resident / routed if routed and resident is not None else None,
                      cpu_fraction=cpu / routed if routed and cpu is not None else None,
                      boundary='Scene snapshot difference of existing target-model Expert row routes, including prompt chunks; resident-GPU versus CPU dispatch, not unique Experts, bytes, disk hits or draft-head compute')
        result.append(dict(row, counters=counters, expert_routes=routes,
                           boundary='Existing Instance engine counters; owner and text counters remain global, not assigned to a Model'))
    return result
