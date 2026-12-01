"""Named interpretation of the owner's counters, shared by perf and comparisons.

Durations are elapsed intervals, not task-clock CPU seconds. Emit is nested in
compose; busy polling, owner work and device execution overlap. Missing fields
stay null. Historical wire layouts remain readable without changing their data.
"""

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

ROUND = ('tokens', 'wall_ns', 'fill_ns', 'copy_ns', 'kernel_ns', 'cpu_ns', 'wait_ns')


def round_profiles(log):
    """Per-round rows and their sums from the serial log's ROLE_ROUND_PROFILE lines.

    Every model prints one line a round. Kernel, copy and CPU time are what the
    devices reported for the round's Programs, Moves and CPU Ops, fill is the
    disk read time of the round, wait is time CPU Ops held for a producer flag.
    Fields overlap wall_ns and each other; they are not an additive partition.
    """
    rows = []
    for line in log.splitlines():
        at = line.find('ROLE_ROUND_PROFILE ')
        if at < 0:
            continue
        fields = dict(part.split('=', 1) for part in line[at:].split()[1:] if '=' in part)
        try:
            rows.append({name: int(fields[name]) for name in ('instance',) + ROUND})
        except (KeyError, ValueError):
            continue
    return dict(rounds=rows, totals={name: sum(r[name] for r in rows) for name in ROUND})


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
