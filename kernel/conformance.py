#!/usr/bin/env python3
"""Report linked executable bytes and M4 symbols; never a conformance gate.

Attribution is by symbol spelling, not source ownership: ThinLTO erases object
boundaries and can inline across subsystems. Unclassified bytes stay visible.
"""
import argparse
import datetime
import hashlib
import json
import re
import subprocess
from pathlib import Path

CHECK = '__schedule pick_next_task_fair copy_process kthread_create_on_node queue_work_on __do_softirq rcu_core hrtimer_interrupt kmem_cache_alloc_noprof __alloc_pages_noprof vmap tcp_v4_rcv net_rx_action'.split()
RULES = {
    'RM': r'(?:^(?:_*(?:nv|rm|Rm|os[A-Z_]|port|k[a-z]+[A-Z]|obj|hal|gsp|rpc|gpu|memmgr|memdesc|ucode|threadState|tls|prb|ioc|cl\d|engine|subdevice|deviceCtrl|regRead|regWrite|libspdm|spdm|finn|pma|dma[A-Z]|vidmem|virtmem|sysmem|mem[A-Z]|memory[A-Z]|heap[A-Z]|libos|util[A-Z]|embeddedParam|confCompute|fbsr|vaspace|gvaspace|dispcmn|p2papi|clires|cl[A-Z]|getNbsi|dwarfParse|mmu[A-Z])))|(?:_(?:IMPL|[A-Z]{2,}[0-9]{2,})\b)',
    'tokenizer': r'^(?:w2c_|wasm|memory_(?:copy|fill|init)|Z_|mos_text_|text_dispatch|text_invoke)',
    'service': r'^(?:mos_(?!net_|nic_|role_(?:dma|memory)_)|role_(?:command|reconfigure|step_boundary|cpu_copy|net_wait)|modelos_|strata_|http_|socket_(?:read|write|close)|backend_connect|wire_|chunk$|json_response|read_all|write_all)',
    'net': r'(?:smoltcp|modelos_net)|^(?:mos_net_|mos_nic_|role_nic_|tcp|udp|ip_|ip[46]|inet|net|__net|skb|__skb|sock|sk_|__sk|eth|dev_(?:queue|hard|forward|close|open|activate|deactivate)|virtnet|virtio_net|napi|gro_|gso_|dst_|neigh|arp_|icmp|rtnl|rtnetlink|loopback)',
    'sched and tasks': r'^(?:__schedule|schedule|sched|__sched|pick_next|pick_task|enqueue_task|dequeue_task|update_(?:curr|load)|task_|__task|wake_|try_to_wake|select_task|set_task|check_preempt|resched|cpu_(?:idle|startup_entry)|do_idle|idle_|kthread|__kthread|copy_process|copy_thread|kernel_thread|fork|do_exit|exit_|release_task|put_task|alloc_task|free_task|dup_task|pid_|alloc_pid|free_pid|find_pid|signal_|send_signal)',
    'softirq/timers/RCU/workqueues': r'^(?:__do_softirq|.*softirq|.*rcu.*|.*workqueue.*|.*work_on.*|.*delayed_work.*|.*worker.*|.*timer.*|tick_|__tick|timekeeping|ktime|clocksource|clockevents|queue_work|__queue_work|flush_work|cancel_work|process_one_work|run_ksoftirqd)',
    'mm': r'(?:modelos_core.*memory)|^(?:mos_role_(?:dma|memory)_|.*kmem.*|.*slab.*|.*slub.*|.*alloc_pages.*|.*free_pages.*|.*folio.*|.*page_pool.*|.*vmalloc.*|.*vmap.*|.*vunmap.*|.*ioremap.*|.*iounmap.*|memblock|__memblock|__alloc|__free|alloc_|free_|get_free|put_page|__put_page|__get_free|page_|zone_|.*buddy.*|kmalloc|kfree|kvfree|kvmalloc|pfn_|pud_|pmd_|pte_|pgd_|map_kernel|map_pages|unmap_|__map|__unmap)',
    'fs': r'^(?:vfs_|filemap|file_|inode|dentry|d_|mnt_|path_|proc_|sysfs|kernfs|seq_|super_|shmem|ramfs)',
    'boot': r'^(?:.*_init$|.*_init[.]|init_|__init|start_kernel|startup_|x86_64_start|setup_|early_|__early|head_|boot_|smp_init|rest_init)',
}
RULES = {key: re.compile(value) for key, value in RULES.items()}


def command(*args):
    return subprocess.check_output(args, text=True)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def report(elf, system_map, label):
    sections = []
    for line in command('readelf', '-SW', str(elf)).splitlines():
        match = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+\S+\s+([0-9a-f]+)\s+\S+\s+(\S+)', line)
        if match and 'X' in match[4]:
            sections.append((match[1], int(match[2], 16), int(match[3], 16)))
    symbols, names = [], set()
    for line in command('nm', '-S', '--defined-only', str(elf)).splitlines():
        fields = line.split()
        if len(fields) in (3, 4):
            names.add(fields[-1])
        if len(fields) == 4 and fields[2].lower() in ('t', 'w'):
            symbols.append((int(fields[0], 16), int(fields[1], 16), fields[3]))
    map_names = {line.split()[-1] for line in system_map.read_text().splitlines() if len(line.split()) == 3}
    # Interval union avoids double-counting aliases and overlapping symbols.
    # Same-address aliases choose a deterministic name; disagreements are exposed.
    groups = {key: 0 for key in RULES}
    groups.update(unclassified=0, padding_or_unsized=0)
    ambiguities = []
    for section, begin, size in sections:
        end = begin + size
        entries = [(max(a, begin), min(a+s, end), n) for a, s, n in symbols if s and a < end and a+s > begin]
        events = {}
        for index, (a, b, name) in enumerate(entries):
            events.setdefault(a, []).append((index, True))
            events.setdefault(b, []).append((index, False))
        active = set()
        previous = begin
        for position in sorted(events):
            if position > previous:
                if not active:
                    group = 'padding_or_unsized'
                else:
                    choices = sorted({next((k for k, regex in RULES.items() if regex.search(entries[i][2])), 'unclassified') for i in active})
                    group = choices[0] if len(choices) == 1 else 'unclassified'
                    if len(choices) > 1:
                        ambiguities.append(dict(address=hex(previous), bytes=position-previous, groups=choices))
                groups[group] += position - previous
            for index, added in events[position]:
                if added: active.add(index)
                else: active.discard(index)
            previous = position
        groups['padding_or_unsized'] += end - previous
    checks = {}
    for name in CHECK:
        # Optimization suffixes retain an identifiable out-of-line implementation.
        matches = sorted(n for n in names | map_names if n == name or n.startswith(name + '.'))
        checks[name] = dict(status='present' if matches else 'absent: gone or inlined (LTO)', matches=matches,
                            in_elf=any(n in names for n in matches), in_system_map=any(n in map_names for n in matches))
    return dict(date=datetime.datetime.now(datetime.timezone.utc).date().isoformat(), label=label,
                vmlinux=str(elf.resolve()), system_map=str(system_map.resolve()),
                sha256=digest(elf), system_map_sha256=digest(system_map),
                method='Executable SHF_EXECINSTR section bytes, interval union of nm sized text/weak symbols; exclusive name heuristics; padding/unsized and unclassified explicit. Includes boot/init text. Not source ownership; inlining crosses groups.',
                executable_sections={n:s for n,a,s in sections}, text_bytes=sum(s for n,a,s in sections),
                classification_rules={k:r.pattern for k,r in RULES.items()}, subsystem_bytes=groups, alias_classification_conflicts=ambiguities, symbols=checks,
                symbol_sets_disagree=sorted((names ^ map_names) & set(CHECK)))


def markdown(rows):
    keys = list(rows[0]['subsystem_bytes'])
    out = ['# Kernel conformance (report only)', '',
           'Text bytes include all executable ELF sections, including init text. Subsystems use exclusive symbol-name heuristics; LTO inlining prevents exact source attribution. Aliases are counted once. Unclassified and padding/unsized bytes are explicit and totals reconcile. RM includes GSP host code, not firmware data.', '',
           'A present symbol is certain. An absent symbol means **gone or inlined under LTO**, not proof of removal. No acceptance gate is imposed.', '',
           '| Date / image | Text bytes | ' + ' | '.join(keys) + ' |',
           '|---|---:|' + '---:|'*len(keys)]
    for row in rows:
        out.append('| '+row['date']+' '+row['label']+' | '+str(row['text_bytes'])+' | '+' | '.join(str(row['subsystem_bytes'][k]) for k in keys)+' |')
    out += ['', '| Symbol | '+' | '.join(r['label'] for r in rows)+' |', '|---|'+'---|'*len(rows)]
    for name in CHECK:
        out.append('| `'+name+'` | '+' | '.join('present' if r['symbols'][name]['status']=='present' else 'gone or inlined (LTO)' for r in rows)+' |')
    out += ['', 'Image identities:', '']
    for row in rows:
        out += ['- '+row['label']+': `'+row['vmlinux']+'`; SHA-256 `'+row['sha256']+'`.']
    return '\n'.join(out)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('image', type=Path, help='Build directory containing vmlinux and System.map')
    p.add_argument('--label'); p.add_argument('--json', type=Path)
    p.add_argument('--markdown', type=Path); p.add_argument('--previous', type=Path, action='append', default=[])
    a = p.parse_args()
    row = report(a.image/'vmlinux', a.image/'System.map', a.label or str(a.image))
    if a.json: a.json.write_text(json.dumps(row, indent=2)+'\n')
    else: print(json.dumps(row, indent=2))
    if a.markdown:
        a.markdown.write_text(markdown([json.loads(path.read_text()) for path in a.previous]+[row]))

if __name__ == '__main__': main()
