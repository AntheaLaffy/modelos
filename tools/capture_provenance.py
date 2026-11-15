#!/usr/bin/env python3
"""Resolve observed graph clones to original launch arguments and module evidence.

This reads an existing production capture, not a CUDA context. Metadata remains
evidence: unknown arguments, mutations and conflicting module bindings are not
filled from another call with the same name.
"""
import argparse
import collections
import hashlib
import importlib
import json
from pathlib import Path


class Provenance:
    def __init__(self):
        self.launches = {}
        self.launch_modules = {}
        self.origins = collections.defaultdict(set)
        self.parents = collections.defaultdict(set)
        self.module_loads = collections.defaultdict(set)
        self.modules = {}
        self.module_handles = collections.defaultdict(set)
        self.function_handles = collections.defaultdict(set)
        self.function_modules = collections.defaultdict(set)
        self.bound_functions = {}
        self.aliases = collections.defaultdict(set)
        self.last_api = {}
        self.counts = collections.Counter()
        self.mutations = 0
        self.gaps = 0

    def observe(self, row):
        event = row['event']; pid = row.get('pid', 0)
        self.counts[event] += 1
        source = row.get('source', {})
        if event == 'launch':
            key = pid, row['correlation']
            self.launches[key] = row
            # Host callback order defines the binding at launch creation.
            # GPU Activity may arrive much later, after handle reuse/unload.
            self.launch_modules[key] = set(self.module_ids(pid, row['function']))
        elif event == 'callback_api':
            # CUPTI Driver=1, Runtime=2. Only a Driver launch's own exit can
            # complete its module evidence. Legacy records were Driver-only.
            if row.get('domain',1)!=1:
                return
            self.last_api[source.get('file')] = row
            launch = self.launches.get((pid, row['correlation']))
            if launch is not None:
                launch['api_interval'] = row
                loaded = self.module_loads[pid, row['correlation']]
                if len(loaded) == 1:
                    self.function_modules[pid, launch['function']].update(loaded)
                    self.launch_modules[pid, row['correlation']].update(loaded)
        elif event == 'module':
            self.modules[pid, row['module_id']] = row
            if row.get('api_correlation') and row.get('api_domain',1)==1:
                self.module_loads[pid, row['api_correlation']].add(row['module_id'])
        elif event == 'module_unload':
            module_id = row['module_id']
            handles = {handle for (process, handle), ids in self.module_handles.items()
                       if process == pid and module_id in ids}
            functions = {function for (process, function), modules in self.function_handles.items()
                         if process == pid and modules.intersection(handles)}
            functions.update(function for (process, function), ids in self.function_modules.items()
                             if process == pid and module_id in ids)
            functions.update(function for (process, function), mid in self.bound_functions.items()
                             if process == pid and mid == module_id)
            for function in functions:
                self.forget_function(pid, function)
            for handle in handles:
                self.module_handles[pid, handle].discard(module_id)
        elif event == 'module_bind':
            if row['loaded_modules'] == 1 and row.get('module_id'):
                self.module_handles[pid, row['module']].add(row['module_id'])
            else:
                self.module_handles[pid, row['module']].clear()
                for (process, function), handles in list(self.function_handles.items()):
                    if process == pid and row['module'] in handles:
                        self.forget_function(pid, function)
        elif event == 'function_bind':
            self.forget_function(pid, row['function'])
            self.function_handles[pid, row['function']].add(row['module'])
            if row.get('abi_bound') == 1 and row.get('module_id'):
                self.bound_functions[pid, row['function']] = row['module_id']
        elif event == 'kernel_function':
            kernel, function = row['kernel'], row['function']
            self.aliases[pid, kernel].add(function)
            self.aliases[pid, function].add(kernel)
            # The observer emits this immediately after callback_api while
            # holding its log mutex. Do not infer the link if adjacency fails.
            previous = self.last_api.get(source.get('file'), {})
            if (previous.get('pid') == pid and
                    previous.get('source', {}).get('line', -2) + 1 == source.get('line', -1)):
                loaded = self.module_loads[pid, previous['correlation']]
                if len(loaded) == 1:
                    self.function_modules[pid, function].update(loaded)
        elif event == 'graph_node':
            node = row.get('node', 0)
            if row['operation'] == 13 and node and row.get('node_status') == 0 and row.get('api_domain',1)==1:
                self.origins[pid, node].add(row['api_correlation'])
            elif (row['operation'] == 20 and node and row.get('original_node') and
                  row.get('node_status') == row.get('original_status') == 0):
                self.parents[pid, node].add(row['original_node'])
            elif row['operation'] in (22, 23):
                self.mutations += 1
        elif event == 'gap':
            self.gaps += 1

    def forget_function(self, pid, function):
        key = pid, function
        self.function_handles.pop(key, None)
        self.function_modules.pop(key, None)
        self.bound_functions.pop(key, None)
        for alias in self.aliases.pop(key, set()):
            self.aliases[pid, alias].discard(function)

    def module_ids(self, pid, function):
        pending, seen, result = [function], set(), set()
        while pending:
            item = pending.pop()
            if item in seen:
                continue
            seen.add(item)
            if (pid, item) in self.bound_functions:
                result.add(self.bound_functions[pid, item])
                continue
            result.update(self.function_modules[pid, item])
            for module in self.function_handles[pid, item]:
                result.update(self.module_handles[pid, module])
            pending.extend(self.aliases[pid, item] - seen)
        return sorted(result)

    def resolve(self, pid, node):
        chain, seen = [], set()
        while node:
            if node in seen:
                return dict(status='clone_cycle', chain=chain)
            seen.add(node); chain.append(node)
            parents = self.parents[pid, node]
            if len(parents) > 1:
                return dict(status='ambiguous_clone', chain=chain)
            if parents:
                node = next(iter(parents)); continue
            calls = [c for c in self.origins[pid, node] if (pid, c) in self.launches]
            if len(calls) != 1:
                return dict(status='missing_launch' if not calls else 'ambiguous_launch', chain=chain)
            launch = self.launches[pid, calls[0]]
            return dict(status='launch_observed', chain=chain, launch=launch,
                        observed_module_ids=sorted(self.launch_modules[pid, calls[0]]))
        return dict(status='missing_node', chain=chain)


def records(root):
    for path in sorted(Path(root).glob('cupti-*.jsonl')):
        pid = int(path.stem.removeprefix('cupti-'))
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                row = json.loads(line)
                row.setdefault('pid', pid)
                if row['pid'] != pid:
                    raise ValueError('PID disagrees with observer file: ' + str(path))
                row['source'] = dict(file=path.name, line=number)
                yield row


def extract(capture, anchor, grids, after_ns):
    index = Provenance(); choices = {}
    for row in records(capture):
        index.observe(row)
        if (row['event'] == 'gpu_kernel' and row.get('graph') and row['name'] == anchor and
                row['grid'][0] in grids and row['start_ns'] >= after_ns):
            grid = row['grid'][0]
            if grid not in choices or row['start_ns'] < choices[grid]['start_ns']:
                choices[grid] = row
    if set(choices) != set(grids):
        raise ValueError('Anchor geometry not observed: ' + str(set(grids) - set(choices)))
    selected = {(r['pid'], r['graph'], r['correlation']): [] for r in choices.values()}
    for row in records(capture):
        if row['event'] != 'gpu_kernel':
            continue
        key = row['pid'], row.get('graph'), row['correlation']
        if key in selected:
            selected[key].append(row)
    inventory = importlib.import_module('kernels.capture.recording.inventory')
    names = {r['name'] for rows in selected.values() for r in rows}
    entries = collections.defaultdict(list)
    for (pid, module_id), meta in index.modules.items():
        path = Path(capture) / f'module-{pid}-{module_id}.cubin'
        if not meta['saved'] or not path.is_file():
            continue
        sections, relocations = inventory.elf_sections(path)
        relevant = names.intersection(n[6:] for n in sections if n.startswith('.text.'))
        if not relevant:
            continue
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        for name in relevant:
            entries[pid, name].append(dict(module_id=module_id, file=str(path), sha256=digest,
                parameter_layout=inventory.parameter_layout(sections, name),
                elf_shared_section_bytes=sections.get('.nv.shared.' + name, {}).get('bytes', 0),
                relocations=relocations))
    counts = collections.Counter(); executions = []
    for (pid, graph, correlation), kernels in selected.items():
        kernels.sort(key=lambda r: (r['start_ns'], r['end_ns']))
        for kernel in kernels:
            resolved = index.resolve(pid, kernel['graph_node'])
            kernel['provenance'] = resolved
            launch = resolved.get('launch', {})
            observed = resolved.get('observed_module_ids', [])
            options = entries[pid, kernel['name']]
            if observed:
                options = [e for e in options if e['module_id'] in observed]
            kernel['loaded_module_candidates'] = options
            geometry = all(launch.get(k) == kernel[k] for k in ('name', 'grid', 'block', 'dynamic_shared'))
            parameters = launch.get('parameters', [])
            layout = [(p['index'], p['offset'], p['size']) for p in parameters]
            complete = bool(parameters) and all(len(p['hex']) == 2*p['size'] for p in parameters)
            exact = (resolved['status'] == 'launch_observed' and geometry and complete and
                     len(observed) == len(options) == 1 and
                     layout == [tuple(p) for p in options[0]['parameter_layout']])
            kernel['arguments_match_observed_entry'] = exact
            counts['arguments_match_observed_entry' if exact else 'unresolved'] += 1
            counts[resolved['status']] += 1
        executions.append(dict(pid=pid, graph=graph, correlation=correlation, kernels=kernels))
    return dict(boundary='Read-only observed launch/module provenance and descriptor matching. '
                'Anchor grids are not request-shape labels. Mutations/gaps remain separate '
                'qualification failures. Selected kernels only: copies, sync and the host schedule '
                'remain unqualified. No native execution, strict schedule parity or performance claim.',
                events=dict(index.counts), counts=dict(counts), mutations=index.mutations,
                gaps=index.gaps, after_ns=after_ns, executions=executions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--anchor', required=True)
    parser.add_argument('--anchor-grid', type=int, nargs='+', required=True)
    parser.add_argument('--after-ns', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = extract(args.capture, args.anchor, args.anchor_grid, args.after_ns)
    report['tool_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'executions'}, indent=2))


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
