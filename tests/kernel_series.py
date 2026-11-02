#!/usr/bin/env python3
"""Reconstruct the pinned fork by applying its real commits to pristine Linux."""
import hashlib
import json
from pathlib import Path
import subprocess as sp

def recorded_tree(paths, patch_hashes):
    for evidence in paths:
        if not evidence.exists():
            continue
        measured = json.loads(evidence.read_text())
        rows = measured.get('series', [])
        if 'core' in measured:
            core = measured['core']
            rows = [core] if isinstance(core.get('patches'), list) else [dict(
                patches=[{'sha256': value} for _, value in sorted(core.get('patch_sha256', core.get('patch_hashes', {})).items())],
                result_tree=core['tree'])]
        for row in rows:
            if [p['sha256'] for p in row['patches']] == patch_hashes:
                return row['result_tree'], str(evidence)
    return None, None


base = '2ff600d29ee478d0a8d46ef8a58afb5e038fe692'  # v6.18.57
repo = Path('/workspaces/repository')
source = Path('/workspaces/src/linux-series')
pin = dict(line.split('=', 1) for line in (repo/'kernel/sources.env').read_text().splitlines()
           if line and not line.startswith('#'))
target = pin['LINUX_COMMIT']
sp.run(['git', 'clone', '--local', '--no-checkout', '/workspaces/src/linux', str(source)], check=True)

def git(*args):
    return sp.check_output(['git', '-C', str(source), *args], text=True).strip()

# A shallow cache can hide deletion commits. Deepen only this disposable clone.
while sp.call(['git', '-C', str(source), 'merge-base', '--is-ancestor', base, target]):
    frontier = (source/'.git/shallow').read_text() if (source/'.git/shallow').exists() else ''
    sp.run(['git', '-C', str(source), 'fetch', '--deepen=32', pin['LINUX_URL'], pin['LINUX_BRANCH']], check=True)
    after = (source/'.git/shallow').read_text() if (source/'.git/shallow').exists() else ''
    if after == frontier and sp.call(['git', '-C', str(source), 'merge-base', '--is-ancestor', base, target]):
        raise RuntimeError('Fork history cannot establish pinned v6.18.57 ancestry')
assert git('rev-parse', 'v6.18.57^{commit}') == base
sp.run(['git', '-C', str(source), 'checkout', '--detach', target], check=True)
patches = source.parent/'linux-series-patches'
exporter = source/'tools/modelos/export-trim-series.sh'
canonical = exporter.exists()
if canonical:
    # Reuse the trim owner's versioned exporter, including its ancestry checks.
    sp.run(['bash', str(exporter), str(patches)], check=True)
    series = [line.split()[1] for line in (source/'tools/modelos/trim-series').read_text().splitlines()
              if line.startswith('core ')]
    names = (patches/'series').read_text().splitlines()
    assert len(names) == len(series)
else:
    series = git('rev-list', '--reverse', f'{base}..{target}').splitlines()
    patches.mkdir()
sp.run(['git', '-C', str(source), 'checkout', '--detach', base], check=True)
assert not git('status', '--porcelain')
assert series, 'No deletion/integration series found'
records = []
previous = base
for index, commit in enumerate(series):
    if canonical:
        path = patches/names[index]
        patch = path.read_bytes()
    else:
        assert git('show', '-s', '--format=%P', commit) == previous, 'Nonlinear source series needs owner review'
        patch = sp.check_output(['git', '-C', str(source), 'show', '--format=', '--binary', '--full-index', commit])
        path = patches/f'{index+1:04d}-{commit}.patch'
        path.write_bytes(patch)
    sp.run(['git', '-C', str(source), 'apply', '--index', '--whitespace=nowarn', str(path)], check=True)
    records.append(dict(commit=commit, subject=git('show', '-s', '--format=%s', commit),
                        patch_sha256=hashlib.sha256(patch).hexdigest()))
    previous = commit
tree = git('write-tree')
expected = reference = None
if canonical:
    expected, reference = recorded_tree(
        [repo/'docs/kernel-trim/notifications/series-application.json',
         repo/'docs/kernel-trim/genl/series-application.json',
         repo/'docs/kernel-trim/dispatch/series-application.json',
         repo/'docs/kernel-trim/controls/series-application.json',
         repo/'docs/kernel-trim/events/series-application.json',
         repo/'docs/kernel-trim/format/series-application.json',
         repo/'docs/kernel-trim/net/final-series-application.json',
         repo/'docs/kernel-trim/continuation/series-application.json'],
        [r['patch_sha256'] for r in records])
    if expected is not None:
        assert tree == expected, 'Source-only tree differs from trim application evidence'
    # The existing builder accepts tracked source changes at the fork pin.
    # Move only this disposable detached HEAD; preserve the applied index and
    # worktree exactly. The source-only tree deliberately excludes L1 payloads
    # and fork documentation, and is recorded separately from the producer pin.
    sp.run(['git', '-C', str(source), 'update-ref', 'HEAD', target, base], check=True)
    assert git('write-tree') == tree
else:
    expected = git('rev-parse', target+'^{tree}')
    assert tree == expected, 'Reconstructed source differs from pinned fork'
    sp.run(['git', '-C', str(source), 'checkout', '--detach', target], check=True)
    assert not git('status', '--porcelain')
out = repo/'docs/test-results/evidence/kernel-series.json'
out.write_text(json.dumps(dict(base=base, fork=pin['LINUX_URL'], branch=pin['LINUX_BRANCH'],
                              target=target, reconstructed_tree=tree, series=records,
                              mode='canonical source-only export' if canonical else 'historical complete fork series',
                              expected_tree=expected, expected_tree_record=reference, builder_reference_head=git('rev-parse', 'HEAD'),
                              source_worktree_differs_from_full_fork=canonical,
                              pass_criterion='Canonical patches apply to pristine base; recorded source tree verified when available; build/static/KVM checks follow',
                              source=str(source), **{'pass': True}), indent=2)+'\n')
print('KERNEL_SERIES_RECONSTRUCTED', len(series), tree)
