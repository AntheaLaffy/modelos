# SPDX-License-Identifier: MIT
"""Retain original floor inputs/outputs and their observed self spread.

Reads the completed stock job and its frozen corpus inputs. No inference,
retokenization, numerical acceptance predicate or digest is introduced.
"""
import argparse
import json
from pathlib import Path


def json_lines(path):
    # JSON strings may contain literal Unicode paragraph separators. Only
    # physical newline-delimited records split this original JSONL corpus.
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def difference(expected, actual):
    count = max(len(expected), len(actual))
    mismatches = abs(len(expected) - len(actual)) + sum(a != b for a, b in zip(expected, actual))
    first = next((i for i, (a, b) in enumerate(zip(expected, actual)) if a != b), None)
    if first is None and len(expected) != len(actual):
        first = min(len(expected), len(actual))
    return dict(compared_tokens=count, token_mismatches=mismatches,
                token_mismatch_rate=mismatches / count if count else None,
                first_divergence=first)


def extract(job, model, input_paths=None):
    job = Path(job).resolve()
    config = json.loads((job / 'inputs.json').read_text())['perf']
    sources = {}
    selected_inputs = {name: (input_paths or {}).get(name) or config.get(name) for name in ('corpus', 'long_corpus')}
    for name, path in selected_inputs.items():
        if path:
            for row in json_lines(path):
                sources[(row['shape'], row['case_id'])] = row
    selected = {}
    observations = []
    for row in json_lines(job / 'closed-gates.jsonl'):
        identity = (row['shape'], row['batch'], row['case_id'])
        observation = dict(shape=row['shape'], batch=row['batch'], case_id=row['case_id'],
                           **difference(row['expected_ids'], row['actual_ids']))
        observations.append(observation)
        if identity in selected:
            continue
        source = sources[(row['shape'], row['case_id'])]
        selected[identity] = dict(case_id=row['case_id'], shape=row['shape'], batch=row['batch'],
                                  text=source['text'], input_ids=source['input_ids'],
                                  references={'sglang-stock': dict(output_ids=row['expected_ids'],
                                      output_text=row['expected_text'],
                                      original_job=str(job), definition='Original expected output of the first closed observation')})
    rows = list(selected.values())
    provenance = dict(model=model, engine='sglang-stock', original_job=str(job),
                      original_shapes=config['closed_shapes'], closed_repeats=config['closed_repeats'],
                      inputs={name: str(path) if path else None for name, path in selected_inputs.items()},
                      recorded_inputs={name: config.get(name) for name in ('corpus', 'long_corpus')},
                      boundary='Original job inputs and outputs, unchanged token arrays; comparisons report numbers, no numerical acceptance predicate')
    # A boot reference has unique case IDs. Prefer its B1 observation when the
    # same input also appears in B16; batch-specific floor JSONL keeps both.
    unique = {}
    for row in sorted(rows, key=lambda r: r['batch'] != 1):
        ref = row['references']['sglang-stock']
        unique.setdefault(row['case_id'], dict(case_id=row['case_id'], input_ids=row['input_ids'],
                          output_ids=ref['output_ids'], output_text=ref['output_text'],
                          original_shape=row['shape'], original_batch=row['batch']))
    compared = sum(r['compared_tokens'] for r in observations)
    mismatches = sum(r['token_mismatches'] for r in observations)
    spread = dict(observations=observations, compared_tokens=compared, token_mismatches=mismatches,
                  token_mismatch_rate=mismatches / compared if compared else None,
                  boundary='Expected original-worker outputs versus each actual original-worker closed repeat at its recorded shape/batch; batch effects and repeats are retained, not a same-batch determinism claim')
    return rows, dict(provenance=provenance, cases=list(unique.values())), spread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--short-input', type=Path, help='Explicit original short corpus when the frozen snapshot is unavailable')
    parser.add_argument('--long-input', type=Path, help='Explicit retained long corpus; selection is recorded, never guessed')
    args = parser.parse_args()
    rows, reference, spread = extract(args.job, args.model, dict(corpus=args.short_input, long_corpus=args.long_input))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (('reference.json', reference), ('spread.json', spread)):
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n')
    for shape, name in (('128/128', 'short.jsonl'), ('2048/128', 'long.jsonl')):
        with (args.output / name).open('w') as stream:
            for row in rows:
                if row['shape'] == shape:
                    stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(dict(cases=len(rows), unique_boot_cases=len(reference['cases']),
                          observations=len(spread['observations']), compared_tokens=spread['compared_tokens'],
                          token_mismatches=spread['token_mismatches'])))


if __name__ == '__main__':
    main()
