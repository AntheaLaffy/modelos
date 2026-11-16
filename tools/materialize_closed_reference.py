"""Reuse completed production-worker observations for a native closed corpus.

No worker is started. Selection is the first complete observation in file order;
expected_* fields are deliberately ignored. Original job data is never modified.
"""
import argparse
import copy
import json
from pathlib import Path


def read_jsonl(path):
    # JSON strings may contain literal U+0085/U+2028/U+2029. Only LF delimits
    # records; str.splitlines() would split valid prompt text at those points.
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def record(path):
    """Name the file and its size. A reader re-reads the path itself
    (operator quote 140: no digests of anything are kept)."""
    path = Path(path)
    return {'path': str(path), 'bytes': path.stat().st_size}


def selected_cases(scene):
    pools = {}
    for key in ('corpus', 'long_corpus'):
        if scene.get(key):
            for case in read_jsonl(scene[key]):
                pools.setdefault(case['shape'], []).append(case)
    selected = {}
    for shape, batch in scene['closed_shapes']:
        group = [c for c in pools.get(shape, []) if c.get('batch', batch) == batch][:batch]
        if len(group) != batch:
            raise ValueError('Incomplete input prefix: ' + shape)
        for case in group:
            key = (shape, case['case_id'])
            if key in selected and selected[key] != case:
                raise ValueError('Conflicting case identity')
            selected[key] = case
    return selected


def materialize(scene, job_dir, checkpoint):
    job_dir, checkpoint = Path(job_dir), Path(checkpoint)
    job = json.loads((job_dir / 'job.json').read_text())
    done = json.loads((job_dir / 'done.json').read_text())
    engine = scene['reference_engine']
    if done.get('pass_') is not True or job.get('engine') != engine:
        raise ValueError('Reference requires a passing matching production worker')
    if engine not in ('sglang-stock', 'vllm'):
        raise ValueError('Reference requires an original SGLang or vLLM worker')
    config = json.loads((checkpoint / 'config.json').read_text())
    if any(config.get(k) != v for k, v in scene['expected_model']['configuration'].items()):
        raise ValueError('Checkpoint dimensions differ')
    # The actual server log, rather than a scene description, identifies the worker.
    log_path = job_dir / 'guest/eval-boot.log'
    with log_path.open() as stream:
        lines = list(stream)
    if engine == 'vllm':
        # Stock vLLM records its API-server arguments and actual engine
        # configuration separately. Require BOTH, never a scene description
        # or an arbitrary mention of the model directory in a guest log.
        api = "'model': " + repr(str(checkpoint))
        actual = 'model=' + repr(str(checkpoint)) + ','
        witnessed = (any('non-default args:' in line and api in line for line in lines)
            and any('Initializing a V1 LLM engine' in line and actual in line for line in lines))
    else:
        model_field = "'model_path': " + repr(str(checkpoint))
        witnessed = any(model_field in line for line in lines)
    if not witnessed:
        raise ValueError('Actual worker checkpoint not witnessed')
    producer = {}
    sources = []
    for key in ('corpus', 'long_corpus'):
        if not job.get(key):
            continue
        path = Path(job[key])
        frozen = path.exists()
        if not frozen:
            matches = [a['source'] for a in job.get('artifacts', [])
                       if a.get('path') == str(path) and a.get('source')]
            if len(matches) != 1:
                raise ValueError('No retained producer input')
            path = Path(matches[0])
        sources.append(dict(record(path), frozen_submission=frozen))
        for case in read_jsonl(path):
            producer[(case['shape'], case['case_id'])] = case
    gates_path = job_dir / 'closed-gates.jsonl'
    observations = {}
    for index, row in enumerate(read_jsonl(gates_path)):
        ids, text = row.get('actual_ids'), row.get('actual_text')
        count = int(row['shape'].split('/')[1])
        if (isinstance(ids, list) and len(ids) == count
                and all(type(x) is int and x >= 0 for x in ids)
                and isinstance(text, str)):
            observations.setdefault((row['shape'], row['case_id']), (index, ids, text))
    output = []
    for key, case in selected_cases(scene).items():
        source = producer.get(key)
        if source is None or any(source.get(k) != case.get(k)
                                 for k in ('case_id', 'shape', 'text', 'input_ids')):
            raise ValueError('Producer input differs: ' + str(key))
        if key not in observations:
            raise ValueError('No complete actual output: ' + str(key))
        index, ids, text = observations[key]
        case = copy.deepcopy(case)
        case.setdefault('references', {})[engine] = {
            'output_ids': ids, 'output_text': text,
            'provenance': {'job': str(job_dir), 'closed_gate_record': index,
                           'selection': 'first complete actual observation; report-only'}}
        output.append(case)
    return output, {'job': str(job_dir), 'checkpoint': str(checkpoint),
                    'checkpoint_config': record(checkpoint / 'config.json'),
                    'done': record(job_dir / 'done.json'),
                    'closed_gates': record(gates_path), 'producer_inputs': sources,
                    'guest_log': record(log_path), 'worker_engine': engine,
                    'cases': len(output), 'gpu_job_started': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cases, receipt = materialize(json.loads(Path(args.scene).read_text()), args.job, args.checkpoint)
    payload = ''.join(json.dumps(c, ensure_ascii=False, separators=(',', ':')) + '\n' for c in cases)
    # Exclusive creation preserves any existing measurement or materialization.
    with Path(args.output).open('x') as stream:
        stream.write(payload)
    receipt['output'] = record(args.output)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
