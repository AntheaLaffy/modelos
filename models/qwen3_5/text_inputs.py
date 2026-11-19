# SPDX-License-Identifier: MIT
"""Bind unchanged source text to its checkpoint's original tokenizer for a control.

The HTTP floor sends text. Its corpus IDs can belong to another tokenizer;
native pretokenized controls must therefore encode that same text explicitly.
Committed corpora, expected outputs and benchmark settings are never written.
"""
import argparse
import copy
import json
from pathlib import Path

from models.qwen3_5.references import difference, json_lines


def bind(reference, corpus, encode, *, tokenizer, cases=None):
    result = copy.deepcopy(reference)
    result['cases'] = [row for row in result['cases'] if cases is None or row['case_id'] in cases]
    observations = []
    for row in result['cases']:
        source = next(item for item in corpus if item['case_id'] == row['case_id'])
        previous = row['input_ids']
        actual = encode(source['text'])
        row['input_ids'] = actual
        observations.append(dict(case_id=row['case_id'], text=source['text'],
            corpus_input_ids=previous, original_tokenizer_input_ids=actual,
            corpus_count=len(previous), actual_count=len(actual), **difference(previous,actual)))
    result['provenance'].update(diagnostic=True, input_binding=dict(tokenizer=str(tokenizer),
        method='Original checkpoint tokenizer.encode over unchanged original HTTP case text',
        cases=[{k:v for k,v in row.items() if k not in ('text','corpus_input_ids','original_tokenizer_input_ids')}
               for row in observations],
        boundary='Functional same-text input control only; original output IDs/text unchanged, original corpora/settings preserved, no timing qualification or numerical gate'))
    return result, observations


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, action='append', required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    reference,observations=bind(json.loads(args.reference.read_text()),
        [row for path in args.corpus for row in json_lines(path)], tokenizer.encode,
        tokenizer=args.tokenizer, cases=args.case)
    reference['provenance']['input_binding'].update(reference=str(args.reference.resolve()),
        corpora=[str(path.resolve()) for path in args.corpus])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'reference.json').write_text(json.dumps(reference,ensure_ascii=False,indent=2)+'\n')
    (args.output/'input-observations.json').write_text(json.dumps(observations,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(reference['provenance']['input_binding']))


if __name__=='__main__': main()
