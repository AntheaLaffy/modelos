"""make_corpus.py PROMPTS OUT [REPEAT]: ModelOS scene corpus with Strata's chat-rendered input IDs.

PROMPTS is a Strata http-prompts.json; every cell's item becomes one request
(REPEAT times each), 128 output tokens, arrivals 10 s apart so requests run
one after another. The text is the decoded chat rendering; it must tokenize
back to exactly the same IDs.
"""
import json, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/workspaces/core/flash-tokenizer-r1/tokenizer.json')
manifest = json.load(open(sys.argv[1]))
repeat = int(sys.argv[3]) if len(sys.argv) > 3 else 1
rows = []
for cell in manifest['cells']:
    for item in cell:
        ids = item['input_ids'] if isinstance(item['input_ids'], list) else json.loads(item['input_ids'])
        text = tok.decode(ids, skip_special_tokens=False)
        back = tok.encode(text, add_special_tokens=False).ids
        assert back == ids, ('round trip differs', len(ids), len(back))
        for _ in range(repeat):
            n = len(rows)
            rows.append(dict(case_id='fair-%d' % n, model_id='qwen3.8-flash-next-iq3_s', input_tokens=len(ids),
                             output_tokens=128, shape='%d/128' % len(ids), text=text, references={},
                             arrival_ns=n * 10_000_000_000))
with open(sys.argv[2], 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
print(len(rows), 'requests', [r['input_tokens'] for r in rows])
