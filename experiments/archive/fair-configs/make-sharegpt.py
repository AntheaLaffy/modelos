import json,sys
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/workspaces/core/flash-tokenizer-r1/tokenizer.json')
pre='<|im_start|>user\n'; post='<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
# reference: the x86 line must tokenize to 140
x=json.loads(open('/workspaces/core/fair/flash-x86-5.jsonl').readline())
print('x86 check',len(tok.encode(x['text'],add_special_tokens=False).ids),x['input_tokens'])
cands=[]
for i,l in enumerate(open('/workspaces/datasets/traces/sharegpt-first6000.jsonl')):
    t=json.loads(l)['text']
    if len(t)<350 or len(t)>1200: continue
    # truncate at a word boundary so the rendered prompt lands in 120..160
    words=t.split(' ')
    for cut in range(len(words),20,-1):
        s=' '.join(words[:cut])
        n=len(tok.encode(pre+s+post,add_special_tokens=False).ids)
        if 120<=n<=160:
            cands.append((json.loads(l)['source_id'],n,pre+s+post));break
    if len(cands)>=12: break
print([(c[0],c[1]) for c in cands])
def line(i,c,case):
    return dict(case_id=case+'-%d'%i,model_id='qwen3.8-flash-next-iq3_s',input_tokens=c[1],output_tokens=128,shape='%d/128'%c[1],text=c[2],references={},arrival_ns=0,source_id=c[0])
five=cands[:5]; four=cands[5:9]; warm=cands[9]
with open('/workspaces/core/fair/flash-sharegpt-5.jsonl','w') as f:
    for i,c in enumerate(five): f.write(json.dumps(line(i,c,'sg5'))+'\n')
with open('/workspaces/core/fair/flash-sharegpt-c4.jsonl','w') as f:
    for i,c in enumerate(four): f.write(json.dumps(line(i,c,'sg4'))+'\n')
json.dump(dict(source_id=warm[0],tokens=warm[1],text=warm[2]),open('/workspaces/core/fair/flash-sharegpt-warmup.json','w'))
print('ok',len(five),len(four),warm[1])
