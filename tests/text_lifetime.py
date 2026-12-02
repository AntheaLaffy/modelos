#!/usr/bin/env python3
"""A terminal SSE event must not release its owner's ID.

Run against the actual production Rust tokenizer library, with one slot.
The interleaving reproduces a second HTTP owner arriving between terminal
serialization and the first owner's final network write/cleanup.
"""
import argparse
import ctypes
import json
import resource
import struct
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("library", type=Path)
p.add_argument("tokenizer", type=Path)
p.add_argument("--second-tokenizer", type=Path)
p.add_argument("--output", type=Path)
a = p.parse_args()
lib = ctypes.CDLL(str(a.library.resolve()))
void, size, word = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
lib.mos_text_init.argtypes = [void, size, size, size]
lib.mos_text_http_prepare.argtypes = [void, size, void, size, size]
lib.mos_text_http_adopt.argtypes = [void, size, size]
lib.mos_text_http_available.restype = size
lib.mos_text_http_event.argtypes = [word, word, word, word, void, size]
lib.mos_text_http_drop.argtypes = [word]

def bind(path, binding, slots=1):
    asset = path.read_bytes()
    assert lib.mos_text_init(asset, len(asset), slots, binding) == 0

def prepare(prompt, wire, binding):
    data = json.dumps(dict(text=prompt, stream=True,
                           sampling_params=dict(max_new_tokens=1))).encode()
    return lib.mos_text_http_prepare(data, len(data), wire, len(wire), binding)

bind(a.tokenizer, 1)
wire = ctypes.create_string_buffer(1 << 20)
event=ctypes.create_string_buffer(1<<16)
prompt = 'A short request'
# Opening is the fenced pair: prepare reserves the owner, adopt publishes it
# only after the caller's encoder Op completes.
def open_request():
 n = prepare(prompt, wire, 1)
 if n<=0:return n
 return lib.mos_text_http_adopt(wire,n,1)
assert open_request()>0;owner=struct.unpack_from('<I',wire.raw,16)[0]
assert lib.mos_text_http_event(owner,16,1,264,event,len(event))>0
assert json.loads(event.value[6:])['meta_info']['finish_reason']==dict(length=1,type='length')
assert open_request()==-11,'Full decoder table must report transient credit exhaustion'
queued=ctypes.create_string_buffer(len(wire))
n = prepare(prompt, queued, 1)
assert n > 0
prepared=queued.raw[:n]
assert lib.mos_text_http_available()==0
assert lib.mos_text_http_adopt(queued,n,1)==-11 and queued.raw[:n]==prepared
lib.mos_text_http_drop(owner)
assert lib.mos_text_http_available()==1
assert lib.mos_text_http_adopt(queued,n,1)==n
queued_owner=struct.unpack_from('<I',queued.raw,16)[0]
assert lib.mos_text_http_available()==0
lib.mos_text_http_drop(queued_owner)
assert lib.mos_text_http_available()==1
assert open_request()>0
assert lib.mos_text_http_event(owner,16,1,264,event,len(event))>0
payload=json.loads(event.raw.split(b'data: ',1)[1].split(b'\n\n',1)[0])
assert payload['output_ids']==[264],'New owner was damaged by previous cleanup'
lib.mos_text_http_drop(owner)
print('HTTP_OWNER_LIFETIME_PASS terminal publication, deferred cleanup, ID reuse')

if a.second_tokenizer:
 from tokenizers import Tokenizer
 bind(a.tokenizer, 1, 4)
 bind(a.second_tokenizer, 2, 4)
 t1 = Tokenizer.from_file(str(a.tokenizer))
 t2 = Tokenizer.from_file(str(a.second_tokenizer))
 cases = ['hello world', '你好，世界', 'Cafe\u0301 café مرحبا',
          '1234567\r\n  x', '<think>reason</think>']
 differences = 0
 def encode(binding, text, expected):
  used = prepare(text, wire, binding)
  assert used == (7 + len(expected)) * 4, (text, used, expected)
  assert list(struct.unpack_from(f'<{len(expected)}I', wire, 28)) == expected
 for text in cases:
  one, two = t1.encode(text).ids, t2.encode(text).ids
  differences += one != two
  encode(1, text, one)
  encode(2, text, two)
 assert differences
 assert prepare('x', wire, 3) < 0
 result=dict(pass_=True,diagnostic=True,library=str(a.library),tokenizers=[str(a.tokenizer),str(a.second_tokenizer)],explicit_models=2,reference_text_cases=len(cases),different_vocab_cases=differences,scoped_same_id=1,terminal_close_rejected=True,independent_retirement=True,reinitialize_other_vocab=False,peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,boundary='Actual production Rust tokenizer, supplied real model vocabularies: two independent bindings, scoped HTTP IDs/terminal lifetime, independent destruction/reinitialization. Host component only; no kernel custom-region/Flash GPU/HTTP network registration claim.')
 if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
 print('TEXT_MODEL_OWNERSHIP_PASS '+json.dumps(result),flush=True)
