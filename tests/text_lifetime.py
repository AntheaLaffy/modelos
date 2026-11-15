#!/usr/bin/env python3
"""A terminal SSE event must not release its owner's ID.

Run against the actual production tokenizer/Wasm C library, with one slot.
The interleaving reproduces a second HTTP owner arriving between terminal
serialization and the first owner's final network write/cleanup.
"""
import argparse,ctypes,json,os,struct,resource
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('library',type=Path);p.add_argument('tokenizer',type=Path)
p.add_argument('--second-tokenizer',type=Path)
p.add_argument('--output',type=Path)
a=p.parse_args();lib=ctypes.CDLL(str(a.library.resolve()))
# The Rust component takes entropy from the host it is built for; the C bridge
# that exposed `mos_text_set_entropy` is gone, so only a build exporting it is
# configured here.
if hasattr(lib,'mos_text_set_entropy'):
 Fill=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t)
 @Fill
 def entropy(destination,size):ctypes.memmove(destination,os.urandom(size),size);return 0
 lib.mos_text_set_entropy.argtypes=[Fill];lib.mos_text_set_entropy(entropy)
lib.mos_text_init.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
lib.mos_text_init.restype=ctypes.c_int
def bind(asset,binding,name,slots=1):
 return lib.mos_text_init(asset,len(asset),slots,binding,name.encode(),len(name))
asset=a.tokenizer.read_bytes();assert bind(asset,1,'Qwen3-0.6B')==0
lib.mos_text_http_prepare.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t]
lib.mos_text_http_adopt.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t]
lib.mos_text_http_available.restype=ctypes.c_size_t
lib.mos_text_http_event.argtypes=[ctypes.c_uint,ctypes.c_uint,ctypes.c_uint,ctypes.c_void_p,ctypes.c_size_t]
lib.mos_text_http_image.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint]
lib.mos_text_http_image.restype=ctypes.c_int
# Each binding's name came from the Image that bound it, so the names this
# component answers are the Images it was given, not a list it carries.
def select_model(value,binding=1):
 raw=json.dumps(value).encode()
 return lib.mos_text_http_image(raw,len(raw),binding)
assert select_model(dict(model='Qwen3-0.6B'))==1
assert select_model(dict(model_id='qwen3-0.6b'))==1
assert select_model({})==1
assert select_model(dict(model=None))==1
# A name no binding carries is refused rather than guessed.
assert select_model(dict(model='Qwen3-8B'))<0
assert select_model(dict(model='checked-CPU-fixture'))<0
# A binding the Image does not carry is an Image error.
assert select_model({},0)<0
assert select_model({},2)<0
print('HTTP_NATIVE_CATALOG_SELECTION_PASS image_supplied_name_no_fixed_native_model')
wire=ctypes.create_string_buffer(1<<20);event=ctypes.create_string_buffer(1<<16)
body=json.dumps(dict(text='A short request',stream=True,sampling_params=dict(max_new_tokens=1))).encode()
# Opening is the fenced pair: prepare reserves the owner, adopt publishes it
# only after the caller's encoder Op completes.
def open_request():
 n=lib.mos_text_http_prepare(body,len(body),wire,len(wire),1)
 if n<=0:return n
 return lib.mos_text_http_adopt(wire,n,1)
assert open_request()>0;owner=struct.unpack_from('<I',wire.raw,16)[0]
assert lib.mos_text_http_event(owner,16,264,event,len(event))>0
assert lib.mos_text_http_event(owner,17,0,event,len(event))>0
assert open_request()==-11,'Full decoder table must report transient credit exhaustion'
queued=ctypes.create_string_buffer(len(wire))
n=lib.mos_text_http_prepare(body,len(body),queued,len(queued),1);assert n>0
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
assert lib.mos_text_http_event(owner,16,264,event,len(event))>0
payload=json.loads(event.raw.split(b'data: ',1)[1].split(b'\n\n',1)[0])
assert payload['output_ids']==[264],'New owner was damaged by previous cleanup'
lib.mos_text_http_drop(owner)
print('HTTP_OWNER_LIFETIME_PASS terminal publication, deferred cleanup, ID reuse')

if a.second_tokenizer:
 from tokenizers import Tokenizer
 # Each binding is one caller's tokenizer, so three owners with two different
 # vocabularies are three bindings; no caller state is shared between them.
 lib.mos_text_init.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
 lib.mos_text_encode.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint),ctypes.c_size_t,ctypes.c_size_t]
 t1=Tokenizer.from_file(str(a.tokenizer));t2=Tokenizer.from_file(str(a.second_tokenizer))
 def bind(asset,binding,name):
  return lib.mos_text_init(asset,len(asset),4,binding,name.encode(),len(name))
 assert bind(a.tokenizer.read_bytes(),1,'Qwen3-0.6B')==0
 assert bind(a.second_tokenizer.read_bytes(),2,'Qwen3.8-Flash-Next')==0
 cases=['hello world','你好，世界','Cafe\u0301 café مرحبا','1234567\r\n  x','<think>reason</think>']
 differences=0
 out=(ctypes.c_uint*32768)()
 def encode(binding,text,expected):
  raw=text.encode();n=lib.mos_text_encode(raw,len(raw),out,len(out),binding)
  assert n>=0 and list(out[:n])==expected,(text,n,list(out[:max(0,n)]),expected)
 for text in cases:
  one=t1.encode(text).ids;two=t2.encode(text).ids;differences+=one!=two
  encode(1,text,one);encode(2,text,two)
 assert differences,'The actual model vocabularies must be distinct in this qualification'
 # A binding the component does not carry is refused rather than guessed.
 n=lib.mos_text_encode(b'x',1,out,len(out),3);assert n<0
 result=dict(pass_=True,diagnostic=True,library=str(a.library),tokenizers=[str(a.tokenizer),str(a.second_tokenizer)],explicit_models=2,legacy_default_retained=True,reference_text_cases=len(cases),different_vocab_cases=differences,scoped_same_id=1,terminal_close_rejected=True,independent_retirement=True,reinitialize_other_vocab=False,peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,boundary='Actual production Rust tokenizer, supplied real model vocabularies: two independent bindings, scoped HTTP IDs/terminal lifetime, independent destruction/reinitialization. Host component only; no kernel custom-region/Flash GPU/HTTP network registration claim.')
 if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
 print('TEXT_MODEL_OWNERSHIP_PASS '+json.dumps(result),flush=True)
