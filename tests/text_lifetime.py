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
Fill=ctypes.CFUNCTYPE(ctypes.c_int,ctypes.c_void_p,ctypes.c_size_t)
@Fill
def entropy(destination,size):ctypes.memmove(destination,os.urandom(size),size);return 0
lib.mos_text_set_entropy.argtypes=[Fill];lib.mos_text_set_entropy(entropy)
lib.mos_text_init.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_size_t]
asset=a.tokenizer.read_bytes();assert lib.mos_text_init(asset,len(asset),1)==0
lib.mos_text_http_open.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
lib.mos_text_http_event.argtypes=[ctypes.c_uint,ctypes.c_uint,ctypes.c_uint,ctypes.c_void_p,ctypes.c_size_t]
lib.mos_text_http_image.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_char_p,ctypes.c_uint]
# The Image carries the binding; the model's name only has to agree with it.
def select_model(value,native,binding=1):
 raw=json.dumps(value).encode()
 return lib.mos_text_http_image(raw,len(raw),native.encode(),binding)
for native in ('Qwen3-0.6B','Qwen3-8B','catalog-native'):
 assert select_model(dict(model=native),native)==1
 assert select_model(dict(model_id=native.lower()),native)==1
 assert select_model({},native)==1
# The second binding is what serves the second asset; naming it on a binding
# the Image does not carry is refused rather than guessed.
assert select_model(dict(model='Qwen3.8-Flash-Next'),'Qwen3-0.6B',2)==2
assert select_model(dict(model='Qwen3.8-Flash-Next'),'Qwen3-0.6B',1)<0
assert select_model({},'Qwen3-0.6B',2)==2
assert select_model({},'Qwen3-0.6B',3)<0
assert select_model(dict(model='Qwen3-8B'),'Qwen3-0.6B')<0
print('HTTP_NATIVE_CATALOG_SELECTION_PASS image_name_and_default_binding_no_fixed_native_model')
wire=ctypes.create_string_buffer(1<<20);event=ctypes.create_string_buffer(1<<16)
body=json.dumps(dict(text='A short request',stream=True,sampling_params=dict(max_new_tokens=1))).encode()
def open_request():return lib.mos_text_http_open(body,len(body),wire,len(wire))
assert open_request()>0;owner=struct.unpack_from('<I',wire.raw,16)[0]
assert lib.mos_text_http_event(owner,16,264,event,len(event))>0
assert lib.mos_text_http_event(owner,17,0,event,len(event))>0
assert open_request()==-11,'Full decoder table must report transient credit exhaustion'
lib.mos_text_http_prepare.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
lib.mos_text_http_adopt.argtypes=[ctypes.c_void_p,ctypes.c_size_t]
lib.mos_text_http_available.restype=ctypes.c_size_t
queued=ctypes.create_string_buffer(len(wire))
n=lib.mos_text_http_prepare(body,len(body),queued,len(queued));assert n>0
prepared=queued.raw[:n]
assert lib.mos_text_http_available()==0
assert lib.mos_text_http_adopt(queued,n)==-11 and queued.raw[:n]==prepared
lib.mos_text_http_drop(owner)
assert lib.mos_text_http_available()==1
assert lib.mos_text_http_adopt(queued,n)==n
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
 resource.setrlimit(resource.RLIMIT_AS,(8<<30,8<<30))
 lib.mos_text_model_bytes.restype=ctypes.c_size_t
 size=lib.mos_text_model_bytes()
 Ptr=ctypes.c_void_p;Size=ctypes.c_size_t;UInt=ctypes.c_uint
 lib.mos_text_model_init.argtypes=[Ptr,Size,Ptr,Ptr,Size,Size]
 lib.mos_text_model_encode.argtypes=[Ptr,Ptr,Size,ctypes.POINTER(UInt),Size]
 lib.mos_text_model_http_open.argtypes=[Ptr,Ptr,Size,Ptr,Size]
 lib.mos_text_model_http_event.argtypes=[Ptr,UInt,UInt,UInt,Ptr,Size]
 lib.mos_text_model_http_drop.argtypes=[Ptr,UInt]
 lib.mos_text_model_close.argtypes=[Ptr]
 def storage():
  backing=ctypes.create_string_buffer(size+63)
  return backing,Ptr((ctypes.addressof(backing)+63)&~63)
 def activate(ptr,path,slots=1):
  raw=path.read_bytes();assert lib.mos_text_model_init(ptr,size,None,raw,len(raw),slots)==0
 def encode(ptr,text,expected):
  raw=text.encode();out=(UInt*32768)();n=lib.mos_text_model_encode(ptr,raw,len(raw),out,len(out))
  assert n>=0 and list(out[:n])==expected,(text,n,list(out[:max(0,n)]),expected)
 def request(ptr,text):
  body=json.dumps(dict(text=text,stream=True,sampling_params=dict(max_new_tokens=1))).encode()
  assert lib.mos_text_model_http_open(ptr,body,len(body),wire,len(wire))>0
  return struct.unpack_from('<I',wire.raw,16)[0]
 first_store,first=storage();second_store,second=storage();third_store,third=storage()
 raw=a.tokenizer.read_bytes();assert lib.mos_text_model_init(first,1,None,raw,len(raw),1)<0
 activate(first,a.tokenizer);activate(second,a.second_tokenizer);activate(third,a.second_tokenizer)
 t1=Tokenizer.from_file(str(a.tokenizer));t2=Tokenizer.from_file(str(a.second_tokenizer))
 cases=['hello world','你好，世界','Cafe\u0301 café مرحبا','1234567\r\n  x','<think>reason</think>']
 differences=0
 for text in cases:
  one=t1.encode(text).ids;two=t2.encode(text).ids;differences+=one!=two
  encode(first,text,one);encode(second,text,two);encode(third,text,two)
 assert differences,'The actual model vocabularies must be distinct in this qualification'
 one_id=request(first,'The first owner');two_id=request(second,'第二个 owner');three_id=request(third,'Third independent owner')
 assert one_id==two_id==three_id==1
 token1=t1.encode(' record').ids[0];token2=t2.encode(' answer').ids[0]
 for ptr,owner,token in ((first,one_id,token1),(second,two_id,token2),(third,three_id,token2)):
  assert lib.mos_text_model_http_event(ptr,owner,16,token,event,len(event))>0
  payload=json.loads(event.raw.split(b'data: ',1)[1].split(b'\n\n',1)[0]);assert payload['output_ids']==[token]
  assert lib.mos_text_model_http_event(ptr,owner,17,0,event,len(event))>0
  assert lib.mos_text_model_close(ptr)==-16,'Terminal SSE must retain its model decoder'
 lib.mos_text_model_http_drop(first,one_id);assert lib.mos_text_model_close(first)==0
 assert lib.mos_text_model_close(second)==-16
 encode(second,'你好',t2.encode('你好').ids)
 # Reusing caller metadata for the other REAL vocabulary must reset every
 # module/heap/guard/request state, while a second Flash owner remains live.
 activate(first,a.second_tokenizer);encode(first,'你好',t2.encode('你好').ids)
 assert lib.mos_text_model_close(first)==0
 lib.mos_text_model_http_drop(second,two_id);assert lib.mos_text_model_close(second)==0
 assert lib.mos_text_model_close(third)==-16
 lib.mos_text_model_http_drop(third,three_id);assert lib.mos_text_model_close(third)==0
 # Real production prepare/adopt must cover the full configured decoder table.
 activate(third,a.tokenizer,128)
 for field,values in (("text",["A short request"]*128),("input_ids",[[10,20,30]]*128)):
  body=json.dumps({field:values,"stream":True,"sampling_params":{"max_new_tokens":1}}).encode()
  n=lib.mos_text_model_http_open(third,body,len(body),wire,len(wire));assert n>0,n
  words=struct.unpack('<'+'I'*(n//4),wire.raw[:n]);assert words[3]==128
  at=4;owners=[]
  for _ in range(128):owners.append(words[at]);at+=3+words[at+1]
  assert len(set(owners))==128 and set(owners)==set(range(1,129))
  assert lib.mos_text_model_close(third)==-16
  for owner in owners:lib.mos_text_model_http_drop(third,owner)
 assert lib.mos_text_model_close(third)==0
 print('TEXT_BATCH_CAPACITY_PASS text_and_input_ids=128 distinct_decoder_owners=128 fenced_drop_reuse=1')
 # Default legacy owner/encoder remains valid after all explicit owners close.
 output=(UInt*128)();text=b'hello world';n=lib.mos_text_encode(text,len(text),output,len(output))
 assert n>=0 and list(output[:n])==t1.encode(text.decode()).ids
 result=dict(pass_=True,diagnostic=True,library=str(a.library),tokenizers=[str(a.tokenizer),str(a.second_tokenizer)],explicit_models=3,legacy_default_retained=True,reference_text_cases=len(cases),different_vocab_cases=differences,scoped_same_id=1,terminal_close_rejected=True,independent_retirement=True,reinitialize_other_vocab=True,peak_host_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,boundary='Actual production C/AOT-Wasm algorithm, supplied real model vocabularies: three independent caller-owned model states plus default, scoped HTTP IDs/terminal lifetime, independent destruction/reinitialization. Host component only; no kernel custom-region/Flash GPU/HTTP network registration claim.')
 if a.output:a.output.write_text(json.dumps(result,indent=2)+'\n')
 print('TEXT_MODEL_OWNERSHIP_PASS '+json.dumps(result),flush=True)
