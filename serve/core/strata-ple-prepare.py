#!/usr/bin/env python3
"""Admit the existing IQ4_NL PLE table; compare production decoding to the capture.

Reads only the GGUF header and this window's cold rows. No table/model copy.
"""
import argparse,bisect,importlib.util,io,json,os,struct,subprocess,sys,zlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
code=Path(__file__).resolve().parent;base=Path('/workspaces/build/core-strata');source=base/'source';out=a.out
assert out.resolve().is_relative_to(base)
model_path=Path('/workspaces/models/strata-resident/iq3_s/model-config.json');model=json.loads(model_path.read_text())
disk=Path('/var/tmp/modelos-disk-tier')/Path(model['disk']).name;name='/'+model['paths']['ple'];extents=out/'ple-extents.json'
subprocess.run(['python3',str(code/'strata-extents.py'),'--disk',str(disk),'--model-config',str(model_path),'--file',name,'--out',str(extents)],check=True)
file=json.loads(extents.read_text())['files'][name];starts=[e['offset'] for e in file['extents']]
def read(disk,offset,size):
 assert 0<=offset<=file['bytes'] and size<=file['bytes']-offset
 result=bytearray();at=bisect.bisect_right(starts,offset)-1
 while size:
  e=file['extents'][at];n=min(size,e['offset']+e['bytes']-offset);assert n>0
  data=bytes(n) if e['sector']==(1<<64)-1 else os.pread(disk.fileno(),n,e['sector']*512+offset-e['offset'])
  assert len(data)==n;result.extend(data);size-=n;offset+=n;at+=1
 return bytes(result)
sys.path.insert(0,str(source/'tools'));import gguf_reader
spec=importlib.util.spec_from_file_location('reader',code/'strata-image-reader.py');reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
image=json.loads((a.run/'capture/image.json').read_text());window=image['windows'][0];info=window['info'];assert info[1:6]==[8,1,0,48,0]
subprocess.run(['g++','-std=c++20','-O2','-no-pie','-I'+str(code),str(code/'strata-ple-control.cpp'),str(base/'cpu-ple/ple.o'),'-o',str(out/'ple-control')],check=True)
temporary=[out/n for n in ('ple-input.bin','ple-rows.bin','ple-raw.bin','ple-floats.bin')]
try:
 with disk.open('rb',buffering=0) as drive,reader.ImageReader(a.run,window['checkpoint']) as pre:
  # Use the production GGUF parser on a bounded virtual file header.
  parsed=object.__new__(gguf_reader.GGUFFile);parsed.path=Path(name);parsed.metadata={};parsed.tensors=[];parsed.version=0;parsed.alignment=32
  parsed._parse(io.BytesIO(read(drive,0,4096)))
  assert len(parsed.tensors)==1;table=parsed.tensors[0]
  assert table.name=='per_layer_token_embd.weight' and table.type_name=='IQ4_NL' and table.shape==[160,320001536]
  offset=parsed._data_start+table.offset;assert table.expected_bytes()==file['bytes']-offset
  expected=pre.cpu(info[15],8*2560*4);tokens=pre.cpu(info[16],8*4);ta,to=pre.binding(info[16],32);pa,po=pre.binding(info[15],len(expected))
  temporary[0].write_bytes(tokens)
  subprocess.run([str(out/'ple-control'),'rows',str(temporary[0]),str(temporary[1])],check=True)
  rows=struct.unpack('<128I',temporary[1].read_bytes());assert all(r<table.shape[1] for r in rows)
  with temporary[2].open('wb') as raw:
   for row in rows:raw.write(read(drive,offset+row*90,90))
  subprocess.run([str(out/'ple-control'),'decode',str(temporary[2]),str(temporary[3])],check=True)
  assert temporary[3].read_bytes()==expected,'same-object production PLE differs from source capture'
  crc=zlib.crc32(expected)
  lines=['static const struct mos_strata_extent strata_ple_extents[]={']
  lines+=['{%dULL,%dULL,%dULL},'%(e['offset'],e['sector'],e['bytes']) for e in file['extents']]
  lines+=['};',f'static const struct mos_strata_file strata_ple_file={{{file["bytes"]}ULL,strata_ple_extents,ARRAY_SIZE(strata_ple_extents)}};',
   f'#define STRATA_PLE_TABLE_OFFSET {offset}ULL',f'#define STRATA_PLE_TABLE_ROWS {table.shape[1]}ULL',f'#define STRATA_PLE_CRC {crc}U',
   f'#define STRATA_PLE_TOKENS_ALLOCATION {ta}',f'#define STRATA_PLE_TOKENS_OFFSET {to}ULL',
   f'#define STRATA_PLE_OUTPUT_ALLOCATION {pa}',f'#define STRATA_PLE_OUTPUT_OFFSET {po}ULL']
  (out/'strata-ple-data.h').write_text('\n'.join(lines)+'\n')
  (out/'ple-component.json').write_text(json.dumps(dict(rows=len(rows),distinct_rows=len(set(rows)),crc=crc,output_bytes=len(expected),
    boundary='same production hash and IQ4_NL decoding object on Linux, eight captured input-token rows from initial history; cold table file extents; decoded bytes equal source PLE inputs; no native GPU/TCP/request-token result'))+'\n')
  print('STRATA_PLE_CONTROL',len(expected),'bytes match source capture; same production object, no native GPU result',flush=True)
finally:
 for path in temporary:path.unlink(missing_ok=True)
