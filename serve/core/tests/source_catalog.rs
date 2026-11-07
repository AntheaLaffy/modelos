// SPDX-License-Identifier: MIT
//! Exercise the actual Python source producer and C consumer together. The
//! binary contains typed model slices, never weights or a filesystem reader.
#[test]
fn object_source_catalog_checks_geometry_extents_and_publication() {
    use std::{fs, process::Command};
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let root = std::env::temp_dir().join(format!("modelos-source-catalog-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let producer = r#"
import hashlib, pathlib, sys
from serve.offload.catalog import compile_catalog, key, tensor_bytes
out=pathlib.Path(sys.argv[1])
files={'tensor':{'bytes':1024,'extents':[{'offset':0,'sector':8,'bytes':512},{'offset':512,'sector':2,'bytes':512}]}}
objects=[{'name':'tensor/ple','file':'tensor','kind':1,'offset':90,'shape':[160,2],'dtype':20},
         {'name':'source/blob','file':'tensor','kind':2,'offset':700,'bytes':128}]
data, report=compile_catalog(files,objects,8192,bytes([7])*32)
assert report['extents']==2 and report['objects']['tensor/ple']['bytes']==180
assert report['sha256']==hashlib.sha256(data).hexdigest()
(out/'catalog.bin').write_bytes(data)
(out/'key.h').write_text('static const unsigned char ple_key[16]={'+','.join(map(str,key('tensor/ple')))+'};\n')
for mutate in ('gap','foreign','duplicate','unaligned-row','outside-source','overflow','zero-pin'):
 import copy
 f,o=copy.deepcopy(files),copy.deepcopy(objects);pin=bytes([7])*32
 if mutate=='gap':f['tensor']['extents'][1]['offset']+=1
 if mutate=='foreign':f['tensor']['extents'][0]['sector']=16
 if mutate=='duplicate':o.append(o[0])
 if mutate=='unaligned-row':o[0]['shape']=[159,2]
 if mutate=='outside-source':o[0]['offset']=1000
 if mutate=='overflow':o[0]['shape']=[1<<63,2]
 if mutate=='zero-pin':pin=bytes(32)
 try:compile_catalog(f,o,8192,pin)
 except ValueError:pass
 else:raise AssertionError(mutate)
assert tensor_bytes(42,[640,2560,512])==235929600
"#;
    assert!(Command::new("python3")
        .args(["-c", producer])
        .arg(&root)
        .current_dir(repo)
        .status()
        .unwrap()
        .success());
    let source = format!(
        "#include <assert.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n#include <stdlib.h>\n#include \"{}\"\n#include \"key.h\"\n{}",
        repo.join("serve/offload/catalog.c").display(),
        r#"
static unsigned char original[512] __attribute__((aligned(8)));
static unsigned char changed[512] __attribute__((aligned(8)));
int main(int argc,char **argv) {
 assert(argc==2);FILE *f=fopen(argv[1],"rb");assert(f);
 size_t n=fread(original,1,sizeof(original),f);assert(n==336 && !ferror(f));fclose(f);
 const struct mos_source_catalog *h=0,*sentinel=(void *)original;
 assert(!mos_source_catalog_validate(original,n,&h)&&h==(void *)original);
 const struct mos_source_object *ple=mos_source_object_find(h,ple_key);
 assert(ple&&ple->bytes==180&&ple->logical==90&&ple->shape[0]==160&&ple->dtype==20);
 unsigned char absent[16]={0};assert(!mos_source_object_find(h,absent));
 for(unsigned mode=0;mode<18;mode++) {
  memcpy(changed,original,n);struct mos_source_catalog *c=(void *)changed;
  struct mos_disk_extent *e=(void *)(changed+c->extents_offset);
  struct mos_source_object *o=(void *)(changed+c->objects_offset);
  struct mos_source_object *p=memcmp(o[0].key,ple_key,16)?&o[1]:&o[0];
  if(mode==0)c->magic[0]='X';if(mode==1)c->bytes++;
  if(mode==2)c->extents=8193;if(mode==3)c->objects=4097;
  if(mode==4)e[1].logical++;if(mode==5)e[0].physical=c->capacity;
  if(mode==6)c->logical_bytes--;if(mode==7)memset(c->disk_sha256,0,32);
  if(mode==8)memcpy(o[1].key,o[0].key,16);
  if(mode==9)o[0].logical=c->logical_bytes;
  if(mode==10)p->dtype=999;if(mode==11)p->bytes++;
  if(mode==12)p->shape[0]=159;if(mode==13)p->shape[3]=1;
  if(mode==14)p->reserved=1;if(mode==15)c->objects_offset+=8;
  if(mode==16)p->shape[1]=UINT64_MAX;if(mode==17)p->source=0;
  h=sentinel;assert(mos_source_catalog_validate(changed,n,&h)<0&&h==sentinel);
 }
 h=sentinel;assert(mos_source_catalog_validate(original+1,n-1,&h)<0&&h==sentinel);
 assert(mos_source_catalog_validate(original,127,&h)<0&&h==sentinel);
 struct mos_source_object tensors[3]={0};
 const struct mos_source_object *inputs[3]={&tensors[0],&tensors[1],&tensors[2]};
 struct mos_strata_expert_format format={.n_embd=256,.n_ff=256,.gu_type=20,.down_type=20,
    .gu_row=144,.down_row=144,.up_offset=36864,.down_offset=73728,.blob_bytes=110592};
 for(unsigned r=0;r<3;r++){
  tensors[r].logical=r*73728;tensors[r].bytes=73728;tensors[r].dtype=20;tensors[r].kind=1;
  tensors[r].shape[0]=tensors[r].shape[1]=256;tensors[r].shape[2]=2;
 }
 struct mos_source_expert_part parts[3],guard[3];memset(guard,0xa5,sizeof(guard));
 assert(!mos_source_expert_parts(inputs,&format,1,parts));
 for(unsigned r=0;r<3;r++)assert(parts[r].logical==r*73728+36864&&parts[r].bytes==36864&&parts[r].destination==r*36864);
 for(unsigned mode=0;mode<8;mode++){
  struct mos_strata_expert_format f=format;struct mos_source_object bad=tensors[1];inputs[1]=&bad;
  unsigned expert=1;
  if(mode==0)expert=2;if(mode==1)f.up_offset++;if(mode==2)bad.dtype=22;
  if(mode==3)bad.shape[2]=3;if(mode==4)bad.shape[3]=1;if(mode==5)f.gu_row++;
  if(mode==6)bad.logical=UINT64_MAX;if(mode==7)f.hadamard=1;
  memcpy(parts,guard,sizeof(parts));assert(mos_source_expert_parts(inputs,&f,expert,parts)<0);
  assert(!memcmp(parts,guard,sizeof(parts)));
 }
 puts("SOURCE_CATALOG_PASS producer and actual parser,18 malformed catalogs, typed PLE and fragmented source");
 puts("SOURCE_EXPERT_PARTS_PASS three typed source slices,8 invalid geometries, no partial publication");
 return 0;
}
"#
    );
    fs::write(root.join("test.c"), source).unwrap();
    assert!(Command::new("cc")
        .args([
            "-std=gnu11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-misleading-indentation"
        ])
        .arg(root.join("test.c"))
        .arg("-o")
        .arg(root.join("check"))
        .status()
        .unwrap()
        .success());
    assert!(Command::new(root.join("check"))
        .arg(root.join("catalog.bin"))
        .status()
        .unwrap()
        .success());
    fs::remove_dir_all(root).unwrap();
}
