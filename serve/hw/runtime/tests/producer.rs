// SPDX-License-Identifier: MIT
//! Exercise the actual offline RM reservation producer with a strict fake RM.
//! This is an allocation-contract test, never an actual GPU ownership receipt.
use std::{fs, process::Command};

#[test]
fn native_arena_requires_independent_successful_physical_and_virtual_reservations() {
    let root = std::env::temp_dir().join(format!("modelos-producer-{}", std::process::id()));
    fs::create_dir_all(root.join("class")).unwrap();
    fs::create_dir_all(root.join("linux")).unwrap();
    fs::write(
        root.join("class/cl50a0.h"),
        "#define NV50_MEMORY_VIRTUAL 0x50a0\n",
    )
    .unwrap();
    fs::write(root.join("linux/types.h"), "").unwrap();
    let header = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../m3/producer-arena.h")
        .canonicalize()
        .unwrap();
    let source = r#"
#include <assert.h>
#include <stdint.h>
#include <string.h>
typedef uint64_t u64; typedef uint32_t NvHandle; typedef int NV_STATUS;
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
#define NVOS32_TYPE_IMAGE 1
#define NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE 1
#define NVOS32_ALLOC_FLAGS_NO_SCANOUT 2
#define NVOS32_ALLOC_FLAGS_VIRTUAL 4
#define NVOS32_ALLOC_FLAGS_EXTERNALLY_MANAGED 8
#define NVOS32_ALLOC_FLAGS_FIXED_ADDRESS_ALLOCATE 16
#define NVOS32_ALLOC_FLAGS_FORCE_DEDICATED_PDE 32
#define NVOS32_ATTR_PHYSICALITY_CONTIGUOUS 1
#define NVOS32_ATTR_COHERENCY_WRITE_COMBINE 1
#define NV_OK 0
#define NV_ERR_INVALID_OBJECT_HANDLE 1
#define NV_ERR_INVALID_ARGUMENT 2
#define NV_ERR_INVALID_ADDRESS 3
#define L1_VA 0
#define pr_info(...) do {} while (0)
typedef struct { u64 owner,type,flags,attr,size,alignment,offset,hVASpace; int numaNode; } NV_MEMORY_ALLOCATION_PARAMS;
struct l1_context { NvHandle client,device; struct { NvHandle value; } resources[1]; };
static struct { unsigned cls,parent; } state_resources[]={{0xcec0,7}};
static unsigned calls,records,mode;
static unsigned char record[128];
static void l2_record(unsigned kind,u64 address,const void *data,unsigned bytes) {
 assert(kind==41 && address==0 && bytes<=sizeof(record));
 records++; memcpy(record,data,bytes);
}
static NV_STATUS l1_alloc(struct l1_context *c,NvHandle parent,NvHandle *handle,unsigned cls,void *p,unsigned bytes) {
 NV_MEMORY_ALLOCATION_PARAMS *a=p;
 assert(c->client==1 && parent==2 && bytes==sizeof(*a)); calls++;
 assert(a->owner==1 && a->alignment==(2ULL<<20) && a->numaNode==-1);
 if(calls==1) {
  assert(cls==0x40 && a->size==(2ULL<<30));
  assert(a->flags==(NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE|NVOS32_ALLOC_FLAGS_NO_SCANOUT));
  if(mode==1)return 99;
  *handle=11; a->offset=4ULL<<30;
  if(mode==2)a->size-=4096;
  if(mode==3)a->offset++;
  if(mode==4)a->offset=31ULL<<30;
  if(mode==5)a->attr=0;
  if(mode==6)*handle=0;
 } else {
  assert(calls==2 && cls==0x50a0 && a->size==(32ULL<<30));
  assert(a->hVASpace==3 && a->offset==0x4000000000ULL);
  assert(a->flags==(1|4|8|16|32));
  if(mode==7)return 98;
  *handle=12;
  if(mode==8)a->offset+=4096;
  if(mode==9)a->size-=4096;
  if(mode==10)*handle=0;
 }
 return NV_OK;
}
#include "PRODUCER_HEADER"
int main(void) {
 struct l1_context c={.client=1,.device=2,.resources={{3}}};
 for(mode=0;mode<=10;mode++) {
  calls=records=0; memset(record,0,sizeof(record));
  int rc=m3_reserve_owner_arena(&c);
  if(mode) { assert(rc && !records); continue; }
  assert(!rc && records==1 && calls==2);
  struct m3_owner_placement p; memcpy(&p,record,sizeof(p));
  assert(p.version==1 && p.vram==(4ULL<<30) && p.vram_bytes==(2ULL<<30));
  assert(p.va==0x4000000000ULL && p.va_bytes==(32ULL<<30));
  assert(p.physical_handle==11 && p.virtual_handle==12 && p.channel==7);
 }
 mode=0; c.resources[0].value=0; calls=records=0;
 assert(m3_reserve_owner_arena(&c)==NV_ERR_INVALID_OBJECT_HANDLE && !calls && !records);
 c.resources[0].value=3; state_resources[0].parent=0;
 assert(m3_reserve_owner_arena(&c)==NV_ERR_INVALID_OBJECT_HANDLE && !calls && !records);
 return 0;
}
"#;
    fs::write(
        root.join("test.c"),
        source.replace("PRODUCER_HEADER", header.to_str().unwrap()),
    )
    .unwrap();
    let binary = root.join("test");
    assert!(Command::new("cc")
        .args([
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-I"
        ])
        .arg(&root)
        .arg(root.join("test.c"))
        .arg("-o")
        .arg(&binary)
        .status()
        .unwrap()
        .success());
    assert!(Command::new(binary).status().unwrap().success());
    fs::remove_dir_all(root).unwrap();
}
