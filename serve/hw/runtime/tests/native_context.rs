// SPDX-License-Identifier: MIT
//! Compile and exercise the actual C import function with owned RAM/BAR mocks.
//! This tests admission before dereference, not replay or GPU execution.
#[test]
fn native_consumer_checks_owned_pages_geometry_and_empty_fifo() {
    use std::{fs, process::Command};
    let source = include_str!("../../../platform/restore.c");
    let function = source
        .split("static int native_channel_aliases(")
        .nth(1)
        .unwrap()
        .split("int m3_generic_start(")
        .next()
        .unwrap();
    let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let dir = std::env::temp_dir().join(format!("modelos-native-context-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let test = r#"
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>
#include <assert.h>
typedef uint64_t u64; typedef uint32_t u32;
#include "serve/hw/m3/native-context.h"
#include "serve/hw/m3/placement.h"
#include "serve/platform/native.h"
#define ARRAY_SIZE(x) (sizeof(x)/sizeof((x)[0]))
#define READ_ONCE(x) (x)
#define pr_info(...) ((void)0)
struct pci_dev { int ignored; };
#define NATIVE_CHANNELS M3_NATIVE_CONTEXTS
static bool native_context_ready, native_channel_held;
static struct mos_native_aliases native_context_aliases[NATIVE_CHANNELS];
static u32 native_context_fenced_put[NATIVE_CHANNELS], native_context_count;
static bool m3_native_channel_in_use(void) { return native_channel_held; }
static unsigned char ram[68*4096] __attribute__((aligned(4096)));
static u32 doorbell[16384];
static int owner_rc, owner_calls;
static int mos_role_memory_contains(u64 p, u64 n) {
 return p>=0x400000000ULL && p-0x400000000ULL<=sizeof(ram) &&
        n<=sizeof(ram)-(p-0x400000000ULL);
}
static void *__va(u64 p) { assert(mos_role_memory_contains(p,4096)); return ram+p-0x400000000ULL; }
static int m3_bar_range(struct pci_dev *p,u64 a,u64 n) { return p && a==0x80000000 && n==65536; }
static void *ioremap(u64 p,u64 n) { assert(p==0x80000000 && n==65536); return doorbell; }
static int m3_gpu_placement(struct m3_owner_placement *p) { p->channel=0x123; return 0; }
static int start_object_owner(void) { owner_calls++; return owner_rc; }
"#;
    let main = r#"
static struct m3_native_context valid(void) {
 struct m3_native_context n={.version=2,.compute_class=0xcec0,.copy_class=0xcab5,
  .copy_handle=0x456,.channel=0x123,.token=0x40000002,.arena_va=0x40000000,
  .arena_bytes=65536,.fifo_entries=1024,.userd_offset=8192,.error_va=0x40010000,
  .error_bytes=4096,.error_physical=0x400010000ULL,.doorbell_physical=0x80000000,
  .doorbell_bytes=65536};
 for(unsigned i=0;i<16;i++) n.arena_pages[i]=0x400000000ULL+4096*i;
 return n;
}
int main(void) {
 struct pci_dev gpu={0};
 for(unsigned test=0;test<17;test++) {
  struct m3_native_context n=valid();
  switch(test) {
   case 0:n.version=1;break; case 1:n.copy_handle=n.channel;break;
   case 2:n.token=1ULL<<32;break; case 3:n.arena_pages[15]=n.arena_pages[0];break;
   case 4:n.arena_pages[15]=0x500000000ULL;break;
   case 5:n.arena_pages[1]+=4096;n.arena_pages[2]-=4096;break;
   case 6:n.arena_pages[0]++;break; case 7:n.error_physical=n.arena_pages[4];break;
   case 8:n.doorbell_physical+=4096;break; case 9:n.fifo_entries=4096;break;
   case 10:n.userd_offset=65536;break;case 11:n.arena_va=(1ULL<<40)-4096;break;
   case 12:n.arena_va=0;break;case 13:n.channel++;break;
   case 14:((u32*)(ram+8192))[0x8c/4]=1;break;
   case 15:native_channel_held=true;break;case 16:n.error_physical=0x500000000ULL;break;
  }
  assert(native_context_start(&gpu,&n,1)<0);
  assert(!native_context_ready && owner_calls==0);
  memset(ram,0,sizeof(ram));native_channel_held=false;
 }
 /* A second channel: same client, VAS and doorbell; its own pages and token. */
 struct m3_native_context pair[4]={valid(),valid(),valid(),valid()};
 pair[1].channel=0x124;pair[1].copy_handle=0x457;pair[1].token=0x40000003;
 pair[1].arena_va=0x40020000;pair[1].error_va=0x40030000;pair[1].error_physical=0x400021000ULL;
 for(unsigned i=0;i<16;i++) pair[1].arena_pages[i]=0x400011000ULL+4096*i;
 assert(native_context_start(&gpu,pair,5)<0 && owner_calls==0);
 for(unsigned j=2;j<4;j++) {
  pair[j].compute_class=0;pair[j].channel=0x123+j;pair[j].copy_handle=0x456+j;
  pair[j].token=0x40000002+j+((j+11)<<16);
  pair[j].arena_va=0x40000000+0x20000*j;pair[j].error_va=pair[j].arena_va+65536;
  pair[j].error_physical=0x400000000ULL+(17*j+16)*4096;
  for(unsigned p=0;p<16;p++)pair[j].arena_pages[p]=0x400000000ULL+(17*j+p)*4096;
 }
 struct m3_native_context duplicate[4];memcpy(duplicate,pair,sizeof(pair));
 duplicate[3].token=duplicate[2].token;
 assert(native_context_start(&gpu,duplicate,4)<0 && owner_calls==0);
 struct m3_native_context bad[2]={pair[0],pair[1]};bad[1].arena_pages[3]=bad[0].arena_pages[3];
 assert(native_context_start(&gpu,bad,2)<0 && owner_calls==0);
 bad[1]=pair[1];bad[1].token=bad[0].token;assert(native_context_start(&gpu,bad,2)<0);
 bad[1]=pair[1];bad[1].client=7;assert(native_context_start(&gpu,bad,2)<0 && owner_calls==0);
 struct m3_native_context n=valid();owner_rc=-ENOMEM;
 assert(native_context_start(&gpu,&n,1)==-ENOMEM && !native_context_ready && owner_calls==1);
 owner_rc=0;assert(native_context_start(&gpu,pair,4)==0 && native_context_ready && owner_calls==2);
 assert(native_context_count==4);
 assert(native_context_aliases[2].token==pair[2].token && native_context_aliases[3].token==pair[3].token);
 assert(native_context_aliases[0].fifo==(void*)ram && native_context_aliases[0].userd==(void*)(ram+8192));
 assert(native_context_aliases[0].doorbell==doorbell && native_context_aliases[0].entries==1024);
 assert(native_context_aliases[0].token==0x40000002 && native_context_aliases[0].userd_bytes==4096);
 assert(native_context_aliases[1].fifo==(void*)(ram+0x11000) && native_context_aliases[1].token==0x40000003);
 assert(native_context_start(&gpu,&n,1)<0 && owner_calls==2);
 return 0;
}
"#;
    fs::write(
        dir.join("test.c"),
        format!("{test}\nstatic int native_channel_aliases({function}\n{main}"),
    )
    .unwrap();
    let status = Command::new("cc")
        .args(["-std=gnu11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(repo)
        .arg(dir.join("test.c"))
        .arg("-o")
        .arg(dir.join("test"))
        .status()
        .unwrap();
    assert!(status.success());
    assert!(Command::new(dir.join("test")).status().unwrap().success());
    fs::remove_dir_all(dir).unwrap();
}
