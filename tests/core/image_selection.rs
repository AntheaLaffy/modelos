// SPDX-License-Identifier: MIT
//! Compile the actual Image-source selector with fenced mock block devices.
//! This checks selection/ownership only, not PCI/NVMe hardware or CRC parsing.
#[test]
fn image_selection_preserves_the_timing_disk_and_publishes_only_complete_reads() {
    use std::{fs, process::Command};
    let source = include_str!("../../os/platform/image.c");
    let function = source
        .split("static int image_open(")
        .nth(1)
        .unwrap()
        .split("int role_gpu_image_load(")
        .next()
        .unwrap();
    let root = std::env::temp_dir().join(format!("modelos-image-select-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let header = r#"
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <errno.h>
#define pr_info(...) ((void)0)
struct mos_strata_disk { int device; };
static struct { char magic[8]; char bytes[504]; } image;
static struct mos_strata_disk timing={1},boot={2},sentinel={3},*active;
static int calls,closes,mode;
static bool image_timing_adapter;
static int mos_strata_disk_open(const char *name,struct mos_strata_disk **out) {
 assert(!active);calls++;
 if(!strcmp(name,"vda")){if(mode==5)return -ENODEV;*out=&timing;}
 else {assert(!strcmp(name,"boot"));if(mode==4)return -ENODEV;*out=&boot;}
 active=*out;return 0;
}
static int mos_strata_disk_read(struct mos_strata_disk *disk,uint64_t offset,void *out,unsigned bytes) {
 assert(active==disk && offset==0 && bytes==512);
 if((mode==2 && disk==&timing)||(mode==3 && disk==&boot))return -EIO;
 memset(out,0,bytes);
 memcpy(out,(disk==&boot || mode==0)?"MOSGPU01":"raw-pack",8);
 return 0;
}
static void mos_strata_disk_close(struct mos_strata_disk *disk) {
 assert(active==disk);active=0;closes++;
}
"#;
    let main = r#"
int main(void) {
 for(mode=0;mode<6;mode++) {
  struct mos_strata_disk *out=&sentinel;calls=closes=0;active=0;image_timing_adapter=false;
  int rc=image_open(&out);
  if(mode==0){assert(rc==0 && out==&timing && calls==1 && closes==0 && !image_timing_adapter);}
  else if(mode==1){assert(rc==0 && out==&boot && calls==2 && closes==1 && image_timing_adapter);}
  else {
   assert(rc<0 && out==&sentinel && !active);
   if(mode==2)assert(calls==1 && closes==1);
   if(mode==3)assert(calls==2 && closes==2);
   if(mode==4)assert(calls==2 && closes==1);
   if(mode==5)assert(calls==1 && closes==0);
  }
  if(active)mos_strata_disk_close(active);
 }
 return 0;
}
"#;
    fs::write(
        root.join("test.c"),
        format!("{header}\nstatic int image_open({function}\n{main}"),
    )
    .unwrap();
    assert!(Command::new("cc")
        .args(["-std=gnu11", "-Wall", "-Wextra", "-Werror"])
        .arg(root.join("test.c"))
        .arg("-o")
        .arg(root.join("check"))
        .status()
        .unwrap()
        .success());
    assert!(Command::new(root.join("check")).status().unwrap().success());
    fs::remove_dir_all(root).unwrap();
}
