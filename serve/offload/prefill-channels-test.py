#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual prompt CE lease admission/return against exclusive transport ports."""
from pathlib import Path
import subprocess,tempfile,sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'serve/hw'))
from transfer_test_support import library
source=(ROOT/'serve/offload/model.c').read_text()
start=source.index('static int joint_copy_get(')
functions=source[start:source.index('static int joint_channel_put(',start)]
prefix=r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/hw/copy-engine-transfer.h"
static void pr_info(const char *format,...){(void)format;}
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
struct joint_owner {
 struct {bool use_cc,disk_cc;u64 cticket,upload_ticket,disk_ticket;} prefill;
 struct {u32 use_copy_channel;} policy;
 struct mos_ce_transfer copy_transfer,upload_transfer;
};
static u32 capacity,held,initialized,init_fail,release_fail,releases;
u32 m3_native_copy_channel(void){for(u32 i=0;i<capacity;i++)if(!(held&(1U<<i)))return i+2;return ~0U;}
int m3_native_channel_acquire_on(u32 index,struct mos_native_aliases *aliases,u64 *lease){
 assert(index>=2&&index<capacity+2&&!(held&(1U<<(index-2))));held|=1U<<(index-2);
 *aliases=(struct mos_native_aliases){.token=index+100};*lease=index+100;return 0;
}
int mos_native_channel_init(struct mos_native_channel *channel,const struct mos_native_channel_aliases *aliases){
 initialized++;if(initialized==init_fail)return -EINVAL;channel->aliases=*aliases;return 0;
}
u32 mos_native_put(const struct mos_native_channel *channel){return channel->aliases.token+20;}
int m3_native_channel_release(u64 lease,u32 put){
 assert(lease>=102&&lease<104&&put==lease+20);releases++;
 if(lease==release_fail)return -EIO;assert(held&(1U<<(lease-102)));held&=~(1U<<(lease-102));return 0;
}
'''
main=r'''
int main(void){
 for(capacity=0;capacity<=2;capacity++){
  struct joint_owner owner={.policy={1}};held=initialized=releases=init_fail=release_fail=0;
  assert(!joint_copy_get(&owner));assert(owner.prefill.use_cc==(capacity!=0));
  assert((owner.copy_transfer.lease!=0)==(capacity!=0));assert((owner.upload_transfer.lease!=0)==(capacity==2));
  assert(initialized==capacity);assert(!joint_copy_get(&owner)&&initialized==capacity);
  owner.prefill.upload_ticket=1;assert(joint_copy_put(&owner)==-EBUSY&&!releases);
  owner.prefill.upload_ticket=0;
  if(capacity==2){
   release_fail=102;assert(joint_copy_put(&owner)==-EIO);
   assert(!owner.upload_transfer.lease&&owner.copy_transfer.lease==102&&held==1);
   release_fail=0;
  }
  assert(!joint_copy_put(&owner)&&!held&&!owner.copy_transfer.lease&&!owner.upload_transfer.lease&&!owner.prefill.use_cc);
 }
 /* Initialization never discards an acquired lease with uncertain metadata. */
 capacity=2;held=initialized=releases=release_fail=0;init_fail=2;
 struct joint_owner owner={.policy={1}};
 assert(joint_copy_get(&owner)==-EINVAL&&held==3&&owner.copy_transfer.lease==102&&owner.upload_transfer.lease==103);
 assert(owner.copy_transfer.initialized&&!owner.upload_transfer.initialized);
 assert(joint_copy_get(&owner)==-EINVAL&&joint_copy_put(&owner)==-EINVAL&&!releases);
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-prefill-channels-') as directory:
 binary=Path(directory)/'check'
 archive=library(directory)
 subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-Wl,--gc-sections','-I',str(ROOT),'-x','c','-','-x','none',archive,'-ldl','-lpthread','-lm','-o',str(binary)],input=prefix+functions+main,text=True,check=True)
 subprocess.run([str(binary)],check=True)
print('PASS actual two-CE leases, single-channel availability, pending credits and failed returns')
