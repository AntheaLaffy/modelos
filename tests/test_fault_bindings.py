# SPDX-License-Identifier: MIT
"""Original RM header/producer -> paired handoff admission. CPU only."""
from pathlib import Path
import struct,subprocess,tempfile,unittest
from kernels.capture import replay as compile_boot
ROOT=Path(__file__).resolve().parents[1]

class FaultBindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source=(ROOT/'kernels/capture/replay.h').read_text()
        body=source[source.index('static int capture_fault_describe('):source.index('/* A second idle compute channel')]
        prefix=r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <errno.h>
#include <string.h>
#include "nvtypes.h"
#include "ctrl/ctrl2080/ctrl2080fifo.h"
#include "ctrl/ctrl2080/ctrl2080mc.h"
typedef uint64_t u64;typedef uint32_t u32;
#include "os/dev/gpu/fault.h"
#include "serve/hw/m3/native-context.h"
struct modelos_nv {void *stack;u32 client,subdevice,channel;};
static struct mos_gpu_fault_binding saved[8];
static int queries,patches,ownership,count,query_error,patch_error,ownership_error,bad_aperture;
static int rm_status(const char *stage,int status){(void)stage;return status;}
static int modelos_rm_control(void *stack,u32 client,u32 subdevice,u32 command,void *out,unsigned bytes){
 (void)stack;assert(client==1&&subdevice==2);
 if(command==NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_INFO){
  queries++;assert(bytes==sizeof(NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_INFO_PARAMS));
  if(query_error)return query_error;
  NV2080_CTRL_CMD_FIFO_GET_CHANNEL_MEM_INFO_PARAMS *p=out;assert(p->hChannel>=7&&p->hChannel<=9);
  p->chMemInfo.inst.base=0x1000000ULL+p->hChannel*8192;
  p->chMemInfo.inst.size=4096;p->chMemInfo.inst.aperture=bad_aperture?0:p->hChannel-6;return 0;
 }
 assert(command==NV2080_CTRL_CMD_MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP);
 assert(bytes==sizeof(NV2080_CTRL_MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP_PARAMS));
 assert(!((NV2080_CTRL_MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP_PARAMS*)out)->bOwnedByRm);
 ownership++;return ownership_error;
}
static int modelos_capture_channel_replay(u64 physical,u64 bytes,u32 tier,u32 *roots){
 assert(physical&&!(physical&4095)&&bytes==4096&&tier<=1);patches++;*roots=2;return patch_error;
}
static void l2_record(unsigned kind,u64 address,const void *data,unsigned bytes){
 assert(kind==43&&!address&&bytes==48&&count<8);saved[count++]=*(const struct mos_gpu_fault_binding*)data;
}
'''
        main=r'''
int main(void){struct modelos_nv c={.client=1,.subdevice=2,.channel=7};
 _Static_assert(sizeof(struct m3_native_context)==288,"unchanged NativeContextv2");
 assert(!capture_channel_replay(&c));assert(!capture_fault_record(&c,8,1));assert(!capture_fault_record(&c,9,0));
 assert(queries==3&&patches==2&&ownership==1&&count==3);
 assert(saved[0].channel==7&&saved[0].aperture==0&&saved[0].roots==2);
 assert(saved[1].channel==8&&saved[1].aperture==2&&saved[1].roots==2);
 assert(saved[2].channel==9&&saved[2].aperture==3&&!saved[2].roots);
 assert(saved[0].instance!=saved[1].instance&&saved[1].instance!=saved[2].instance);
 struct mos_gpu_fault_binding out;memset(&out,0xa5,sizeof(out));struct mos_gpu_fault_binding before=out;
 query_error=-EIO;assert(capture_fault_describe(&c,8,1,&out)==-EIO&&!memcmp(&out,&before,sizeof(out)));query_error=0;
 patch_error=-EIO;assert(capture_fault_record(&c,8,1)==-EIO&&count==3);patch_error=0;
 bad_aperture=1;assert(capture_fault_record(&c,9,0)==-EOPNOTSUPP&&count==3);bad_aperture=0;
 ownership_error=-EIO;assert(capture_channel_replay(&c)==-EIO&&count==3);
 assert(fwrite(saved,48,3,stdout)==3);return 0;}
'''
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary);(p/'linux').mkdir();(p/'linux/types.h').write_text('');(p/'check.c').write_text(prefix+body+main)
            vendor=Path('/workspaces/modelos/sources/nvidia-capture/src/common/sdk/nvidia/inc')
            subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-I',str(p),'-I',str(ROOT),'-I',str(vendor),str(p/'check.c'),'-o',str(p/'check')],check=True)
            cls.raw=subprocess.check_output([str(p/'check')])
        cls.bindings=[struct.unpack_from('<4Q4I',cls.raw,i) for i in range(0,len(cls.raw),48)]
        cls.contexts=[dict(channel=x[1],compute_class=0 if x[1]==9 else 0xcec0) for x in cls.bindings]

    def rows(self,bindings=None):
        rows=[]
        for b in self.bindings if bindings is None else bindings:
            version,channel,instance,size,aperture,roots,owned,reserved=b
            if aperture:rows.append((instance,13,struct.pack('<4Q',size,4096,2,0)))
            for offset in [0x200,0x2a0][:roots]:rows.append((instance+offset,34 if aperture==0 else 37,struct.pack('<Q',0x400030)))
            rows.append((0,43,struct.pack('<4Q4I',*b)))
        return rows
    def write(self,path,rows):
        path.write_bytes(b''.join(compile_boot.H.pack(i,0,a,k,len(d))+d for i,(a,k,d) in enumerate(rows,1)))
    def test_original_rm_producer_keeps_every_actual_channel_and_aperture(self):
        with tempfile.TemporaryDirectory() as tmp:
            left,right=Path(tmp)/'a',Path(tmp)/'b';self.write(left,self.rows());self.write(right,self.rows())
            actual=compile_boot.native_fault_bindings(left,right,self.contexts)
            self.assertEqual(list(actual),[7,8,9]);self.assertEqual([x['aperture'] for x in actual.values()],[0,2,3])
            self.assertEqual([x['roots'] for x in actual.values()],[2,2,0]);self.assertNotEqual(actual[7]['instance'],actual[8]['instance'])
            self.write(left,[]);self.write(right,[]);self.assertEqual(compile_boot.native_fault_bindings(left,right,self.contexts),{})
    def test_unpaired_partial_or_unowned_roots_are_not_a_replay_capability(self):
        with tempfile.TemporaryDirectory() as tmp:
            left,right=Path(tmp)/'a',Path(tmp)/'b';rows=self.rows();self.write(left,rows);self.write(right,rows)
            with self.assertRaises(ValueError):compile_boot.native_fault_bindings(left,None,self.contexts)
            bads=[rows[:-1],rows+[rows[-1]],[r for r in rows if r[1] not in (34,37)],
                  [r for r in rows if r[1]!=13]]
            for index,value in [(4,1),(5,66),(6,0),(7,1)]:
                binding=list(self.bindings[0]);binding[index]=value;bads.append(self.rows([tuple(binding),*self.bindings[1:]]))
            for bad in bads:
                self.write(left,bad);self.write(right,bad)
                with self.assertRaises(ValueError):compile_boot.native_fault_bindings(left,right,self.contexts)
            self.write(left,rows);self.write(right,[r for r in rows if r[1] not in (34,37)])
            with self.assertRaises(ValueError):compile_boot.native_fault_bindings(left,right,self.contexts)
