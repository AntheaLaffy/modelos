"""Actual allocated backing is distinct from a KV VA view or admission budget."""
from pathlib import Path
import subprocess
import tempfile
import unittest
import importlib


class NativeStorage(unittest.TestCase):
    def test_actual_snapshot_counts_chunks_and_preserves_output_on_failure(self):
        source=Path('serve/engine/native-owner.c').read_text()
        begin=source.index('static int source_storage_add(')
        end=source.index('/* Empty-batch lifecycle work.',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'actual.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "serve/core/core.h"
#include "serve/platform/objects.h"
struct source_object {bool allocated;u32 tier;u64 bytes;};
struct source_kv_piece {struct mos_object_id id;u64 map;};
struct source_image {u32 layer_count;};
struct source_instance {bool live,pending,step_queued,placement_queued;u32 move_stage,kv_chunks;int load_error;u64 va_lease,storage_owner;
 struct source_object weights,scratch,local,frames,kv,kv_table;struct source_image *input;};
static struct source_kv_piece pieces[2][2];static int location_error;
static struct source_kv_piece *source_kv_pieces(struct source_instance *m,u32 chunk){(void)m;assert(chunk<2);return pieces[chunk];}
int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier){
 if(location_error)return location_error;*physical=4096;*bytes=id.slot*4096;*tier=1;return 0;
}
#define SOURCE_KV_IDLE_CHUNKS 1U
#define SOURCE_KV_CHUNK_BYTES (2ULL<<20)
#include "actual.h"
int main(void){
 struct source_image input={.layer_count=1};
 struct source_instance m={.live=true,.va_lease=3,.storage_owner=77,.input=&input,
  .weights={true,1,8192},.scratch={true,1,4096},.local={true,1,8192},.frames={true,1,16384},
  .kv={true,1,1ULL<<38},.kv_table={true,0,4096},.kv_chunks=2};
 for(unsigned i=0;i<2;i++)for(unsigned j=0;j<2;j++)pieces[i][j].id.slot=i*2+j+1;
 u64 out[MOS_STORAGE_WORDS];assert(!source_storage_snapshot(&m,out));
 assert(out[0]==77&&out[1]==0&&out[2]==8192&&out[4]==12288&&out[8]==16384);
 assert(out[MOS_STORAGE_KV_VRAM]==10*4096&&out[MOS_STORAGE_KV_VRAM]!=m.kv.bytes);
 assert(out[MOS_STORAGE_KV_IDLE_VRAM]==4ULL<<20&&out[MOS_STORAGE_KV_RESERVED_VA]==m.kv.bytes);
 m.kv_chunks=0;m.weights.tier=0;m.scratch.allocated=m.local.allocated=m.frames.allocated=false;
 assert(!source_storage_snapshot(&m,out)&&out[1]==8192&&!out[2]&&!out[4]&&!out[6]&&!out[8]);
 m.kv_table.allocated=false;m.kv.tier=0;m.kv.bytes=32768;
 assert(!source_storage_snapshot(&m,out)&&out[5]==32768&&!out[6]);
 for(unsigned i=0;i<MOS_STORAGE_WORDS;i++)out[i]=99;
 m.pending=true;assert(source_storage_snapshot(&m,out)==-EBUSY);m.pending=false;
 m.kv_table.allocated=true;m.kv_chunks=1;location_error=-ESTALE;
 assert(source_storage_snapshot(&m,out)==-ESTALE);location_error=0;m.weights.tier=2;
 assert(source_storage_snapshot(&m,out)==-EINVAL);
 for(unsigned i=0;i<MOS_STORAGE_WORDS;i++)assert(out[i]==99);
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror','-Wno-misleading-indentation',
                            '-fsanitize=address,undefined','-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)

    def test_owned_protocol_accepts_independent_steps_and_checks_each_real_fence(self):
        native=importlib.import_module('serve.gpu-native.gpu')
        def policy(owner,va):return f'M6_NATIVE_STORAGE_POLICY owner={owner} weight_bytes=2097152 weight_source_bytes=2093056 weight_va={va:x} working=discard kv=discard'
        def post(owner,step,target):return f'M5_NATIVE_PLACEMENT_POST step={step} resident={target} empty_batch=1 owners=0 weights_tier={1-target} owner={owner}'
        def obj(owner,step,va,target):return f'M5_NATIVE_PLACEMENT_OBJECT step={step} object=weights bytes=2097152 initial={1-target} stable_va={va:x} owner={owner}'
        def move(ticket,target,va):return f'MODEL_MOVE object=weights tier={target} bytes=2097152 ticket={ticket} copy_fenced=1 mmu_fenced=1 stable_va={va:x} elapsed_ns=10'
        def done(owner,step,target):return f'M5_NATIVE_PLACEMENT_PASS step={step} resident={target} weights_tier={target} private_kv=1 kv_tier=1 copy_fenced=1 mmu_fenced=1 owner={owner} storage_status=0 kv_ram=0 kv_vram={4096*target} work_ram=0 work_vram={8192*target} frame_ram=0 frame_vram={4096*target}'
        a,b=0x4200000000,0x4300000000
        rows=[policy(11,a),policy(22,b),post(11,1,0),obj(11,1,a,0),post(22,1,0),obj(22,1,b,0),
              move(32,0,b),done(22,1,0),move(31,0,a),done(11,1,0),post(11,2,1),obj(11,2,a,1),move(33,1,a),done(11,2,1)]
        result=native.relocation_summary('\n'.join(rows));self.assertTrue(result['pass_']);self.assertEqual(len(result['records']),3)
        self.assertEqual({r['owner']for r in result['records']},{11,22})
        bad=[rows[:-1],rows[:8]+rows[9:],rows+[rows[8]],
             [r.replace('work_vram=0','work_vram=4096')if r.startswith('M5_NATIVE_PLACEMENT_PASS') and 'resident=0'in r else r for r in rows],
             [r.replace('ticket=33','ticket=31')for r in rows],
             [r.replace('copy_fenced=1','copy_fenced=0')for r in rows],
             [r.replace('storage_status=0','storage_status=-5')for r in rows],
             [r.replace('step=2','step=1')if 'owner=11'in r else r for r in rows]]
        for lines in bad:
            with self.subTest(lines=lines),self.assertRaises((AssertionError,ValueError,KeyError)):
                native.relocation_summary('\n'.join(lines))

    def test_cycle_retains_snapshots_and_balances_discarded_workspaces(self):
        import copy
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock,patch
        native=importlib.import_module('serve.gpu-native.gpu')
        storage=dict(owner=9,weights_ram_bytes=0,weights_vram_bytes=8192,
                     working_tensor_ram_bytes=0,working_tensor_vram_bytes=4096,
                     kv_ram_bytes=0,kv_vram_bytes=1024,frames_ram_bytes=0,frames_vram_bytes=4096,
                     kv_idle_vram_bytes=256,kv_reserved_va_bytes=4096)
        ready=dict(models=[dict(state='ready',default_instance=1)],admission_open=True,drained=False,
                   live=0,queued=0,running=0,bytes=dict(ram=[0,128],vram=[12288,1024]),
                   instance_profiles=[dict(instance=1,storage_status=0,storage=storage)])
        retained=copy.deepcopy(ready);retained.update(models=[dict(state='retained',default_instance=1)],admission_open=False,drained=True)
        retained['bytes']=dict(ram=[8192,128],vram=[0,0])
        retained['instance_profiles'][0]['storage']={k:storage[k] if k in ('owner','kv_idle_vram_bytes','kv_reserved_va_bytes') else 8192 if k=='weights_ram_bytes' else 0 for k in storage}
        for failure in (None,'leaked_workspace','lost_weights','wrong_counter','wrong_restore','bad_idle_pool','changed_capacity','global_kv_leak'):
            parked,restored=copy.deepcopy(retained),copy.deepcopy(ready)
            restored['instance_profiles'][0]['storage']['kv_vram_bytes']=256
            restored['bytes']['vram'][1]=256
            if failure=='leaked_workspace':parked['instance_profiles'][0]['storage']['working_tensor_vram_bytes']=4096
            if failure=='lost_weights':parked['instance_profiles'][0]['storage']['weights_ram_bytes']=0
            if failure=='wrong_counter':parked['bytes']['vram'][0]=4096
            if failure=='wrong_restore':restored['instance_profiles'][0]['storage']['frames_vram_bytes']=8192
            if failure=='bad_idle_pool':restored['instance_profiles'][0]['storage']['kv_vram_bytes']=512
            if failure=='changed_capacity':restored['instance_profiles'][0]['storage']['kv_reserved_va_bytes']=8192
            if failure=='global_kv_leak':restored['bytes']['vram'][1]=512
            with self.subTest(failure=failure),tempfile.TemporaryDirectory() as directory,patch('http.client.HTTPConnection') as http:
                root=Path(directory);responses=[{},ready,{},parked,{},restored]
                http.return_value.getresponse.side_effect=[SimpleNamespace(status=200,read=lambda row=row:json.dumps(row).encode())for row in responses]
                request=Mock(return_value=dict(exact_tokens=True,exact_text=True))
                if failure:
                    with self.assertRaises(AssertionError):native.placement_cycle(SimpleNamespace(host='guest'),{},root,request)
                    self.assertFalse((root/'placement-cycle.json').exists())
                    self.assertTrue((root/'placement-before-storage.json').exists())
                    self.assertTrue((root/'placement-retained-storage.json').exists())
                else:
                    result=native.placement_cycle(SimpleNamespace(host='guest'),{},root,request)
                    self.assertEqual(result['tensor_bytes_moved_each_way'],8192)
                    self.assertEqual(result['tensor_workspace_bytes_discarded'],4096)
                    self.assertEqual(result['kv_device_bytes_reclaimed'],768)
                    self.assertEqual(request.call_count,2)


if __name__=='__main__':unittest.main()
