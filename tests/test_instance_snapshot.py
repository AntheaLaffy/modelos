"""Per-Instance management JSON uses scoped state and preserves unavailable data."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest


class InstanceSnapshot(unittest.TestCase):
    def test_actual_models_keep_default_control_route_and_unique_instance_states(self):
        source=Path('serve/core/http-owner.c').read_text()
        begin=source.index('static int control_models_snapshot(')
        end=source.index('/* Counts connections,',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'models.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include "serve/core/core.h"
#define scnprintf snprintf
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
static u64 flash_instance=3;
static const char *default_model_name(void){return "Qwen3-0.6B";}
static const char *control_state(u64 state){(void)state;return "loading";}
static const char *flash_state_name(void){return flash_instance?"ready":"unloaded";}
void mos_management(u64 out[3]){out[0]=1;out[1]=out[2]=0;}
int mos_stats_for(u64 id,struct mos_accounting *out){(void)id;*out=(struct mos_accounting){0};return 0;}
u64 mos_instance_default(void){return 7;}
int mos_instance_next(u64 after,struct mos_instance_info *out){
 static const struct mos_instance_info models[]={{7,1,1,0},{3,2,1,0},{5,1,6,0},{9,1,4,0}};
 for(unsigned i=0;i<4;i++)if(!after||models[i].id==after){
  unsigned next=after?i+1:0;if(next==4)return 0;*out=models[next];return 1;
 }
 return 0;
}
#include "models.h"
int main(void){char json[4096];int n=control_models_snapshot(json,sizeof(json));
 assert(n>0&&(size_t)n<sizeof(json));printf("[%s]\n",json);return 0;}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                '-fsanitize=address,undefined','-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            rows=json.loads(subprocess.check_output([str(root/'check')],text=True))
            self.assertEqual(len(rows),4)
            by_id={row['id']:row for row in rows}
            self.assertEqual(len(by_id),4)
            default=by_id['Qwen3-0.6B']
            self.assertNotIn('instance',default) # legacy perf chooses /unload, not /unload/<name>
            self.assertEqual((default['default_instance'],default['state']),(7,'loading'))
            self.assertEqual(by_id['Qwen3.8-Flash-Next']['instance'],3)
            self.assertEqual(by_id['native-copy-5']['state'],'restoring')
            self.assertEqual(by_id['native-copy-9']['state'],'failed')

    def test_actual_pending_placement_detection_keeps_nondefault_owner_awake(self):
        source=Path('serve/core/http-owner.c').read_text()
        begin=source.index('static bool any_placement(')
        end=source.index('static bool default_drained(',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'pending.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include "serve/core/core.h"
static struct mos_instance_info models[]={{9,1,1,0},{4,1,1,0},{1,1,5,0}};
int mos_instance_next(u64 after,struct mos_instance_info *out){
 for(unsigned i=0;i<3;i++)if(!after||models[i].id==after){
  unsigned next=after?i+1:0;if(next==3)return 0;*out=models[next];return 1;
 }
 return 0;
}
#include "pending.h"
int main(void){
 assert(!any_placement());
 models[1].state=7;assert(any_placement());
 /* No completion notification is needed: a pending nondefault Instance
  * keeps owner work active until the existing poll observes its fence. */
 assert(any_placement());models[1].state=5;assert(!any_placement());
 models[2].state=6;assert(any_placement());models[2].state=1;assert(!any_placement());
 models[0].state=4;assert(!any_placement());return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                '-fsanitize=address,undefined','-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)

    def test_actual_formatter_keeps_models_separate_and_failed_fields_null(self):
        source=Path('serve/core/http-owner.c').read_text()
        begin=source.index('static int control_instance_snapshot(')
        end=source.index('static void control_stats(',begin)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'snapshot.h').write_text(source[begin:end])
            (root/'check.c').write_text(r'''
#include <assert.h>
#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include "serve/core/core.h"
#define scnprintf snprintf
struct mos_idle_policy {u64 after_ns,idle_since,deadline,parks,wake_posts,wake_started,wake_ready;int status;};
static struct mos_idle_policy idle={.after_ns=100,.idle_since=10,.deadline=110,.parks=3,.wake_posts=2,.wake_started=10,.wake_ready=30};
static struct mos_idle_policy *mos_idle_find(u64 id){return id==2?&idle:NULL;}
static void http_waiting_for(u64 id,u64 out[3]){out[0]=id;out[1]=id+1;out[2]=1;}
int mos_instance_storage(u64 id,u64 out[MOS_STORAGE_WORDS]){
 if(id>=8)return -EBUSY;
 for(unsigned i=0;i<MOS_STORAGE_WORDS;i++)out[i]=id*100+i;
 return 0;
}
int mos_management_for(u64 id,u64 out[3]){
 if(id==9)return -EIO;
 out[0]=1;out[1]=id*10+1;out[2]=id;return 0;
}
int mos_stats_for(u64 id,struct mos_accounting *out){
 if(id>=8)return -EIO;
 *out=(struct mos_accounting){.host=100+id,.device=1000+id,
  .admitted=10+id,.released=20+id,.steps=30+id};return 0;
}
#include "snapshot.h"
int main(void){
 for(u64 id=2;id<=9;id++){
  if(id>3&&id<8)continue;
  char json[2048];int n=control_instance_snapshot(json,sizeof(json),id);
  assert(n>0&&(size_t)n<sizeof(json));
  printf("{\"instance\":%llu%s}\n",(unsigned long long)id,json);
 }
 return 0;
}
''')
            subprocess.run(['cc','-std=c11','-O1','-Wall','-Wextra','-Werror',
                '-fsanitize=address,undefined','-I.',str(root/'check.c'),'-o',str(root/'check')],check=True)
            run=subprocess.run([str(root/'check')],check=True,text=True,capture_output=True)
            rows={row['instance']:row for row in map(json.loads,run.stdout.splitlines())}
            self.assertEqual(set(rows),{2,3,8,9})
            self.assertEqual(rows[2]['idle_after_ns'],100)
            self.assertEqual(rows[2]['idle_park_posts'],3)
            self.assertEqual(rows[2]['http_wake_posts'],2)
            self.assertEqual(rows[2]['storage']['owner'],200)
            self.assertEqual(rows[2]['storage']['weights_vram_bytes'],202)
            self.assertIsNone(rows[8]['storage'])
            self.assertLess(rows[8]['storage_status'],0)
            self.assertEqual(rows[2]['http_wake_ready_ns']-rows[2]['http_wake_started_ns'],20)
            self.assertEqual(rows[3]['idle_after_ns'],0)
            self.assertEqual(rows[3]['http_waiting_connections'],3)
            self.assertEqual(rows[3]['http_active_connections'],4)
            self.assertEqual(rows[3]['http_unrouted_connections'],1)
            for instance in (2,3):
                row=rows[instance]
                self.assertEqual((row['management_status'],row['accounting_status']),(0,0))
                self.assertEqual((row['queued'],row['running']),(instance*10+1,instance))
                self.assertEqual((row['accounted_host_bytes'],row['accounted_device_bytes']),
                                 (100+instance,1000+instance))
            self.assertEqual((rows[8]['queued'],rows[8]['running']),(81,8))
            self.assertLess(rows[8]['accounting_status'],0)
            self.assertIsNone(rows[8]['accounted_device_bytes'])
            self.assertLess(rows[9]['management_status'],0)
            for key in ('queued','running','accounted_host_bytes','accounted_device_bytes',
                        'admitted','released','steps'):
                self.assertIsNone(rows[9][key])


if __name__=='__main__':unittest.main()
