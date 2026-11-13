"""Per-Instance management JSON uses scoped state and preserves unavailable data."""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest


class InstanceSnapshot(unittest.TestCase):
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
