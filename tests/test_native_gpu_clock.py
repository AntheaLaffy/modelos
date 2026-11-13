"""Execute the real restore prefix and clock reader with CPU MMIO fixtures.

No kernel build, GPU implementation/context or descriptor rewriting. The
native early return must inherit the SAME timer mapping as captured restore.
"""
from pathlib import Path
import subprocess
import tempfile
import unittest


class NativeGpuClock(unittest.TestCase):
    def test_native_early_return_has_a_clock_and_map_failures_cannot_be_hidden(self):
        source = Path('serve/platform/restore.c').read_text()
        start = source.index('static u64 state_gpu_time(')
        reader = source[start:source.index('struct state_resource {', start)]
        start = source.index('int m3_generic_start(struct pci_dev *gpu) {')
        end = source.index('    end = role_now_ns();', start)
        # Actual production entry through BOTH early returns. The captured
        # continuation is outside this regression's boundary and returns23.
        prefix = source[start:end]+'    return 23;\n}\n'
        fixture = r'''
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#define __iomem
typedef uint32_t u32;typedef uint64_t u64;
enum {EINVAL=22,ENOMEM=12,ENODEV=19,NATIVE_CHANNELS=4};
struct pci_dev {int unused;};struct l1_context {int unused;};struct m3_native_context {int unused;};
static struct {void *timer;} state_profile;
static u32 mmio[1024];static unsigned maps,starts;static int image_rc,context_rc,bar_ok=1,map_ok=1;
static u64 role_now_ns(void){return 1;}
static int role_gpu_image_wait(void){return image_rc;}
static u64 pci_resource_start(struct pci_dev *g,unsigned i){return 0xf0000000ULL;}
static int m3_bar_range(struct pci_dev *g,u64 at,u64 bytes){assert(at==0xf0bb0000ULL&&bytes==4096);return bar_ok;}
static void *ioremap(u64 at,u64 bytes){maps++;return map_ok?mmio:NULL;}
static u32 readl(const void *p){return *(const u32*)p;}
static int m3_gpu_native_contexts(struct m3_native_context *p,unsigned n){return context_rc;}
static int native_context_start(struct pci_dev *g,const struct m3_native_context *p,unsigned n){starts++;assert(state_profile.timer==mmio);return 7;}
'''+reader+prefix+r'''
static void reset(void){state_profile.timer=NULL;maps=starts=0;image_rc=0;context_rc=2;bar_ok=map_ok=1;mmio[0x80/4]=0x12345678;mmio[0x84/4]=2;}
int main(void){struct pci_dev g={0};reset();assert(mos_gpu_clock()==0);
 assert(m3_generic_start(&g)==7&&starts==1&&maps==1);
 assert(mos_gpu_clock()==((2ULL<<32)|0x12345660));
 reset();context_rc=-ENODEV;assert(m3_generic_start(&g)==23&&starts==0&&maps==1&&mos_gpu_clock()!=0);
 reset();image_rc=-5;assert(m3_generic_start(&g)==-5&&!maps&&!starts&&!mos_gpu_clock());
 reset();bar_ok=0;assert(m3_generic_start(&g)==-EINVAL&&!maps&&!starts&&!mos_gpu_clock());
 reset();map_ok=0;assert(m3_generic_start(&g)==-ENOMEM&&maps==1&&!starts&&!mos_gpu_clock());
 reset();context_rc=0;assert(m3_generic_start(&g)==-EINVAL&&maps==1&&!starts);
 return 0;}
'''
        with tempfile.TemporaryDirectory(prefix='modelos-native-clock-') as directory:
            out=Path(directory);(out/'clock.c').write_text(fixture)
            subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror',
                            '-Wno-unused-parameter','-Wno-unused-variable',str(out/'clock.c'),
                            '-o',str(out/'clock')],check=True)
            subprocess.run([str(out/'clock')],check=True)


if __name__=='__main__':unittest.main()
