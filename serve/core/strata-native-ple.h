/* SPDX-License-Identifier: MIT
 * Thin read-only block adapter. Hash and IQ4_NL arithmetic are existing Strata.
 * The production row-cache/dedup/prefetch worker is not yet ported; this is a
 * functional cold-row path, not a tuned Linux/ModelOS performance comparison.
 */
#include <asm/fpu/api.h>
#include <linux/crc32.h>
#include "strata-ple.h"
#include "strata-ple-data.h"
struct strata_ple_instance {
 struct mos_strata_disk *disk;struct mos_strata_reader reader;
 u32 rows[128];int previous[2];unsigned char *raw;float *output;
 u32 crc;u64 read_bytes,read_requests;bool gathered;
 unsigned gathers;
};
static void strata_ple_close(struct strata_ple_instance *p)
{
 mos_strata_disk_close(p->disk);vfree(p->reader.scratch);kvfree(p->raw);
 memset(p,0,sizeof(*p));
}
static int strata_ple_prepare(struct strata_ple_instance *p)
{
 const void *tokens=NULL;int ret;
 ret=strata_native_ram(NULL,STRATA_PLE_TOKENS_ALLOCATION,STRATA_PLE_TOKENS_OFFSET,STRATA_WINDOW_ROWS*4,&tokens);if(ret)return ret;
 kernel_fpu_begin();ret=mos_strata_ple_rows(tokens,p->previous,STRATA_WINDOW_ROWS,p->rows);kernel_fpu_end();
 if(ret)return ret;
 for(unsigned n=0;n<STRATA_WINDOW_ROWS*16;n++)if(p->rows[n]>=STRATA_PLE_TABLE_ROWS)return -EINVAL;
 p->gathered=false;memset(p->output,0xff,STRATA_WINDOW_ROWS*2560*4);return 0;
}
static int strata_ple_open(struct strata_ple_instance *p)
{
 const void *output=NULL;int ret;
 ret=mos_strata_file_validate(&strata_ple_file);if(ret)return ret;
 ret=strata_native_ram(NULL,STRATA_PLE_OUTPUT_ALLOCATION,STRATA_PLE_OUTPUT_OFFSET,STRATA_WINDOW_ROWS*2560*4,&output);if(ret)return ret;
 p->output=(float *)output;p->raw=kvzalloc(128*90,GFP_KERNEL);
 p->reader.capacity=4096;p->reader.scratch=vzalloc(p->reader.capacity);
 if(!p->raw || !p->reader.scratch)return -ENOMEM;
 ret=mos_strata_disk_open("vda",&p->disk);if(ret)return ret;p->reader.disk=p->disk;
 p->previous[0]=strata_ple_initial_history[0];p->previous[1]=strata_ple_initial_history[1];
 /* Poison captured PLE bytes: only real disk reads may replace this buffer. */
 return STATE_HAS_FULL_PROMPT?0:strata_ple_prepare(p);
}
static int strata_ple_gather(struct strata_ple_instance *p)
{
 struct mos_strata_io_stats before,after;int ret=0;
 if(p->gathered)return -EBUSY;
 mos_strata_disk_stats(p->disk,&before);
 for(unsigned n=0;n<STRATA_WINDOW_ROWS*16;n++){
  ret=mos_strata_file_read(&p->reader,&strata_ple_file,STRATA_PLE_TABLE_OFFSET+(u64)p->rows[n]*90,p->raw+n*90,90);
  if(ret)break;
 }
 mos_strata_disk_stats(p->disk,&after);
 p->read_bytes=after.read_bytes-before.read_bytes;p->read_requests=after.read_requests-before.read_requests;
 if(!ret){
  kernel_fpu_begin();
  for(unsigned n=0;n<STRATA_WINDOW_ROWS*16;n++)mos_strata_ple_decode_iq4(p->raw+n*90,p->output+n*160);
  kernel_fpu_end();
  p->crc=crc32_le(~0U,p->output,STRATA_WINDOW_ROWS*2560*4)^~0U;
  if(!STATE_HAS_TCP && !p->gathers && p->crc!=STRATA_PLE_CRC)ret=-EILSEQ;
 }
 p->gathered=!ret;p->gathers++;
 pr_info("STRATA_NATIVE_PLE result=%d rows=%u output_bytes=%u crc=%08x first_expected=%08x first_gate=%u disk_bytes=%llu disk_requests=%llu IQ4_NL=1 page_cache=none prefetch=none cpl=0 mm=none no_TCP=%u no_request_token_gate=1\n",ret,STRATA_WINDOW_ROWS*16,STRATA_WINDOW_ROWS*2560*4,p->crc,STRATA_PLE_CRC,!STATE_HAS_TCP && p->gathers==1,p->read_bytes,p->read_requests,!STATE_HAS_TCP);
 return ret;
}
