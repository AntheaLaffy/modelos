/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_INSTANCE_PATH_H
#define MODELOS_INSTANCE_PATH_H
#include "core.h"
/* Parse a nonzero Instance ID without wrapping into another Instance. */
static inline int mos_http_instance_id(const char *text,const char **tail,u64 *id)
{
 if(!text||!tail||!id||*text<'0'||*text>'9')return -22;
 u64 value=0;
 do {
  u64 digit=(u64)(*text-'0');
  if(value>(~(u64)0-digit)/10)return -22;
  value=value*10+digit;text++;
 }while(*text>='0'&&*text<='9');
 if(!value)return -22;
 *id=value;*tail=text;return 0;
}
#endif
