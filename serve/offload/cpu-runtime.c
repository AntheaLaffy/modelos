/* SPDX-License-Identifier: MIT */
/* Production CPU dispatcher ABI and the admitted expert catalogue. */
#include "platform.h"
#include "residency.c"
#include "strata-tier-data.h"
#include "offload-fixtures.h"
__attribute__((used,retain,visibility("default")))
const struct mos_strata_tier_image *mos_strata_initial_tier_image(void) {return &strata_tier_image;}

char *mos_strata_getenv(const char *name){return NULL;}
long mos_strata_strtol(const char *s,char **end,int base){role_panic("ROLE_CPU_RUNTIME_FATAL unexpected parser\n");__builtin_unreachable();}
int mos_strata_cxa_guard_acquire(unsigned long long *guard)
{
 for(;;){u64 value=__atomic_load_n(guard,__ATOMIC_ACQUIRE),expected=0;
  if(value&1)return 0;
  if(!value&&__atomic_compare_exchange_n(guard,&expected,256,0,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED))return 1;
  role_pause();
 }
}
void mos_strata_cxa_guard_release(unsigned long long *guard){__atomic_store_n(guard,1,__ATOMIC_RELEASE);}
void mos_strata_cxa_guard_abort(unsigned long long *guard){__atomic_store_n(guard,0,__ATOMIC_RELEASE);}
