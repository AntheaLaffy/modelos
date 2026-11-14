/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../serve/cache/prefix-index.h"
static unsigned random_state=17;
static unsigned draw(void){random_state=random_state*1664525U+1013904223U;return random_state;}
int main(void)
{
 struct mos_prefix_index tree;struct mos_prefix_node nodes[256];
 mos_prefix_index_init(&tree,nodes,256);
 mos_mem_u32 a[]={1,2,3},b[]={1,2},c[]={1,9},q[]={1,2,3,4};
 assert(!mos_prefix_index_insert(&tree,a,3,a));
 assert(!mos_prefix_index_insert(&tree,b,2,b));
 assert(!mos_prefix_index_insert(&tree,c,2,c));
 assert(mos_prefix_index_longest(&tree,q,4)->value==a);
 assert(mos_prefix_index_longest(&tree,q,2)->value==b);
 assert(!mos_prefix_index_longest(&tree,q,1));
 assert(mos_prefix_index_insert(&tree,a,3,c)==-17);
 assert(mos_prefix_index_remove(&tree,b,2)==b);
 assert(!mos_prefix_index_longest(&tree,q,2));
 assert(mos_prefix_index_remove(&tree,a,3)==a);
 assert(mos_prefix_index_remove(&tree,c,2)==c&&!tree.root.child);
 /* Exhaustion halfway through a split leaves the existing key intact. */
 struct mos_prefix_node tiny[2];mos_prefix_index_init(&tree,tiny,2);
 assert(!mos_prefix_index_insert(&tree,a,3,a));
 assert(mos_prefix_index_insert(&tree,c,2,c)==-28);
 assert(mos_prefix_index_longest(&tree,a,3)->value==a);
 assert(mos_prefix_index_remove(&tree,a,3)==a);
 mos_mem_u32 *large=calloc(262144,sizeof(*large)),*other=calloc(262144,sizeof(*other));
 assert(large&&other);large[262143]=1;other[262143]=2;
 mos_prefix_index_init(&tree,nodes,256);
 assert(!mos_prefix_index_insert(&tree,large,262144,large));
 assert(!mos_prefix_index_insert(&tree,other,262144,other));
 assert(mos_prefix_index_remove(&tree,other,262144)==other);
 free(other);
 assert(mos_prefix_index_longest(&tree,large,262144)->value==large);
 assert(mos_prefix_index_remove(&tree,large,262144)==large);free(large);
 /* Compare random mutations to a linear reference, freeing removed key bytes
  * immediately so ASan checks representative lifetime, not merely results. */
 mos_mem_u32 *keys[80]={0};unsigned lengths[80]={0};
 for(unsigned round=0;round<20000;round++) {
  unsigned id=draw()%80;
  if(keys[id]) {
   assert(mos_prefix_index_remove(&tree,keys[id],lengths[id])==keys[id]);
   memset(keys[id],0xff,lengths[id]*sizeof(**keys));free(keys[id]);keys[id]=0;
  } else {
   lengths[id]=1+draw()%48;keys[id]=malloc(lengths[id]*sizeof(**keys));assert(keys[id]);
   for(unsigned j=0;j<lengths[id];j++)keys[id][j]=draw()%5;
   int rc=mos_prefix_index_insert(&tree,keys[id],lengths[id],keys[id]);
   if(rc==-17){free(keys[id]);keys[id]=0;}else assert(!rc);
  }
  mos_mem_u32 query[64];unsigned size=1+draw()%64;
  for(unsigned j=0;j<size;j++)query[j]=draw()%5;
  if(keys[id]) {
   unsigned n=lengths[id]<size?lengths[id]:size;
   memcpy(query,keys[id],n*sizeof(*query));
  }
  void *expected=0;unsigned best=0;
  for(unsigned j=0;j<80;j++)
   if(keys[j]&&lengths[j]<=size&&lengths[j]>best&&!memcmp(keys[j],query,lengths[j]*sizeof(*query))) {
    best=lengths[j];expected=keys[j];
   }
  const struct mos_prefix_node *match=mos_prefix_index_longest(&tree,query,size);
  assert((match?match->value:0)==expected);
 }
 for(unsigned j=0;j<80;j++)if(keys[j]) {
  assert(mos_prefix_index_remove(&tree,keys[j],lengths[j])==keys[j]);free(keys[j]);
 }
 assert(!tree.root.child);puts("prefix index: exact 256K keys, atomic capacity, randomized lifetime PASS");
}
