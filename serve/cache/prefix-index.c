/* SPDX-License-Identifier: MIT */
#include "prefix-index.h"
void mos_prefix_index_init(struct mos_prefix_index *t,struct mos_prefix_node *nodes,mos_mem_u32 count)
{
 *t=(struct mos_prefix_index){0};
 for(mos_mem_u32 i=0;i<count;i++) {
  nodes[i]=(struct mos_prefix_node){.next=t->free};t->free=nodes+i;
 }
}
static struct mos_prefix_node *take(struct mos_prefix_index *t)
{
 struct mos_prefix_node *n=t->free;
 if(n){t->free=n->next;*n=(struct mos_prefix_node){0};}
 return n;
}
static void give(struct mos_prefix_index *t,struct mos_prefix_node *n)
{*n=(struct mos_prefix_node){.next=t->free};t->free=n;}
static struct mos_prefix_node **edge(struct mos_prefix_node *n,mos_mem_u32 token)
{
 struct mos_prefix_node **p=&n->child;
 while(*p&&(*p)->key[n->length]!=token)p=&(*p)->next;
 return p;
}
int mos_prefix_index_insert(struct mos_prefix_index *t,const mos_mem_u32 *key,mos_mem_u64 length,void *value)
{
 if(!t||!key||!length||!value)return -22;
 struct mos_prefix_node *parent=&t->root;
 for(;;) {
  struct mos_prefix_node **link=edge(parent,key[parent->length]),*old=*link;
  if(!old) {
   struct mos_prefix_node *n=take(t);if(!n)return -28;
   *n=(struct mos_prefix_node){.key=key,.length=length,.value=value,.parent=parent};
   *link=n;return 0;
  }
  mos_mem_u64 common=parent->length;
  while(common<length&&common<old->length&&key[common]==old->key[common])common++;
  if(common==old->length) {
   if(common<length){parent=old;continue;}
   if(old->value)return -17;
   old->value=value;old->key=key;return 0;
  }
  /* Preallocate the whole split before changing any link. */
  struct mos_prefix_node *branch=take(t);if(!branch)return -28;
  struct mos_prefix_node *leaf=0;
  if(common<length) {
   leaf=take(t);if(!leaf){give(t,branch);return -28;}
   *leaf=(struct mos_prefix_node){.key=key,.length=length,.value=value,.parent=branch};
  }
  *branch=(struct mos_prefix_node){.key=key,.length=common,.value=leaf?0:value,
   .parent=parent,.child=old,.next=old->next};
  old->next=leaf;old->parent=branch;*link=branch;return 0;
 }
}
const struct mos_prefix_node *mos_prefix_index_longest(const struct mos_prefix_index *t,
 const mos_mem_u32 *key,mos_mem_u64 limit)
{
 if(!t||!key||!limit)return 0;
 const struct mos_prefix_node *parent=&t->root,*best=0;
 while(parent->length<limit) {
  const struct mos_prefix_node *n=parent->child;
  while(n&&n->key[parent->length]!=key[parent->length])n=n->next;
  if(!n||n->length>limit)break;
  mos_mem_u64 i=parent->length;
  while(i<n->length&&key[i]==n->key[i])i++;
  if(i<n->length)break;
  if(n->value)best=n;
  parent=n;
 }
 return best;
}
void *mos_prefix_index_remove(struct mos_prefix_index *t,const mos_mem_u32 *key,mos_mem_u64 length)
{
 const struct mos_prefix_node *found=mos_prefix_index_longest(t,key,length);
 if(!found||found->length!=length)return 0;
 struct mos_prefix_node *n=(struct mos_prefix_node *)found;
 void *value=n->value;n->value=0;
 while(n!=&t->root) {
  struct mos_prefix_node *parent=n->parent;
  if(!n->value&&(!n->child||!n->child->next)) {
   struct mos_prefix_node **link=&parent->child;
   while(*link!=n)link=&(*link)->next;
   struct mos_prefix_node *child=n->child;
   if(child){child->parent=parent;child->next=n->next;*link=child;}
   else *link=n->next;
   give(t,n);
  } else if(!n->value)n->key=n->child->key;
  n=parent;
 }
 return value;
}
