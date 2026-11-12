// SPDX-License-Identifier: MIT
/* CPU-only CUDA ELF decoding; checked against the toolkit's cuobjdump. */
#include <elf.h>
struct parameter {unsigned offset,size;};
struct kernel_info {char *name;int registers,shared;unsigned count,module_id;struct parameter params[256];struct kernel_info *next;};
struct function_info {void *function;struct kernel_info *info;struct function_info *next;};
struct module_info {void *module;unsigned id;struct module_info *next;};
static struct kernel_info *kernel_infos;
static struct function_info *function_infos;
static struct module_info *module_infos;
static void forget_module_abi(unsigned id) {
 for(struct module_info *m=module_infos;m;m=m->next)if(m->id==id)m->id=0;
 for(struct function_info **p=&function_infos;*p;) {
  struct function_info *f=*p;
  if(id&&f->info->module_id==id){*p=f->next;free(f);}else p=&f->next;
 }
}
static unsigned module_abi(void *module) {
 for(struct module_info *m=module_infos;m;m=m->next)if(m->module==module)return m->id;
 return 0;
}
static void bind_module_abi(void *module,unsigned id) {
 struct module_info *m=module_infos;
 while(m&&m->module!=module)m=m->next;
 if(m) {
  if(m->id!=id&&m->id)forget_module_abi(m->id);
 } else {m=calloc(1,sizeof(*m));if(!m)return;m->module=module;m->next=module_infos;module_infos=m;}
 m->id=id;
}
static int bind_function_abi(void *function,void *module,const char *name) {
 for(struct function_info **p=&function_infos;*p;) {
  struct function_info *f=*p;
  if(f->function==function){*p=f->next;free(f);}else p=&f->next;
 }
 unsigned id=module_abi(module);struct kernel_info *found=NULL;
 if(!id)return 0;
 for(struct kernel_info *k=kernel_infos;k;k=k->next)if(k->module_id==id&&!strcmp(k->name,name)) {
  if(found)return 0;
  found=k;
 }
 if(!found)return 0;
 struct function_info *f=calloc(1,sizeof(*f));if(!f)return 0;
 f->function=function;f->info=found;f->next=function_infos;function_infos=f;return 1;
}
static unsigned elf_u16(const void *p){unsigned short v;memcpy(&v,p,2);return v;}
static unsigned elf_u32(const void *p){unsigned v;memcpy(&v,p,4);return v;}
static void read_module(const unsigned char *b,size_t bytes) {
 if(bytes<sizeof(Elf64_Ehdr)||memcmp(b,ELFMAG,4))return;
 const Elf64_Ehdr *e=(const void*)b;
 if(e->e_shentsize!=sizeof(Elf64_Shdr)||e->e_shoff+(size_t)e->e_shnum*sizeof(Elf64_Shdr)>bytes||e->e_shstrndx>=e->e_shnum)return;
 const Elf64_Shdr *s=(const void*)(b+e->e_shoff);
 if(s[e->e_shstrndx].sh_offset+s[e->e_shstrndx].sh_size>bytes)return;
 const char *names=(const void*)(b+s[e->e_shstrndx].sh_offset);
 for(unsigned i=0;i<e->e_shnum;i++) {
  if(s[i].sh_name>=s[e->e_shstrndx].sh_size)continue;
  const char *name=names+s[i].sh_name;if(strncmp(name,".text.",6))continue;
  struct kernel_info *k=calloc(1,sizeof(*k));k->name=strdup(name+6);k->registers=-1;k->next=kernel_infos;kernel_infos=k;
  for(unsigned j=0;j<e->e_shnum;j++) {
   if(s[j].sh_name>=s[e->e_shstrndx].sh_size)continue;
   const char *n=names+s[j].sh_name;
   if(!strncmp(n,".nv.shared.",11)&&!strcmp(n+11,k->name))k->shared=s[j].sh_size;
   if(s[j].sh_offset+s[j].sh_size>bytes||strncmp(n,".nv.info.",9)||strcmp(n+9,k->name))continue;
   const unsigned char *info=b+s[j].sh_offset;size_t length=s[j].sh_size;
   for(size_t at=0;at+4<=length;) {
    unsigned format=info[at],kind=info[at+1],size=format==4?elf_u16(info+at+2):0;
    if(at+4+size>length)break;
    if(format==4&&kind==0x17&&size==12) {
     unsigned ordinal=elf_u16(info+at+8),offset=elf_u16(info+at+10),width=elf_u32(info+at+12)>>18;
     if(ordinal<256){k->params[ordinal]=(struct parameter){offset,width};if(k->count<=ordinal)k->count=ordinal+1;}
    }
    at+=4+size;
   }
  }
  for(unsigned j=0;j<e->e_shnum;j++) {
   if(s[j].sh_name>=s[e->e_shstrndx].sh_size||s[j].sh_offset+s[j].sh_size>bytes||strcmp(names+s[j].sh_name,".nv.info")||s[j].sh_link>=e->e_shnum)continue;
   const Elf64_Shdr *symbols=s+s[j].sh_link;
   if(symbols->sh_entsize!=sizeof(Elf64_Sym)||symbols->sh_offset+symbols->sh_size>bytes||symbols->sh_link>=e->e_shnum)continue;
   const Elf64_Shdr *strings=s+symbols->sh_link;if(strings->sh_offset+strings->sh_size>bytes)continue;
   const unsigned char *info=b+s[j].sh_offset;size_t length=s[j].sh_size;
   for(size_t at=0;at+4<=length;) {
    unsigned format=info[at],kind=info[at+1],size=format==4?elf_u16(info+at+2):0;
    if(at+4+size>length)break;
    if(format==4&&kind==0x2f&&size==8) {
     unsigned index=elf_u32(info+at+4);
     if((size_t)(index+1)*sizeof(Elf64_Sym)<=symbols->sh_size) {
      const Elf64_Sym *sym=(const void*)(b+symbols->sh_offset+index*sizeof(*sym));
      if(sym->st_name<strings->sh_size&&!strcmp((const char*)b+strings->sh_offset+sym->st_name,k->name))k->registers=elf_u32(info+at+8);
     }
    }
    at+=4+size;
   }
  }
 }
}
/* The Triton hook supplies the exact function handle outside the CUDA callback. */
void modelos_bind_function(void *function,const void *blob,size_t bytes,const char *name) {
 pthread_mutex_lock(&lock);read_module(blob,bytes);
 struct kernel_info *k=kernel_infos;while(k&&strcmp(k->name,name))k=k->next;
 if(k){struct function_info *f=calloc(1,sizeof(*f));f->function=function;f->info=k;f->next=function_infos;function_infos=f;}
 pthread_mutex_unlock(&lock);
}
/* Driver-param metadata may be bound OUTSIDE every CUDA/CUPTI callback,
 * after a warm call has returned. Same mangled names can occur in modules
 * with different ABIs; the actual CUfunction, not a name, is authoritative. */
int modelos_bind_function_layout(void *function,const char *name,int registers,
                                int shared,const unsigned *layout,unsigned count) {
 if(!function||!name||!*name||registers<1||registers>255||shared<0||!layout||!count||count>256)return -1;
 for(unsigned i=0;i<count;i++)if(!layout[2*i+1]||layout[2*i]>4096||layout[2*i+1]>4096-layout[2*i])return -1;
 struct kernel_info *k=calloc(1,sizeof(*k));struct function_info *f=calloc(1,sizeof(*f));
 if(!k||!f){free(k);free(f);return -1;}
 k->name=strdup(name);if(!k->name){free(k);free(f);return -1;}
 k->registers=registers;k->shared=shared;k->count=count;
 for(unsigned i=0;i<count;i++)k->params[i]=(struct parameter){layout[2*i],layout[2*i+1]};
 f->function=function;f->info=k;
 pthread_mutex_lock(&lock);k->next=kernel_infos;kernel_infos=k;f->next=function_infos;function_infos=f;pthread_mutex_unlock(&lock);
 return 0;
}
static struct kernel_info *find_kernel(void *function,const char *name) {
 for(struct function_info *f=function_infos;f;f=f->next)if(f->function==function)return f->info;
 struct kernel_info *found=NULL;
 for(struct kernel_info *k=kernel_infos;k;k=k->next)if(!strcmp(k->name,name)) {
  if(found&&(found->count!=k->count||memcmp(found->params,k->params,sizeof(k->params))))return NULL;
  found=k;
 }
 return found;
}
