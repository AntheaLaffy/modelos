// SPDX-License-Identifier: MIT
/* Guest-only address evidence, with the guest parked for host-side pagemap capture. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <glob.h>
void l2_snapshot(const char *label)
{
 char path[256],line[1024];unsigned long start,end;
 snprintf(path,sizeof(path),"/trace/maps-%s.txt",label);
 FILE *out=fopen(path,"w"),*maps=fopen("/proc/self/maps","r");
 snprintf(path,sizeof(path),"/trace/pages-%s.tsv",label);FILE *pages=fopen(path,"w");
 int fd=open("/proc/self/pagemap",O_RDONLY);
 if(!out||!maps||!pages||fd<0)_exit(110);
 while(fgets(line,sizeof(line),maps)) {
  if(!strstr(line,"/dev/nvidia"))continue;
  fputs(line,out);
  if(sscanf(line,"%lx-%lx",&start,&end)!=2)_exit(111);
  for(unsigned long va=start;va<end;va+=4096) {
   uint64_t entry=0;
   if(pread(fd,&entry,8,(va/4096)*8)!=8)_exit(112);
   fprintf(pages,"%lx\t%016llx\n",va,(unsigned long long)entry);
  }
 }
 close(fd);fclose(pages);fclose(maps);fclose(out);
 snprintf(path,sizeof(path),"/trace/guest-resources-%s.txt",label);out=fopen(path,"w");
 glob_t paths;
 if(!out)_exit(115);
 if(!glob("/sys/bus/pci/devices/*/resource",0,NULL,&paths)) {
  for(size_t i=0;i<paths.gl_pathc;i++) {
   FILE *f=fopen(paths.gl_pathv[i],"r");if(!f)continue;
   fprintf(out,"RESOURCE %s\n",paths.gl_pathv[i]);
   while(fgets(line,sizeof(line),f))fputs(line,out);
   fclose(f);
  }
  globfree(&paths);
 }
 fclose(out);
 /* Export successful driver IO-remap metadata without reading the mapped window. */
 snprintf(path,sizeof(path),"/trace/remaps-%s.tsv",label);out=fopen(path,"w");
 FILE *tape=fopen("/proc/l2trace","rb");
 struct {uint64_t seq,time,address;uint32_t kind,size;} h;
 unsigned char discard[65536];
 if(!tape||!out)_exit(116);
 while(fread(&h,1,sizeof(h),tape)==sizeof(h)) {
  if(h.kind==12 && h.size==40) {
   uint64_t v[5];if(fread(v,1,40,tape)!=40)_exit(117);
   if(h.address==(uint64_t)getpid())fprintf(out,"%llx %llx %llx\n",(unsigned long long)v[0],(unsigned long long)v[1],(unsigned long long)v[2]);
  }else {
   uint32_t left=h.size;
   while(left){size_t n=left>sizeof(discard)?sizeof(discard):left;if(fread(discard,1,n,tape)!=n)_exit(118);left-=n;}
  }
 }
 fclose(tape);fclose(out);
 snprintf(path,sizeof(path),"/trace/ready-%s",label);FILE *ready=fopen(path,"w");
 if(!ready)_exit(113);
 fputs("ready\n",ready);fclose(ready);
 snprintf(path,sizeof(path),"/trace/ack-%s",label);
 for(unsigned i=0;i<6000;i++){if(!access(path,F_OK))return;usleep(10000);}
 _exit(114);
}
