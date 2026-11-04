/* SPDX-License-Identifier: MIT */
/* Reuse stock Linux softirq tracepoint timestamps for the reference guests. */
#include <sys/mount.h>
#include <sys/stat.h>
static int net_trace_write(const char *name,const char *value)
{
 char path[512];snprintf(path,sizeof(path),"/sys/kernel/tracing/%s",name);
 FILE *file=fopen(path,"w");if(!file)return-errno;
 int result=fputs(value,file)<0?-EIO:0;if(fclose(file)&&!result)result=-errno;return result;
}
int modelos_account_net_start(void)
{
 if(access("/sys/kernel/tracing/tracing_on",F_OK)&&mount("tracefs","/sys/kernel/tracing","tracefs",0,NULL))return-errno;
 const char *names[]={"tracing_on","current_tracer","buffer_size_kb","events/irq/softirq_entry/filter","events/irq/softirq_exit/filter","events/irq/softirq_entry/enable","events/irq/softirq_exit/enable","trace","tracing_on"};
 const char *values[]={"0","nop","1024","vec == 2 || vec == 3","vec == 2 || vec == 3","1","1","","1"};
 for(unsigned i=0;i<sizeof(names)/sizeof(*names);i++){int ret=net_trace_write(names[i],values[i]);if(ret)return ret;}return 0;
}
static uint64_t net_trace_timestamp(const char *begin)
{
 char *end;uint64_t seconds=strtoull(begin,&end,10),fraction=0;unsigned digits=0;
 if(*end=='.')for(end++;*end>='0'&&*end<='9';end++)if(digits++<9)fraction=fraction*10+*end-'0';
 while(digits++<9)fraction*=10;return seconds*1000000000+fraction;
}
int modelos_account_net_read(uint64_t *elapsed,uint64_t *events)
{
 int status=net_trace_write("tracing_on","0");if(status)return status;
 FILE *file=fopen("/sys/kernel/tracing/trace","r");if(!file)return-errno;
 char *line=NULL;size_t capacity=0;uint64_t starts[256][2]={{0}};*elapsed=*events=0;
 while(getline(&line,&capacity,file)>0){
  unsigned long buffered,written;
  if(sscanf(line,"# entries-in-buffer/entries-written: %lu/%lu",&buffered,&written)==2&&buffered!=written)status=-ENOSPC;
  char *event=strstr(line,": softirq_"),*cpu=strchr(line,'[');if(!event||!cpu)continue;
  unsigned c=strtoul(cpu+1,NULL,10);char *vec=strstr(event,"vec=");if(c>=256||!vec)continue;
  unsigned v=strtoul(vec+4,NULL,10);if(v!=2&&v!=3)continue;v-=2;
  char *timestamp=event;while(timestamp>line&&timestamp[-1]!=' '&&timestamp[-1]!='\t')timestamp--;
  uint64_t time=net_trace_timestamp(timestamp);
  if(strstr(event,"softirq_entry")){if(starts[c][v])status=-EIO;starts[c][v]=time;}
  else if(strstr(event,"softirq_exit")){if(!starts[c][v]||time<starts[c][v])status=-EIO;else{*elapsed+=time-starts[c][v];(*events)++;}starts[c][v]=0;}
 }
 for(unsigned c=0;c<256;c++)for(unsigned v=0;v<2;v++)if(starts[c][v])status=-EIO;
 free(line);fclose(file);return status;
}
