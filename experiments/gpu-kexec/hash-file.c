// SPDX-License-Identifier: MIT
#include <stdint.h>
#include <stdio.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdlib.h>
int main(int argc,char **argv)
{
 struct stat s;uint32_t h=2166136261U;int fd;
 if((argc!=2&&argc!=3)||(fd=open(argv[1],O_RDONLY))<0||fstat(fd,&s))return 1;
 char *end=NULL;uint64_t start=argc==3?strtoull(argv[2],&end,0):0;
 if(start>(uint64_t)s.st_size||(argc==3&&(!argv[2][0]||*end)))return 1;
 unsigned char *p=mmap(0,s.st_size,PROT_READ,MAP_PRIVATE,fd,0);
 if(p==MAP_FAILED)return 2;
 for(uint64_t i=start;i<(uint64_t)s.st_size;i++)h=(h^p[i])*16777619U;
 printf("%u\n",h);munmap(p,s.st_size);close(fd);return 0;
}
