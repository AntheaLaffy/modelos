/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_TEXT_HTTP_SERVICE_H
#define MODELOS_TEXT_HTTP_SERVICE_H
#ifdef __KERNEL__
#include <linux/types.h>
#else
#include <stddef.h>
#endif
struct mos_http_ops {
 void *(*allocate)(size_t);
 void (*release)(void *);
 int (*read)(void *,void *,size_t);
 int (*write)(void *,const void *,size_t);
 void *(*connect)(unsigned short);
 void (*close)(void *);
 int (*open_text)(const void *,size_t,void *,size_t);
 int (*event_text)(unsigned int,unsigned int,unsigned int,void *,size_t);
 void (*drop_text)(unsigned int);
 void (*profile)(unsigned int,unsigned long long[6]);
 unsigned long long (*cpu_clock)(void);
 void (*complete)(unsigned long long);
};
int mos_http_serve(void *,const struct mos_http_ops *);
#endif
