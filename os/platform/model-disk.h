/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_MODEL_DISK_H
#define MODELOS_MODEL_DISK_H
/* External model extents retain their own device ordinal. Native v2+ reads
 * its whole MOSNAT01 disk; v4 Flash parts name bounded offsets in one model
 * container. Boot sectors never stand in for those device byte ranges. */
static inline int mos_model_disk_external(unsigned version,unsigned kind,
    unsigned device,unsigned long long physical,unsigned long long sector,
    unsigned crc)
{
    if(device<1 || device>8 || physical)return 0;
    if(kind==6)return (version==2 || version==3 || version==4) && !sector && !crc;
    return version==4 && (kind==7 || kind==8) && sector;
}
/* v3+ kind8 names its own model data disk; other descriptors keep zero. */
static inline int mos_model_disk_source_valid(unsigned version,unsigned kind,unsigned device)
{
    return (version==3 || version==4) && kind==8 ? device>=1 && device<=8 : device==0;
}
static inline const char *mos_model_disk_name(unsigned device)
{
    static const char names[8][10]={"model-vda","model-vdb","model-vdc","model-vdd","model-vde","model-vdf","model-vdg","model-vdh"};
    return device>=1 && device<=8?names[device-1]:0;
}
#endif
