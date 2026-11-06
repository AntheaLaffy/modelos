/* SPDX-License-Identifier: GPL-2.0-only */
/* Firmware format/opcodes and MDIO modes from Linux r8169_firmware.c.
 * Hardware accessors below return errors; a failed firmware instruction does
 * not silently become register data. Only hash-pinned blobs enter the build. */
static u32 r8126_word(const u8 *p){u32 v;memcpy(&v,p,4);return v;}
static int r8126_firmware(const u8 *data,unsigned bytes)
{
 unsigned start=0,count=bytes/4;
 if(bytes<4)return -EINVAL;
 if(!r8126_word(data)){
  if(bytes<45)return -EINVAL;
  u8 sum=0;for(unsigned i=0;i<bytes;i++)sum+=data[i];if(sum)return -EINVAL;
  start=r8126_word(data+36);count=r8126_word(data+40);
  if(start>bytes||count>(bytes-start)/4)return -EINVAL;
 }else if(bytes&3)return -EINVAL;
 for(unsigned i=0;i<count;i++){
  u32 a=r8126_word(data+start+4*i),op=a>>28,reg=(a>>16)&4095,v=a&65535;
  switch(op){
  case 0:case 1:case 2:case 7:case 8:case 12:case 14:break;
  case 3:if(reg>i)return -EINVAL;break;
  case 4:if(v>1)return -EINVAL;break;
  case 9:if(i+2>=count)return -EINVAL;break;
  case 10:case 11:case 13:if(i+1+reg>=count)return -EINVAL;break;
  default:return -EINVAL;
  }
 }
 unsigned base=0xa400,reads=0;u16 previous=0;bool mac=false;
 u64 deadline=role_tsc()+60*role_tsc_hz;
 for(unsigned i=0;i<count;i++){
  if(role_tsc()>deadline)return -ETIMEDOUT;
  u32 a=r8126_word(data+start+4*i),op=a>>28,reg=(a>>16)&4095,v=a&65535;
  if(op==0||op==8||op==12){
   if(reg==31&&!mac){
    if(op==0){previous=base==0xa400?0:base>>4;reads++;}
    else base=(op==12?previous:v)?(op==12?previous:v)<<4:0xa400;
    continue;
   }
   if(reg==31&&mac&&op!=0){base=(op==12?previous:v)<<4;continue;}
   unsigned addr=mac?base+reg:base+2*(base==0xa400?reg:reg-16);
   if(addr>65534||(addr&1))return -EINVAL;
   if(op==0){int value=mac?r8126_mac_read(addr):r8126_phy_read(addr);if(value<0)return value;previous=value;reads++;}
   else if(mac)r8126_mac_write(addr,op==12?previous:v);
   else{int rc=r8126_phy_write(addr,op==12?previous:v);if(rc)return rc;}
  }else switch(op){
   case 1:previous|=v;break;
   case 2:previous&=v;break;
   case 3:i-=reg+1;break;
   case 4:mac=!!v;break;
   case 7:reads=0;break;
   case 9:if(reads==v)i++;break;
   case 10:if(previous==v)i+=reg;break;
   case 11:if(previous!=v)i+=reg;break;
   case 13:i+=reg;break;
   case 14:while(v--)udelay(1000);break;
  }
 }
 return 0;
}
