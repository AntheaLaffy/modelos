/* SPDX-License-Identifier: MIT */
/* Reuse SGLang's existing i64 small-copy cubin for host metadata staging.
 * An extra dependent QMD precedes each graph. No new GPU instructions.
 * Field one optionally stages the per-Request attention partition vector. */
static unsigned metadata_copy_roots[PRODUCTION_FRAME_COUNT],metadata_copy_count;
static NvU64 metadata_copy_root(struct executor *c,unsigned root)
{
 unsigned index;
 for(index=0;index<metadata_copy_count;index++)if(metadata_copy_roots[index]==root)break;
 NvU64 qa=command_gpu(c)+0x200000+index*0x200;
 if(index<metadata_copy_count)return qa;
 BUG_ON(index==ARRAY_SIZE(metadata_copy_roots));metadata_copy_roots[metadata_copy_count++]=root;
 unsigned region=production_is_decode(root)?0:1,bytes=region?metadata_regions[region].bytes:METADATA_DECODE_BYTES;
 NvU64 ca=command_gpu(c)+0xe00000+index*0x800;
 NvU32 q[96],cb[512];
 memcpy(q,c->nodes[METADATA_COPY_NODE].qmd,sizeof(q));
 if(c->system)memcpy(cb,(char *)c->r->host.cpu+cb_address(c,METADATA_COPY_NODE)-command_gpu(c),sizeof(cb));
 else memcpy_fromio(cb,(char __iomem *)c->r->local.cpu+COMMAND_OFFSET+cb_address(c,METADATA_COPY_NODE)-command_gpu(c),sizeof(cb));
 /* Three-source ABI; field one optionally carries split counts. BLOCK=256 i64. */
 memset((char *)cb+0x380,0,112);
 *(NvU64 *)((char *)cb+0x380)=c->r->host.gpu+metadata_regions[region].host;
 *(NvU64 *)((char *)cb+0x398)=c->r->local.gpu+metadata_regions[region].device;
 cb[(0x380+48)/4]=DIV_ROUND_UP(bytes,8);
 cb[(0x380+60)/4]=DIV_ROUND_UP(bytes,8);cb[(0x380+64)/4]=1;cb[(0x380+68)/4]=1;
 unsigned fields=1;
 if(PRODUCTION_HOST_SPLITS&&!region){
  fields=2;
  *(NvU64 *)((char *)cb+0x388)=c->r->host.gpu+metadata_regions[0].host+PRODUCTION_SPLIT_OFFSET;
  *(NvU64 *)((char *)cb+0x3a0)=c->r->local.gpu+PRODUCTION_SPLIT_DEVICE;
  cb[(0x380+52)/4]=PRODUCTION_SPLIT_WORDS;cb[(0x380+64)/4]=PRODUCTION_SPLIT_WORDS;
 }
 unsigned grid_y=DIV_ROUND_UP(bytes,2048);
 cb[0x370/4]=fields;cb[0x374/4]=grid_y;cb[0x378/4]=1;
 field(q,1279,1248,fields);field(q,1295,1280,grid_y);field(q,1327,1312,1);
 field(q,1375,1344,(NvU32)(ca>>6));field(q,1394,1376,ca>>38);
 field(q,288,288,0);field(q,291,291,0);field(q,625,624,3);field(q,639,639,0);
 field(q,336,336,1);field(q,339,337,3);field(q,340,340,1);field(q,350,350,1);field(q,415,384,qmd_address(c,root)>>8);
 store(c,ca-command_gpu(c),cb,sizeof(cb));store(c,qa-command_gpu(c),q,sizeof(q));return qa;
}
