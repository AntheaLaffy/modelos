/* SPDX-License-Identifier: MIT */
/* Included by the native owner. Discovery uses no GPU channel or mapping.
 * Source selection, directory bytes and decoded pointer tables remain held
 * until full Instance teardown, independently of temporary ELF upload RAM. */
static int source_descriptor_compatible(const struct mos_native_descriptor *d) {
    const struct mos_native_descriptor_header *h=&d->header;
    struct source_image shape={.program_family=h->family,.layer_count=h->layers,.hidden_size=h->hidden,
        .intermediate_size=h->intermediate,.query_heads=h->query_heads,.kv_heads=h->kv_heads,
        .head_dim=h->head_dim,.vocab_size=h->vocab,.sequence=h->sequence,.output=h->output,
        .batch=h->batch,.rows=h->rows,.kv_slots=h->kv_slots,.attention_maximum=h->attention_maximum};
    struct source_layout layout;int rc=source_layout_derive(&shape,&layout);if(rc)return rc;
    /* Catalogue labels are carried by the admitted input. Key 2 belongs to
     * the distinct Flash provider; it cannot disguise native bytes as Flash. */
    if(!h->key || h->key==2)return -EOPNOTSUPP;
    return mos_native_descriptor_qwen(d);
}
static int source_descriptor_bind(struct source_instance *model,const struct mos_native_descriptor *d) {
    int rc=source_descriptor_compatible(d);if(rc)return rc;
    const struct mos_native_descriptor_header *h=&d->header;
    const struct source_image *original=model->binding_input;
    if(!original || original->training_parameter_count || original->training_derivative_count ||
       original->training_forward_ids || original->training_initial || original->training_moments)return -EOPNOTSUPP;
    struct source_image in=*original;
    u64 at=ALIGN(h->bytes,512),tensor_bytes=(u64)h->tensor_count*sizeof(struct mos_native_tensor_source);
    u64 program_bytes=(u64)h->program_count*sizeof(struct mos_native_program_source);
    if(at>model->descriptor.bytes || tensor_bytes>model->descriptor.bytes-at ||
       program_bytes>model->descriptor.bytes-at-tensor_bytes)return -EINVAL;
    struct mos_native_tensor_source *t=role_va(model->descriptor.physical+at);
    struct mos_native_program_source *p=role_va(model->descriptor.physical+at+tensor_bytes);
    for(u32 i=0;i<h->tensor_count;i++){rc=mos_native_descriptor_tensor(d,i,&t[i]);if(rc)return rc;}
    for(u32 i=0;i<h->program_count;i++){rc=mos_native_descriptor_program(d,i,&p[i]);if(rc)return rc;}
    in.bytes=model->image_disk_bytes;in.tensors=t;in.programs=p;
    in.tensor_count=h->tensor_count;in.program_count=h->program_count;
    in.layer_count=h->layers;in.hidden_size=h->hidden;in.intermediate_size=h->intermediate;
    in.query_heads=h->query_heads;in.kv_heads=h->kv_heads;in.head_dim=h->head_dim;
    in.vocab_size=h->vocab;in.epsilon_bits=h->epsilon_bits;in.kv_slots=h->kv_slots;
    in.attention_maximum=h->attention_maximum;in.program_family=h->family;
    in.sequence=h->sequence;in.output=h->output;in.batch=h->batch;in.rows=h->rows;
    in.key=h->key;in.name=mos_native_descriptor_string(d,h->name);in.captured_kv=false;in.directory_required=false;
    /* Training has its own paired descriptor schema; do not graft compiled
     * derivative pointers onto a foreign directory's inference weights. */
    if(source_lora_programs(&in)!=0 || source_loss_programs(&in)!=0)return -EOPNOTSUPP;
    struct source_layout layout;rc=source_layout_derive(&in,&layout);if(rc)return rc;
    model->layout=layout;model->runtime_image=in;model->input=&model->runtime_image;model->descriptor_bound=true;
    model->training_programs=model->training_loss_programs=false;
    if(source_captured_owner==model)source_captured_owner=NULL;
    pr_info("ROLE_NATIVE_DIRECTORY_BOUND key=%llu family=%u layers=%u tensors=%u programs=%u bytes=%llu\n",
        in.key,in.program_family,in.layer_count,in.tensor_count,in.program_count,h->bytes);
    return 0;
}
static int source_image_header_poll(struct source_instance *model) {
    if(model->image_header_read)return 1;
    if(!model->image_header.allocated) {
        int rc=source_backing(model,&model->image_header,0,4,4096);if(rc)return rc;
    }
    u8 *page=role_va(model->image_header.physical);
    int rc=role_native_image_stream_read(model->image_reader,0,page,4096);if(rc)return rc<0?rc:-EIO;
    struct mos_native_model_header h;memcpy(&h,page,sizeof(h));
    if(memcmp(h.magic,"MOSNAT01",8) || h.bytes!=model->image_disk_bytes)return -EINVAL;
    if(h.version==2) {
#ifdef MOS_NATIVE_RUNTIME_ONLY
        return -EOPNOTSUPP;
#else
        if(model->input->directory_required)return -EOPNOTSUPP;
        if(h.bytes!=model->input->bytes || memcmp(page,native_expected_header,sizeof(h)))return -EINVAL;
#endif
    } else {
        struct mos_native_descriptor_locator loc;
        rc=mos_native_descriptor_locate(page,model->image_disk_bytes,&loc);if(rc)return rc;
    }
    model->image_header_read=true;return 0; /* one completed transport pass */
}
static int source_image_directory_poll(struct source_instance *model) {
    const u8 *page=role_va(model->image_header.physical);
    struct mos_native_model_header h;memcpy(&h,page,sizeof(h));
    if(h.version==2 || model->descriptor_bound)return 1;
    struct mos_native_descriptor_locator loc;
    int rc=mos_native_descriptor_locate(page,model->image_disk_bytes,&loc);if(rc)return rc;
    if(!model->descriptor.allocated) {
        u64 bytes=ALIGN(loc.bytes,512)+(u64)h.tensors*sizeof(struct mos_native_tensor_source)+
            (u64)h.programs*sizeof(struct mos_native_program_source);
        rc=source_backing(model,&model->descriptor,0,4,bytes);if(rc)return rc;
    }
    struct mos_native_descriptor d;
    rc=mos_native_descriptor_read_poll(&model->descriptor_read,model->image_reader,page,
        model->image_disk_bytes,role_va(model->descriptor.physical),model->descriptor.bytes,&d);
    if(rc!=1)return rc;
    rc=source_descriptor_bind(model,&d);return rc?rc:1;
}
