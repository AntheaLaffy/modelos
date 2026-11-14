/* SPDX-License-Identifier: MIT */
/* Included by the native owner. Discovery uses no GPU channel or mapping.
 * Source selection, directory bytes and decoded pointer tables remain held
 * until full Instance teardown, independently of temporary ELF upload RAM. */
static int source_descriptor_compatible(const struct mos_native_descriptor *d) {
    const struct mos_native_descriptor_header *h=&d->header;
    /* Transitional ABI boundary. The next owner-layout batch removes these
     * compiled-shape restrictions together with both-family dispatch and
     * catalogue adoption. Never interpret a foreign shape in today's arena. */
    if(h->family!=MOS_NATIVE_PROGRAM_FAMILY || h->layers!=MOS_NATIVE_LAYERS ||
       h->hidden!=MOS_NATIVE_HIDDEN || h->intermediate!=MOS_NATIVE_INTERMEDIATE ||
       h->query_heads!=MOS_NATIVE_QUERY_HEADS || h->kv_heads!=MOS_NATIVE_KV_HEADS ||
       h->head_dim!=MOS_NATIVE_HEAD_DIM || h->vocab!=MOS_NATIVE_VOCAB ||
       h->sequence!=MOS_NATIVE_MAX_SEQUENCE || h->output!=MOS_NATIVE_MAX_OUTPUT ||
       h->batch!=MOS_NATIVE_BATCH || h->rows!=MOS_NATIVE_ROWS || h->kv_slots!=MOS_NATIVE_KV_SLOTS ||
       h->attention_maximum!=MOS_NATIVE_ATTENTION_MAXIMUM ||
       h->key!=MOS_NATIVE_CATALOG_KEY ||
       strcmp(mos_native_descriptor_string(d,h->name),MOS_NATIVE_MODEL_NAME))return -EOPNOTSUPP;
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
    in.key=h->key;in.name=mos_native_descriptor_string(d,h->name);in.captured_kv=false;
    /* Training has its own paired descriptor schema; do not graft compiled
     * derivative pointers onto a foreign directory's inference weights. */
    if(source_lora_programs(&in)!=0 || source_loss_programs(&in)!=0)return -EOPNOTSUPP;
    model->runtime_image=in;model->input=&model->runtime_image;model->descriptor_bound=true;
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
        if(h.bytes!=model->input->bytes || memcmp(page,native_expected_header,sizeof(h)))return -EINVAL;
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
