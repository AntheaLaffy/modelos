"""Observe original GPU operands after a completed model retirement.

Runs inside GDB on the existing guest. No function is called or injected into
the kernel. Only the original PRAMIN selector is temporarily written/restored.
"""
import json
from pathlib import Path
import struct
import sys
import traceback
import gdb


def command_roots(native,read,root):
    """Keep actual retained CPU command bytes, including headless Programs."""
    compiler=native['compiler'];current=native['current']['Some']['__0']
    storage,encoding=current['storage'],current['encoding']
    entries=compiler['registry']['entries'];registry=[]
    for i in range(int(entries['length'])):
        entry=entries['data_ptr'][i]['kernel'];name=entry['_name']
        resources={key:int(entry['resources'][key]) for key in
            ('program','code_bytes','registers','barriers','shared_section_bytes','local_bytes','parameter_base','parameter_bytes')}
        registry.append(dict(name=read(int(name['data_ptr']),int(name['length'])).decode(),resources=resources))
    descriptors=read(int(storage['descriptor_bytes']['data_ptr']),int(encoding['used']))
    push=read(int(storage['push_words']['data_ptr']),int(encoding['words'])*4)
    region=storage['descriptors'];base=int(region['mapping'].dereference()['va'])+int(region['offset'])
    root.mkdir(exist_ok=True)
    (root/'descriptors.bin').write_bytes(descriptors);(root/'push.bin').write_bytes(push)
    (root/'registry.json').write_text(json.dumps(dict(descriptor_va=base,entries=registry),indent=2)+'\n')
    return registry,descriptors,push,base


def locate(native,read,root):
    """Read fields through this artifact's DWARF, without executing a method."""
    compiler=native['compiler']
    try:
        hybrid=compiler['hybrid']['Some']['__0']
    except (KeyError,gdb.error):
        hybrid=None
    if hybrid is not None:
        from tests.support.gpu_observation import kernel_parameters,hybrid_operand_views,hybrid_logit_shape
        current=native['current']['Some']['__0']
        storage,encoding=current['storage'],current['encoding']
        registry,descriptors,push,base=command_roots(native,read,root)
        matches=[entry['resources'] for entry in registry if entry['name']=='softcap_inplace_logits_kernel']
        if len(matches)!=1:
            raise ValueError('Hybrid logits observation needs its sole original cast entry')
        entry=matches[0]
        banks=kernel_parameters(push,descriptors,base,int(entry['program']),
            int(entry['parameter_base']),int(entry['parameter_bytes']))
        if len(banks)!=1 or len(banks[0]['parameters'])!=48:
            raise ValueError('Hybrid sampled Program needs one original 48-byte logit cast')
        bank=banks[0]
        head,count,stride,logits=struct.unpack_from('<QIIQ',bank['parameters'])
        extra={}
        try:
            embedding=next(e['resources'] for e in registry if 'indexSelectSmallIndex' in e['name'])
            quant=next(e['resources'] for e in registry if 'quantize_with_block_size' in e['name'] and e['resources']['parameter_bytes']==52)
            def parameters(resource):
                return kernel_parameters(push,descriptors,base,resource['program'],
                    resource['parameter_base'],resource['parameter_bytes'])
            inputs=parameters(embedding)
            quants=parameters(quant)
            if len(inputs)!=1 or not quants:
                raise ValueError('Original sampled Program lacks embedding or head quantization')
            extra=hybrid_operand_views(inputs[0]['parameters'],quants[-1]['parameters'])
            (root/'embedding-parameters.bin').write_bytes(inputs[0]['parameters'])
            (root/'head-quantization-parameters.bin').write_bytes(quants[-1]['parameters'])
            maps=encoding['operands']
            extra['mappings']=[]
            for i in range(int(maps['length'])):
                held=maps['data_ptr'][i].dereference()
                extra['mappings'].append(dict(va=int(held['va']),bytes=int(held['bytes']),
                    granule=int(held['granule']),root_tier=int(held['root']['tier']),root_address=int(held['root']['address'])))
            port=hybrid['metadata'].dereference()
            destination=port['destination']
            destination_va=int(destination['mapping'].dereference()['va'])+int(destination['offset'])
            ids=extra['views'][0]
            offset=ids['address']-destination_va
            if offset<0 or ids['bytes']>int(port['cpu']['length'])-offset:
                raise ValueError('Original input IDs do not fit the coherent metadata source')
            cpu=read(int(port['cpu']['data_ptr'])+offset,ids['bytes'])
            (root/'input-ids.cpu.i64').write_bytes(cpu)
            extra['cpu_input_ids']=list(struct.unpack('<%dQ'%(len(cpu)//8),cpu))
            marker='MODELOS_QWEN35_STAGE_OBSERVATION'
            if (gdb.lookup_global_symbol('modelos_models::qwen3_5::observation::'+marker)
                    or gdb.lookup_global_symbol(marker)) is not None:
                from tests.support.gpu_observation import stage_views
                model=hybrid['model'].dereference()
                schema=model['schema'];header=schema['directory']['header']
                raw=read(int(schema['data']['data_ptr']),56)
                kh,vh,kd,vd=struct.unpack_from('<4I',raw,40)
                geometry=dict(layers=int(header['layers']),hidden=int(header['hidden']),
                    intermediate=int(header['intermediate']),packed=2*(kh*kd+vh*vd),gates=2*vh,value=vh*vd)
                if (gdb.lookup_global_symbol('modelos_models::qwen3_5::observation::MODELOS_QWEN35_ATTENTION_OBSERVATION') or gdb.lookup_global_symbol('MODELOS_QWEN35_ATTENTION_OBSERVATION')):
                    geometry.update(query=int(header['query_heads'])*int(header['head_dim']),key=int(header['kv_heads'])*int(header['head_dim']))
                extra['stage_geometry']=geometry
                workspace=hybrid['workspace']['mapping'].dereference()
                extra['views'].extend(stage_views(int(workspace['va']),**geometry))
        except Exception as error:
            extra['error']=repr(error)
        mapping=hybrid['workspace']['mapping'].dereference()
        identity=mapping['id']
        shape=hybrid_logit_shape(bank['parameters'],extra)
        return dict(architecture='qwen3_5',operand_inputs=extra,mapping=dict(va=int(mapping['va']),bytes=int(mapping['bytes']),
            granule=int(mapping['granule']),root_tier=int(mapping['root']['tier']),
            root_address=int(mapping['root']['address'])),
            object={k:int(identity[k]) for k in ('namespace','slot','generation')},
            channel=int(native['queue_id']),**shape,logits_address=logits,head_address=head,
            cast_qmd=bank['qmd'],cast_cb0=bank['cb0'],cast_input_stride=stride,
            readback_cpu=int(compiler['readback']['cpu']['data_ptr']))
    automatic=compiler['automatic']['Some']['__0']
    forward=automatic['forward'].dereference()['Some']['__0']['config']
    mapping=automatic['workspace']['mapping'].dereference()
    identity=mapping['id']
    return dict(mapping=dict(va=int(mapping['va']),bytes=int(mapping['bytes']),
        granule=int(mapping['granule']),root_tier=int(mapping['root']['tier']),
        root_address=int(mapping['root']['address'])),
        object={k:int(identity[k]) for k in ('namespace','slot','generation')},
        channel=int(native['queue_id']),vocabulary=int(forward['vocab_size']),
        logits_address=int(forward['logits_f32']),head_address=int(forward['logits']),
        readback_cpu=int(compiler['readback']['cpu']['data_ptr']))


def hidden_stages(native, read):
    """Locate only the original fixed diagnostic prefix, without a head Op."""
    from tests.support.gpu_observation import stage_views
    marker='MODELOS_QWEN35_STAGE_OBSERVATION'
    if not (gdb.lookup_global_symbol('modelos_models::qwen3_5::observation::'+marker)
            or gdb.lookup_global_symbol(marker)):
        return None
    hybrid=native['compiler']['hybrid']['Some']['__0']
    model=hybrid['model'].dereference()
    schema=model['schema']; header=schema['directory']['header']
    kh,vh,kd,vd=struct.unpack_from('<4I',read(int(schema['data']['data_ptr']),56),40)
    mapping=hybrid['workspace']['mapping'].dereference()
    held={key:int(mapping[key]) for key in ('va','bytes','granule')}
    held.update(root_tier=int(mapping['root']['tier']),root_address=int(mapping['root']['address']))
    geometry=dict(layers=int(header['layers']),hidden=int(header['hidden']),
        intermediate=int(header['intermediate']),packed=2*(kh*kd+vh*vd),gates=2*vh,value=vh*vd)
    if (gdb.lookup_global_symbol('modelos_models::qwen3_5::observation::MODELOS_QWEN35_ATTENTION_OBSERVATION') or gdb.lookup_global_symbol('MODELOS_QWEN35_ATTENTION_OBSERVATION')):
        geometry.update(query=int(header['query_heads'])*int(header['head_dim']),key=int(header['kv_heads'])*int(header['head_dim']))
    return dict(mapping=held,geometry=geometry,views=stage_views(held['va'],**geometry))


def gdn_states(native, read, write, bar0, destination, *, selected_only, intervening=(), mode='decode'):
    """Read actual live state after its GPU Step, before CPU retirement.

    No new device operation, state initialization or model callback. The
    caller matches adjacent actual Request/slot/position receipts, never
    assumes the same batch row in two scheduler-selected Programs.
    """
    from tests.support.gpu_observation import kernel_parameters, work_values, OperandReader
    from tests.support.gdn_observation import layout, cells
    destination.mkdir(exist_ok=False)
    receipt=dict(observed=False, intervening=list(intervening), boundary='Original completed GPU Step at Native::retire entry; read-only retained layer0 state, not an initialized-state grant')
    reader=None
    try:
        compiler=native['compiler'];hybrid=compiler['hybrid']['Some']['__0']
        current=native['current']['Some']['__0'];batch=work_values(current['batch'])
        registry,descriptors,push,base=command_roots(native,read,destination)
        def first(name):
            entry=next(e['resources']for e in registry if e['name']==name)
            banks=kernel_parameters(push,descriptors,base,entry['program'],entry['parameter_base'],entry['parameter_bytes'])
            if not banks:raise ValueError('Original decode state entry has no launch')
            return banks[0]
        if mode=='prefill':
            conv=first('_causal_conv1d_fwd_kernel')
            recurrent=first('chunk_gated_delta_rule_fwd_kernel_h_blockdim64')
        else:
            conv=first('_fused_qkvzba_causal_conv1d_update_contiguous_kernel')
            recurrent=first('fused_recurrent_gated_delta_rule_packed_decode_kernel')
        qmd=descriptors[conv['qmd']-base:conv['qmd']-base+384]
        if len(qmd)!=384:raise ValueError('Original convolution QMD truncated')
        rows=(int.from_bytes(qmd,'little')>>1248)&0xffffffff
        model=hybrid['model'].dereference();schema=model['schema']
        kh,vh,kd,vd,cw,slots=struct.unpack_from('<6I',read(int(schema['data']['data_ptr']),64),40)
        plan=layout(conv['parameters'],recurrent['parameters'],rows=rows,key_heads=kh,
            value_heads=vh,key_dim=kd,value_dim=vd,conv_width=cw,state_slots=slots,mode=mode)
        maps=[];operands=current['encoding']['operands']
        for i in range(int(operands['length'])):
            m=operands['data_ptr'][i].dereference()
            maps.append(dict(va=int(m['va']),bytes=int(m['bytes']),granule=int(m['granule']),
                root_tier=int(m['root']['tier']),root_address=int(m['root']['address'])))
        def mapping(address,size):
            return next(m for m in maps if m['va']<=address and size<=m['bytes']-(address-m['va']))
        reader=OperandReader(read,write,bar0)
        view=plan['indices'];raw=reader.operand(view['address'],view['bytes'],mapping(view['address'],view['bytes']))
        indices=list(struct.unpack('<%di'%rows,raw));(destination/'state-indices.i32').write_bytes(raw)
        selected=cells(plan,indices,batch,selected_only=selected_only)
        receipt.update(step_id=int(current['key']['bindings']),batch=batch,indices=indices,layout=plan,rows=selected)
        for table in plan.get('tables',[]):
            raw=reader.operand(table['address'],table['bytes'],mapping(table['address'],table['bytes']))
            (destination/(table['name']+'.bin')).write_bytes(raw)
            count=table['bytes']//struct.calcsize(table['format'])
            receipt.setdefault('tables',{})[table['name']]=list(struct.unpack('<%d%s'%(count,table['format']),raw))
        for row in selected:
            for view in row['views']:
                try:
                    data=reader.operand(view['address'],view['bytes'],mapping(view['address'],view['bytes']))
                    name='request-%d-%s.after.bin'%(row['work']['request'],view['name'])
                    (destination/name).write_bytes(data);view.update(observed=True,file=name)
                except Exception as error:view.update(observed=False,error=repr(error))
        marker='MODELOS_QWEN35_GDN_PREFILL_OBSERVATION'
        lookup=getattr(gdb,'lookup_global_symbol',lambda name:None)
        if mode=='prefill'and (lookup('modelos_models::qwen3_5::observation::'+marker)or lookup(marker))is not None:
            try:
                from models.qwen3_5.upgrade import metadata_parts
                from models.qwen3_5.specializations import OPS
                from tests.support.gdn_observation import prefill_probes
                raw=read(int(schema['data']['data_ptr']),int(schema['data']['length']))
                _,_,records=metadata_parts(raw)
                kkt=next(struct.unpack('<18I',r)for r in records if struct.unpack_from('<I',r)[0]==OPS.index('PrefillKkt'))
                chunk=kkt[12]
                stage=hidden_stages(native,read)
                views=prefill_probes(batch,stage['mapping']['va'],stage['geometry'],chunk)
                receipt.update(prefill_chunk=chunk,prefill_observations=views)
                for view in views:
                    try:
                        (destination/view['file']).write_bytes(reader.operand(view['address'],view['bytes'],stage['mapping']))
                        view['observed']=True
                    except Exception as error:view.update(observed=False,error=repr(error))
            except Exception as error:receipt['prefill_probe_error']=repr(error)
        receipt['observed']=bool(selected)and all(r['views']and all(v.get('observed')for v in r['views'])for r in selected)
        receipt['page_words']=len(reader.page_cache)
    except Exception as error:receipt['error']=repr(error)
    finally:
        if reader is not None:
            try:reader.restore();receipt['selector_restored']=True
            except Exception as error:receipt.update(selector_restored=False,restore_error=repr(error))
        (destination/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def observe(directory):
    root = Path(directory)
    config = json.loads((root/'inputs.json').read_text())
    sys.path.insert(0,config['repository'])
    from tests.support.gpu_observation import DIRECT, top_values, program_values, sampled_product, OperandReader, work_values, hybrid_stage_row
    captured = {}
    inferior = gdb.selected_inferior()
    gdb.execute('set language c')

    def read(at,n):
        return bytes(inferior.read_memory(at,n))

    def value(at):
        return gdb.Value(at).cast(gdb.lookup_type('modelos_models::qwen3::execution::Native').pointer()).dereference()

    class Finished(gdb.FinishBreakpoint):
        def __init__(self, frame, native):
            super().__init__(frame,internal=True)
            self.native = native
        def stop(self):
            captured.update(native=self.native, result=str(self.return_value))
            return True

    class HiddenFinished(gdb.FinishBreakpoint):
        def __init__(self, frame, metadata):
            super().__init__(frame,internal=True)
            self.metadata=metadata
        def stop(self):
            destination=root/'hidden-prefill';destination.mkdir(exist_ok=True)
            receipt=dict(self.metadata,retirement_result=str(self.return_value),observed=False)
            reader=None
            try:
                reader=OperandReader(read,inferior.write_memory,config['bar0'])
                for view in receipt['views']:
                    (destination/view['name']).write_bytes(reader.operand(view['address'],view['bytes'],receipt['mapping']))
                receipt.update(observed=True,page_words=len(reader.page_cache))
            except Exception as error:
                receipt['error']=repr(error)
            finally:
                if reader is not None:
                    try:reader.restore();receipt['selector_restored']=True
                    except Exception as error:receipt.update(selector_restored=False,restore_error=repr(error))
                (destination/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
            return False

    class Retire(gdb.Breakpoint):
        def __init__(self):
            # Exact entry, before an optimized prologue can reuse RDI.
            super().__init__('*'+hex(config['retire_address']),internal=True)
            self.count = 0
            self.hidden_seen = False
            self.gdn_previous = False
            self.gdn_intervening = []
            self.gdn_first_decode = False
        def stop(self):
            # SysV ABI: Result<(), Error> is a scalar return, self is RDI.
            # The stopped frame's typed DWARF, not guessed field offsets,
            # describes the original model-owned compiler/argument frame.
            native = int(gdb.parse_and_eval('$rdi'))
            current=value(native)['current']['Some']['__0']
            mode='decode'
            if config.get('gdn_state'):
                try:
                    batch=work_values(current['batch'])
                    mode='prefill'if any(w['count']>1 for w in batch)else'decode'
                    if mode=='prefill':
                        step=int(current['key']['bindings'])
                        gdn_states(value(native),read,inferior.write_memory,config['bar0'],
                            root/('gdn-prefill-%d'%step),selected_only=False,mode=mode)
                    elif not self.gdn_first_decode:
                        self.gdn_first_decode=True
                        gdn_states(value(native),read,inferior.write_memory,config['bar0'],
                            root/'gdn-first-decode',selected_only=False,mode=mode)
                except Exception as error:
                    (root/'gdn-prefill-error.json').write_text(json.dumps(dict(error=repr(error)))+'\n')
            # One output may follow several hidden prompt continuation Steps.
            # Use this retained Program's actual Product, not retirement ordinal.
            try:
                product=sampled_product(current)
            except gdb.error:
                product=None
            if product is None:
                if config.get('gdn_state') and self.gdn_previous:
                    try:
                        self.gdn_intervening.append(dict(step_id=int(current['key']['bindings']),batch=work_values(current['batch'])))
                    except Exception as error:self.gdn_intervening.append(dict(error=repr(error)))
                if not self.hidden_seen:
                    self.hidden_seen=True
                    try:
                        metadata=hidden_stages(value(native),read)
                        if metadata is not None:
                            batch=work_values(current['batch']);selection=hybrid_stage_row(batch,0)
                            metadata.update(step_id=int(current['key']['bindings']),
                                work=batch[-1],batch=batch,stage_selection=selection,
                                boundary='First hidden prefill retirement, actual copied last logical row; no sampled token or timing claim')
                            metadata['position']=metadata['work']['position']+metadata['work']['count']-1
                            try:
                                command_roots(value(native),read,root/'hidden-prefill')
                                metadata['command_roots_observed']=True
                            except Exception as error:metadata['command_roots_error']=repr(error)
                            HiddenFinished(gdb.newest_frame(),metadata)
                    except Exception as error:
                        (root/'hidden-prefill-error.json').write_text(json.dumps(dict(error=repr(error)))+'\n')
                return False
            self.count += 1
            if config.get('gdn_state') and self.count in (config['step'],config['step']+1):
                phase='current' if self.count==config['step']+1 else 'previous'
                if phase=='previous':
                    self.gdn_previous=True
                    self.gdn_intervening=[]
                try:
                    gdn_states(value(native),read,inferior.write_memory,config['bar0'],
                        root/('gdn-'+phase),selected_only=phase=='current',intervening=self.gdn_intervening,mode=mode)
                except Exception as error:
                    (root/('gdn-'+phase+'-error.json')).write_text(json.dumps(dict(error=repr(error)))+'\n')
            if self.count == config['step']+1:
                batch=work_values(current['batch'])
                captured.update(step_id=int(current['key']['bindings']),
                    work=batch[0],batch=batch)
                captured.update(program_values(current,read))
                try:
                    captured['located']=locate(value(native),read,root)
                    located=captured['located']
                    if located.get('architecture')=='qwen3_5':
                        captured['stage_selection']=hybrid_stage_row(batch,located['operand_inputs']['rows'],located['logit_rows'])
                except Exception as error:
                    captured['locate_error']=repr(error)
                Finished(gdb.newest_frame(),native)
                self.enabled=False
            return False

    receipt = dict(observed=False,step=config['step'],boundary=config['boundary'])
    selector = None
    try:
        breakpoint = Retire()
        (root/'armed.json').write_text(json.dumps(dict(armed=True))+'\n')
        gdb.execute('continue')
        if 'native' not in captured:
            raise RuntimeError('Guest stopped before the requested model retirement')
        if 'located' not in captured:
            raise RuntimeError(captured.get('locate_error','Original operand metadata unavailable'))
        located=captured['located']
        receipt.update(native_address=captured['native'],retirement_result=captured['result'],
            step_id=captured['step_id'],work=captured['work'],batch=captured['batch'],**located,bar0_physical=config['bar0'])
        receipt.update({field:captured[field] for field in
            ('encoding_reused','program','metadata_publication','program_observation_error','metadata_observation_error','stage_selection')
            if field in captured})
        held=located['mapping']; count=located['vocabulary']
        f32=located['logits_address'];bf16=located['head_address']
        if count<=0 or any(at<held['va'] or n>held['bytes']-(at-held['va'])
                for at,n in ((f32,count*4),(bf16,count*2))):
            raise ValueError('Observed original operands exceed their retained Mapping')
        reader=OperandReader(read,inferior.write_memory,config['bar0'])
        selector=reader.selector
        page_cache=reader.page_cache
        def operand(at,n,mapping=None):
            return reader.operand(at,n,held if mapping is None else mapping)

        extra=located.get('operand_inputs',{})
        observations=[]
        receipt['operand_observations']=observations
        views=list(extra.get('views',[]))
        ids=extra.get('cpu_input_ids',[])
        if len(ids)==1 and ids[0]<extra.get('vocabulary',0):
            views.append(dict(name='embedding-row.bf16',address=extra['embedding_weight']+ids[0]*extra['hidden']*2,bytes=extra['hidden']*2))
        for view in views:
            item=dict(view)
            observations.append(item)
            try:
                mapping=next(m for m in extra['mappings'] if view['address']>=m['va'] and view['bytes']<=m['bytes']-(view['address']-m['va']))
                raw=operand(view['address'],view['bytes'],mapping)
                (root/view['name']).write_bytes(raw)
                item.update(observed=True,mapping=mapping)
                if view['name']=='input-ids.i64':
                    item['values']=list(struct.unpack('<%dQ'%(len(raw)//8),raw))
                    item['cpu_differences']=sum(a!=b for a,b in zip(item['values'],ids))
            except Exception as error:
                item.update(observed=False,error=repr(error))
        sampled=struct.unpack('<q',read(located['readback_cpu'],8))[0]
        cast=operand(f32,count*4);head=operand(bf16,count*2)
        (root/'logits.f32').write_bytes(cast)
        (root/'head.bf16').write_bytes(head)
        receipt.update(observed=True,vocabulary=count,logits_address=f32,head_address=bf16,
            summary=top_values(cast,sampled,list(dict.fromkeys([*config.get('candidates',[]),sampled]))),page_words=len(page_cache))
    except BaseException as error:
        receipt['error']=repr(error)
        traceback.print_exc()
    finally:
        if selector is not None:
            try:
                inferior.write_memory(DIRECT+config['bar0']+0x10fd40,struct.pack('<I',selector))
                restored=struct.unpack('<I',read(DIRECT+config['bar0']+0x10fd40,4))[0]
                receipt['selector_restored']=restored==selector
            except BaseException as error:
                receipt.update(selector_restored=False,restore_error=repr(error))
        (root/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
        try:
            gdb.execute('detach')
        except gdb.error:
            pass
