# SPDX-License-Identifier: MIT
"""Whole generated-graph native binding inventory. CPU evidence, no numerical gate.

Each source operation is retained once. A source operation covered by a fused
native recipe is distinct from a standalone frame; neither implies GPU output
equivalence. Missing adapters stay unbound, including all Flash operations until
their original builder actually constructs a checked frame at the source cut.
"""
import argparse, ast, collections, csv, json, struct
from pathlib import Path
def declared_ports(plan, manifest):
    """Report external roles from the production replay, without mapping them."""
    groups = {1: "weights", 2: "state", 3: "live"}
    names = {
        kind: {role["index"]: role.get("key") for role in manifest["roles"].get(group, [])}
        for kind, group in groups.items()
    }
    stages = plan["graph"]["stages"]
    calls = plan["calls"]
    ports = {}
    unpaired = 0
    for stage, call in zip(stages, calls):
        operands = stage["operands"]
        if (
            stage["op"] != call["op"]
            or not stage["first"] <= call["layer"] <= stage["last"]
            or [kind for kind, _ in operands] != [r[0] for r in call["operands"]]
        ):
            unpaired += 1
            continue
        for kind, index in operands:
            if kind not in groups:
                continue
            # Weight and Live resolve by layer, whereas STATE uses a group.
            layer = None if kind == 2 else call["layer"]
            key = kind, layer, index
            port = ports.setdefault(key, {
                "kind": groups[kind], "layer": layer, "index": index,
                "source_key": names[kind].get(index), "uses": 0,
            })
            port["uses"] += 1
    return {
        "rows": sorted({call["rows"] for call in calls}),
        "unpaired": {"stages": unpaired + max(len(stages) - len(calls), 0),
                     "calls": unpaired + max(len(calls) - len(stages), 0)},
        "ports": list(ports.values()),
        "scope": "Original graph operand declarations only; no native Mapping, readiness or execution.",
    }


parser=argparse.ArgumentParser(description=__doc__)
for family in ('q27','flash'):
 for part in ('plan','manifest','comparison'):parser.add_argument('--'+family+'-'+part, required=True,type=Path)
parser.add_argument('--native-frames',required=True,type=Path)
parser.add_argument('--native-compounds',type=Path)
parser.add_argument('--host-metadata',type=Path)
parser.add_argument('--flash-host-metadata',type=Path,help='original Flash host guards and distinct CPU cast reference receipts')
parser.add_argument('--flash-native-inventory',type=Path)
parser.add_argument('--flash-native-recipes',type=Path,help='decoded original recipes; never counted as source bindings')
parser.add_argument('--model',required=True,type=Path)
parser.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--output',required=True,type=Path)
args=parser.parse_args()
families={family:tuple(getattr(args,family+'_'+part) for part in ('plan','manifest','comparison')) for family in ('q27','flash')}
native={
 "q27":{
  "embedding":"qwen3_5::forward::Wave::prelude / tensor::embedding",
  "input_norm":"qwen3_5::forward::Wave::input_norm / norm::Norm::build",
  "gated_delta":"qwen3_5::forward::Wave::mixing / gdn + prefill leaf factories",
  "attention":"qwen3_5::forward::Wave::mixing / attention + transform + kv_store leaf factories",
  "feed_forward":"qwen3_5::forward::Wave::feed_forward / layers + norm + quantization + blockscaled",
  "final_norm":"qwen3_5::forward::Wave::final_norm / norm::Norm::build",
  "logits":"qwen3_5::forward::Wave::head / layers + sampling",
 },
 "flash":{
  "embedding":"flash::prelude::Embedding / NativeEmbedding / Broadcast",
  "positions_and_mask":"flash::qsa::PositionRows / prepared Live metadata",
  "rotary":"flash::qsa::Qsa / original retained rotary entries",
  "hc_read":"flash::hc::Read",
  "hc_write":"flash::hc::Write",
  "hc_output":"flash::hc::Output",
  "gdn":"flash::gdn::Gdn",
  "qsa":"flash::qsa::Qsa",
  "ple":"flash::prelude::Ple / PleBuffers",
  "router":"flash::vocabulary router / original route Kernel",
  "shared":"flash::expert::Shared",
  "routed_experts":"flash::expert::Group / MixedGroup / StreamGroup",
  "combine_shared_routed":"flash::expert::Combine",
  "combine":"flash::expert::Combine",
  "logits":"flash::prelude::NativeEmbedding / original head and greedy builders",
 }}
existing=json.loads(args.native_frames.read_text())
frames={(x['layer'],x['source_node']['fragment'],x['source_node']['node']):x for x in existing['bindings']+existing.get('embedding_bindings',[])}
compound_report=json.loads(args.native_compounds.read_text()) if args.native_compounds else {'groups':[]}
compound_by_instance={}
for index,group in enumerate(compound_report['groups']):
 if group['error'] is not None:continue
 for instance in group['source_instances']:
  if instance in compound_by_instance:raise ValueError('overlapping native compound coverage')
  compound_by_instance[instance]=index
host_metadata=json.loads(args.host_metadata.read_text()) if args.host_metadata else {'bindings':[]}
flash_host_metadata=json.loads(args.flash_host_metadata.read_text()) if args.flash_host_metadata else {'bindings':[],'casts':[]}
host_metadata_by_family={'q27':{x['instance']:x for x in host_metadata['bindings'] if x['error'] is None},
 'flash':{x['instance']:x for x in flash_host_metadata['bindings'] if x['error'] is None}}
flash_cast_by_instance={x['instance']:x for x in flash_host_metadata.get('casts',[]) if x['error'] is None}
result={'scope':__doc__,'models':{}}
for family,(plan,manifest,comparison) in families.items():
 p=json.loads(plan.read_text());m=json.loads(manifest.read_text());c=json.loads(comparison.read_text())
 kinds={};macros={};all_weights={}
 instances=[]
 for instance,(stage,call) in enumerate(zip(p["graph"]["stages"],p["calls"])):
  d=json.loads(call["op"]);layer=call["layer"];fragment=d["source"]["fragment"];node=d["source"]["node"]
  key=(d["macro"],d["target"],d.get("trace_vocabulary",{}).get("adapter",""))
  row=kinds.setdefault(key,dict(kind=d["target"],macro=d["macro"],adapter=key[2],instances=0,call_frames=0,builder=native[family].get(d["macro"],"UNMAPPED"),weight_roles={},examples=[]))
  compound=compound_by_instance.get(instance) if family=='q27' else None
  direct=(family=='q27' and (layer,fragment,node) in frames and compound is None)
  if direct and compound is not None:raise ValueError('standalone/compound coverage overlap')
  host_bound=instance in host_metadata_by_family[family] and not direct and compound is None
  instances.append(dict(instance=instance,layer=layer,source=d['source'],macro=d['macro'],kind=d['target'],adapter=key[2],builder=row['builder'],standalone_frame=direct,compound=compound,host_metadata=host_bound,status='standalone-frame' if direct else 'compound-frame-with-boundary-copies' if compound is not None else 'original-ATen-host-metadata' if host_bound else 'missing-source-cut-adapter'))
  row["instances"]+=1
  row["call_frames"]+=int(direct)
  if len(row["examples"])<2:row["examples"].append([layer,fragment,node])
  macro=macros.setdefault(d["macro"],dict(instances=0,call_frames=0,weight_roles={},builder=row["builder"]))
  macro["instances"]+=1;macro["call_frames"]+=int(direct)
  for kind,role in stage["operands"]:
   if kind!=1:continue
   weight=m["roles"]["weights"][role];target=weight["target"]
   identity=(layer,role)
   hf=("model.language_model.norm.weight" if fragment=="final_norm" else
       "model.language_model.embed_tokens.weight" if fragment in {"embedding","prelude"} and target.endswith("embed_tokens.weight") else
       "lm_head.weight" if fragment=="head" else
       f"model.language_model.layers.{layer}.{target}" if family=="q27" else
       f"export:{fragment}:layer{layer}:{target}")
   w=dict(layer=layer,role=role,key=weight["key"],target=target,hf_tensor=hf,meta=weight["meta"])
   row["weight_roles"][identity]=w;macro["weight_roles"][identity]=w;all_weights[identity]=w
 rows=[]
 for key,row in sorted(kinds.items()):
  row['compound_covered']=sum(x['compound'] is not None for x in instances if (x['macro'],x['kind'],x['adapter'])==key)
  row['host_metadata_bound']=sum(x['host_metadata'] for x in instances if (x['macro'],x['kind'],x['adapter'])==key)
  row["weight_roles"]=list(row["weight_roles"].values())
  row["unbound"]=row["instances"]-row["call_frames"]
  row["differs"]="pending whole native call-frame/interface comparison; builder association alone is not binding"
  rows.append(row)
 for row in macros.values():row["weight_roles"]=list(row["weight_roles"].values())
 result["models"][family]=dict(instances=len(p["calls"]),operation_kinds=len(rows),native_comparison=c["alignment"],declared_ports=declared_ports(p,m),kinds=rows,macros=macros,weight_roles=list(all_weights.values()),instance_bindings=instances)
c=result
root=args.model
index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];headers={}
for shard in set(index.values()):
 with (root/shard).open('rb') as stream:
  length=struct.unpack('<Q',stream.read(8))[0];headers[shard]=json.loads(stream.read(length))
roles=[]
for node in ast.parse((args.repository/'models/flash/weights.py').read_text()).body:
 if isinstance(node,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='ROLES' for x in node.targets):roles=ast.literal_eval(node.value)
native_q27={
 'linear_attn.in_proj_a.weight':'GatedDelta.ba merged [b,a] a columns', 'linear_attn.in_proj_b.weight':'GatedDelta.ba merged [b,a] b columns',
 'input_layernorm.weight':'Model.layer.input_norm', 'post_attention_layernorm.weight':'Model.layer.output_norm',
 'linear_attn.in_proj_qkv.weight':'GatedDelta.qkvz merged FP8', 'linear_attn.in_proj_z.weight':'GatedDelta.qkvz merged FP8',
 'linear_attn.in_proj_ba.weight':'GatedDelta.ba', 'linear_attn.conv1d.weight':'GatedDelta.convolution; singleton-dimension adapter',
 'linear_attn.A_log':'GatedDelta.a_log','linear_attn.dt_bias':'GatedDelta.dt_bias','linear_attn.norm.weight':'GatedDelta.norm',
 'linear_attn.out_proj.weight':'GatedDelta.output FP8',
 'self_attn.q_proj.weight':'Attention.qkv merged FP8','self_attn.k_proj.weight':'Attention.qkv merged FP8','self_attn.v_proj.weight':'Attention.qkv merged FP8',
 'self_attn.o_proj.weight':'Attention.output FP8','self_attn.q_norm.weight':'Attention.query_norm','self_attn.k_norm.weight':'Attention.key_norm',
 'mlp.gate_proj.weight':'Model.layer.gate_up merged NVFP4','mlp.up_proj.weight':'Model.layer.gate_up merged NVFP4','mlp.down_proj.weight':'Model.layer.down NVFP4'}
native_flash={
 'linear_attn.in_proj_a.weight':['ssm_alpha.weight'],'linear_attn.in_proj_b.weight':['ssm_beta.weight'],
 'ple.key_proj.weight':['ple_key.weight'],'ple.value_proj.weight':['ple_value.weight'],
 'ple.norm_key.weight':['ple_norm_key.weight'],'ple.norm_query.weight':['ple_norm_query.weight'],'ple.norm_conv.weight':['ple_norm_conv.weight'],
 'linear_attn.in_proj_qkv.weight':['attn_qkv.weight'],'linear_attn.in_proj_z.weight':['attn_gate.weight'],
 'linear_attn.in_proj_ba.weight':['ssm_alpha.weight','ssm_beta.weight'],'linear_attn.out_proj.weight':['ssm_out.weight'],
 'linear_attn.conv1d.weight':['ssm_conv1d.weight'],'linear_attn.norm.weight':['ssm_norm.weight'],
 'linear_attn.dt_bias':['ssm_dt.bias'],'linear_attn.A_log':['ssm_a'],
 'self_attn.q_proj.weight':['attn_q.weight'],'self_attn.k_proj.weight':['attn_k.weight'],'self_attn.v_proj.weight':['attn_v.weight'],
 'self_attn.o_proj.weight':['attn_output.weight'],'self_attn.q_norm.weight':['attn_q_norm.weight'],'self_attn.k_norm.weight':['attn_k_norm.weight'],
 'self_attn.indexer.index_qk_proj.weight':['indexer.q_proj.weight','indexer.k_proj.weight'],
 'self_attn.indexer.q_layernorm.weight':['indexer.q_norm.weight'],'self_attn.indexer.k_layernorm.weight':['indexer.k_norm.weight'],
 'mlp.gate.weight':['ffn_gate_inp.weight'],'mlp.shared_expert_gate.weight':['ffn_gate_inp_shexp.weight'],
 'mlp.shared_expert.gate_proj.weight':['ffn_gate_shexp.weight'],'mlp.shared_expert.up_proj.weight':['ffn_up_shexp.weight'],'mlp.shared_expert.down_proj.weight':['ffn_down_shexp.weight']}
for owner,prefix in [('attn_hyper_connection','hc_attn'),('mlp_hyper_connection','hc_ffn')]:
 for suffix,end in [('hc_norm','norm'),('input_mix_weight_down','down'),('input_mix_weight_up','up'),('block_inject_weight','inject')]:native_flash[owner+'.'+suffix+'.weight']=[prefix+'_'+end+'.weight']
flash_builders={
 'embedding':'Model.compile_embedding','positions_and_mask':'qsa::PositionRows::write_positions and caller Live metadata','rotary':'Model.compile_qsa retained rotary entries',
 'hc_read':'Model.compile_hc_read','hc_write':'Model.compile_hc_write','hc_output':'Model.compile_hc_output','gdn':'Model.compile_gdn','qsa':'Model.compile_qsa','ple':'Model.compile_ple',
 'router':'Model.compile_scan_stage / vocabulary router+route_readback','shared':'Model.compile_shared_expert',
 'routed_experts':'Model.compile_expert_group/compile_mixed_expert_group/compile_streamed_expert_group',
 'combine_shared_routed':'Model.compile_expert_combine','combine':'Model.compile_expert_combine','logits':'Model.compile_graph original head/greedy entries'}
types={'torch.bfloat16':'BF16','torch.float32':'F32','torch.int64':'I64','torch.float16':'F16','torch.uint8':'U8'}
def enrich(family,entry):
 w=dict(entry);target=w['target'];key=w['key'];layer=w['layer']
 if family=='q27':
  special={'embedding:':('model.language_model.embed_tokens.weight','Model.embedding'),'final_norm:':('model.language_model.norm.weight','Model.final_norm'),'head:':('lm_head.weight','Model head projection')}
  name,native=next((value for prefix,value in special.items() if key.startswith(prefix)),(f'model.language_model.layers.{layer}.{target}',native_q27.get(target,'UNRESOLVED native weight role')))
  w.update(hf_tensor=name,native_binding=native)
  storage=headers.get(index.get(name,''),{}).get(name);w['hf_key_verified']=storage is not None
  if storage:
   w['hf_storage']={'shape':storage['shape'],'dtype':storage['dtype'],'shard':index[name]}
   w['storage_differs_from_logical_export']=storage['shape']!=[int(x) for x in w['meta']['shape']] or storage['dtype']!=types.get(w['meta']['dtype'])
 else:
  names=native_flash.get(target,[])
  if key.startswith('prelude:') and target=='embed_tokens.weight':names=['GLOBAL:token_embd.weight']
  elif key.startswith('hc_output:'):names=[{'hc_norm.weight':'GLOBAL:output_hc_norm.weight','input_mix_weight_down.weight':'GLOBAL:output_hc_down.weight','input_mix_weight_up.weight':'GLOBAL:output_hc_up.weight'}.get(target,'UNRESOLVED')]
  elif key.startswith('head:'):names=['HEAD:full']
  elif target.startswith('mlp.experts.'):names=['GGUF IQ3_S expert banks / GroupPlan']
  elif target=='ple.conv1d.weight':names=['STATE:ple_conv']
  elif target.startswith('ple.ple_embedding.'):names=['HOST:PLE hash/lookups and original embedding table']
  elif target.startswith('ple.') and not names:names=['PLE source-specific packing/hash/lookups']
  w['native_roles']=[{'name':name,'role':roles.index(name) if name in roles else None} for name in names]
  w['hf_tensor']='lm_head.weight' if key.startswith('head:') else 'model.hyper_connection_mixer.'+target if key.startswith('hc_output:') else 'model.'+target if key.startswith('prelude:') else f'model.layers.{layer}.{target}'
  w['hf_key_verified']=False;w['hf_name_scope']='original Qwen4ExpForCausalLM ownership, not checked against a downloaded HF weight checkpoint'
 return w
flash_recipes=json.loads(args.flash_native_recipes.read_text()) if args.flash_native_recipes else None
flash_inventory=json.loads(args.flash_native_inventory.read_text()) if args.flash_native_inventory else None
flash_native_weights={(w['layer'],w['role']):w['weight'] for w in flash_inventory['weights']} if flash_inventory else {}
flash_native_globals={w['role']:w['weight'] for w in flash_inventory['globals']} if flash_inventory else {}
def native_flash_weight(w):
 values=[]
 for role in w.get('native_roles',[]):
  item=flash_native_weights.get((w['layer'],role['role'])) if role['role'] is not None else None
  if role['name'].startswith('GLOBAL:'):
   global_names=['token_embd.weight','output_hc_norm.weight','output_hc_down.weight','output_hc_up.weight']
   name=role['name'].split(':',1)[1]
   if name in global_names:item=flash_native_globals.get(global_names.index(name))
  if role['name']=='HEAD:full' and flash_recipes:
   head=flash_recipes['head_weights'].get('full')
   if head:item=flash_native_globals.get(head['global_role'])
  if item:values.append(dict(role=role,metadata=item))
 return values
for family,data in c['models'].items():
 for row in data['kinds']:
  if family=='flash':row['builder']=flash_builders[row['macro']]
  row['weight_roles']=[enrich(family,w) for w in row['weight_roles']]
  row['standalone_frames']=row.pop('call_frames')
  row['bound']=row['standalone_frames']+row['compound_covered']+row['host_metadata_bound']
  row['unbound']=row['instances']-row['bound']
  row['differs']={'compound_interface':row['compound_covered'],'unresolved':row['unbound'],'numerical_comparison':None}
  row['comparison']='Native compound coverage means one original recipe plus source-boundary copies, not one native kernel per source primitive. No whole-model GPU numerical comparison.'
  row['known_signature_differences']=[]
  if any(w.get('storage_differs_from_logical_export') for w in row['weight_roles']):row['known_signature_differences'].append('packed/quantized HF storage versus logical BF16 export')
  if row['macro'] in {'gated_delta','attention','gdn','qsa'}:row['known_signature_differences'].append('native Request state/cache/positions versus source no-cache export')
  if row['macro'] in {'feed_forward','shared','routed_experts','combine_shared_routed'}:row['known_signature_differences'].append('native quantized/fused or host Expert interface versus source logical operators')
 data['weight_roles']=[enrich(family,w) for w in data['weight_roles']]
 if family=='flash' and flash_inventory:
  for w in data['weight_roles']:
   w['native_image_weights']=native_flash_weight(w)
  data['native_inventory']={'parts':flash_inventory['parts'],'directory_extent':flash_inventory['directory_extent'],'registered_operations':flash_inventory['vocabulary'],'native_metadata_roles':sum(bool(w['native_image_weights']) for w in data['weight_roles']),'unresolved_metadata_roles':sum(not w['native_image_weights'] for w in data['weight_roles']),'placement':flash_inventory.get('placement'),'scope':'typed original Image metadata; no Mapping or native call-frame admission inferred'}

 by_macro={}
 for w in data['weight_roles']:
  by_macro[w['layer'],w['role']]=w
 for row in data['kinds']:
  macro_roles=data['macros'][row['macro']]['weight_roles']
  row['builder_weight_roles']=sorted({(w['layer'],w['role']) for w in macro_roles})
 for item in data['instance_bindings']:
  item['builder']=('original torch.ops.aten._assert_tensor_metadata.default' if item['host_metadata'] else compound_report['groups'][item['compound']]['builder'] if item['compound'] is not None else flash_builders[item['macro']] if family=='flash' else native[family][item['macro']])
 for row in data['kinds']:
  row['actual_builders']=sorted({x['builder'] for x in data['instance_bindings'] if (x['macro'],x['kind'],x['adapter'])==(row['macro'],row['kind'],row['adapter']) and x['status']!='missing-source-cut-adapter'})
 if family=='flash':
  for item in data['instance_bindings']:
   item['host_cast_reference']=item['instance'] in flash_cast_by_instance
  for row in data['kinds']:
   row['host_cast_references']=sum(x['host_cast_reference'] for x in data['instance_bindings'] if (x['macro'],x['kind'],x['adapter'])==(row['macro'],row['kind'],row['adapter']))
  data['host_cast_evidence']={'path':str(args.flash_host_metadata) if args.flash_host_metadata else None,
   'references':len(flash_cast_by_instance),'native_source_cut_bound':False,
   'scope':'original CPU ATen cast fixtures; metadata differences recorded, neither counted as native frames nor subtracted from unbound'}
 if family=='flash' and flash_recipes:
  data['native_recipe_evidence']={'path':str(args.flash_native_recipes),'summary':flash_recipes['summary'],'source_cut_bound':False,'scope':'actual Programs/push/QMD arguments; associations do not bind source ports'}
  associations={'embedding':['prelude'],'positions_and_mask':[],'rotary':[],'hc_read':['attention','route'],'hc_write':['attention','experts_combine'],'hc_output':['head_mixer'],'gdn':['attention'],'qsa':['attention'],'ple':['attention'],'router':['route'],'shared':['shared'],'routed_experts':['expert_groups','expert_input_readback','join','join_rows','join_collect'],'combine_shared_routed':['experts_combine'],'combine':['experts_combine'],'logits':[]}
  for row in data['kinds']:
   layers={e[0] for e in row['examples']}
   row['native_recipe_examples']=[i for i,a in enumerate(flash_recipes['attempts']) if a['segment'] in associations[row['macro']] and a['layer'] in layers]
   row['known_signature_differences'].append('BF16 source versus native FP32 residual/epilogues; typed conversion and host ownership pending')
 data['summary']={'instances':data['instances'],'target_kinds':len({x['kind'] for x in data['kinds']}),'variants':len(data['kinds']),'standalone_frames':sum(x['standalone_frames'] for x in data['kinds']),'compound_covered':sum(x['compound_covered'] for x in data['kinds']),'host_metadata_bound':sum(x['host_metadata_bound'] for x in data['kinds']),'bound':sum(x['bound'] for x in data['kinds']),'unbound':sum(x['unbound'] for x in data['kinds']),'native_alignment':data['native_comparison']}
c['host_metadata_evidence']=host_metadata
c['flash_host_metadata_evidence']=flash_host_metadata
c['native_compound_evidence']=compound_report
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(c,indent=2))
with args.output.with_suffix('.tsv').open('w') as stream:
 writer=csv.writer(stream,delimiter='	')
 writer.writerow(['model','kind','macro','instances','bound','standalone_frames','compound_covered','host_metadata_bound','host_cast_references','differs','unbound','builder','weight_roles'])
 for family,data in c['models'].items():
  for row in data['kinds']:
   writer.writerow([family,row['kind'],row['macro'],row['instances'],row['bound'],row['standalone_frames'],row['compound_covered'],row['host_metadata_bound'],row.get('host_cast_references',0),json.dumps(row['differs']),row['unbound'],row['builder'],json.dumps(row['builder_weight_roles'])])
print(json.dumps({family:data['summary'] for family,data in c['models'].items()}))
