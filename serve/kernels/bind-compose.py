#!/usr/bin/env python3
"""Bind a witnessed, complete copied-kernel token step to the private L1 image.

CUDA ELF R_CUDA_64 relocations are applied to module data, never rewritten
arithmetic. Original cubins and the stock allocation snapshot remain immutable.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

from inventory import elf_sections

REPO = Path(__file__).resolve().parents[2]
ROOT = Path('/workspaces/kernels/composed')
LOCAL = 0x10000000
CODE = 0x100000
TLS = 0x10000000
DATA = 0x40000000
HOST = 0x4000000
META = 0xf00000
PHYS = 0x100000000


def align(n, a):
    return (n + a - 1) // a * a


def array(name, data):
    return 'static const unsigned char %s[]={%s};\n' % (name, ','.join(map(str, data)))


def batch_fixture(snapshot, stock, roots, parameters):
    batch = snapshot['batch_size']
    assert batch in (4, 16) and len(stock['cases']) == 1
    case = stock['cases'][0]
    assert len(case['input_ids']) == batch * 128 and len(case['output_ids']) == batch * 128
    metadata = snapshot['metadata_layout']
    prefill = snapshot['prefill_layout']
    root = roots['prefill_%d_p0' % (batch * 128)]
    lines = [f'#define COMPOSE_BATCH {batch}',
             f'#define COMPOSE_METADATA_BYTES {snapshot["metadata_bytes"]}',
             f'#define COMPOSE_PREFILL_BYTES {snapshot["prefill_metadata_bytes"]}',
             f'#define COMPOSE_PREFILL_ROOT {root}']
    assert snapshot['metadata_bytes'] <= 0x80000
    for name, offsets in [('META', metadata), ('PREFILL', prefill)]:
        for field, offset in offsets.items():
            lines.append(f'#define COMPOSE_{name}_{field.upper()} {offset}')
    for name, values in [('input', case['input_ids']), ('stock', case['output_ids']), ('fp32', case['expected_ids'])]:
        lines.append('static const NvU32 compose_%s[]={%s};' % (name, ','.join(map(str, values))))
    lines.append('''
static unsigned char compose_metadata[COMPOSE_METADATA_BYTES],compose_prefill[COMPOSE_PREFILL_BYTES];
static NvU64 compose_tokens[COMPOSE_BATCH];
static void compose_write64(unsigned char *p,unsigned offset,NvU64 value){memcpy(p+offset,&value,8);}
static void compose_write32(unsigned char *p,unsigned offset,NvU32 value){memcpy(p+offset,&value,4);}
static NV_STATUS production_fixture(struct executor *c){
''')
    lines += parameters
    lines.append('''
 unsigned generated=0,matched=0,fp32=0;NvU64 start=ktime_get_ns();
 memset(compose_prefill,0,sizeof(compose_prefill));
 for(unsigned sequence=0;sequence<COMPOSE_BATCH;sequence++){
  for(unsigned p=0;p<128;p++){unsigned index=sequence*128+p;
   compose_write64(compose_prefill,COMPOSE_PREFILL_IDS+index*8,compose_input[index]);
   compose_write64(compose_prefill,COMPOSE_PREFILL_POSITION+index*8,p);
   compose_write64(compose_prefill,COMPOSE_PREFILL_SLOT+index*8,index+1);
  }
 }
 for(unsigned s=0;s<=COMPOSE_BATCH;s++)compose_write64(compose_prefill,COMPOSE_PREFILL_QO+s*8,s*128);
 memcpy((char *)c->r->host.cpu+0xf80000,compose_prefill,sizeof(compose_prefill));wmb();
 for(unsigned output=0;output<128;output++){
  if(output){unsigned position=127+output;
   memset(compose_metadata,0,sizeof(compose_metadata));
   for(unsigned s=0;s<COMPOSE_BATCH;s++){
    compose_write64(compose_metadata,COMPOSE_META_IDS+s*8,compose_tokens[s]);
    compose_write64(compose_metadata,COMPOSE_META_POSITION+s*8,position);
    compose_write64(compose_metadata,COMPOSE_META_SLOT+s*8,COMPOSE_BATCH*128+(output-1)*COMPOSE_BATCH+s+1);
    compose_write32(compose_metadata,COMPOSE_META_LENGTHS+s*4,position+1);
    for(unsigned p=0;p<128;p++)compose_write64(compose_metadata,COMPOSE_META_INDICES+(s*(position+1)+p)*8,s*128+p+1);
    for(unsigned p=0;p<output;p++)compose_write64(compose_metadata,COMPOSE_META_INDICES+(s*(position+1)+128+p)*8,COMPOSE_BATCH*128+p*COMPOSE_BATCH+s+1);
   }
   for(unsigned s=0;s<=COMPOSE_BATCH;s++)compose_write32(compose_metadata,COMPOSE_META_INDPTR+s*4,s*(position+1));
   memcpy((char *)c->r->host.cpu+0xf00000,compose_metadata,sizeof(compose_metadata));wmb();
  }
  NV_STATUS status=wait_counter(release_ptr(c),submit(c,output?0:COMPOSE_PREFILL_ROOT,true));
  if(status!=NV_OK){pr_err("L1_COMPOSE_SUBMIT_FAIL batch=%u output=%u status=0x%x completed_nodes=%u\\n",COMPOSE_BATCH,output,status,READ_ONCE(*(NvU32 *)((char *)c->r->host.cpu+0x1010)));return status;}
  for(unsigned s=0;s<COMPOSE_BATCH;s++){
   NvU64 token=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000+COMPOSE_META_IDS+s*8));unsigned index=s*128+output;
   compose_tokens[s]=token;generated++;matched+=token==compose_stock[index];fp32+=token==compose_fp32[index];
   pr_info("L1_COMPOSE_TOKEN request=%u index=%u id=%llu stock=%u fp32=%u\\n",s,output,token,compose_stock[index],compose_fp32[index]);
  }
 }
 pr_info("L1_COMPOSE_REQUEST batch=%u outputs=%u elapsed_ns=%llu\\n",COMPOSE_BATCH,generated,ktime_get_ns()-start);
 pr_info("L1_COMPOSE_RESULT generated=%u stock_matched=%u fp32_matched=%u cpl=0 mm=none no_libcuda=1\\n",generated,matched,fp32);
 return generated==COMPOSE_BATCH*128&&matched==generated?NV_OK:NV_ERR_INVALID_DATA;
}
''')
    return lines


class ModuleImage:
    def __init__(self):
        self.data = bytearray()
        self.modules = {}
        self.records = []

    def load(self, module):
        path = Path(module['path'])
        if str(path) in self.modules:
            return self.modules[str(path)]
        blob = path.read_bytes()
        assert hashlib.sha256(blob).hexdigest() == module['sha256'], path
        assert blob[:4] == b'\x7fELF' and struct.unpack_from('<H', blob, 18)[0] == 190
        offset = struct.unpack_from('<Q', blob, 40)[0]
        width, count, strings_index = struct.unpack_from('<HHH', blob, 58)
        sh = [struct.unpack_from('<IIQQQQIIQQ', blob, offset + i * width) for i in range(count)]
        strings = blob[sh[strings_index][4]:sh[strings_index][4] + sh[strings_index][5]]
        names = [strings[h[0]:].split(b'\0', 1)[0].decode() for h in sh]
        locations = {}
        for i, h in enumerate(sh):
            if not h[2] & 2 or names[i].startswith('.nv.shared'):
                continue
            start = align(len(self.data), max(256, h[8] or 1))
            self.data.extend(bytes(start - len(self.data)))
            locations[i] = start
            self.data.extend(bytes(h[5]) if h[1] == 8 else blob[h[4]:h[4] + h[5]])
        relocations = []
        for h in sh:
            if h[1] not in (4, 9) or not h[5] or h[7] not in locations:
                continue
            assert h[1] == 4, ('Unsupported allocated REL section', path)
            assert not names[h[7]].startswith('.text.'), ('Instruction relocation needs a separate witness', path)
            symtab = sh[h[6]]
            for at in range(h[4], h[4] + h[5], 24):
                target, info, addend = struct.unpack_from('<QQq', blob, at)
                assert info & 0xffffffff == 2, ('Unsupported CUDA relocation', info & 0xffffffff, path)
                symbol = struct.unpack_from('<IBBHQQ', blob, symtab[4] + (info >> 32) * 24)
                index, value = symbol[3], symbol[4]
                if index == 0xfff1:
                    result = value + addend
                elif index == 0:
                    strings = sh[symtab[6]]
                    strings = blob[strings[4]:strings[4] + strings[5]]
                    symbol_name = strings[symbol[0]:].split(b'\0', 1)[0].decode()
                    # CUDA's device assertion service is not a tensor operation.
                    # Valid captured shapes never call it; an assertion must fault
                    # rather than silently acquire a CUDA runtime dependency.
                    assert symbol_name == '__assertfail' and addend == 0, symbol_name
                    result = 0
                else:
                    assert index in locations, ('Unresolved CUDA symbol', path, names[h[7]], index)
                    result = LOCAL + CODE + locations[index] + value + addend
                struct.pack_into('<Q', self.data, locations[h[7]] + target, result)
                relocations.append({'section': names[h[7]], 'offset': target, 'type': 2, 'value': result})
        mapped = {names[i]: {'gpu': LOCAL + CODE + start, 'offset': start, 'bytes': sh[i][5]}
                  for i, start in locations.items()}
        self.modules[str(path)] = mapped
        self.records.append({'path': str(path), 'sha256': module['sha256'], 'relocations': relocations})
        self.data.extend(bytes(align(len(self.data), 4096) + 4096 - len(self.data)))
        return mapped


def main():
    global LOCAL
    run = Path(sys.argv[1]).resolve()
    snapshot = json.loads((run / 'schedule.json').read_text())
    stock = json.loads((run / 'result.json').read_text())
    assert snapshot['complete'] and stock['cases']
    # Keep the large B16 user arena away from RM-managed low-address ranges.
    # The recorded VAS is 47-bit; kernel pointers and QMD program addresses
    # already use its full width.
    if snapshot.get('batch_size', 1) == 16:
        LOCAL = 0x1000000000
    if snapshot.get('batch_size', 1) > 1:
        reference_path = Path(sys.argv[2]) if len(sys.argv) > 2 else run / 'sglang-reference.json'
        reference = json.loads(reference_path.read_text())
        assert reference.get('source_run', str(run)) == str(run), 'Reference belongs to another snapshot'
        assert reference['composed_equal'], 'Only port a production path that passed its SGLang HTTP token gate'
    with (run / 'memory.bin').open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == snapshot['memory_sha256']
    out = ROOT / 'native/init/modelos_l1'
    out.mkdir(parents=True, exist_ok=True)
    # Reuse the tested production ABI/window overlay without overwriting its
    # accepted build or its committed binding record.
    spec = importlib.util.spec_from_file_location('bind_native', REPO / 'serve/kernels/bind-native.py')
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    baseline.BASE = ROOT
    binding_path = REPO / 'docs/kernels/native-binding.json'
    saved = binding_path.read_bytes()
    try:
        baseline.main()
    finally:
        binding_path.write_bytes(saved)
    def relocate(v):
        meta = snapshot['metadata_gpu']
        if meta <= v < meta + snapshot.get('metadata_bytes', 32):
            return HOST + META + v - meta
        prefill_meta = snapshot.get('prefill_metadata_gpu', 0)
        if prefill_meta and prefill_meta <= v < prefill_meta + snapshot['prefill_metadata_bytes']:
            return HOST + META + (0x80000 if snapshot.get('batch_size', 1) > 1 else 0x1000) + v - prefill_meta
        for a in snapshot['allocations']:
            if a['gpu'] <= v < a['gpu'] + a['bytes']:
                return LOCAL + DATA + a['blob_offset'] + v - a['gpu']
        return v
    image = ModuleImage()
    header = ['#define L1_LAUNCH_IS_QWEN 0', '#define L1_LAUNCH_IS_OPTIM 0', '#define L1_LAUNCH_IS_PARALLEL 0']
    nodes, parameters, bindings = [], [], []
    frames = [('decode', snapshot['nodes']), *sorted(snapshot.get('frames', {}).items())]
    launches, roots, ends = [], {}, []
    for frame, members in frames:
        roots[frame] = len(launches)
        launches.extend(members)
        ends.extend([len(launches)] * len(members))
    base_qmd = bytes.fromhex(json.loads((REPO / 'docs/kernels/stock-abi.json').read_text())['qmd_hex'])
    for i, node in enumerate(launches):
        sections = image.load(node['module'])
        name = node['entry']
        code, constant = sections['.text.' + name], sections['.nv.constant0.' + name]
        c0 = bytes(image.data[constant['offset']:constant['offset'] + constant['bytes']])
        assert len(c0) <= 2048, (name, len(c0))
        header.append(array('constant_%d' % i, c0))
        size = max(p['offset'] + p['size'] for p in node['parameters'])
        assert size + 0x380 <= 2048, (name, size)
        args = bytearray(size)
        for p in node['parameters']:
            b = bytearray.fromhex(p['hex'])
            original = bytes(b)
            fixes = []
            for at in range(0, len(b) - 7, 4):
                v = struct.unpack_from('<Q', original, at)[0]
                if relocate(v) != v:
                    fixes.append((at, relocate(v)))
            assert all(y[0] - x[0] >= 8 for x, y in zip(fixes, fixes[1:])), (name, fixes)
            for at, value in fixes:
                struct.pack_into('<Q', b, at, value)
            args[p['offset']:p['offset'] + len(b)] = b
        header.append(array('arguments_%d' % i, args))
        parameters.append('memcpy((char *)c->r->host.cpu+0x%x,arguments_%d,sizeof(arguments_%d));' %
                          (0x400000 + i * 0x800 + 0x380, i, i))
        q = base_qmd
        # SM120 reserves 1024 bytes before both the module's static area and
        # dynamic shared memory. Argmax has a 16-byte static completion flag.
        shared = 1024 + node['static_shared'] + node['shared']
        assert node.get('local_bytes', 0) <= 1600, (name, node.get('local_bytes'))
        for hi, lo, value in [(1136, 1128, node['registers']), (1162, 1152, align(shared, 128) // 128),
                              (1279, 1248, node['grid'][0]), (1295, 1280, node['grid'][1]), (1327, 1312, node['grid'][2]),
                              (1103, 1088, node['block'][0]), (1119, 1104, node['block'][1]), (1127, 1120, node['block'][2])]:
            q = baseline.field(q, hi, lo, value)
        banks, sizes = [0] * 8, [0] * 8
        for bank in range(1, 8):
            section = sections.get('.nv.constant%d.%s' % (bank, name), sections.get('.nv.constant%d' % bank))
            if section:
                banks[bank], sizes[bank] = section['gpu'], align(section['bytes'], 16)
                assert sizes[bank] <= 0x1fff * 16
        nodes.append('{.name=%s,.constant=constant_%d,.constant_bytes=sizeof(constant_%d),.code_bytes=%d,'
                     '.code_gpu=%dULL,.registers=%d,.shared_bytes=%d,.next=-1,.qmd={%s},.bank_gpu={%s},.bank_bytes={%s}}' %
                     (json.dumps(name), i, i, code['bytes'], code['gpu'], node['registers'], node['shared'],
                      ','.join(map(str, struct.unpack('<96I', q))), ','.join(str(v) + 'ULL' for v in banks), ','.join(map(str, sizes))))
        bindings.append({'label': node['label'], 'entry': name, 'code_gpu': code['gpu'], 'banks': banks,
                         'arguments_sha256': hashlib.sha256(args).hexdigest()})
    assert len(nodes) <= 4096 and len(image.data) + CODE < TLS
    (ROOT / 'modules.bin').write_bytes(image.data)
    header.append('static const struct l1_launch_node graph_nodes[]={\n' + ',\n'.join(nodes) + '\n};\n')
    header.append('static const unsigned compose_ends[]={%s};\n' % ','.join(map(str, ends)))
    (out / 'l1-launch.h').write_text('\n'.join(header))
    data_bytes = (run / 'memory.bin').stat().st_size
    module_phys = PHYS + align(data_bytes, 0x200000)
    local_bytes = align(DATA + data_bytes, 0x4000000)
    plan = (out / 'l1-plan.h').read_text()
    old = '.size={.slot=-1,.add=536870912ULL}'
    assert plan.count(old) == 1
    (out / 'l1-plan.h').write_text(plan.replace(old, '.size={.slot=-1,.add=%dULL}' % local_bytes))
    if LOCAL != 0x10000000:
        plan = (out / 'l1-plan.h').read_text()
        lines = plan.splitlines(True)
        matches = [i for i, line in enumerate(lines) if '.out=L1_LOCAL,' in line]
        assert len(matches) == 1
        i = matches[0]
        before = '.gpu={.slot=L1_GPU_BIAS,.field=0,.add=268435456ULL}'
        assert before in lines[i]
        lines[i] = lines[i].replace(before, '.gpu={.slot=L1_GPU_BIAS,.field=0,.add=%dULL}' % LOCAL)
        (out / 'l1-plan.h').write_text(''.join(lines))
    upload = '''static NV_STATUS compose_upload(struct executor *c) {
 if(c->r->local.gpu!=%dULL||c->r->host.gpu!=0x4000000ULL)return NV_ERR_INVALID_ARGUMENT;
''' % LOCAL
    for label, physical, offset, size in [('data', PHYS, DATA, data_bytes), ('modules', module_phys, CODE, len(image.data))]:
        upload += ''' {void *source=memremap(%dULL,%dULL,MEMREMAP_WB);if(!source)return NV_ERR_NO_MEMORY;
 for(NvU64 off=0;off<%dULL;off+=0x10000){memcpy_toio((char __iomem *)c->r->local.cpu+%dULL+off,(char *)source+off,min_t(NvU64,0x10000,%dULL-off));cond_resched();}
 memunmap(source);pr_info("L1_COMPOSE_UPLOAD %s bytes=%d\\n");}
''' % (physical, size, size, offset, size, label, size)
    upload += ' wmb();return NV_OK;}\n'
    (out / 'l1-compose-upload.h').write_text(upload)
    refs = stock['cases']
    old_refs = json.loads((REPO / 'docs/minimal-serve/reference.json').read_text())['cases']
    refs = [dict(c, input_ids=c.get('input_ids', old_refs[i]['input_ids'] if i < len(old_refs) else [])) for i, c in enumerate(refs)]
    expected_tokens = sum(len(c['output_ids']) for c in refs)
    fixture = []
    for i, (case, result) in enumerate(zip(refs, stock['cases'])):
        for name, values in [('input', case['input_ids']), ('fp32', case['expected_ids']), ('stock', result['output_ids'])]:
            fixture.append('static const NvU32 %s_%d[]={%s};' % (name, i, ','.join(map(str, values))))
    fixture.append('static NvU64 prefill_metadata[512];')
    fixture.append('static const struct {const NvU32 *input,*fp32,*stock;unsigned inputs,outputs,prefix;int prefill;} compose_requests[]={%s};' %
                   ','.join('{input_%d,fp32_%d,stock_%d,%d,%d,%d,%d}' %
                            (i, i, i, len(c['input_ids']), len(c['output_ids']), c.get('prefix_tokens', 0),
                             roots.get('prefill_%d_p%d' % (len(c['input_ids']), c.get('prefix_tokens', 0)), -1)) for i, c in enumerate(refs)))
    fixture.append('static NV_STATUS production_fixture(struct executor *c) {')
    fixture += parameters
    fixture += ['wmb();unsigned generated=0,matched=0,fp32=0;',
                'for(unsigned request=0;request<ARRAY_SIZE(compose_requests);request++){',
                'const typeof(compose_requests[0]) *r=&compose_requests[request];NvU64 token=0,start=ktime_get_ns();',
                'if(r->prefill>=0){memset(prefill_metadata,0,sizeof(prefill_metadata));for(unsigned p=0;p<r->inputs-r->prefix;p++){prefill_metadata[p]=r->input[p+r->prefix];prefill_metadata[128+p]=p+r->prefix;prefill_metadata[256+p]=p+r->prefix+1;}prefill_metadata[385]=r->inputs-r->prefix;prefill_metadata[386]=(NvU64)r->prefix<<32;',
                'memcpy((char *)c->r->host.cpu+0xf01000,prefill_metadata,sizeof(prefill_metadata));wmb();NV_STATUS status=wait_counter(release_ptr(c),submit(c,r->prefill,true));if(status!=NV_OK){pr_err("L1_COMPOSE_SUBMIT_FAIL request=%u prefill=%u status=0x%x completed_nodes=%u\\n",request,r->inputs,status,READ_ONCE(*(NvU32 *)((char *)c->r->host.cpu+0x1010)));return status;}',
                'token=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000));generated++;matched+=token==r->stock[0];fp32+=token==r->fp32[0];pr_info("L1_COMPOSE_TOKEN request=%u index=0 id=%llu stock=%u fp32=%u\\n",request,token,r->stock[0],r->fp32[0]);}',
                'for(unsigned step=0;step<r->inputs+r->outputs-1;step++){',
                'if(r->prefill>=0&&step<r->inputs)continue;',
                'struct {NvU64 token,position,slot;NvU32 begin,end;} metadata={step<r->inputs?r->input[step]:token,step,step+1,0,step+1};',
                'memcpy((char *)c->r->host.cpu+0xf00000,&metadata,sizeof(metadata));wmb();',
                'NV_STATUS status=wait_counter(release_ptr(c),submit(c,0,true));if(status!=NV_OK){pr_err("L1_COMPOSE_SUBMIT_FAIL request=%u step=%u status=0x%x completed_nodes=%u\\n",request,step,status,READ_ONCE(*(NvU32 *)((char *)c->r->host.cpu+0x1010)));return status;}',
                'token=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000));',
                'if(step+1>=r->inputs){unsigned out=step+1-r->inputs;generated++;matched+=token==r->stock[out];fp32+=token==r->fp32[out];pr_info("L1_COMPOSE_TOKEN request=%u index=%u id=%llu stock=%u fp32=%u\\n",request,out,token,r->stock[out],r->fp32[out]);}',
                '}',
                'pr_info("L1_COMPOSE_REQUEST request=%u outputs=%u elapsed_ns=%llu\\n",request,r->outputs,ktime_get_ns()-start);',
                '}',
                'pr_info("L1_COMPOSE_RESULT generated=%u stock_matched=%u fp32_matched=%u cpl=0 mm=none no_libcuda=1\\n",generated,matched,fp32);',
                'return generated==%d&&matched==generated?NV_OK:NV_ERR_INVALID_DATA;}' % expected_tokens]
    if snapshot.get('batch_size', 1) > 1:
        fixture = batch_fixture(snapshot, stock, roots, parameters)
    (out / 'l1-production-fixture.h').write_text('\n'.join(fixture) + '\n')
    source = ROOT / 'linux/init/modelos_l1/launch.c'
    original = source.read_text()
    text = original.replace('int next;NvU32 qmd[96];', 'int next;NvU32 qmd[96];NvU64 code_gpu,bank_gpu[8];NvU32 bank_bytes[8];')
    text = text.replace('0x60000+i*0x800', '0x400000+i*0x800')
    text = text.replace('static NV_STATUS prepare(struct executor *c)', '#include "l1-compose-upload.h"\nstatic NV_STATUS prepare(struct executor *c)')
    text = text.replace('if(n>512)return NV_ERR_INVALID_ARGUMENT;', 'if(n>4096)return NV_ERR_INVALID_ARGUMENT;NV_STATUS upload=compose_upload(c);if(upload!=NV_OK)return upload;')
    begin = text.index('  if(node->constant_bytes>sizeof(cb)')
    end = text.index('  memcpy(cb,node->constant', begin)
    text = text[:begin] + '  if(node->constant_bytes>sizeof(cb))return NV_ERR_INVALID_ARGUMENT;\n  c->nodes[i].code=node->code_gpu;\n' + text[end:]
    text = text.replace('j?0:(NvU32)(ca>>6)', 'j?(NvU32)(node->bank_gpu[j]>>6):(NvU32)(ca>>6)')
    text = text.replace('j?0:ca>>38', 'j?node->bank_gpu[j]>>38:ca>>38')
    text = text.replace('j?0:sizeof(cb)/16', 'j?node->bank_bytes[j]/16:sizeof(cb)/16')
    text = text.replace('j?0:9);', 'j?(node->bank_bytes[j]?9:0):9);')
    text = text.replace('field(q,288,288,node->next<0);', 'field(q,288,288,1);')
    text = text.replace('(c->r->host.gpu+0x1000)', '(c->r->host.gpu+(i+1==compose_ends[i]?0x1000:0x1010))')
    text = text.replace('field(c->nodes[node].qmd,575,544,completion)', 'field(c->nodes[node].qmd,575,544,node+1==compose_ends[root]?completion:node+1)')
    text = text.replace('NvU32 push[32],completion=', 'NvU32 *push=compose_push,completion=')
    text = text.replace('#include "l1-launch.h"', '#include "l1-launch.h"\nstatic NvU32 compose_push[64+6*ARRAY_SIZE(graph_nodes)];')
    text = text.replace('for(int node=root;node>=0;node=graph_nodes[node].next)', 'for(unsigned node=root;node<compose_ends[root];node++)')
    text = text.replace('c->r->local.gpu+0x200000;', 'c->r->local.gpu+0x10000000;')
    old = ' push[words++]=0x20012000|(0x2b4/4);push[words++]=qmd_address(c,root)>>8;\n push[words++]=0x20012000|(0x2c0/4);push[words++]=9;'
    assert old in text
    text = text.replace(old, ''' for(unsigned node=root;node<compose_ends[root];node++){
 push[words++]=0x20012000|(0x2b4/4);push[words++]=qmd_address(c,node)>>8;
 push[words++]=0x20012000|(0x2c0/4);push[words++]=9;
 push[words++]=0x20012000|(0x110/4);push[words++]=0;}
''')
    text = text.replace('0xe0000+slot*128', '0x240000')
    text = '\n'.join(line for line in text.splitlines()
                     if not line.strip().startswith('pr_info("L1_GRAPH_NODE ')) + '\n'
    baseline.replace_source('launch.c', original, text)
    replay_path = ROOT / 'linux/init/modelos_l1/replay.c'
    replay = replay_path.read_text()
    replay_new = replay.replace('c->resources[L1_HOST_BYTES].value=0x400000;', 'c->resources[L1_HOST_BYTES].value=0x1000000;')
    assert replay_new != replay
    baseline.replace_source('replay.c', replay, replay_new)
    manifest = {'snapshot': str(run), 'memory_sha256': snapshot['memory_sha256'], 'data_bytes': data_bytes,
                'modules_sha256': hashlib.sha256(image.data).hexdigest(), 'module_bytes': len(image.data),
                'data_phys': PHYS, 'modules_phys': module_phys, 'reserved_bytes': align(data_bytes, 0x200000) + align(len(image.data), 4096),
                'local_bytes': local_bytes, 'modules': image.records, 'bindings': bindings,
                'local_gpu': LOCAL,
                'node_count': len(nodes), 'expected_tokens': expected_tokens, 'frames': roots,
                'batch_size': snapshot.get('batch_size', 1),
                'sglang_reference': str(reference_path) if snapshot.get('batch_size', 1) > 1 else None,
                'launch': 'one GPFIFO entry per prefill or token step; WFI between unchanged production kernels',
                'scope': 'batch one, compiled request queue; not TCP or a generic CUDA runtime'}
    (ROOT / 'binding.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('COMPOSE_NATIVE_BOUND', len(nodes), 'module_bytes', len(image.data), 'data_bytes', data_bytes)


if __name__ == '__main__':
    main()
