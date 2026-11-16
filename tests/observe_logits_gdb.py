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


def locate(native):
    """Read fields through this artifact's DWARF, without executing a method."""
    compiler=native['compiler']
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


def observe(directory):
    root = Path(directory)
    config = json.loads((root/'inputs.json').read_text())
    sys.path.insert(0,config['repository'])
    from tests.support.gpu_observation import DIRECT, translate, top_values, program_values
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

    class Retire(gdb.Breakpoint):
        def __init__(self):
            # Exact entry, before an optimized prologue can reuse RDI.
            super().__init__('*'+hex(config['retire_address']),internal=True)
            self.count = 0
        def stop(self):
            # SysV ABI: Result<(), Error> is a scalar return, self is RDI.
            # The stopped frame's typed DWARF, not guessed field offsets,
            # describes the original model-owned compiler/argument frame.
            native = int(gdb.parse_and_eval('$rdi'))
            self.count += 1
            if self.count == config['step']+1:
                current=value(native)['current']['Some']['__0']
                batch=current['batch'];work=batch['data_ptr'].dereference()
                captured.update(step_id=int(current['key']['bindings']),
                    work={name:int(work[name]) for name in ('request','position','count','token')})
                captured.update(program_values(current,read))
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
        native = value(captured['native'])
        located=locate(native)
        receipt.update(native_address=captured['native'],retirement_result=captured['result'],
            step_id=captured['step_id'],work=captured['work'],**located,bar0_physical=config['bar0'])
        receipt.update({field:captured[field] for field in
            ('encoding_reused','program','metadata_publication','program_observation_error','metadata_observation_error')
            if field in captured})
        held=located['mapping']; count=located['vocabulary']
        f32=located['logits_address'];bf16=located['head_address']
        if count<=0 or any(at<held['va'] or n>held['bytes']-(at-held['va'])
                for at,n in ((f32,count*4),(bf16,count*2))):
            raise ValueError('Observed original operands exceed their retained Mapping')
        bar = DIRECT+config['bar0']
        selector = struct.unpack('<I',read(bar+0x10fd40,4))[0]
        page_cache = {}

        def physical(tier,at,n):
            if tier==0:
                return read(DIRECT+at,n)
            data = bytearray()
            while len(data)<n:
                current=at+len(data); selected=current>>16
                inferior.write_memory(bar+0x10fd40,struct.pack('<I',selected))
                if struct.unpack('<I',read(bar+0x10fd40,4))[0]!=selected:
                    raise RuntimeError('Original PRAMIN selector did not read back')
                count=min(n-len(data),65536-(current&65535))
                data.extend(read(bar+0x700000+(current&65535),count))
            return bytes(data)

        def word(tier,at):
            key=(tier,at)
            if key not in page_cache:
                page_cache[key]=struct.unpack('<Q',physical(tier,at,8))[0]
            return page_cache[key]

        def operand(at,n):
            out=bytearray()
            while len(out)<n:
                va=at+len(out); tier,pa,leaf=translate(va,held,word)
                count=min(n-len(out),4096,leaf-(va&(leaf-1)))
                out.extend(physical(tier,pa,count))
            return bytes(out)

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
