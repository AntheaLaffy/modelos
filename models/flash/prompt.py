"""Flash prompt Program catalogue. Opaque device modules stay byte for byte."""
import struct

HEADER = struct.Struct('<8sIIQ14IQQ')
MODULE = struct.Struct('<QQ')
ENTRY = struct.Struct('<III')
MMQ = struct.Struct('<10I')
QUANTIZE = struct.Struct('<II')
NATIVE_HEADER = struct.Struct('<4I')
NATIVE_MMVQ = struct.Struct('<12I')

def encode(modules, entries, mmq, quantize, *, nv_module, nv_asm, chunk, parallel, weights,
           native_mmvq=None):
    """One immutable part: typed host metadata, names, then original ELF bytes."""
    if not modules or not entries or not mmq or not quantize or chunk <= 0:
        raise ValueError('Incomplete Flash prompt catalogue')
    native = [] if native_mmvq is None else native_mmvq['rows']
    if native_mmvq is not None and (not native or native_mmvq['device_class'] <= 0):
        raise ValueError('Incomplete native MMVQ metadata')
    # Resolve the original row result once, into the entries already named by
    # the catalogue. Runtime never reconstructs role ordinals or launch rules.
    from models.flash.programs import STABLE_KERNELS
    index = {row[0]:i for i,row in enumerate(STABLE_KERNELS)}
    selected = []
    for kind, inputs, columns, outputs, warp_rows in native:
        name, divisor, small_at = {8:('small_Q80Block',32,32),20:('small_IQ4NLBlock',32,64),
            12:('q4_k',256,8),14:('q6_k',256,4),13:('q5_k',256,8),23:('iq4_xs',256,16)}[kind]
        if not 1 <= columns <= 8 or inputs <= 0 or inputs % divisor or inputs*columns > 0x7fffffff or outputs <= 0 or warp_rows not in (0,1,2,4):
            raise ValueError('Invalid original native MMVQ shape/result')
        layout, block = int(columns > 1), (32,4,1)
        if warp_rows and kind not in (8,20):
            rows = min(warp_rows,2) if columns > 4 else warp_rows
            role = f'native_{name.upper().replace("_", "")}_il_{columns}_{rows}'
            rows *= 4
            layout, block = 2 + int(kind == 23), (128,1,1)
        elif columns == 1:
            small = inputs // divisor < small_at
            role, rows = f'native_{name}_{int(small)}', 4 if small else 1
        else:
            name = name if kind in (8,20) else name.upper().replace('_','')
            role, rows = f'native_{name}_multi_{columns}', 2
        selected.append((kind,inputs,columns,outputs,index[role],layout,(outputs+rows-1)//rows,1,1,*block))
    native = selected
    ma = HEADER.size + NATIVE_HEADER.size
    ea = ma + len(modules)*MODULE.size
    qa = ea + len(entries)*ENTRY.size
    za = qa + len(mmq)*MMQ.size
    native_at = za + len(quantize)*QUANTIZE.size
    na = native_at + len(native)*NATIVE_MMVQ.size
    names = bytearray()
    erows = []
    ordinals = {}
    for module, name in entries:
        if name is None:
            if module != 0xffffffff:
                raise ValueError('Absent prompt role has a module')
            erows.append(ENTRY.pack(module, 0, 0xffffffff))
        else:
            if not 0 <= module < len(modules) or not name or '\0' in name:
                raise ValueError('Invalid prompt entry')
            erows.append(ENTRY.pack(module, na+len(names), ordinals.setdefault((module, name), len(ordinals))))
            names.extend(name.encode('ascii')+b'\0')
    names.extend(bytes(-len(names) % 8))
    weight_at=na+len(names)
    pa=weight_at+len(weights)
    blobs, rows, cursor = [], [], pa
    for blob in modules:
        if not blob:
            raise ValueError('Empty prompt module')
        rows.append(MODULE.pack(cursor,len(blob)))
        blobs.append(blob+bytes(-len(blob) % 8))
        cursor += len(blobs[-1])
    if nv_module == nv_asm or not all(0 <= i < len(modules) for i in (nv_module,nv_asm)):
        raise ValueError('Invalid NVIDIA prompt module ownership')
    header = HEADER.pack(b'MOSPRM01',8,ma,cursor,len(modules),len(entries),
        len(mmq),len(quantize),ma,ea,qa,za,na,pa,nv_module,nv_asm,chunk,int(parallel),weight_at,len(weights))
    header += NATIVE_HEADER.pack(len(native),native_at,
                                 native_mmvq['device_class'] if native_mmvq is not None else 0,0)
    return (header+b''.join(rows)+b''.join(erows)+b''.join(MMQ.pack(*r) for r in mmq)+
            b''.join(QUANTIZE.pack(*r) for r in quantize)+
            b''.join(NATIVE_MMVQ.pack(*r) for r in native)+names+weights+b''.join(blobs))
