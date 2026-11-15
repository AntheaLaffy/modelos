"""Decode retained CPU store records and inline QMD packet framing.

These original recording readers were folded from the retired normalizer.
GPU instructions, descriptors, parameters and arithmetic remain unchanged.
"""
import struct

REGISTERS=(13,14,12,11,15,10,9,8,0,1,2,3,4,5,6,7)

def store_value(data):
    if len(data)!=240 or struct.unpack_from('<I',data,232)[0]!=1:
        raise ValueError('incomplete x86 store record')
    registers=struct.unpack_from('<23Q',data,32)
    code=data[216:232];i=0;rex=0;small=False
    while code[i] in (0x66,0x67) or 0x40<=code[i]<=0x4f:
        if code[i]==0x66:small=True
        if 0x40<=code[i]<=0x4f:rex=code[i]
        i+=1
    opcode=code[i];i+=1
    if opcode==0x0f and code[i]==0xc3:opcode=0x89;i+=1  # MOVNTI
    if opcode not in (0x88,0x89):
        raise ValueError(f'unsupported MMIO store opcode: {code.hex()}')
    modrm=code[i]
    if modrm>>6==3:
        raise ValueError('MMIO fault instruction has no memory destination')
    reg=((modrm>>3)&7)+(8 if rex&4 else 0)
    width=1 if opcode==0x88 else 8 if rex&8 else 2 if small else 4
    if width==1 and not rex and 4<=reg<8:
        value=registers[REGISTERS[reg-4]]>>8
    else:
        value=registers[REGISTERS[reg]]
    return width,value&((1<<(8*width))-1)

def u32(data,offset):return struct.unpack_from('<I',data,offset)[0]
def bits(data,hi,lo):return (int.from_bytes(data,'little')>>lo)&((1<<(hi-lo+1))-1)

def find_qmd(data,any_geometry=False):
    """Recognize SET_INLINE_QMD_ADDRESS_A/B + 96 words, not aligned copies."""
    at=-4
    while True:
        at=data.find(bytes.fromhex("c6206220"),at+4)
        if at<0 or at+396>len(data):break
        if at%4:continue
        header=u32(data,at)
        # Increasing packet, compute subchannel 1, method 0x318, 98 words.
        if header!=0x206220c6:
            continue
        qmd=data[at+12:at+396]
        if bits(qmd,471,468)!=5:
            continue
        if not any_geometry and tuple(bits(qmd,hi,lo) for hi,lo in ((1103,1088),(1119,1104),(1127,1120)))!=(32,1,1):
            continue
        if not any_geometry and tuple(bits(qmd,hi,lo) for hi,lo in ((1279,1248),(1295,1280),(1327,1312)))!=(1,1,1):
            continue
        address=(((u32(data,at+4)&0x1ff)<<32)|u32(data,at+8))<<8
        yield at,qmd,address


def records(path):
    with path.open('rb') as stream:
        while data := stream.read(56):
            assert len(data) == 56
            magic, kind, seq, a, b, c, result, error, size = struct.unpack('<IIQQQQqII', data)
            assert magic == 0x31544c4d
            position = stream.tell()
            payload = stream.read(size)
            assert len(payload) == size
            yield dict(kind=kind, seq=seq, a=a, b=b, c=c, result=result, error=error,
                       data=payload, payload=position)

