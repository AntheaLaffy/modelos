"""Read-only VER3 snapshot decoding for debugger tests, never a runtime port."""
import math
import struct

DIRECT = 0xffff888000000000
ADDRESS = 0x000ffffffffff000


def top_values(data, sampled, candidates=()):
    values = struct.unpack('<' + str(len(data)//4) + 'f', data)
    order = sorted(range(len(values)), key=lambda i:
        (not math.isnan(values[i]), -values[i] if not math.isnan(values[i]) else 0, i))
    best = order[:2]
    gap = values[best[0]]-values[best[1]] if len(best)==2 else None
    if gap is not None and not math.isfinite(gap):
        gap = None
    return dict(sampled_token=sampled, top_two=[dict(token=i, value=values[i]) for i in best],
        gap=gap, first_maximal=best[0], candidates=[dict(token=i,value=values[i])
            for i in candidates if 0 <= i < len(values)], nan_count=sum(math.isnan(v) for v in values))



def program_values(current, read):
    """Inspect this artifact's typed current Program and its original CE slot.

    Called at the original retire entry after Step drainage. No method, kernel
    call or data write is performed; unavailable fields are observation data.
    """
    result = {}
    try:
        encoding = current['encoding']
        result.update(encoding_reused=bool(current['reused']),
            program={field:int(encoding[field]) for field in ('root','kernels','roots','copies')})
    except Exception as error:
        return dict(program_observation_error=repr(error))
    try:
        slot = encoding['input']['Some']['__0']
        address = int(current['storage']['push_words']['data_ptr']) + int(slot['at'])*4
        words = struct.unpack('<23I', read(address, 23*4))
        result['metadata_publication'] = dict(
            command_cpu=address,engine_class=words[1],
            source=words[3]<<32 | words[4],destination=words[5]<<32 | words[6],
            bytes=words[8],release=words[12]<<32 | words[13],value=words[14])
    except Exception as error:
        result['metadata_observation_error'] = repr(error)
    return result


def translate(va, mapping, read_word):
    """Decode the stopped owner's actual Mapping/root, including its 4K tail.

    `read_word(tier, physical)` only reads existing table words. It creates no
    mappings, translations, allocation, fence or permission to run a device.
    """
    offset = va-mapping['va']
    if not 0 <= offset < mapping['bytes']:
        raise ValueError('Observation outside its retained Mapping')
    large = mapping['granule']==2<<20 and offset < mapping['bytes']//(2<<20)*(2<<20)
    tier, table = mapping['root_tier'], mapping['root_address']
    for depth, shift in enumerate((56,47,38,29,21)):
        index = va>>shift & (1 if depth==0 else 255 if depth==4 else 511)
        slot = table+index*(16 if depth==4 else 8)
        entry = read_word(tier,slot)
        if depth==4 and large:
            if read_word(tier,slot+8) != 0:
                raise ValueError('Expected large leaf has a live small directory')
            leaf = 2<<20
            break
        if entry & 1:
            raise ValueError('Unexpected leaf in observation page walk')
        if depth==4:
            if entry:
                raise ValueError('Unexpected 64K directory in this Mapping')
            entry = read_word(tier,slot+8)
        aperture = entry>>1 & 3
        if aperture==0:
            raise ValueError('Missing page-table child')
        tier, table = (1 if aperture==1 else 0), entry & ADDRESS
    else:
        entry = read_word(tier,table+((va>>12)&511)*8)
        leaf = 4096
    if not entry & 1:
        raise ValueError('Missing page-table leaf')
    aperture = entry>>1 & 3
    if aperture not in (0,2,3):
        raise ValueError('Unknown leaf aperture')
    return (1 if aperture==0 else 0), (entry & ADDRESS)+(va & (leaf-1)), leaf
