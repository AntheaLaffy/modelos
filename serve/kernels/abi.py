"""Read the actual CUDA module parameter ABI for program compilation."""
from pathlib import Path
import struct


def parameter_layout(path, entry):
    """Read CUDA KPARAM_INFO offsets/widths and the full parameter extent."""
    data = Path(path).read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Require little-endian ELF64")
    offset = struct.unpack_from("<Q", data, 40)[0]
    stride, count, names = struct.unpack_from("<HHH", data, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, offset + i * stride) for i in range(count)]
    strings = data[sections[names][4] : sections[names][4] + sections[names][5]]
    target = ".nv.info." + entry
    for row in sections:
        name = strings[row[0] :].split(b"\x00", 1)[0].decode()
        if name != target:
            continue
        info = data[row[4] : row[4] + row[5]]
        at = 0
        parameters = {}
        parameter_bytes = 0
        while at < len(info):
            kind, attribute, value = struct.unpack_from("<BBH", info, at)
            at += 4
            size = value if kind == 4 else 0
            body = info[at : at + size]
            at += size
            if attribute == 0x17:
                ordinal = struct.unpack_from("<H", body, 4)[0]
                parameters[ordinal] = dict(offset=struct.unpack_from("<H", body, 6)[0],
                    bytes=struct.unpack_from("<I", body, 8)[0] >> 18)
            elif attribute == 0x19:
                parameter_bytes = value
            elif attribute == 0x0a:
                parameter_bytes = struct.unpack_from("<H", body, 6)[0]
        return dict(parameters=[parameters[i] for i in range(len(parameters))], bytes=parameter_bytes)
    raise ValueError("Missing CUDA parameter metadata")


def parameter_sizes(path, entry):
    return [parameter["bytes"] for parameter in parameter_layout(path, entry)["parameters"]]

