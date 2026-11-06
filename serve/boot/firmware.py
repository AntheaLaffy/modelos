# SPDX-License-Identifier: MIT
"""Pin RTL8126 PHY firmware into the same kernel; no runtime filesystem."""
import hashlib
import json
from pathlib import Path
import urllib.request

BASE = 'https://gitlab.com/kernel-firmware/linux-firmware/-/raw/20251021/'
PINS = {
    'rtl8126a-2.fw': '2ffa201aa7dec5e3726e268a10342b175ae8de4fa9f39f535bbbbf5cb8245879',
    'rtl8126a-3.fw': '18ffaf3b873d217bf780503a80f04fe2b03c088ba2d0c2a3d626145cb8e53b26',
}


def prepare(output, cache=Path('/workspaces/modelos/firmware/rtl8126')):
    cache.mkdir(parents=True, exist_ok=True)
    text = ['/* Generated from linux-firmware tag 20251021; see LICENSE.r8169. */']
    for name, expected in PINS.items():
        path = cache / name
        data = path.read_bytes() if path.exists() else urllib.request.urlopen(BASE + 'rtl_nic/' + name, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Firmware hash mismatch: ' + name)
        path.write_bytes(data)
        symbol = 'r8126_fw' + name[9]
        text.append('static const unsigned char ' + symbol + '[] __attribute__((aligned(4))) = {' + ','.join(map(str, data)) + '};')
    licence = cache / 'LICENSE.r8169'
    if not licence.exists():
        licence.write_bytes(urllib.request.urlopen(BASE + 'LICENSE.r8169', timeout=60).read())
    text.insert(1, 'static const char r8126_firmware_licence[] = ' + json.dumps(licence.read_text()) + ';')
    Path(output).write_text('\n'.join(text) + '\n')
    return dict(tag='20251021', url=BASE, sha256=PINS, licence=str(licence))
