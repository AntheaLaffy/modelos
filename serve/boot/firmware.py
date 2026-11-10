# SPDX-License-Identifier: MIT
"""Pin RTL8126 PHY firmware into the same kernel; no runtime filesystem."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths


import json
import urllib.request

BASE = 'https://gitlab.com/kernel-firmware/linux-firmware/-/raw/20251021/'
FILES = ('rtl8126a-2.fw', 'rtl8126a-3.fw')


def prepare(output, cache=Path(paths['firmware_cache']/'rtl8126')):
    cache.mkdir(parents=True, exist_ok=True)
    text = ['/* Generated from linux-firmware tag 20251021; see LICENSE.r8169. */']
    for name in FILES:
        path = cache / name
        data = path.read_bytes() if path.exists() else urllib.request.urlopen(BASE + 'rtl_nic/' + name, timeout=60).read()
        path.write_bytes(data)
        symbol = 'r8126_fw' + name[9]
        text.append('static const unsigned char ' + symbol + '[] __attribute__((aligned(4))) = {' + ','.join(map(str, data)) + '};')
    licence = cache / 'LICENSE.r8169'
    if not licence.exists():
        licence.write_bytes(urllib.request.urlopen(BASE + 'LICENSE.r8169', timeout=60).read())
    text.insert(1, 'static const char r8126_firmware_licence[] = ' + json.dumps(licence.read_text()) + ';')
    Path(output).write_text('\n'.join(text) + '\n')
    return dict(tag='20251021', url=BASE, files=[str(cache / name) for name in FILES], licence=str(licence))
