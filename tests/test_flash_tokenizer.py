"""A graph Image's own tokenizer part is the codec its requests need.

Flash's Image carries its tokenizer as `Part::Tokenizer` (24,8320 words). The
boot used to bind the native catalogue's tokenizer for every Image, so every
HTTP request to Flash was encoded and decoded with Qwen3-0.6B's 151,669-word
vocabulary. This reads the part out of the actual parts disk the build wrote
and holds the binding to it: the probe prompt must encode to the Flash
family's ids, and must differ from the native codec's.

Host only: it asserts the bytes the boot now hands `mos_text_init`, not a GPU
step or a network registration.
"""
import ctypes
from pathlib import Path
import json
import struct
import unittest

from tools.paths import paths


PROMPT = '<|im_start|>user\nWhat is a hash table?<|im_end|>\n<|im_start|>assistant\n'
# The Flash family's own ids for PROMPT. `<|im_start|>` is 248045 and
# `<|im_end|>` 248046 in that vocabulary; the native codec spells the same
# text 151644/151645 and a different word split for every other token.
FLASH_IDS = [248045, 846, 198, 3710, 369, 264, 5010, 1898, 30, 248046, 198,
             248045, 74455, 198]


def tokenizer_part(disk):
    """The graph Image's `Part::Tokenizer` bytes, from the parts container."""
    with Path(disk).open('rb') as stream:
        header = stream.read(512)
        if header[:8] != b'MOSFLC01':
            raise AssertionError('not a Flash parts container: ' + str(disk))
        at, bytes_ = struct.unpack_from('<QQ', header, 48)
        stream.seek(at)
        initializer = stream.read(bytes_)
    locator = struct.unpack_from('<8sQQII', initializer, len(initializer) - 32)
    magic, root, extent, version, reserved = locator
    if magic != b'MOSFLEND' or version != 1 or reserved:
        raise AssertionError('invalid graph Image directory')
    directory = initializer[root:root + extent]
    # Root: 8s II Q Q Q I I Q then the part offsets, of which `text` (the
    # tokenizer) is the eighteenth field. Reading the field is the point: a
    # constant offset would only hold for one Image.
    fields = struct.unpack_from('<8sIIQQQIIQ' + 'I' * 14, directory, 0)
    names = ['magic', 'version', 'header_bytes', 'payload_bytes', 'key',
             'context', 'vocab', 'name', 'program_bytes', 'bank_count',
             'map_count', 'banks', 'maps', 'data', 'controls', 'graphs',
             'state', 'text', 'prompt', 'catalog', 'live', 'experts']
    at = fields[names.index('text')]
    offset, span = struct.unpack_from('<QQ', directory, at)
    if not span:
        raise AssertionError('graph Image carries no tokenizer part')
    return initializer[offset:offset + span]


class FlashTokenizer(unittest.TestCase):
    def setUp(self):
        disk = paths['model_disks'] / 'flash-parts.raw'
        if not disk.exists():
            self.skipTest('no Flash parts disk at ' + str(disk))
        self.part = tokenizer_part(disk)

    def ids(self, tokenizer):
        return list(tokenizer.encode(PROMPT, add_special_tokens=True).ids)

    def test_the_part_encodes_the_probe_prompt_to_the_flash_family(self):
        from tokenizers import Tokenizer
        self.assertEqual(self.ids(Tokenizer.from_buffer(self.part)), FLASH_IDS)
    def test_the_native_codec_names_the_same_text_differently(self):
        # The defect this pins: binding the boot's tokenizer to Flash encodes
        # the prompt to a different vocabulary, so the ids the model reads and
        # the text it writes are both wrong.
        from tokenizers import Tokenizer
        native = Tokenizer.from_file(
            str(paths['models'] / 'qwen3-0.6b' / 'hf' / 'tokenizer.json'))
        self.assertNotEqual(self.ids(native), FLASH_IDS)
        self.assertEqual(len(self.ids(native)), len(FLASH_IDS))

    def test_the_bound_component_encodes_with_the_image_part(self):
        """`mos_text_init` with this part is what the boot binds to Flash."""
        library = paths['build'] / 'text' / 'libmodelos-text.so'
        if not library.exists():
            self.skipTest('no host text library at ' + str(library))
        component = ctypes.CDLL(str(library))
        component.mos_text_init.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t]
        component.mos_text_init.restype = ctypes.c_int
        component.mos_text_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint),
            ctypes.c_size_t, ctypes.c_size_t]
        component.mos_text_encode.restype = ctypes.c_int
        self.assertEqual(component.mos_text_init(
            self.part, len(self.part), 4, 5, b'Qwen3.8-Flash-Next',
            len(b'Qwen3.8-Flash-Next')), 0)
        out = (ctypes.c_uint * 4096)()
        raw = PROMPT.encode()
        count = component.mos_text_encode(raw, len(raw), out, len(out), 5)
        self.assertEqual(list(out[:count]), FLASH_IDS)


if __name__ == '__main__':
    unittest.main()