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
import json
import struct
import unittest

from tools.paths import paths
from kernels.capture.image.tokenizer_import import tokenizer_part


PROMPT = '<|im_start|>user\nWhat is a hash table?<|im_end|>\n<|im_start|>assistant\n'
# The Flash family's own ids for PROMPT. `<|im_start|>` is 248045 and
# `<|im_end|>` 248046 in that vocabulary; the native codec spells the same
# text 151644/151645 and a different word split for every other token.
FLASH_IDS = [248045, 846, 198, 3710, 369, 264, 5010, 1898, 30, 248046, 198,
             248045, 74455, 198]


class FlashTokenizer(unittest.TestCase):
    def setUp(self):
        disk = paths['model_disks'] / 'flash-live8/flash-parts.raw'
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
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t]
        component.mos_text_init.restype = ctypes.c_int
        component.mos_text_http_prepare.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t]
        component.mos_text_http_prepare.restype = ctypes.c_int
        self.assertEqual(component.mos_text_init(self.part, len(self.part), 4, 5), 0)
        wire = ctypes.create_string_buffer(1 << 16)
        body = json.dumps(dict(text=PROMPT, stream=True,
                               sampling_params=dict(max_new_tokens=1))).encode()
        used = component.mos_text_http_prepare(body, len(body), wire, len(wire), 5)
        self.assertEqual(used, (7 + len(FLASH_IDS)) * 4)
        self.assertEqual(list(struct.unpack_from(f'<{len(FLASH_IDS)}I', wire, 28)), FLASH_IDS)


if __name__ == '__main__':
    unittest.main()
