"""One oracle and exact IDs/text predicate for closed and open HTTP gates."""
import ctypes
import json
from pathlib import Path


class Oracle:
    def __init__(self, path, library):
        self.path = Path(path)
        self.cases = json.loads(self.path.read_text())
        self.library = ctypes.CDLL(str(library))
        self.exact = self.library.modelos_gate_exact
        pointer = ctypes.POINTER(ctypes.c_int32)
        self.exact.argtypes = [pointer, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
                               pointer, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
                               ctypes.c_int]
        self.exact.restype = ctypes.c_int

    def check(self, expected, text, actual, actual_text, check_text=True):
        left = (ctypes.c_int32 * len(expected))(*expected)
        right = (ctypes.c_int32 * len(actual))(*actual)
        a = text.encode() if check_text else b""
        b = actual_text.encode() if check_text else b""
        assert self.exact(left, len(left), a, len(a), right, len(right), b, len(b), 1), (
            "exact token/text gate", actual, expected, actual_text, text
        )
