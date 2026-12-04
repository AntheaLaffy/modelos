"""Same raw Image on Linux/CUDA, using the production Rust model and composer."""
import ctypes as C
import fcntl
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import time

U64, U32, PTR, SIZE = C.c_uint64, C.c_uint32, C.c_void_p, C.c_size_t
ALLOC = C.CFUNCTYPE(U64, U64)
UPLOAD = C.CFUNCTYPE(C.c_int, U64, PTR, SIZE)
LOAD = C.CFUNCTYPE(C.c_int, U32, PTR, SIZE, PTR, SIZE)
KERNEL = C.CFUNCTYPE(C.c_int, U32, PTR, SIZE, C.POINTER(U32), C.POINTER(U32), U32, C.POINTER(U32))
COPY = C.CFUNCTYPE(C.c_int, U64, U64, U32)
SYNC = C.CFUNCTYPE(C.c_int)
PROGRAM = C.CFUNCTYPE(C.c_int, U32, U64)
EVENT = C.CFUNCTYPE(C.c_int, U32, U32, U32, U32)
PATCH = C.CFUNCTYPE(C.c_int, U64, U32, U64, U64, U32)
FLAG = C.CFUNCTYPE(C.c_int, U64, U64, U32, U32)
MOVEMENT = C.CFUNCTYPE(C.c_int, U32, U64, U64, U32)
SOURCE_READ = C.CFUNCTYPE(C.c_int, U64, PTR, SIZE)
AVAILABLE = C.CFUNCTYPE(U64)


class Driver(C.Structure):
    _fields_ = [('allocate', ALLOC), ('upload', UPLOAD), ('load', LOAD),
                ('kernel', KERNEL), ('copy', COPY), ('sync', SYNC),
                ('program', PROGRAM), ('event', EVENT), ('compute_units', U32), ('max_threads_per_sm', U32),
                ('patch', PATCH), ('coherent', ALLOC), ('flag', FLAG), ('query', SYNC),
                ('movement', MOVEMENT), ('workers', U32),
                ('source_read', SOURCE_READ), ('source_bytes', U64), ('available', AVAILABLE)]


class Memcpy3D(C.Structure):
    _fields_ = [(side+name, kind) for side in ('src', 'dst') for name, kind in
                (('XInBytes', SIZE), ('Y', SIZE), ('Z', SIZE), ('LOD', SIZE),
                 ('MemoryType', C.c_int), ('Host', PTR), ('Device', U64), ('Array', PTR),
                 ('Reserved', PTR), ('Pitch', SIZE), ('Height', SIZE))] + [
                ('WidthInBytes', SIZE), ('Height', SIZE), ('Depth', SIZE)]


class KernelNode(C.Structure):
    _fields_ = [('function', PTR), *[(name, U32) for name in ('gx', 'gy', 'gz', 'bx', 'by', 'bz', 'shared')],
                ('parameters', C.POINTER(PTR)), ('extra', C.POINTER(PTR))]


class MemOpNode(C.Structure):
    _fields_ = [('context', PTR), ('count', U32), ('operations', PTR), ('flags', U32)]


class Request(C.Structure):
    _fields_ = [('tokens', C.POINTER(U32)), ('count', U32), ('outputs', U32)]


def freeze(config, storage):
    # The Image stays at its sole original path. The stock guest attaches that
    # file read-only, as source_control already does for component controls.
    root = Path(__file__).resolve().parents[1]
    model_inputs = json.loads((root/config['model_inputs']).read_text())
    from tools.paths import paths, build_locks
    disks = []
    if config.get('graph_model'):
        selected = model_inputs['graph_models'][config.get('model_index', 0)]
        from tools.build import graph_images
        with build_locks(paths['build'], exclusive=True):
            graph_images(dict(graph_models=[selected]), [], refresh=True)
        image = Path(selected['parts_disk'])
        disks.append(dict(path=str(Path(selected['weights_disk']))))
        tokenizer = None
    else:
        selected = model_inputs['native_models'][config.get('model_index', 0)]
        from kernels.capture.image.model_disk import describe, tokenizer_input
        manifest = json.loads((Path(selected['directory'])/'image.json').read_text())
        image = Path(describe(selected, manifest)['path'])
        tokenizer = Path(tokenizer_input(dict(model=selected, manifest=manifest))).resolve()
    corpus = Path(config['corpus'])
    corpus = (root/'eval'/corpus if corpus.parts[0] == 'bench' else root/corpus).resolve()
    for path in (image, corpus, *([tokenizer] if tokenizer else []), *(Path(d['path']) for d in disks)):
        if not path.is_file():
            raise FileNotFoundError(path)
    from eval.build import state, reusable, metadata
    published = paths['build']/'linux-image.so'
    published.parent.mkdir(parents=True, exist_ok=True)
    receipt = published.with_suffix('.json')
    current = state(root, root/config['model_inputs'])
    previous = json.loads(receipt.read_text()) if receipt.is_file() else {}
    if not reusable(previous, current):
        subprocess.run(['python3', 'kernels/capture/cpu.py', '--linux'], cwd=root, check=True)
        subprocess.run(['cargo', 'rustc', '--release', '--manifest-path', str(root/'models/Cargo.toml'),
                        '--example', 'linux-image', '--features', 'linux-vendor', '--',
                        '-C', 'link-arg='+str(paths['build']/'offload/cpu-linux/production.o'), '--emit=link='+str(published)],
                       cwd=root, check=True, env={**os.environ, 'CARGO_BUILD_JOBS': '4'})
        receipt.write_text(json.dumps(dict(pass_=True, reuse_state=current,
                                          reuse_outputs=[metadata(published)]), indent=2)+'\n')
    library = str(published)
    return dict(image=str(image), corpus=str(corpus), tokenizer=str(tokenizer) if tokenizer else None, library=library,
                image_metadata=dict(bytes=image.stat().st_size, modified_ns=image.stat().st_mtime_ns),
                data_disks=[dict(path=str(image)), *disks], profile=config.get('profile', 'small'),
                bench=config.get('bench'),
                boundary='Original raw Image, read-only /dev/vda; production Rust Image/graph/recipes and original CUDA kernels; shared serving target/draft/acceptance/promotion and Flash Walk/Join; retained CUDA graphs with current COPY bindings')


class Cycles:
    """Hardware cycles of the inference owner thread, excluding load/setup."""
    def __init__(self, tid=0, guest=False):
        self.fd = None
        self.error = None
        self.timing = None
        self.before = (0, 0)
        if platform.machine() != 'x86_64':
            self.error = 'perf_event_open syscall number unavailable for this architecture'
            return
        # Hybrid hosts require the PMU belonging to the pinned owner CPU.
        kind, event = 0, 0  # PERF_TYPE_HARDWARE, CPU_CYCLES
        affinity = os.sched_getaffinity(tid)
        for pmu in Path('/sys/bus/event_source/devices').glob('cpu_*'):
            cpus = pmu/'cpus'
            if cpus.is_file() and len(affinity) == 1:
                members = {cpu for span in cpus.read_text().strip().split(',')
                           for cpu in range(int(span.split('-')[0]), int(span.split('-')[-1])+1)}
                if affinity <= members:
                    kind, event = int((pmu/'type').read_text()), 0x3c
                    break
        # disabled, pinned, exclude_hv; guest-only excludes host execution.
        flags = 1 | (1 << 2) | (1 << 6) | (1 << (19 if guest else 20))
        attr = C.create_string_buffer(struct.pack('<IIQQQQQ', kind, 64, event, 0, 0, 3, flags), 64)
        libc = C.CDLL(None, use_errno=True)
        libc.syscall.restype = C.c_long
        fd = libc.syscall(298, C.byref(attr), tid, -1, -1, 0)
        if fd < 0:
            self.error = os.strerror(C.get_errno())
        else:
            self.fd = fd

    def start(self):
        self.timing = None
        if self.fd is not None:
            try:
                fcntl.ioctl(self.fd, 0x2403, 0)  # RESET
                self.before = struct.unpack('<QQQ', os.read(self.fd, 24))[1:]
                fcntl.ioctl(self.fd, 0x2400, 0)  # ENABLE
            except (OSError, struct.error) as error:
                self.error = str(error)
                self.close()

    def stop(self):
        if self.fd is None:
            return None
        try:
            fcntl.ioctl(self.fd, 0x2401, 0)  # DISABLE
            value = os.read(self.fd, 24)
            if len(value) != 24:
                raise OSError('Pinned hardware cycle counter could not run')
            cycles, enabled, running = struct.unpack('<QQQ', value)
            self.timing = dict(enabled_ns=enabled-self.before[0], running_ns=running-self.before[1])
            if not self.timing['running_ns']:
                raise OSError('Hardware cycle counter was not scheduled')
            return cycles
        except OSError as error:
            self.error = str(error)
            self.close()
            return None

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def interrupts():
    try:
        line = next(line for line in Path('/proc/stat').read_text().splitlines() if line.startswith('intr '))
        return int(line.split()[1])
    except (OSError, StopIteration, ValueError):
        return None


def kernel_text():
    try:
        symbols = {words[2]: int(words[0], 16) for line in Path('/proc/kallsyms').read_text().splitlines()
                   if len(words := line.split()) == 3 and words[2] in ('_stext', '_etext')}
        return symbols['_etext'] - symbols['_stext'] if symbols.get('_stext') else None
    except (OSError, KeyError):
        return None


def module_text():
    """Read section sizes from the installed, loaded vendor modules' ELF files."""
    import gzip
    import lzma
    modules = {p.name: dict(text_bytes=None) for p in Path('/sys/module').glob('nvidia*')}
    for path in (Path('/lib/modules')/platform.release()).rglob('nvidia*.ko*'):
        name = path.name.split('.ko')[0].replace('-', '_')
        if name not in modules:
            continue
        try:
            data = path.read_bytes()
            if path.suffix == '.xz':
                data = lzma.decompress(data)
            elif path.suffix == '.gz':
                data = gzip.decompress(data)
            if len(data) < 64 or data[:6] != b'\x7fELF\x02\x01':
                continue
            offset = struct.unpack_from('<Q', data, 40)[0]
            size, count, names = struct.unpack_from('<HHH', data, 58)
            if size < 64 or offset+size*count > len(data) or names >= count:
                continue
            section = lambda i: struct.unpack_from('<IIQQQQIIQQ', data, offset+size*i)
            table = section(names)
            if table[4]+table[5] > len(data):
                continue
            strings = data[table[4]:table[4]+table[5]]
            total = 0
            for i in range(count):
                header = section(i)
                if header[0] >= len(strings):
                    raise ValueError('Module section name outside ELF string table')
                text = strings[header[0]:].split(b'\0', 1)[0]
                if text == b'.text' or text.startswith(b'.text.'):
                    total += header[5]
            modules[name] = dict(path=str(path), text_bytes=total)
        except (OSError, ValueError, struct.error, lzma.LZMAError):
            continue
    return modules


class Cuda:
    def __init__(self):
        self.driver = C.CDLL('libcuda.so.1')
        self.modules, self.functions, self.graphs = {}, {}, {}
        self.recording, self.host_allocations = None, []
        self.error = None
        self.context = PTR()
        self.api('cuInit', [U32], 0)
        device = C.c_int()
        self.api('cuDeviceGet', [C.POINTER(C.c_int), C.c_int], C.byref(device), 0)
        self.api('cuCtxCreate_v2', [C.POINTER(PTR), U32, C.c_int], C.byref(self.context), 8, device)
        self.stream = PTR()
        self.api('cuStreamCreate', [C.POINTER(PTR), U32], C.byref(self.stream), 0)
        self.copy_stream, self.copy_event = PTR(), PTR()
        self.api('cuStreamCreate', [C.POINTER(PTR), U32], C.byref(self.copy_stream), 1)
        self.api('cuEventCreate', [C.POINTER(PTR), U32], C.byref(self.copy_event), 2)
        self.version = C.c_int()
        self.api('cuDriverGetVersion', [C.POINTER(C.c_int)], C.byref(self.version))
        self.units = self.attribute(device, 16)
        self.max_threads = self.attribute(device, 39)

    def api(self, name, types, *args):
        fn = getattr(self.driver, name)
        fn.argtypes, fn.restype = types, C.c_int
        code = fn(*args)
        if code:
            raise RuntimeError(f'{name}: CUDA status {code}')

    def attribute(self, device, key):
        value = C.c_int()
        self.api('cuDeviceGetAttribute', [C.POINTER(C.c_int), C.c_int, C.c_int], C.byref(value), key, device)
        return value.value

    def allocate(self, size):
        pointer = U64()
        self.api('cuMemAllocManaged', [C.POINTER(U64), SIZE, U32], C.byref(pointer), size, 1)
        return pointer.value

    def upload(self, destination, source, size):
        self.api('cuMemcpyHtoD_v2', [U64, PTR, SIZE], destination, source, size)

    def load(self, ordinal, data, size, name, name_size):
        # Programs sharing one original CUBIN share one CUDA module as well.
        key = (data, size)
        if key not in self.modules:
            module = PTR()
            self.api('cuModuleLoadData', [C.POINTER(PTR), PTR], C.byref(module), data)
            self.modules[key] = module
        function = PTR()
        self.api('cuModuleGetFunction', [C.POINTER(PTR), PTR, C.c_char_p],
                 C.byref(function), self.modules[key], C.string_at(name, name_size))
        self.functions[ordinal] = function

    def available(self):
        free, total = SIZE(), SIZE()
        self.api('cuMemGetInfo_v2', [C.POINTER(SIZE), C.POINTER(SIZE)], C.byref(free), C.byref(total))
        return free.value

    def coherent(self, size):
        if size == 0:
            available = next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))
            return max(0, available - (1 << 30)) & ~4095
        pointer, device = PTR(), U64()
        self.api('cuMemHostAlloc', [C.POINTER(PTR), SIZE, U32], C.byref(pointer), size, 3)
        self.host_allocations.append(pointer)
        self.api('cuMemHostGetDevicePointer_v2', [C.POINTER(U64), PTR, U32], C.byref(device), pointer, 0)
        if device.value != pointer.value:
            raise RuntimeError('Pinned host allocation has no identical UVA CPU/device alias')
        return pointer.value

    def node(self, api, types, *parameters):
        graph, tail, _, _ = self.recording
        node = PTR()
        dependencies = (PTR * 1)(tail) if tail else None
        self.api(api, [C.POINTER(PTR), PTR, C.POINTER(PTR), SIZE, *types],
                 C.byref(node), graph, dependencies, int(bool(tail)), *parameters)
        self.recording[1] = node
        return node

    def kernel(self, ordinal, parameters, size, grid, block, shared, cluster):
        fn = self.functions[ordinal]
        if shared > 49152:
            self.api('cuFuncSetAttribute', [PTR, C.c_int, C.c_int], fn, 8, shared)
        length = SIZE(size)
        extra = (PTR * 5)(PTR(1), PTR(parameters), PTR(2), C.cast(C.byref(length), PTR), None)
        params = KernelNode(fn, *grid[:3], *block[:3], shared, None, extra)
        node = self.node('cuGraphAddKernelNode', [C.POINTER(KernelNode)], C.byref(params))
        if cluster[0]:
            value = C.create_string_buffer(struct.pack('<III', *cluster[:3]), 64)
            self.api('cuGraphKernelNodeSetAttribute', [PTR, C.c_int, PTR], node, 4, value)

    @staticmethod
    def copy_parameters(source, destination, size):
        return Memcpy3D(srcMemoryType=4, srcDevice=source, srcPitch=size, srcHeight=1,
                        dstMemoryType=4, dstDevice=destination, dstPitch=size, dstHeight=1,
                        WidthInBytes=size, Height=1, Depth=1)

    def copy(self, source, destination, size):
        params = self.copy_parameters(source, destination, size)
        node = self.node('cuGraphAddMemcpyNode', [C.POINTER(Memcpy3D), PTR], C.byref(params), self.context)
        self.recording[2].append(node)

    def flag(self, key, address, value, mode):
        # CUstreamBatchMemOpParams: 48-byte union. Default WRITE includes
        # its system fence; default WAIT uses the original monotonic GEQ.
        operation = C.create_string_buffer(struct.pack('<I4xQQI4xQ', 2 if mode == 1 else 1, address, value, 0, 0), 48)
        params = MemOpNode(self.context, 1, C.cast(operation, PTR), 0)
        if mode == 2:
            _, executable, _, waits = self.graphs[key]
            self.api('cuGraphExecBatchMemOpNodeSetParams', [PTR, PTR, C.POINTER(MemOpNode)],
                     executable, waits[address], C.byref(params))
        else:
            node = self.node('cuGraphAddBatchMemOpNode', [C.POINTER(MemOpNode)], C.byref(params))
            if mode == 0:
                self.recording[3][address] = node

    def sync(self):
        self.api('cuCtxSynchronize', [])

    def query(self):
        code = self.driver.cuStreamQuery(self.stream)
        if code == 600:
            return 1
        if code:
            raise RuntimeError(f'cuStreamQuery: CUDA status {code}')
        return 0

    def movement(self, mode, source, destination, size):
        if mode == 0:
            self.api('cuMemcpyAsync', [U64, U64, SIZE, PTR], destination, source, size, self.copy_stream)
        elif mode == 1:
            self.api('cuEventRecord', [PTR, PTR], self.copy_event, self.copy_stream)
        else:
            code = self.driver.cuEventQuery(self.copy_event)
            if code == 600:
                return 1
            if code:
                raise RuntimeError(f'cuEventQuery: CUDA status {code}')

    def program(self, mode, key):
        if mode in (0, 4):
            if key not in self.graphs:
                return 1
            if mode == 0:
                self.api('cuGraphLaunch', [PTR, PTR], self.graphs[key][1], self.stream)
        elif mode == 1:
            graph = PTR()
            self.api('cuGraphCreate', [C.POINTER(PTR), U32], C.byref(graph), 0)
            self.recording = [graph, None, [], {}]
        else:
            graph, _, copies, waits = self.recording
            self.recording = None
            if mode == 3:
                self.api('cuGraphDestroy', [PTR], graph)
                return
            executable = PTR()
            try:
                self.api('cuGraphInstantiateWithFlags', [C.POINTER(PTR), PTR, U64], C.byref(executable), graph, 0)
            except Exception:
                self.api('cuGraphDestroy', [PTR], graph)
                raise
            self.graphs[key] = (graph, executable, copies, waits)
            self.api('cuGraphLaunch', [PTR, PTR], executable, self.stream)

    def patch(self, key, port, source, destination, size):
        _, executable, copies, _ = self.graphs[key]
        params = self.copy_parameters(source, destination, size)
        self.api('cuGraphExecMemcpyNodeSetParams', [PTR, PTR, C.POINTER(Memcpy3D), PTR],
                 executable, copies[port], C.byref(params), self.context)

    def close(self, completed=False):
        # Context destruction terminates accepted work even after a failed
        # synchronize; uncertain host allocations stay pinned until process exit.
        try:
            if self.recording:
                self.api('cuGraphDestroy', [PTR], self.recording[0])
                self.recording = None
            for graph, executable, _, _ in self.graphs.values():
                self.api('cuGraphExecDestroy', [PTR], executable)
                self.api('cuGraphDestroy', [PTR], graph)
            if completed:
                for pointer in self.host_allocations:
                    self.api('cuMemFreeHost', [PTR], pointer)
        finally:
            self.api('cuCtxDestroy_v2', [PTR], self.context)

    def callback(self, kind, function):
        def call(*args):
            try:
                result = function(*args)
                return result if result is not None else 0
            except Exception as error:
                self.error = self.error or str(error)
                return 0 if kind in (ALLOC, AVAILABLE) else -1
        return kind(call)


def worker(config, out):
    from tokenizers import Tokenizer
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in Path(config['corpus']).read_text().splitlines() if line.strip()]
    if config['tokenizer']:
        tokenizer = Tokenizer.from_file(config['tokenizer'])
    else:
        from kernels.capture.image.tokenizer_import import tokenizer_part
        tokenizer = Tokenizer.from_str(tokenizer_part('/dev/vda').decode('utf-8'))
    tokens = [(U32 * len(ids))(*ids) for row in rows for ids in [tokenizer.encode(row['text'], add_special_tokens=False).ids]]
    requests = (Request * len(rows))(*(Request(ids, len(ids), row['output_tokens']) for row, ids in zip(rows, tokens)))
    cycles, cuda = Cycles(), Cuda()
    result = dict(complete=False, same_image_linux=None, tpot_ns=None, cpu_cycles=None, threads=None,
                  interrupts=None, kernel_text_bytes=kernel_text(), requests=[],
                  kernel_release=platform.release(), python_version=sys.version, cuda_driver_version=cuda.version.value,
                  cycle_boundary='Hardware user+kernel cycles of the Linux inference owner thread; all helper threads excluded',
                  interrupt_boundary='All guest CPUs, /proc/stat intr delta during each request',
                  thread_boundary='Linux process threads sampled at request start, each committed output, and request end',
                  allocation='Vendor managed allocations; the driver owns RAM/VRAM placement and migration',
                  boundary=config['boundary'])
    result['kernel_modules'] = module_text()
    modules = result['kernel_modules'].values()
    result['kernel_modules_text_bytes'] = sum(row['text_bytes'] for row in modules) if modules and all(row.get('text_bytes') is not None for row in modules) else None
    current = None

    def event(kind, index, token, position):
        nonlocal current
        threads = len(list(Path('/proc/self/task').iterdir()))
        now = time.monotonic_ns()
        if kind == 0:
            current = dict(case_id=rows[index]['case_id'], recorded_input_tokens=rows[index]['input_tokens'],
                           input_tokens=len(tokens[index]), start_ns=now, interrupts_before=interrupts(),
                           threads_start=threads, threads_peak_observed=threads, output_ids=[], token_ns=[])
            cycles.start()
            result['requests'].append(current)
        elif kind == 1:
            current['output_ids'].append(token)
            current['token_ns'].append(now)
            current['threads_peak_observed'] = max(current['threads_peak_observed'], threads)
        else:
            current.update(end_ns=now, cpu_cycles=cycles.stop(), threads_end=threads,
                           interrupts_after=interrupts(), output_text=tokenizer.decode(current['output_ids']))
            current['cpu_cycle_clock'] = cycles.timing
            times = current['token_ns']
            current.update(ttft_ns=times[0]-current['start_ns'] if times else None,
                           tpot_ns=(times[-1]-times[0])/(len(times)-1) if len(times) > 1 else None)
            current['interrupts'] = (current['interrupts_after'] - current['interrupts_before']
                if current['interrupts_after'] is not None and current['interrupts_before'] is not None else None)
        if kind != 1:
            (out/'progress.json').write_text(json.dumps(result, indent=2)+'\n')

    callbacks = [cuda.callback(kind, function) for kind, function in
                 ((ALLOC, cuda.allocate), (UPLOAD, cuda.upload), (LOAD, cuda.load), (KERNEL, cuda.kernel),
                  (COPY, cuda.copy), (SYNC, cuda.sync), (PROGRAM, cuda.program), (EVENT, event))]
    extra_callbacks = [cuda.callback(kind, function) for kind, function in
                       ((PATCH, cuda.patch), (ALLOC, cuda.coherent), (FLAG, cuda.flag),
                        (SYNC, cuda.query), (MOVEMENT, cuda.movement))]
    source = open('/dev/vdb', 'rb', buffering=0) if not config['tokenizer'] else None
    source_bytes = struct.unpack('<Q', fcntl.ioctl(source.fileno(), 0x80081272, bytes(8)))[0] if source else 0
    def read_source(offset, target, size):
        return 0 if source and os.preadv(source.fileno(), [(C.c_ubyte*size).from_address(target)], offset) == size else -1
    source_read = cuda.callback(SOURCE_READ, read_source)
    available = cuda.callback(AVAILABLE, cuda.available)
    driver = Driver(*callbacks, cuda.units, cuda.max_threads, *extra_callbacks,
                    max(1, len(os.sched_getaffinity(0))-1), source_read, source_bytes, available)
    library = C.CDLL(config['library'])
    run = library.modelos_linux_image_run
    run.argtypes = [PTR, SIZE, U64, C.POINTER(Request), SIZE, C.POINTER(Driver)]
    run.restype = C.c_int
    image = b'/dev/vda'
    try:
        with open(image, 'rb', buffering=0) as disk:
            size = struct.unpack('<Q', fcntl.ioctl(disk.fileno(), 0x80081272, bytes(8)))[0]
        result['same_image_linux'] = dict(image=config['image'], metadata=config['image_metadata'], device='/dev/vda', bytes=size,
            source_disks=[dict(row, bytes=source_bytes) for row in config['data_disks'][1:]],
            backend='CUDA production Image serving target/draft/acceptance/promotion')
        code = run(image, len(image), size, requests, len(requests), C.byref(driver))
        if code:
            raise RuntimeError(cuda.error or f'Image inference returned {code}')
        result['complete'] = all(len(row['output_ids']) == source['output_tokens']
                                 for row, source in zip(result['requests'], rows)) and len(result['requests']) == len(rows)
        if result['complete']:
            intervals = sum(max(0, len(row['token_ns'])-1) for row in result['requests'])
            result['tpot_ns'] = sum(row['token_ns'][-1]-row['token_ns'][0]
                                    for row in result['requests'] if len(row['token_ns']) > 1)/intervals if intervals else None
            result['cpu_cycles'] = sum(row['cpu_cycles'] for row in result['requests']) if all(row.get('cpu_cycles') is not None for row in result['requests']) else None
            result['threads'] = max(max(row['threads_peak_observed'], row['threads_end']) for row in result['requests'])
            result['interrupts'] = sum(row['interrupts'] for row in result['requests']) if all(row['interrupts'] is not None for row in result['requests']) else None
        result['cpu_cycles_error'] = cycles.error
    finally:
        cycles.close()
        if source:
            source.close()
        try:
            cuda.close(result['complete'])
        finally:
            (out/'done.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    if len(sys.argv) != 4 or sys.argv[1] != 'worker':
        raise SystemExit('usage: linux_image.py worker INPUTS OUTPUT')
    worker(json.loads(Path(sys.argv[2]).read_text()), sys.argv[3])
