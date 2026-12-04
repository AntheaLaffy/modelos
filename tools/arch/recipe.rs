// SPDX-License-Identifier: MIT
//! The `modelos.recipe` record of the BF16 matrix family: the launch frames of
//! the CUTLASS WMMA and tensor-op kernels, the split-K reduction and the GEMV,
//! the library's candidate entries, and the work-rule selector that picks one.
//! The offsets and arithmetic are the witnessed ABI of each kernel.

const NONE: u32 = u32::MAX;
const ADD: u32 = 0;
const SUB: u32 = 1;
const MUL: u32 = 2;
const DIVC: u32 = 3;
const DIVF: u32 = 4;
const REM: u32 = 5;
const MIN: u32 = 6;
const MAX: u32 = 7;
const AND: u32 = 8;
const BITS: u32 = 9;
const SHL: u32 = 10;
const LT: u32 = 12;
const LE: u32 = 13;
const EQ: u32 = 14;
const SEL: u32 = 15;
const I32MAX: i64 = i32::MAX as i64;

/// A register by role: argument, extra, entry constant, constant or result.
#[derive(Clone, Copy)]
enum R {
    A(u32),
    E(u32),
    P(u32),
    K(u32),
    T(u32),
}

struct Prog {
    args: u32,
    extra: u32,
    own: u32,
    consts: Vec<i64>,
    ops: Vec<[u32; 5]>,
    temps: u32,
}
impl Prog {
    fn new(args: u32, extra: u32, own: u32) -> Self {
        Self { args, extra, own, consts: vec![], ops: vec![], temps: 0 }
    }
    fn k(&mut self, v: i64) -> R {
        let at = self.consts.iter().position(|c| *c == v).unwrap_or_else(|| {
            self.consts.push(v);
            self.consts.len() - 1
        });
        R::K(at as u32)
    }
    fn code(r: R) -> u32 {
        match r {
            R::A(i) => i,
            R::E(i) => 1 << 24 | i,
            R::P(i) => 2 << 24 | i,
            R::K(i) => 3 << 24 | i,
            R::T(i) => 4 << 24 | i,
        }
    }
    fn reg(&self, code: u32) -> u32 {
        let (kind, i) = (code >> 24, code & 0xff_ffff);
        match kind {
            0 => i,
            1 => self.args + i,
            2 => self.args + self.extra + i,
            3 => self.args + self.extra + self.own + i,
            _ => self.args + self.extra + self.own + self.consts.len() as u32 + i,
        }
    }
    fn put(&mut self, op: u32, a: R, b: R, c: R) -> R {
        let t = self.temps;
        self.temps += 1;
        self.ops.push([op, Self::code(R::T(t)), Self::code(a), Self::code(b), Self::code(c)]);
        R::T(t)
    }
    fn bin(&mut self, op: u32, a: R, b: R) -> R {
        self.put(op, a, b, a)
    }
    fn add(&mut self, a: R, b: R) -> R { self.bin(ADD, a, b) }
    fn sub(&mut self, a: R, b: R) -> R { self.bin(SUB, a, b) }
    fn mul(&mut self, a: R, b: R) -> R { self.bin(MUL, a, b) }
    fn divc(&mut self, a: R, b: R) -> R { self.bin(DIVC, a, b) }
    fn divck(&mut self, a: R, b: i64) -> R { let b = self.k(b); self.divc(a, b) }
    fn lt(&mut self, a: R, b: R) -> R { self.bin(LT, a, b) }
    fn le(&mut self, a: R, b: R) -> R { self.bin(LE, a, b) }
    fn eq(&mut self, a: R, b: R) -> R { self.bin(EQ, a, b) }
    fn sel(&mut self, c: R, a: R, b: R) -> R { self.put(SEL, a, b, c) }
    fn and(&mut self, a: R, b: R) -> R { self.bin(AND, a, b) }
    fn min(&mut self, a: R, b: R) -> R { self.bin(MIN, a, b) }
    fn max(&mut self, a: R, b: R) -> R { self.bin(MAX, a, b) }
    /// The bit length of `a`.
    fn bits(&mut self, a: R) -> R { self.bin(BITS, a, a) }
    fn shl(&mut self, a: R, b: R) -> R { self.bin(SHL, a, b) }
    fn rem(&mut self, a: R, b: R) -> R { self.bin(REM, a, b) }
    fn divf(&mut self, a: R, b: R) -> R { self.bin(DIVF, a, b) }
    fn mulk(&mut self, a: R, v: i64) -> R { let k = self.k(v); self.mul(a, k) }
    fn addk(&mut self, a: R, v: i64) -> R { let k = self.k(v); self.add(a, k) }
    fn ltk(&mut self, v: i64, a: R) -> R { let k = self.k(v); self.lt(k, a) } // v < a
    fn lek(&mut self, v: i64, a: R) -> R { let k = self.k(v); self.le(k, a) } // v <= a
    fn lea(&mut self, a: R, v: i64) -> R { let k = self.k(v); self.le(a, k) } // a <= v
    fn eqk(&mut self, a: R, v: i64) -> R { let k = self.k(v); self.eq(a, k) }
    /// The swizzle log of a tile count: 3 from six tiles, 2 from three, 1 from two.
    fn log(&mut self, tiled: R) -> R {
        let (k0, k1, k2, k3) = (self.k(0), self.k(1), self.k(2), self.k(3));
        let c2 = self.lek(2, tiled);
        let s2 = self.sel(c2, k1, k0);
        let c3 = self.lek(3, tiled);
        let s3 = self.sel(c3, k2, s2);
        let c6 = self.lek(6, tiled);
        self.sel(c6, k3, s3)
    }
    /// `(ceil(k / splits) + 63) & !63`, the K extent of one split.
    fn k_size(&mut self, k: R, splits: R) -> R {
        let per = self.divc(k, splits);
        let up = self.addk(per, 63);
        let mask = self.k(!63);
        self.and(up, mask)
    }
}

pub struct Frame {
    bytes: u32,
    prog: Prog,
    fields: Vec<(u32, u32, bool, R)>,
    slots: Vec<(u32, u32)>,
    requires: Vec<R>,
    grid: [R; 3],
    block: [R; 3],
    shared: R,
    workspace: Option<R>,
    semaphore: Option<R>,
    seed: Vec<u8>,
}
impl Frame {
    pub fn words(&self) -> Vec<u32> {
        let p = &self.prog;
        let r = |x: R| p.reg(Prog::code(x));
        let mut w = vec![0, self.bytes, p.args, p.own, p.consts.len() as u32, p.ops.len() as u32,
            self.fields.len() as u32, self.slots.len() as u32, self.requires.len() as u32];
        w.extend(self.grid.iter().map(|x| r(*x)));
        w.extend(self.block.iter().map(|x| r(*x)));
        w.push(r(self.shared));
        w.push(self.workspace.map_or(NONE, r));
        w.push(self.semaphore.map_or(NONE, r));
        for c in &p.consts {
            w.extend([*c as u64 as u32, (*c as u64 >> 32) as u32]);
        }
        for op in &p.ops {
            w.extend([op[0], p.reg(op[1]), p.reg(op[2]), p.reg(op[3]), p.reg(op[4])]);
        }
        for (offset, width, signed, source) in &self.fields {
            w.extend([*offset, *width | (*signed as u32) << 8, r(*source)]);
        }
        for (operand, offset) in &self.slots {
            w.extend([*operand, *offset]);
        }
        w.extend(self.requires.iter().map(|x| r(*x)));
        w.extend(self.seed.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())));
        w[0] = w.len() as u32;
        w
    }
}

fn frame(bytes: u32, prog: Prog, grid: [R; 3], block: [R; 3], shared: R) -> Frame {
    Frame { bytes, prog, fields: vec![], slots: vec![], requires: vec![], grid, block, shared, workspace: None, semaphore: None, seed: vec![] }
}

/// CUTLASS WMMA 16x16x128-family params, 360 bytes. Arguments: m n k splits.
/// Entry constants: tm tn tk delta steps e0..e7 threads shared.
fn wmma() -> Frame {
    let mut p = Prog::new(5, 0, 15);
    let (m, n, k, splits) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (tm, tn, tk, delta, steps, threads, shared) = (R::P(0), R::P(1), R::P(2), R::P(3), R::P(4), R::P(13), R::P(14));
    let tiled_m = p.divc(m, tm);
    let tiled_n = p.divc(n, tn);
    let log = p.log(tiled_n);
    let one = p.k(1);
    let swizzle = p.shl(one, log);
    let grid_x = p.mul(tiled_m, swizzle);
    let grid_y = p.divc(tiled_n, swizzle);
    let k_size = p.k_size(k, splits);
    let tiled_k = p.divc(k, k_size);
    let split = p.ltk(1, splits);
    let mn = p.mul(m, n);
    let zero = p.k(0);
    let stride = p.sel(split, mn, zero);
    let stride_k = p.mul(stride, tiled_k);
    let workspace = p.mulk(stride_k, 2);
    let mut f = frame(360, p, [grid_x, grid_y, tiled_k], [threads, one, one], shared);
    for (at, v) in [(0, m), (4, n), (8, k), (12, tiled_m), (16, tiled_n), (20, tiled_k), (24, log), (28, split), (32, splits), (36, k_size)] {
        f.fields.push((at, 4, false, v));
    }
    f.fields.push((40, 8, false, stride));
    let (dk, two_tk) = (f.prog.mul(delta, k), f.prog.mulk(tk, 2));
    let back = f.prog.mul(steps, k);
    let step_back = f.prog.sub(two_tk, back);
    for base in [56, 88] {
        f.fields.push((base, 8, false, k));
        f.fields.push((base + 8, 8, true, dk));
        f.fields.push((base + 16, 8, true, step_back));
        f.fields.push((base + 24, 8, false, two_tk));
    }
    for base in [120, 184] {
        for i in 0..8 {
            let v = f.prog.mul(R::P(5 + i), n);
            f.fields.push((base + 8 * i, 8, true, v));
        }
    }
    let alpha = f.prog.k(0x3f80_0000);
    let nan = f.prog.k(0x7fc0_0000);
    f.fields.push((248, 4, false, alpha));
    f.fields.push((256, 4, false, nan));
    f.slots = vec![(0, 280), (1, 288), (2, 296), (3, 304)];
    f.workspace = Some(workspace);
    f
}

/// CUTLASS tensor-op params, 440 bytes. Arguments: m n k splits semaphore.
/// Entry constants: tn tm tk step_a step_b e0..e7 threads shared.
fn tensor() -> Frame {
    let mut p = Prog::new(5, 0, 15);
    let (m, n, k, splits, sem) = (R::A(0), R::A(1), R::A(2), R::A(3), R::A(4));
    let (tn, tm, tk, step_a, step_b, threads, shared) = (R::P(0), R::P(1), R::P(2), R::P(3), R::P(4), R::P(13), R::P(14));
    let mut requires = vec![];
    requires.push(p.ltk(0, m));
    requires.push(p.lek(96, n));
    let nrem = p.k(16);
    let nmod = p.rem(n, nrem);
    requires.push(p.eqk(nmod, 0));
    requires.push(p.ltk(0, k));
    let kk = p.k(64);
    let kmod = p.rem(k, kk);
    requires.push(p.eqk(kmod, 0));
    requires.push(p.ltk(0, splits));
    requires.push(p.lea(splits, 65535));
    for (a, b) in [(m, n), (m, k), (n, k)] {
        let v = p.mul(a, b);
        requires.push(p.lea(v, I32MAX));
    }
    let tiled_m = p.divc(m, tm);
    let tiled_n = p.divc(n, tn);
    let log = p.log(tiled_n);
    let one = p.k(1);
    let swizzle = p.shl(one, log);
    let k_size = p.k_size(k, splits);
    let tiled_k = p.divc(k, k_size);
    let serial = p.ltk(0, sem);
    let multi = p.ltk(1, splits);
    let four = p.k(4);
    let three = p.k(3);
    let sem_mod = p.and(sem, three);
    let sem_aligned = p.eqk(sem_mod, 0);
    let sem_low = p.lea(sem, (1 << 57) - 1);
    let sem_ok = p.and(sem_aligned, sem_low);
    let serial_ok = p.and(multi, sem_ok);
    let ok = p.sel(serial, serial_ok, one);
    requires.push(ok);
    let parallel = p.eqk(serial, 0);
    let split = p.and(multi, parallel);
    let mn = p.mul(m, n);
    let zero = p.k(0);
    let stride = p.sel(split, mn, zero);
    let grid_y = p.divc(tiled_n, swizzle);
    requires.push(p.lea(grid_y, 65535));
    requires.push(p.lea(tiled_k, 65535));
    let stride_k = p.mul(stride, tiled_k);
    requires.push(p.lea(stride_k, I32MAX));
    let grid_x = p.mul(tiled_m, swizzle);
    let workspace = p.mulk(stride_k, 2);
    let tiles = p.mul(tiled_m, tiled_n);
    let sem_bytes = p.mul(tiles, four);
    let semaphore = p.sel(serial, sem_bytes, zero);
    let mut f = frame(440, p, [grid_x, grid_y, tiled_k], [threads, one, one], shared);
    f.requires = requires;
    for (at, v) in [(0, m), (4, n), (8, k), (12, tiled_m), (16, tiled_n), (20, tiled_k), (24, log), (28, split), (32, splits), (36, k_size)] {
        f.fields.push((at, 4, false, v));
    }
    f.fields.push((40, 8, true, stride));
    f.fields.push((48, 8, true, sem));
    let is32 = f.prog.eqk(tk, 32);
    let (sixteen, eight) = (f.prog.k(16), f.prog.k(8));
    let wide = f.prog.sel(is32, sixteen, eight);
    let step = f.prog.mul(k, wide);
    let two_tk = f.prog.mulk(tk, 2);
    for (base, steps) in [(56, step_a), (88, step_b)] {
        let back = f.prog.mul(steps, k);
        let rewind = f.prog.sub(two_tk, back);
        f.fields.push((base, 8, true, k));
        f.fields.push((base + 8, 8, true, step));
        f.fields.push((base + 16, 8, true, rewind));
        f.fields.push((base + 24, 8, true, two_tk));
    }
    for base in [120, 184] {
        for i in 0..8 {
            let v = f.prog.mul(R::P(5 + i), n);
            f.fields.push((base + 8 * i, 8, true, v));
        }
    }
    let alpha = f.prog.k(0x3f80_0000);
    let bound = f.prog.k(0x7fff);
    f.fields.push((312, 4, false, alpha));
    f.fields.push((336, 4, false, bound));
    f.slots = (0..4).map(|i| (i, 344 + 8 * i)).collect();
    f.workspace = Some(workspace);
    f.semaphore = Some(semaphore);
    f
}

/// The split-K reduction, 224 bytes. Arguments: m n k splits reduction_rows.
/// Operands: output (the partials), source.
fn splitk() -> Frame {
    let mut p = Prog::new(5, 0, 0);
    let (m, n, k, splits, rows) = (R::A(0), R::A(1), R::A(2), R::A(3), R::A(4));
    let k_size = p.k_size(k, splits);
    let tiled_k = p.divc(k, k_size);
    let stride = p.mul(m, n);
    let (one, zero) = (p.k(1), p.k(0));
    let alpha = p.k(0x3f80_0000);
    let thirty_two = p.k(32);
    let grid_x = p.divc(n, thirty_two);
    let grid_y = p.divc(m, rows);
    let sixteen = p.k(16);
    let mut f = frame(224, p, [grid_x, grid_y, one], [thirty_two, sixteen, one], zero);
    for (i, v) in [alpha, zero, n, m, n, n, n, n, one, stride, tiled_k, zero, zero, zero, one].into_iter().enumerate() {
        f.fields.push((4 * i as u32, 4, false, v));
    }
    f.slots = vec![(0, 64), (1, 72), (1, 80), (1, 88)];
    f
}

/// cuBLAS BF16 GEMV, 152 bytes. Arguments: m n k lanes rows. `check` (entry
/// constant) requires the library's ABI bounds on the shape.
fn gemv() -> Frame {
    let mut p = Prog::new(5, 0, 1);
    let (m, n, k, lanes, rows) = (R::A(0), R::A(1), R::A(2), R::A(3), R::A(4));
    let check = R::P(0);
    let mut requires = vec![];
    let unchecked = p.eqk(check, 0);
    let mut shape = vec![p.lek(96, n), p.ltk(0, k)];
    let sixteen = p.k(16);
    let nmod = p.rem(n, sixteen);
    shape.push(p.eqk(nmod, 0));
    let sixty_four = p.k(64);
    let kmod = p.rem(k, sixty_four);
    shape.push(p.eqk(kmod, 0));
    for (a, b) in [(m, n), (m, k), (n, k)] {
        let v = p.mul(a, b);
        shape.push(p.lea(v, I32MAX));
    }
    let mut all = shape[0];
    for s in &shape[1..] {
        all = p.and(all, *s);
    }
    requires.push(p.sel(unchecked, unchecked, all));
    let grid_x = p.divc(n, rows);
    let one = p.k(1);
    let lanes1 = p.add(lanes, one);
    let lr = p.mul(lanes1, rows);
    let shared = p.mulk(lr, 4);
    let alpha = p.k(0x3f80_0000);
    let mut f = frame(152, p, [grid_x, one, one], [lanes, rows, one], shared);
    f.requires = requires;
    for (at, v) in [(64, k), (68, n), (72, k), (76, one), (80, one), (84, one), (88, one), (120, alpha), (140, sixty_four), (144, lanes)] {
        f.fields.push((at, 4, false, v));
    }
    // Operands: input, weight, output.
    f.slots = vec![(1, 0), (0, 16), (2, 32), (2, 48)];
    f
}

/// A frame's constant: a field of `width` bytes at `at`.
fn put(f: &mut Frame, at: u32, width: u32, v: R) {
    f.fields.push((at, width, false, v));
}
/// Frames whose original specialization chooses the launch use seven shape
/// arguments. Geometry is evaluated in the same frame as the kernel parameters.
fn shaped(mut f: Frame) -> Frame {
    f.prog.args += 7;
    for op in &mut f.prog.ops {
        for r in &mut op[1..] { if *r >> 24 == 0 { *r += 7; } }
    }
    for (_,_,_,r) in &mut f.fields { if let R::A(i) = r { *i += 7; } }
    for r in &mut f.requires { if let R::A(i) = r { *i += 7; } }
    (f.grid,f.block,f.shared) = ([R::A(0),R::A(1),R::A(2)],[R::A(3),R::A(4),R::A(5)],R::A(6));
    f
}
/// The FlashInfer CuTe norm, 52 bytes. Arguments: rows hidden epsilon_bits.
/// Operands: input, weight, output; or hidden, residual, weight when fused.
fn norm_cute(fused: bool) -> Frame {
    let mut p = Prog::new(3, 0, 3);
    let (rows, hidden, eps) = (R::A(0), R::A(1), R::A(2));
    let (one, threads) = (p.k(1), R::P(1));
    let per = p.k(if fused { 16 } else { 8 });
    let bytes = p.mul(hidden, per);
    let computed = p.addk(bytes, 16);
    let override_shared = p.ltk(0, R::P(2));
    let shared = p.sel(override_shared, R::P(2), computed);
    let ctas = p.divc(rows, R::P(0));
    let mut f = frame(52, p, [ctas, one, one], [threads, one, one], shared);
    for at in [8, if fused { 24 } else { 32 }, 40] {
        put(&mut f, at, 8, rows);
    }
    put(&mut f, 48, 4, eps);
    f.slots = vec![(0, 0), (1, 16), (2, if fused { 32 } else { 24 })];
    f
}
/// The upstream SGLang norm kernels. Arguments: rows hidden epsilon_bits.
/// Operands: input, weight, output; or hidden, residual, weight when fused.
fn norm_upstream(fused: bool) -> Frame {
    let mut p = Prog::new(3, 0, 0);
    let (rows, hidden, eps) = (R::A(0), R::A(1), R::A(2));
    let (one, zero, eight, sixteen, thirty_two) = (p.k(1), p.k(0), p.k(8), p.k(16), p.k(32));
    let (bytes, block, vectors) = if fused {
        let vectors = p.divf(hidden, sixteen);
        let groups = p.divc(vectors, thirty_two);
        (32, p.mul(groups, thirty_two), Some(vectors))
    } else {
        (48, p.divf(hidden, eight), None)
    };
    let mut f = frame(bytes, p, [rows, one, one], [block, one, one], zero);
    if let Some(vectors) = vectors {
        put(&mut f, 24, 4, vectors);
        put(&mut f, 28, 4, eps);
    } else {
        put(&mut f, 24, 8, hidden);
        put(&mut f, 32, 8, hidden);
        put(&mut f, 40, 4, rows);
        put(&mut f, 44, 4, eps);
    }
    f.slots = vec![(0, 0), (1, 8), (2, 16)];
    f
}
/// The heads, `(q, kv, packed)` of a packed QKV row: element counts.
fn packed(p: &mut Prog, qh: R, kvh: R, hd: R) -> (R, R, R) {
    let (q, kv) = (p.mul(qh, hd), p.mul(kvh, hd));
    let both = p.add(q, kv);
    (q, kv, p.add(both, kv))
}
/// The grid of the QK norm and rotary: `(q + kv heads) * rows * head_dim / 1024`.
fn rotary_grid(p: &mut Prog, rows: R, qh: R, kvh: R, hd: R) -> R {
    let heads = p.add(qh, kvh);
    let (work, per) = (p.mul(heads, rows), p.k(1024));
    let work = p.mul(work, hd);
    p.divf(work, per)
}
/// The QK norm, 72 bytes. Arguments: rows q_heads kv_heads head_dim epsilon_bits.
/// Operands: packed QKV, Q weight, K weight.
fn qk_norm() -> Frame {
    let mut p = Prog::new(5, 0, 0);
    let (rows, qh, kvh, hd, eps) = (R::A(0), R::A(1), R::A(2), R::A(3), R::A(4));
    let (_, _, qkv) = packed(&mut p, qh, kvh, hd);
    let (grid, one, threads) = (rotary_grid(&mut p, rows, qh, kvh, hd), p.k(1), p.k(128));
    let zero = p.k(0);
    let mut f = frame(72, p, [grid, one, one], [threads, one, one], zero);
    put(&mut f, 16, 8, qkv);
    put(&mut f, 24, 8, qkv);
    put(&mut f, 32, 4, qh);
    put(&mut f, 36, 4, kvh);
    put(&mut f, 40, 4, eps);
    put(&mut f, 64, 4, rows);
    f.slots = vec![(0, 0), (0, 8), (1, 48), (2, 56)];
    f
}
/// The rotary embedding, 72 bytes. Arguments: rows q_heads kv_heads head_dim.
/// Operands: packed QKV, cos/sin table, positions.
fn rope() -> Frame {
    let mut p = Prog::new(4, 0, 0);
    let (rows, qh, kvh, hd) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (_, _, qkv) = packed(&mut p, qh, kvh, hd);
    let (bytes, row) = (p.mulk(hd, 2), p.mulk(qkv, 2));
    let (grid, one, threads) = (rotary_grid(&mut p, rows, qh, kvh, hd), p.k(1), p.k(128));
    let zero = p.k(0);
    let mut f = frame(72, p, [grid, one, one], [threads, one, one], zero);
    put(&mut f, 32, 8, row);
    put(&mut f, 40, 8, row);
    put(&mut f, 48, 8, bytes);
    put(&mut f, 56, 4, qh);
    put(&mut f, 60, 4, kvh);
    put(&mut f, 64, 4, rows);
    f.slots = vec![(0, 0), (0, 8), (1, 16), (2, 24)];
    f
}
/// The KV-slot store, 104 bytes. Arguments: rows q_heads kv_heads head_dim kv_slots.
/// Operands: the K and V views of the packed QKV, K cache, V cache, slots.
fn kv_store() -> Frame {
    let mut p = Prog::new(5, 0, 0);
    let (rows, qh, kvh, hd, slots) = (R::A(0), R::A(1), R::A(2), R::A(3), R::A(4));
    let (_, kv, qkv) = packed(&mut p, qh, kvh, hd);
    let (row, kv_row, one) = (p.mulk(qkv, 2), p.mulk(kv, 2), p.k(1));
    let (blocks, depth) = (p.k(32), p.k(4));
    let zero = p.k(0);
    let mut f = frame(104, p, [rows, one, one], [blocks, depth, one], zero);
    for (at, v) in [(40, row), (48, row), (56, kv_row), (64, kv_row), (72, one)] {
        put(&mut f, at, 8, v);
    }
    put(&mut f, 80, 4, rows);
    put(&mut f, 88, 8, slots);
    f.slots = (0..5).map(|i| (i, 8 * i)).collect();
    f
}
/// The SiLU and multiply, 64 bytes. Arguments: rows columns. Operands: gate/up, output.
fn silu() -> Frame {
    let mut p = Prog::new(2, 0, 0);
    let (rows, columns) = (R::A(0), R::A(1));
    let (sixteen, groups, one, threads) = (p.k(16), p.k(256), p.k(1), p.k(256));
    let per_row = p.divf(columns, sixteen);
    let vectors = p.mul(rows, per_row);
    let grid = p.divc(vectors, groups);
    let zero = p.k(0);
    let mut f = frame(64, p, [grid, one, one], [threads, one, one], zero);
    put(&mut f, 16, 4, columns);
    put(&mut f, 20, 4, rows);
    put(&mut f, 32, 4, one);
    f.slots = vec![(0, 0), (1, 8)];
    f
}
/// The packed GDN decode entries: parameter frames of nine to twelve pointers
/// at 8-byte steps, then their scalar words. The launch shape is the kernel's
/// own specialization. Operands are the pointers in frame order.
fn pointers(bytes: u32, args: u32, count: u32, words: &[(u32, u32, u32)]) -> Frame {
    let mut p = Prog::new(args, 0, 0);
    let one = p.k(1);
    let mut f = frame(bytes, p, [one; 3], [one; 3], one);
    for (at, width, arg) in words {
        put(&mut f, *at, *width, R::A(*arg));
    }
    f.slots = (0..count).map(|i| (i, 8 * i)).collect();
    f
}
/// The SGLang fused convolution, 88 bytes. No arguments.
fn gdn_convolution() -> Frame {
    pointers(88, 0, 9, &[])
}
/// The packed recurrence, 96 bytes. Arguments: scale_bits.
fn gdn_recurrence() -> Frame {
    pointers(96, 1, 9, &[(72, 4, 0)])
}
/// The gated RMSNorm, 88 bytes. Arguments: value_dim heads epsilon_bits.
fn gdn_norm() -> Frame {
    pointers(88, 3, 5, &[(40, 4, 0), (44, 4, 0), (48, 4, 0), (60, 4, 1), (64, 4, 2)])
}
/// The fused MTP recurrence, 168 bytes. Arguments: key_heads value_heads
/// state_columns bias norm_bfloat16 scale_bits epsilon_bits, then five strides.
fn gdn_mtp() -> Frame {
    let mut words: Vec<_> = (0..7).map(|i| (96 + 4 * i, 4, i)).collect();
    words.extend((0..5).map(|i| (128 + 8 * i, 8, 7 + i)));
    pointers(168, 12, 12, &words)
}
/// The hybrid Q/K Gemma norm and partial rotary, 120 bytes, for the MTP
/// layer's dense QKV layout. Arguments: query_heads kv_heads head_dim rotary_dim.
fn rope_mtp() -> Frame {
    let mut p = Prog::new(4, 0, 0);
    let (qh, kvh, hd, rotary) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (q, k) = (p.mul(qh, hd), p.mul(kvh, hd));
    let (q2, k2) = (p.mulk(q, 2), p.mulk(k, 2));
    let packed = p.add(q2, k2);
    let (zero, one) = (p.k(0), p.k(1));
    let mut f = frame(120, p, [one; 3], [one; 3], one);
    for (i, v) in [packed, packed, q, k, q, rotary, zero].into_iter().enumerate() {
        put(&mut f, 72 + 4 * i as u32, 4, v);
    }
    f.slots = (0..9).map(|i| (i, 8 * i)).collect();
    f
}
/// The same kernel over the packed layout, 128 bytes. Arguments: the seven strides.
fn rope_packed() -> Frame {
    pointers(128, 7, 10, &(0..7).map(|i| (80 + 4 * i, 4, i)).collect::<Vec<_>>())
}
/// The sigmoid gate, 48 bytes. Arguments: gate_row gate_head. Operands: output, input, gate.
fn sigmoid_gate() -> Frame {
    pointers(48, 2, 3, &[(24, 4, 0), (28, 4, 1)])
}
/// The SGLang KV store, 104 bytes. Arguments: the five strides, rows, slots,
/// the reserved slot to skip, the entry's threads and the CTA's warps.
/// Operands: key, value, key cache, value cache, indices.
fn kv_store_fp8() -> Frame {
    let mut f = pointers(104, 10, 5, &(0..5).map(|i| (40 + 8 * i, 8, i)).collect::<Vec<_>>());
    put(&mut f, 80, 4, R::A(5));
    put(&mut f, 88, 8, R::A(6));
    f.fields.push((96, 8, true, R::A(7)));
    let (threads, warps) = (R::A(8), R::A(9));
    let p = &mut f.prog;
    let (zero, one, k32) = (p.k(0), p.k(1), p.k(32));
    let per_row = p.divf(threads, k32);
    let lanes = p.mul(R::A(5), per_row);
    let ctas = p.divc(lanes, warps);
    (f.grid, f.block, f.shared) = ([ctas, one, one], [k32, warps, one], zero);
    f
}
/// The static FP8 quantization, 56 bytes. Arguments: input_stride columns
/// minimum_bits maximum_bits. Operands: input, output, scale.
fn fp8_quant() -> Frame {
    let mut f = pointers(56, 6, 3, &[(24, 4, 0), (28, 4, 1), (32, 4, 2), (36, 4, 3)]);
    let (zero, one) = (f.prog.k(0), f.prog.k(1));
    (f.grid, f.block, f.shared) = ([R::A(4),one,one], [R::A(5),one,one],zero);
    f
}
/// The single-row FP8 GEMV, 32 bytes. Operands: output, input, weight, alpha.
fn fp8_gemv() -> Frame {
    let mut f = pointers(32, 4, 4, &[]);
    let one = f.prog.k(1);
    let ctas = f.prog.divc(R::A(0),R::A(1));
    (f.grid, f.block, f.shared) = ([ctas,one,one], [R::A(2),one,one],R::A(3));
    f
}
/// FlashInfer's `uint_fastdiv` of `d`: the divisor, multiplier, add and shift,
/// then the divisor again.
fn fast_divisor(p: &mut Prog, d: R) -> [R; 5] {
    let (zero, one) = (p.k(0), p.k(1));
    let shift = p.bits(d);
    let shift = p.sub(shift, one);
    let below = p.sub(d, one);
    let low = p.and(d, below);
    let pow2 = p.eq(low, zero);
    let k32 = p.k(32);
    let wide = p.add(shift, k32);
    let power = p.shl(one, wide);
    let (q, r) = (p.divf(power, d), p.rem(power, d));
    let top = p.shl(one, shift);
    let threshold = p.sub(d, top);
    let carry = p.le(threshold, r);
    let raw = p.add(q, carry);
    let mask = p.k(0xffff_ffff);
    let raw = p.and(raw, mask);
    let multiplier = p.sel(pow2, zero, raw);
    let add = p.lt(r, threshold);
    let add = p.sel(pow2, zero, add);
    [d, multiplier, add, shift, d]
}
/// FlashInfer paged attention, 384 bytes. Arguments: page_size kv_heads
/// query_dim requests, the six cache strides, heads, the two query strides,
/// the bits of sm_scale, rope_rcp_scale and rope_rcp_theta, window_left, rows,
/// blocks and partition. Operands: query, key, value, indices, indptr,
/// last_page, rope_offsets, query_indptr, output, lse, then the plan's
/// requests, query_tiles, kv_tiles, merge_indptr, output_indptr, valid_mask,
/// chunk_size and total_rows; an absent one is address zero.
fn paged_attention() -> Frame {
    let mut p = Prog::new(20, 0, 0);
    let a = |i| R::A(i);
    let group = p.divf(a(10), a(1));
    let page = fast_divisor(&mut p, a(0));
    let heads = fast_divisor(&mut p, group);
    let one = p.k(1);
    let mut f = frame(384, p, [one; 3], [one; 3], one);
    for (i, v) in page.into_iter().enumerate() {
        put(&mut f, 8 + 4 * i as u32, 4, v);
    }
    for (i, v) in heads.into_iter().enumerate() {
        put(&mut f, 136 + 4 * i as u32, 4, v);
    }
    for (at, arg) in [(28, 1), (32, 2), (36, 3), (264, 10), (268, 11), (272, 12), (300, 16), (360, 17), (376, 18)] {
        put(&mut f, at, 4, a(arg));
    }
    for i in 0..6 {
        put(&mut f, 40 + 4 * i, 4, a(4 + i));
    }
    for (at, arg) in [(232, 13), (240, 14), (248, 15)] {
        put(&mut f, at, 8, a(arg));
    }
    put(&mut f, 380, 1, a(19));
    let at = [0, 64, 72, 80, 88, 96, 104, 112, 120, 128, 304, 312, 320, 328, 336, 344, 352, 368];
    f.slots = at.into_iter().enumerate().map(|(i, o)| (i as u32, o)).collect();
    f
}
/// The attention split merge, 60 bytes. Arguments: rows heads. Operands:
/// partial, lse, indptr, output, output_lse, total_rows.
fn attention_merge() -> Frame {
    let mut f = pointers(60, 2, 4, &[(40, 4, 0), (56, 4, 1)]);
    f.slots.extend([(4, 32), (5, 48)]);
    f
}
/// The FP8 conversion, 24 bytes. Arguments: elements threads items_per_thread.
/// Operands: output, input.
fn float8() -> Frame {
    let mut f = pointers(24, 3, 0, &[(0, 4, 0)]);
    f.slots = vec![(0, 8), (1, 16)];
    let (threads, items) = (R::A(1), R::A(2));
    let p = &mut f.prog;
    let (zero, one) = (p.k(0), p.k(1));
    let per = p.mul(threads, items);
    let ctas = p.divc(R::A(0), per);
    (f.grid, f.block, f.shared) = ([ctas, one, one], [threads, one, one], zero);
    f
}
/// The FP32 logit cast, 48 bytes. Arguments: rows columns input_stride
/// output_stride tile threads shared. Dense rows run as one flat row.
/// Operands: input, output.
fn logits_cast() -> Frame {
    let mut p = Prog::new(7, 0, 0);
    let (rows, columns, input, output) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (tile, threads, shared) = (R::A(4), R::A(5), R::A(6));
    let one = p.k(1);
    let dense_in = p.eq(input, columns);
    let dense_out = p.eq(output, columns);
    let flat = p.and(dense_in, dense_out);
    let all = p.mul(rows, columns);
    let width = p.sel(flat, all, columns);
    let input = p.sel(flat, width, input);
    let output = p.sel(flat, width, output);
    let ctas = p.divc(width, tile);
    let lines = p.sel(flat, one, rows);
    let mut f = frame(48, p, [ctas, lines, one], [threads, one, one], shared);
    put(&mut f, 8, 4, width);
    put(&mut f, 12, 4, input);
    put(&mut f, 24, 4, output);
    f.slots = vec![(0, 0), (1, 16)];
    f
}
/// The KV division by a scale, 656 bytes. Arguments: rows columns input_stride
/// output_stride. Operands: output, input, scale. Flat when one row or both
/// strides are dense; the PyTorch offset calculator then has one dimension.
fn kv_divide() -> Frame {
    let mut p = Prog::new(4, 0, 0);
    let (rows, columns, input, output) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (zero, one, two) = (p.k(0), p.k(1), p.k(2));
    let n = p.mul(rows, columns);
    let dense_in = p.eq(input, columns);
    let dense_out = p.eq(output, columns);
    let dense = p.and(dense_in, dense_out);
    let single = p.eq(rows, one);
    let flat = p.max(dense, single);
    let first = p.sel(flat, n, columns);
    let second = p.sel(flat, one, rows);
    let (d0, d1) = (divider(&mut p, first), divider(&mut p, second));
    let dims = p.sel(flat, one, two);
    let out2 = p.mul(output, two);
    let in2 = p.mul(input, two);
    let strided = p.sub(one, flat);
    let (k15, k6) = (p.k(15), p.k(6));
    let mut f = frame(656, p, [one; 3], [one; 3], one);
    put(&mut f, 0, 4, n);
    put(&mut f, 8, 4, dims);
    for i in 0..3 {
        put(&mut f, 12 + 4 * i, 4, d0[i as usize]);
    }
    let mut keep = |f: &mut Frame, at: u32, v: R| {
        let v = f.prog.mul(v, strided);
        put(f, at, 4, v);
    };
    for i in 0..3 {
        keep(&mut f, 24 + 4 * i, d1[i as usize]);
    }
    keep(&mut f, 312 + 12, out2);
    keep(&mut f, 312 + 16, in2);
    put(&mut f, 312, 4, two);
    put(&mut f, 316, 4, two);
    put(&mut f, 641, 1, k15);
    put(&mut f, 642, 1, k15);
    put(&mut f, 643, 1, k6);
    f.slots = vec![(0, 616), (1, 624), (2, 632)];
    let (k512, k128) = (f.prog.k(512), f.prog.k(128));
    let ctas = f.prog.divc(n, k512);
    (f.grid, f.block, f.shared) = ([ctas, one, one], [k128, one, one], zero);
    f
}
/// The BF16 to NVFP4 quantization, 52 bytes. Arguments: batches rows columns
/// padded_columns scale_layout. Operands: input, scale, output, scale factors.
fn fp4_quant() -> Frame {
    let mut f = pointers(52, 5, 0, &[(0, 4, 0), (4, 4, 1), (8, 4, 2), (12, 4, 3), (48, 4, 4)]);
    f.slots = vec![(0, 16), (1, 24), (2, 32), (3, 40)];
    f
}
/// The fused SiLU, multiply and NVFP4 quantization, 56 bytes. Arguments: rows
/// columns silu experts. Operands: input, scale, output, scale factors, mask.
fn fp4_silu_quant() -> Frame {
    let mut f = pointers(56, 4, 0, &[(0, 4, 0), (4, 4, 1), (48, 1, 2), (52, 4, 3)]);
    f.slots = (0..5).map(|i| (i, 8 + 8 * i)).collect();
    f
}
/// The MTP input: embedding lookup, two Gemma norms and the hidden
/// concatenation, 80 bytes. Arguments: rows. Operands: ids, embedding,
/// embedding norm, hidden, hidden norm, and the two halves of the concatenation.
fn mtp_input() -> Frame {
    pointers(80, 1, 7, &[(56, 4, 0), (60, 4, 0)])
}
/// The nine parallel GDN prefill entries and the strided Q/K/V materialization:
/// `(name, bytes, pointers, [(offset, width, argument)])`. Arguments are the
/// words listed, in the order of first use.
const PREFILL: [(&str, u32, u32, &[(u32, u32, u32)]); 10] = [
    ("prefill_convolution", 80, 7, &[(56, 4, 0)]),
    ("prefill_gating", 72, 6, &[(48, 4, 0), (52, 4, 0)]),
    ("prefill_l2", 40, 2, &[(16, 4, 0), (20, 4, 1)]),
    ("prefill_cumsum", 56, 4, &[(32, 4, 0)]),
    ("prefill_kkt", 72, 6, &[(48, 4, 0)]),
    ("prefill_recompute", 96, 9, &[(72, 4, 0)]),
    ("prefill_state", 112, 10, &[(64, 4, 0), (92, 4, 1)]),
    ("prefill_output", 88, 8, &[(64, 4, 0), (68, 4, 1)]),
    ("prefill_norm", 88, 5, &[(40, 4, 0), (44, 4, 0), (56, 4, 0), (52, 4, 1), (60, 4, 2), (64, 4, 3)]),
    ("prefill_qkv", 96, 6, &[(72, 4, 0), (48, 4, 1), (52, 4, 2), (56, 4, 3), (60, 4, 4), (64, 4, 5), (68, 4, 6)]),
];
fn prefill(stage: usize) -> Frame {
    let (_, bytes, count, words) = PREFILL[stage];
    let args = words.iter().map(|w| w.2 + 1).max().unwrap();
    let mut f = pointers(bytes, args, count, words);
    if stage == 6 {
        // The state kernel's last two pointers sit past its scalar words.
        f.slots = (0..count).map(|i| (i, if i < 8 { 8 * i } else { 72 + 8 * (i - 8) })).collect();
    }
    f
}
/// Triton decode attention, partial stage, 168 bytes. Arguments: rows q_heads
/// kv_heads head_dim maximum scale_bits. Operands: packed QKV, K, V, indptr,
/// indices, partials, lse, splits, uneven.
fn decode_partial() -> Frame {
    let mut p = Prog::new(6, 0, 0);
    let (rows, qh, kvh, hd, maximum, scale) = (R::A(0), R::A(1), R::A(2), R::A(3), R::A(4), R::A(5));
    let (_, kv, qkv) = packed(&mut p, qh, kvh, hd);
    let (width, one, threads, shared) = (p.k(8), p.k(1), p.k(128), p.k(21504));
    let stride = p.mul(width, hd);
    let partial = p.mul(qh, stride);
    let mut f = frame(168, p, [rows, kvh, maximum], [threads, one, one], shared);
    put(&mut f, 24, 4, scale);
    let words = [qkv, hd, kv, hd, kv, hd, kv, kv, kv, kv, partial, stride, hd];
    for (i, v) in words.into_iter().enumerate() {
        put(&mut f, 72 + 4 * i as u32, 4, v);
    }
    f.slots = [0, 8, 16, 32, 40, 48, 56, 64, 144].into_iter().enumerate().map(|(i, at)| (i as u32, at)).collect();
    f
}
/// Triton decode attention, merge stage, 88 bytes. Arguments: rows q_heads head_dim.
/// Operands: partials, lse, output, indptr, splits.
fn decode_merge() -> Frame {
    let mut p = Prog::new(3, 0, 0);
    let (rows, qh, hd) = (R::A(0), R::A(1), R::A(2));
    let (width, one, threads, scale) = (p.k(8), p.k(1), p.k(128), p.k(0x3f80_0000));
    let stride = p.mul(width, hd);
    let partial = p.mul(qh, stride);
    let q = p.mul(qh, hd);
    let zero = p.k(0);
    let mut f = frame(88, p, [rows, qh, one], [threads, one, one], zero);
    put(&mut f, 24, 4, scale);
    for (at, v) in [(48, partial), (52, stride), (56, hd), (60, q), (64, hd)] {
        put(&mut f, at, 4, v);
    }
    f.slots = vec![(0, 0), (1, 8), (2, 16), (3, 32), (4, 40)];
    f
}
/// The split-count metadata program, 64 bytes. Arguments: rows q_heads kv_heads
/// maximum cores shared. Operands: splits, lengths, uneven.
fn metadata() -> Frame {
    let mut p = Prog::new(6, 0, 0);
    let (one, threads) = (p.k(1), p.k(128));
    let mut f = frame(64, p, [one, one, one], [threads, one, one], R::A(5));
    for (at, v) in [(16, 0), (20, 1), (24, 2), (28, 3), (32, 4)] {
        put(&mut f, at, 4, R::A(v));
    }
    f.slots = vec![(0, 0), (1, 8), (2, 40)];
    f
}
/// Triton causal extend attention, 192 bytes. Arguments: rows requests
/// max_extend new_kv_stride q_heads kv_heads head_dim scale_bits. Operands: q,
/// new K, new V, output, K cache, V cache, qo, indptr, indices.
fn extend() -> Frame {
    let mut p = Prog::new(8, 0, 0);
    let (_, requests, max_extend, stride) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (qh, kvh, hd, scale) = (R::A(4), R::A(5), R::A(6), R::A(7));
    let (q, kv, packed) = packed(&mut p, qh, kvh, hd);
    let (group, one_f, tile) = (p.divf(qh, kvh), p.k(0x3f80_0000), p.k(64));
    let (threads, shared, one) = (p.k(256), p.k(65536), p.k(1));
    let tiles = p.divc(max_extend, tile);
    let mut f = frame(192, p, [requests, qh, tiles], [threads, one, one], shared);
    let words = [scale, one_f, one_f, group, packed, hd, stride, hd, stride, hd, q, hd];
    let rest = [(14, kv), (15, hd), (16, kv), (17, hd), (18, kv), (19, kv), (20, kv), (21, kv), (22, requests)];
    for (i, v) in words.into_iter().enumerate() {
        put(&mut f, 72 + 4 * i as u32, 4, v);
    }
    for (i, v) in rest {
        put(&mut f, 72 + 4 * i, 4, v);
    }
    f.slots = (0..9).map(|i| (i, 8 * i)).collect();
    f
}

/// PyTorch's `IntDivider<uint32_t>` of `d`: the divisor, its magic number and shift.
fn divider(p: &mut Prog, d: R) -> [R; 3] {
    let (one, k32) = (p.k(1), p.k(32));
    let less = p.sub(d, one);
    let shift = p.bits(less);
    let top = p.shl(one, shift);
    let gap = p.sub(top, d);
    let gap = p.shl(gap, k32);
    let quotient = p.divf(gap, d);
    [d, p.add(quotient, one), shift]
}
/// The PyTorch embedding index-select, 672 bytes. Arguments: rows hidden vocab
/// blocks source_stride. Operands: output, weight, ids.
fn embedding() -> Frame {
    let mut p = Prog::new(5, 0, 0);
    let (rows, hidden, vocab, blocks) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (one, two, threads) = (p.k(1), p.k(2), p.k(128));
    let zero = p.k(0);
    let mut f = frame(672, p, [blocks, one, one], [threads, one, one], zero);
    for (at, table) in [(0, true), (216, true), (432, false)] {
        let at = at as u32;
        put(&mut f, at + 8, 4, if table { one } else { rows });
        put(&mut f, at + 108, 4, if at == 216 { R::A(4) } else if table { hidden } else { one });
        put(&mut f, at + 208, 4, if table { two } else { one });
        if table {
            put(&mut f, at + 12, 4, hidden);
            put(&mut f, at + 112, 4, one);
        }
    }
    put(&mut f, 656, 4, hidden);
    put(&mut f, 664, 8, vocab);
    f.slots = vec![(0, 0), (1, 216), (2, 432)];
    f
}
/// Original PyTorch rank-three index-select over layers, selected row and words.
/// Arguments: words, rows, blocks, source row stride, layers, destination/source
/// layer strides. The selected dimension is reduced before linear traversal.
fn promotion() -> Frame {
    let mut p = Prog::new(7, 0, 0);
    let (one, three, threads, zero) = (p.k(1), p.k(3), p.k(128), p.k(0));
    let elements = p.mul(R::A(0), R::A(4));
    let mut f = frame(672, p, [R::A(2), one, one], [threads, one, one], zero);
    for (at, layer_stride, row_stride) in [(0, R::A(5), R::A(0)), (216, R::A(6), R::A(3))] {
        for (offset, value) in [(8, R::A(4)), (12, one), (16, R::A(0)),
            (108, layer_stride), (112, row_stride), (116, one), (208, three)] {
            put(&mut f, at + offset, 4, value);
        }
    }
    for offset in [440, 540, 640] { put(&mut f, offset, 4, one); }
    put(&mut f, 648, 4, one); put(&mut f, 652, 4, one);
    put(&mut f, 656, 4, elements); put(&mut f, 664, 8, R::A(1));
    f.slots = vec![(0, 0), (1, 216), (2, 432)];
    f
}
/// The PyTorch BF16 to FP32 copy of the logits, 44 bytes. Arguments: rows vocab.
/// Operands: BF16 logits, FP32 logits.
fn cast() -> Frame {
    let mut p = Prog::new(2, 0, 0);
    let (rows, vocab) = (R::A(0), R::A(1));
    let (n, group, one, threads, zero) = (p.mul(rows, vocab), p.k(512), p.k(1), p.k(128), p.k(0));
    let grid = p.divc(n, group);
    let (bf16, float, two, four) = (p.k(15), p.k(6), p.k(2), p.k(4));
    let mut f = frame(44, p, [grid, one, one], [threads, one, one], zero);
    put(&mut f, 0, 4, n);
    put(&mut f, 28, 1, bf16);
    put(&mut f, 32, 4, two);
    put(&mut f, 36, 1, float);
    put(&mut f, 40, 4, four);
    f.slots = vec![(0, 16), (1, 8)];
    f
}
/// The PyTorch FP32 argmax reduction, 1064 bytes. Arguments: rows vocab cores
/// max_threads_per_sm. Operands: logits, token, partials, semaphores. The
/// partials and semaphores are used when `splits > 1`, as `workspace_bytes`
/// and `semaphore_bytes` say.
fn argmax() -> Frame {
    let mut p = Prog::new(4, 0, 0);
    let (rows, vocab, cores, resident) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (one, k512, k256, k16) = (p.k(1), p.k(512), p.k(256), p.k(16));
    let mut height = one;
    for tall in [2, 4, 8, 16] {
        let fits = p.lek(tall, rows);
        let tall = p.k(tall);
        height = p.sel(fits, tall, height);
    }
    let width = p.divf(k512, height);
    let values = p.divc(vocab, k512);
    let (low, high) = (p.divc(values, k256), p.divc(values, k16));
    let waves = p.divf(resident, k512);
    let target = p.mul(cores, waves);
    let wanted = p.divc(target, rows);
    let atleast = p.max(wanted, low);
    let ranged = p.min(atleast, high);
    let split = p.le(rows, target);
    let splits = p.sel(split, ranged, one);
    let several = p.ltk(1, splits);
    let (zero, k4, k16) = (p.k(0), p.k(4), p.k(16));
    let partial_bytes = p.mul(rows, splits);
    let partial_bytes = p.mul(partial_bytes, k16);
    let partials = p.sel(several, partial_bytes, zero);
    let counters = p.mul(rows, k4);
    let semaphores = p.sel(several, counters, zero);
    let across = p.sel(several, k512, zero);
    let spread = p.mul(k512, splits);
    let (rows_divider, vocab_divider) = (divider(&mut p, rows), divider(&mut p, vocab));
    let row_bytes = p.mul(vocab, k4);
    let (eight, shared, negative_infinity) = (p.k(8), p.k(8192), p.k(0xff80_0000));
    let mut f = frame(1064, p, [rows, splits, one], [width, height, one], shared);
    f.workspace = Some(partials);
    f.semaphore = Some(semaphores);
    put(&mut f, 8, 4, negative_infinity);
    let words = [k16, vocab, rows, spread, one, splits, one, width, across, zero, zero, width, height, k512, one, one];
    for (i, v) in words.into_iter().enumerate() {
        put(&mut f, 24 + 4 * i as u32, 4, v);
    }
    put(&mut f, 88, 4, one);
    for (i, v) in vocab_divider.into_iter().enumerate() {
        put(&mut f, 92 + 4 * i as u32, 4, v);
    }
    put(&mut f, 392, 4, k4);
    put(&mut f, 492, 4, one);
    for (i, v) in rows_divider.into_iter().enumerate() {
        put(&mut f, 496 + 4 * i as u32, 4, v);
    }
    put(&mut f, 796, 4, eight);
    put(&mut f, 800, 4, row_bytes);
    put(&mut f, 1057, 1, one);
    put(&mut f, 1060, 4, one);
    f.slots = vec![(0, 1000), (1, 1008), (2, 1032), (3, 1040)];
    f
}

struct Entry {
    name: &'static str,
    frame: u32,
    consts: Vec<i64>,
}

/// `(role ordinal, name, tm, tn, tk, delta, steps, epilogue, threads, shared)`
const WMMA: [(&str, [i64; 5], [i64; 8], i64, i64, i64, i64); 4] = [
    ("gemm", [16, 16, 128, 4, 28], [2, 16, -14, -14, 32, 0, 32, 32], 32, 16896, 2, 0),
    ("gemm_w32_k128", [32, 32, 128, 16, 48], [2, 8, -6, -6, 32, 32, 64, 64], 128, 33792, 20, 0),
    ("gemm_w32_k64", [32, 32, 64, 32, 32], [2, 8, -6, -6, 32, 32, 64, 64], 128, 17408, 21, 0),
    ("gemm_w16_stage1", [16, 16, 128, 4, 28], [2, 16, -14, -14, 32, 0, 32, 32], 32, 8704, 22, 0),
];
/// `(name, [tn tm tk step_a step_b], epilogue, threads, shared, role ordinal, is candidate)`
const TENSOR: [(&str, [i64; 5], [i64; 8], i64, i64, i64, i64); 11] = [
    ("prefill_qkv_gemm", [128, 128, 32, 48, 48], [2, 4, -2, -2, 16, 128, 256, 32], 128, 65536, 15, 1),
    ("gemm_t256x64_k32", [256, 64, 32, 16, 112], [2, 4, 2, 2, 16, 0, 128, 16], 128, 81920, 0, 0),
    ("prefill_gate_up_gemm", [256, 128, 32, 16, 48], [2, 4, 2, 2, 16, 128, 256, 32], 256, 73728, 17, 1),
    ("prefill_output_gemm", [64, 64, 32, 16, 16], [2, 8, 2, 2, 16, 64, 128, 32], 128, 81920, 16, 1),
    ("prefill_down_gemm", [64, 64, 64, 24, 24], [2, 8, 2, 2, 16, 64, 128, 32], 128, 98304, 18, 1),
    ("gemm_t64_k32_s6", [64, 64, 32, 16, 16], [2, 8, 2, 2, 16, 64, 128, 32], 128, 49152, 23, 1),
    ("gemm_t128x64_k64", [128, 64, 64, 24, 56], [2, 4, -2, -2, 16, 64, 128, 32], 128, 73728, 24, 1),
    ("gemm_t128x64_k32", [128, 64, 32, 16, 48], [2, 4, -2, -2, 16, 64, 128, 32], 128, 73728, 25, 1),
    ("gemm_t64x128_k64", [64, 128, 64, 56, 24], [2, 8, 2, 2, 16, 128, 256, 32], 128, 73728, 26, 1),
    ("gemm_t128x256_k32", [128, 256, 32, 48, 16], [2, 4, -2, -2, 16, 384, 512, 64], 256, 73728, 27, 1),
    ("gemm_t64x256_k32", [64, 256, 32, 112, 16], [2, 8, -6, -6, 16, 384, 512, 64], 128, 81920, 30, 1),
];

/// The library's work rule: waves of CTAs scored by padded dot-product and
/// staged work plus the partial writes, with the library's candidate order as
/// the tie-break. It is a work estimate, not nanoseconds.
fn selector() -> Vec<u32> {
    let mut p = Prog::new(4, 2, 4);
    let (m, n, k, max_splits) = (R::A(0), R::A(1), R::A(2), R::A(3));
    let (cores, splits) = (R::E(0), R::E(1));
    let (ordinal, tm, tn, threads) = (R::P(0), R::P(1), R::P(2), R::P(3));
    let mut requires = vec![p.ltk(0, m), p.ltk(0, n), p.ltk(0, k), p.ltk(0, cores), p.lek(96, n)];
    let sixteen = p.k(16);
    let nmod = p.rem(n, sixteen);
    requires.push(p.eqk(nmod, 0));
    let sixty_four = p.k(64);
    let kmod = p.rem(k, sixty_four);
    requires.push(p.eqk(kmod, 0));
    for (a, b) in [(m, n), (m, k), (n, k)] {
        let v = p.mul(a, b);
        requires.push(p.lea(v, I32MAX));
    }
    let tiled_n = p.divc(n, tn);
    let (k1, k2, k4, k8) = (p.k(1), p.k(2), p.k(4), p.k(8));
    let c2 = p.lek(2, tiled_n);
    let s2 = p.sel(c2, k2, k1);
    let c3 = p.lek(3, tiled_n);
    let s3 = p.sel(c3, k4, s2);
    let c6 = p.lek(6, tiled_n);
    let swizzle = p.sel(c6, k8, s3);
    let columns = p.divc(tiled_n, swizzle);
    let columns = p.mul(columns, swizzle);
    let tiled_m = p.divc(m, tm);
    let base = p.mul(tiled_m, columns);
    let by_k = p.divc(k, sixty_four);
    let wanted = p.max(max_splits, k1);
    let hi = p.min(wanted, by_k);
    let cap = p.k(65535);
    let limit = p.min(hi, cap);
    let per = p.divc(k, splits);
    let chunks = p.divc(per, sixty_four);
    let chunk = p.mul(chunks, sixty_four);
    let used = p.divc(k, chunk);
    let same = p.eq(used, splits);
    let skip = p.eqk(same, 0);
    let work = p.mul(base, splits);
    let waves = p.divc(work, cores);
    let multi = p.ltk(1, splits);
    let mn = p.mul(m, n);
    let s1 = p.addk(splits, 1);
    let pw = p.mul(mn, s1);
    let zero = p.k(0);
    let partial = p.sel(multi, pw, zero);
    let tile = p.mul(tm, tn);
    let dot = p.divc(tile, threads);
    let staged = p.add(tm, tn);
    let both = p.add(dot, staged);
    let scored = p.mul(waves, chunk);
    let scored = p.mul(scored, both);
    let spill = p.divc(partial, cores);
    let score = p.add(scored, spill);
    let keys = [score, partial, ordinal, splits];
    let mut w = vec![0, 0, 4, 0, p.consts.len() as u32, p.ops.len() as u32, requires.len() as u32];
    let r = |x: R| p.reg(Prog::code(x));
    w.extend([r(limit), r(skip)]);
    w.extend(keys.iter().map(|x| r(*x)));
    w.push(4);
    for c in &p.consts {
        w.extend([*c as u64 as u32, (*c as u64 >> 32) as u32]);
    }
    for op in &p.ops {
        w.extend([op[0], p.reg(op[1]), p.reg(op[2]), p.reg(op[3]), p.reg(op[4])]);
    }
    w.extend(requires.iter().map(|x| r(*x)));
    w
}

fn words_of(name: impl AsRef<[u8]>, body: &mut Vec<u32>) {
    body.extend(name.as_ref().chunks(4).map(|c| {
        let mut word = [0u8; 4];
        word[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(word)
    }));
}

/// A graph op's launches. Its registers are the named inputs, then its operands.
struct Stage {
    name: Vec<u8>,
    inputs: Vec<&'static str>,
    operands: u32,
    ports: Vec<&'static str>,
    prog: Prog,
    launches: Vec<StageLaunch>,
}
/// Kind 0 runs an entry, 1 runs selector `raw` leaving its entry and splits in the two
/// registers at `out`, 2 copies `args[0]` bytes from `addrs[0]` to `addrs[1]`, 3 probes an
/// entry's workspace and semaphore sizes into the two registers at `out`.
struct StageLaunch {
    kind: u32,
    when: R,
    entry: R,
    raw: u32,
    out: R,
    args: Vec<R>,
    addrs: Vec<R>,
    ops: Vec<[u32; 5]>,
    role: Vec<u8>,
}
impl Stage {
    fn new(name: &'static str, inputs: &[&'static str], operands: u32) -> Self {
        Self { name: name.as_bytes().to_vec(), inputs: inputs.to_vec(), operands, ports: vec![], prog: Prog::new(inputs.len() as u32, operands, 0), launches: vec![] }
    }
    fn i(&self, name: &str) -> R {
        R::A(self.inputs.iter().position(|i| *i == name).unwrap() as u32)
    }
    fn o(&self, n: u32) -> R {
        R::E(n)
    }
    /// Two registers a launch leaves its results in.
    fn pair(&mut self) -> (R, R) {
        let t = self.prog.temps;
        self.prog.temps += 2;
        (R::T(t), R::T(t + 1))
    }
    /// The next instruction index: the instructions written after it belong to the next launch.
    fn mark(&self) -> usize {
        self.prog.ops.len()
    }
    /// Add a launch of `kind`; the instructions written since `mark` become its own.
    fn launch(&mut self, mark: usize, kind: u32, when: R, entry: R, args: &[R], addrs: &[R], role: &'static str) -> &mut StageLaunch {
        let ops = self.prog.ops.split_off(mark);
        self.launches.push(StageLaunch { kind, when, entry, raw: 0, out: R::K(0), args: args.to_vec(), addrs: addrs.to_vec(), ops, role: role.as_bytes().to_vec() });
        self.launches.last_mut().unwrap()
    }
    /// An always-run launch of `entry`, named by `role`.
    fn run(&mut self, entry: R, args: &[R], addrs: &[R], role: &'static str) {
        let (mark, always) = (self.mark(), self.prog.k(1));
        self.launch(mark, 0, always, entry, args, addrs, role);
    }
    fn words(&self) -> Vec<u32> {
        let p = &self.prog;
        let r = |x: R| p.reg(Prog::code(x));
        let ops = |w: &mut Vec<u32>, ops: &[[u32; 5]]| ops.iter().for_each(|op| w.extend([op[0], p.reg(op[1]), p.reg(op[2]), p.reg(op[3]), p.reg(op[4])]));
        let mut w = vec![0, self.name.len() as u32, self.inputs.len() as u32, self.operands, p.consts.len() as u32, p.ops.len() as u32, self.launches.len() as u32];
        for c in &p.consts {
            w.extend([*c as u64 as u32, (*c as u64 >> 32) as u32]);
        }
        ops(&mut w, &p.ops);
        for l in &self.launches {
            let at = w.len();
            let entry = if l.kind == 1 { l.raw } else { r(l.entry) };
            w.extend([0, l.kind, r(l.when), entry, r(l.out), l.args.len() as u32, l.addrs.len() as u32, l.ops.len() as u32]);
            ops(&mut w, &l.ops);
            w.extend(l.args.iter().chain(&l.addrs).map(|x| r(*x)));
            w.push(l.role.len() as u32);
            words_of(&l.role, &mut w);
            w[at] = (w.len() - at) as u32;
        }
        for input in &self.inputs {
            w.push(input.len() as u32);
            words_of(input, &mut w);
        }
        words_of(&self.name, &mut w);
        w[0] = w.len() as u32;
        w
    }
}

/// The dense graph's ops that are a short fixed run of launches, over the
/// round's values by name. `entry` gives an entry's index.
fn stages(entry: &dyn Fn(&str) -> i64) -> Vec<Stage> {
    let mut out = vec![];
    let e = |s: &mut Stage, name: &str| s.prog.k(entry(name));

    // The sampler's counters are cleared in the embedding's launch run, before compute.
    let mut s = Stage::new("embedding", &["sample", "outputs", "vocab", "rows", "hidden", "logits_f32", "tokens", "partial", "counters", "counter_zero"], 3);
    let [sample, outputs, vocab, rows, hidden, l32, tokens, partial, counters, zero] =
        ["sample", "outputs", "vocab", "rows", "hidden", "logits_f32", "tokens", "partial", "counters", "counter_zero"].map(|n| s.i(n));
    let (one, c512, eight) = (s.prog.k(1), s.prog.k(512), s.prog.k(8));
    let argmax = e(&mut s, "argmax");
    let (_, semaphore) = {
        let found = s.pair();
        let mark = s.mark();
        s.launch(mark, 3, sample, argmax, &[outputs, vocab, one, c512], &[l32, tokens, partial, counters], "").out = found.0;
        found
    };
    let mark = s.mark();
    let has = s.prog.ltk(0, semaphore);
    let clear = s.prog.and(sample, has);
    s.launch(mark, 2, clear, argmax, &[semaphore], &[zero, counters], "");
    let embedding = e(&mut s, "embedding");
    let (o0, o1, o2) = (s.o(0), s.o(1), s.o(2));
    s.run(embedding, &[rows, hidden, vocab, eight, hidden], &[o1, o2, o0], "embedding");
    out.push(s);

    let mut s = Stage::new("metadata", &["phase", "rows", "decode_rows", "query_heads", "kv_heads", "attention_maximum", "device_cores", "metadata_shared"], 3);
    let [phase, rows, decode_rows, qh, kvh, maximum, cores, shared] =
        ["phase", "rows", "decode_rows", "query_heads", "kv_heads", "attention_maximum", "device_cores", "metadata_shared"].map(|n| s.i(n));
    let mark = s.mark();
    let decoding = s.prog.eqk(phase, 1);
    let decode = s.prog.sel(decoding, rows, decode_rows);
    let any = s.prog.ltk(0, decode);
    let metadata = e(&mut s, "metadata");
    let (o0, o1, o2) = (s.o(0), s.o(1), s.o(2));
    s.launch(mark, 0, any, metadata, &[decode, qh, kvh, maximum, cores, shared], &[o1, o0, o2], "metadata");
    out.push(s);

    out.push(Stage::new("residual", &[], 0));

    // The first layer's input norm starts the residual stream; every other norm adds into it.
    for name in ["input_norm", "post_norm", "final_norm"] {
        let mut s = Stage::new(name, &["layer", "rows", "hidden", "epsilon", "norm_abi"], 3);
        let [layer, rows, hidden, eps, abi] = ["layer", "rows", "hidden", "epsilon", "norm_abi"].map(|n| s.i(n));
        let mark = s.mark();
        let upstream = s.prog.eqk(abi, 1);
        let [plain, plain_upstream, fused, fused_upstream] = ["rms_norm", "rms_norm_upstream", "add_rms_norm", "add_rms_norm_upstream"].map(|n| e(&mut s, n));
        let add = s.prog.sel(upstream, fused_upstream, fused);
        let (o0, o1, o2) = (s.o(0), s.o(1), s.o(2));
        let args = [rows, hidden, eps];
        if name == "input_norm" {
            let first = s.prog.eqk(layer, 0);
            let rest = s.prog.eqk(first, 0);
            let start = s.prog.sel(upstream, plain_upstream, plain);
            s.launch(mark, 0, first, start, &args, &[o0, o2, o1], "rms_norm");
            s.launch(s.mark(), 0, rest, add, &args, &[o1, o0, o2], "add_rms_norm");
        } else {
            let always = s.prog.k(1);
            s.launch(mark, 0, always, add, &args, &[o0, o1, o2], "add_rms_norm");
        }
        out.push(s);
    }

    let mut s = Stage::new("activation", &["rows", "intermediate"], 2);
    let (rows, intermediate) = (s.i("rows"), s.i("intermediate"));
    let silu = e(&mut s, "silu");
    let (o0, o1) = (s.o(0), s.o(1));
    s.run(silu, &[rows, intermediate], &[o0, o1], "silu");
    out.push(s);

    let mut s = Stage::new("sample", &["outputs", "vocab", "logits_f32", "tokens", "partial", "counters"], 4);
    let [outputs, vocab, l32, tokens, partial, counters] = ["outputs", "vocab", "logits_f32", "tokens", "partial", "counters"].map(|n| s.i(n));
    let (cast, argmax) = (e(&mut s, "cast"), e(&mut s, "argmax"));
    let (one, c512) = (s.prog.k(1), s.prog.k(512));
    let (o0, o1) = (s.o(0), s.o(1));
    s.run(cast, &[outputs, vocab], &[o0, o1], "cast");
    s.run(argmax, &[outputs, vocab, one, c512], &[l32, tokens, partial, counters], "argmax");
    out.push(s);

    // Attention: QK norm, rotary, the KV store, then the extend rows' attention and the
    // decode rows' two-stage attention. Extend rows follow the decode rows in the buffers.
    let mut s = Stage::new("attention", &["rows", "query_heads", "kv_heads", "head_dim", "epsilon", "kv_slots", "phase", "decode_rows", "config_outputs", "max_extend", "attention_maximum", "scale_bits"], 16);
    let [rows, qh, kvh, hd, eps, kv_slots, phase, decode_rows, outputs, max_extend, maximum, scale] =
        ["rows", "query_heads", "kv_heads", "head_dim", "epsilon", "kv_slots", "phase", "decode_rows", "config_outputs", "max_extend", "attention_maximum", "scale_bits"].map(|n| s.i(n));
    let o: Vec<R> = (0..16).map(|n| s.o(n)).collect();
    let mark = s.mark();
    let query = s.prog.mul(qh, hd);
    let kv = s.prog.mul(kvh, hd);
    let two_kv = s.prog.mulk(kv, 2);
    let qkv = s.prog.add(query, two_kv);
    let decoding = s.prog.eqk(phase, 1);
    let skip = s.prog.sel(decoding, rows, decode_rows);
    let query_bytes = s.prog.mulk(query, 2);
    let (query_kv, qkv_bytes) = (s.prog.add(query, kv), s.prog.mulk(qkv, 2));
    let query_kv_bytes = s.prog.mulk(query_kv, 2);
    let key_view = s.prog.add(o[0], query_bytes);
    let value_view = s.prog.add(o[0], query_kv_bytes);
    let [qk_norm, rope, kv_store, extend, partial, merge] = ["qk_norm", "rope", "kv_store", "extend", "decode_partial", "decode_merge"].map(|n| e(&mut s, n));
    let always = s.prog.k(1);
    s.launch(mark, 0, always, qk_norm, &[rows, qh, kvh, hd, eps], &[o[0], o[1], o[2]], "qk_norm");
    s.run(rope, &[rows, qh, kvh, hd], &[o[0], o[3], o[4]], "rope");
    s.run(kv_store, &[rows, qh, kvh, hd, kv_slots], &[key_view, value_view, o[5], o[6], o[7]], "kv_store");
    let mark = s.mark();
    let extending = s.prog.eqk(phase, 0);
    let skipped = s.prog.mul(skip, qkv_bytes);
    let base = s.prog.add(o[0], skipped);
    let new_key = s.prog.add(base, query_bytes);
    let new_value = s.prog.add(base, query_kv_bytes);
    let skip_query = s.prog.mul(skip, query_bytes);
    let output = s.prog.add(o[14], skip_query);
    let skip1 = s.prog.addk(skip, 1);
    let skip_indptr = s.prog.mulk(skip1, 4);
    let shifted = s.prog.add(o[8], skip_indptr);
    let none = s.prog.eqk(skip, 0);
    let indptr = s.prog.sel(none, o[8], shifted);
    let (extend_rows, extend_outputs) = (s.prog.sub(rows, skip), s.prog.sub(outputs, skip));
    s.launch(mark, 0, extending, extend, &[extend_rows, extend_outputs, max_extend, qkv, qh, kvh, hd, scale], &[base, new_key, new_value, output, o[5], o[6], o[15], indptr, o[9]], "prefill_attention");
    let mark = s.mark();
    let any = s.prog.ltk(0, skip);
    s.launch(mark, 0, any, partial, &[skip, qh, kvh, hd, maximum, scale], &[o[0], o[5], o[6], o[8], o[9], o[12], o[13], o[10], o[11]], "attention1");
    let mark = s.mark();
    s.launch(mark, 0, any, merge, &[skip, qh, hd], &[o[12], o[13], o[14], o[8], o[10]], "attention2");
    out.push(s);

    // The matrix ops: m, n, k and the split budget by op. One row runs the GEMV; more run the
    // selector's pick, then the split-K reduction when it split.
    for name in ["qkv", "output", "gate_up", "down", "head"] {
        let mut s = Stage::new(name, &["rows", "outputs", "hidden", "vocab", "intermediate", "query_heads", "kv_heads", "head_dim", "down_splits"], 4);
        let [rows, outputs, hidden, vocab, intermediate, qh, kvh, hd, down] =
            ["rows", "outputs", "hidden", "vocab", "intermediate", "query_heads", "kv_heads", "head_dim", "down_splits"].map(|n| s.i(n));
        let (o0, o1, o2, o3) = (s.o(0), s.o(1), s.o(2), s.o(3));
        let mark = s.mark();
        let query = s.prog.mul(qh, hd);
        let kv = s.prog.mul(kvh, hd);
        let one = s.prog.k(1);
        let (m, n, k, budget) = match name {
            "qkv" => {
                let two_kv = s.prog.mulk(kv, 2);
                (rows, s.prog.add(query, two_kv), hidden, one)
            }
            "output" => (rows, hidden, query, one),
            "gate_up" => (rows, s.prog.mulk(intermediate, 2), hidden, one),
            "down" => (rows, hidden, intermediate, down),
            _ => (outputs, vocab, hidden, one),
        };
        let single = s.prog.eqk(m, 1);
        let many = s.prog.eqk(single, 0);
        let wide = s.prog.le(k, n);
        let (eight, sixteen, sixty_four) = (s.prog.k(8), s.prog.k(16), s.prog.k(64));
        let lanes = s.prog.sel(wide, eight, sixteen);
        let rows_per = s.prog.divf(sixty_four, lanes);
        let gemv = e(&mut s, "gemv");
        s.launch(mark, 0, single, gemv, &[m, n, k, lanes, rows_per], &[o0, o1, o2], "gemv");
        let (picked, splits) = s.pair();
        let mark = s.mark();
        let l = s.launch(mark, 1, many, R::K(0), &[m, n, k, budget], &[], "");
        l.out = picked;
        let mark = s.mark();
        let multi = s.prog.ltk(1, splits);
        let dest = s.prog.sel(multi, o3, o2);
        let zero = s.prog.k(0);
        s.launch(mark, 0, many, picked, &[m, n, k, splits, zero], &[o0, o1, o2, dest], "");
        let mark = s.mark();
        let reduce = s.prog.and(many, multi);
        let splitk = e(&mut s, "splitk");
        s.launch(mark, 0, reduce, splitk, &[m, n, k, splits, sixteen], &[dest, o2], "splitk");
        out.push(s);
    }
    out
}

/// The record for the BF16 matrix family.
pub fn matrix() -> Vec<u8> { record(None, None).0 }
#[path = "hybrid.rs"]
pub mod hybrid;
pub fn hybrid(directory: modelos_core::image::NativeDirectory<'_>, source: &hybrid::specialization::Source<'_>) -> Vec<u8> {
    let schema = modelos_models::qwen3_5::image::Schema::parse(&source.metadata, directory).unwrap();
    record(Some((&schema, source)), None).0
}
pub(super) fn record(schema: Option<(&modelos_models::qwen3_5::image::Schema<'_>, &hybrid::specialization::Source<'_>)>, dense: Option<modelos_core::image::NativeDirectory<'_>>) -> (Vec<u8>, Vec<(Vec<u8>, Vec<&'static str>)>) {
    let mut frames = [
        wmma(), tensor(), splitk(), gemv(), norm_cute(false), norm_cute(true), norm_upstream(false), norm_upstream(true),
        qk_norm(), rope(), kv_store(), silu(), decode_partial(), decode_merge(), metadata(), extend(),
        embedding(), cast(), argmax(), shaped(gdn_convolution()), shaped(gdn_recurrence()), shaped(gdn_norm()), shaped(gdn_mtp()),
        shaped(rope_mtp()), shaped(rope_packed()), shaped(sigmoid_gate()), kv_store_fp8(), fp8_quant(), fp8_gemv(),
        shaped(paged_attention()), shaped(attention_merge()), float8(), logits_cast(), kv_divide(), shaped(fp4_quant()), shaped(fp4_silu_quant()), shaped(mtp_input()),
    ]
    .into_iter()
    .chain((0..PREFILL.len()).map(|i| shaped(prefill(i))))
    .collect::<Vec<_>>();
    if let Some(directory) = dense {
        for (frame, role, original) in [
            (12, b"attention1".as_slice(), b"_fwd_grouped_kernel_stage1".as_slice()),
            (13, b"attention2".as_slice(), b"_fwd_kernel_stage2".as_slice()),
            (15, b"prefill_attention".as_slice(), b"_fwd_kernel".as_slice()),
        ] {
            let source = directory.program_named(role).unwrap();
            if source.entry != original {
                frames[frame].shared = frames[frame].prog.k(source.dynamic_shared.into());
            }
        }
    }
    let mut entries: Vec<Entry> = vec![];
    for (name, [tm, tn, tk, delta, steps], epi, threads, shared, _, _) in WMMA {
        let mut consts = vec![tm, tn, tk, delta, steps];
        consts.extend(epi);
        consts.extend([threads, shared]);
        entries.push(Entry { name, frame: 0, consts });
    }
    for (name, [tn, tm, tk, a, b], epi, threads, shared, _, _) in TENSOR {
        let mut consts = vec![tn, tm, tk, a, b];
        consts.extend(epi);
        consts.extend([threads, shared]);
        entries.push(Entry { name, frame: 1, consts });
    }
    entries.push(Entry { name: "splitk", frame: 2, consts: vec![] });
    entries.push(Entry { name: "gemv", frame: 3, consts: vec![1] });
    entries.push(Entry { name: "gemv128", frame: 3, consts: vec![0] });
    for (frame, name) in [
        "rms_norm", "add_rms_norm", "rms_norm_upstream", "add_rms_norm_upstream", "qk_norm", "rope", "kv_store", "silu",
        "decode_partial", "decode_merge", "metadata", "extend", "embedding", "cast", "argmax", "gdn_convolution",
        "gdn_recurrence", "gdn_norm", "gdn_mtp", "rope_mtp", "rope_packed", "sigmoid_gate", "kv_store_fp8",
        "fp8_quant", "fp8_gemv", "paged_attention", "attention_merge", "float8", "logits_cast", "kv_divide", "fp4_quant", "fp4_silu_quant", "mtp_input",
    ].into_iter().chain(PREFILL.map(|p| p.0)).enumerate() {
        entries.push(Entry { name, frame: 4 + frame as u32, consts: if frame < 2 {vec![1,128,0]} else {vec![]} });
    }
    let hybrid_stages = schema.map(|(s, source)| hybrid::stages(s, source, &mut frames, &mut entries)).unwrap_or_default();
    // The library's candidate table: every WMMA entry and the ten candidate tensor entries.
    let mut select = selector();
    let mut candidates = 0;
    for (index, e) in entries.iter().enumerate() {
        let (tm, tn, threads, ordinal) = match e.frame {
            0 => (e.consts[0], e.consts[1], e.consts[13], WMMA[index].5),
            1 if TENSOR[index - 4].6 == 1 => {
                let t = &TENSOR[index - 4];
                (t.1[1], t.1[0], t.3, t.5)
            }
            _ => continue,
        };
        select.push(index as u32);
        for c in [ordinal, tm, tn, threads] {
            select.extend([c as u64 as u32, (c as u64 >> 32) as u32]);
        }
        candidates += 1;
    }
    select[3] = candidates;
    words_of("gemm_bf16", &mut select);
    select[1] = "gemm_bf16".len() as u32;
    select[0] = select.len() as u32;
    let mut out: Vec<u32> = vec![0x5253_4f4d, 0x3130_5043, frames.len() as u32, entries.len() as u32, 1, 0, 0];
    for f in &frames {
        out.extend(f.words());
    }
    out[5] = out.len() as u32;
    for e in &entries {
        let at = out.len();
        out.extend([0, e.name.len() as u32, e.frame, e.consts.len() as u32]);
        for c in &e.consts {
            out.extend([*c as u64 as u32, (*c as u64 >> 32) as u32]);
        }
        words_of(e.name, &mut out);
        out[at] = (out.len() - at) as u32;
    }
    out[6] = out.len() as u32;
    out.extend(select);
    let index = |name: &str| entries.iter().position(|e| e.name == name).unwrap() as i64;
    let mut stages = stages(&index);
    let ports = hybrid_stages.iter().map(|s| (s.name.clone(), s.ports.clone())).collect();
    stages.extend(hybrid_stages);
    if let Some((s, source)) = schema { stages.extend(hybrid::verification(s, source, &index)); }
    out.push(stages.len() as u32);
    stages.iter().for_each(|s| out.extend(s.words()));
    (out.iter().flat_map(|w| w.to_le_bytes()).collect(), ports)
}
