// SPDX-License-Identifier: MIT
//! Initialized Image identity and original Program banks carried by initialized model data.
//! Every returned table/string borrows that immutable Image through retirement.
use super::{
    record,
    graphs::{Abi, Graphs, Workspace},
    tensors::{self, Source, Tensors},
};
use core::{
    ffi::{c_char, c_void},
    mem::size_of,
    ptr, slice,
};
const ROOT_BYTES: usize = 112;
const LOCATOR_BYTES: usize = 32;
#[repr(C)]
#[derive(Clone, Copy)]
struct Root {
    magic: [u8; 8],
    version: u32,
    header_bytes: u32,
    payload_bytes: u64,
    key: u64,
    context: u64,
    vocab: u32,
    name: u32,
    program_bytes: u64,
    bank_count: u32,
    map_count: u32,
    banks: u32,
    maps: u32,
    data: u32,
    controls: u32,
    graphs: u32,
    state: u32,
    text: u32,
    prompt: u32,
    catalog: u32,
    live: u32,
    experts: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Locator {
    magic: [u8; 8],
    offset: u64,
    bytes: u64,
    version: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProgramBank {
    source: u64,
    bytes: u64,
    first: u32,
    count: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Alias {
    pub bank: u32,
    pub reserved: u32,
    pub va: u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ProgramSource {
    bytes: u64,
    banks: *const ProgramBank,
    aliases: *const Alias,
    count: u32,
    maps: u32,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OwnerBinding {
    source: ProgramSource,
    controls: Source,
    owner_bytes: u64,
    banks_offset: u64,
    maps_offset: u64,
    control_banks_offset: u64,
    control_maps_offset: u64,
    graphs: Workspace,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Description {
    pub name: *const c_char,
    pub context: u64,
    pub vocab: u32,
    pub key: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct TextSource {
    pub offset: u64,
    pub bytes: u64,
}
/// Checked metadata is independent of transport, allocation and GPU visibility.
/// Instance publication still requires its initialization and Program fences.
pub struct Directory<'a> {
    root: Root,
    directory: &'a [u8],
    name: &'a [u8],
    pub tensors: Tensors<'a>,
    controls: Tensors<'a>,
    pub graphs: Graphs<'a>,
    text: TextSource,
    prompt: TextSource,
    state: TextSource,
    catalog: TextSource,
    live: TextSource,
    experts: TextSource,
}
fn align(n: u64, a: u64) -> Result<u64, i32> {
    if !a.is_power_of_two() {
        return Err(-22);
    }
    n.checked_add(a - 1).map(|n| n & !(a - 1)).ok_or(-22)
}
impl<'a> Directory<'a> {
    pub fn parse(input: &'a [u8]) -> Result<Self, i32> {
        let locator_at = input.len().checked_sub(LOCATOR_BYTES).ok_or(-22)?;
        let loc: Locator = record(input, locator_at)?;
        if loc.magic != *b"MOSFLEND"
            || loc.version != 1
            || loc.reserved != 0
            || loc.offset > locator_at as u64
            || loc.bytes > locator_at as u64 - loc.offset
            || loc.bytes < ROOT_BYTES as u64
            || loc.offset & 7 != 0
            || input.len() & 511 != 0
        {
            return Err(-22);
        }
        let directory = &input[loc.offset as usize..(loc.offset + loc.bytes) as usize];
        let padding = &input[(loc.offset + loc.bytes) as usize..locator_at];
        if padding.len() >= 512 || padding.iter().any(|&b| b != 0) {
            return Err(-22);
        }
        let r: Root = record(directory, 0)?;
        let maps = u64::from(r.banks) + u64::from(r.bank_count) * size_of::<ProgramBank>() as u64;
        let data = u64::from(r.maps) + u64::from(r.map_count) * size_of::<Alias>() as u64;
        if r.magic != *b"MOSFLS01"
            || r.version != 11
            || r.reserved != 0
            || r.header_bytes != ROOT_BYTES as u32
            || r.payload_bytes == 0
            || align(r.payload_bytes, 8)? != loc.offset
            || r.key == 0
            || !(2..=u32::MAX as u64).contains(&r.context)
            || r.vocab == 0
            || r.program_bytes == 0
            || r.bank_count == 0
            || r.map_count == 0
            || r.banks != ROOT_BYTES as u32
            || u64::from(r.maps) != maps
            || u64::from(r.data) != data
        {
            return Err(-22);
        }
        let tensors = Tensors::parse(directory, r.data, input.len() as u64, r.payload_bytes)?;
        if u64::from(r.controls) != tensors.end() {
            return Err(-22);
        }
        let controls = Tensors::parse(directory, r.controls, input.len() as u64, r.payload_bytes)?;
        if u64::from(r.graphs) != controls.end() || controls.pack_bytes() != tensors.pack_bytes() {
            return Err(-22);
        }
        tensors.disjoint(&controls)?;
        let graphs = Graphs::parse(directory, r.graphs)?;
        let mut metadata_end = graphs.end();
        // Image owns the opaque immutable extent; Memory owns its state ABI.
        let state = if r.state == 0 {
            TextSource::default()
        } else {
            if u64::from(r.state) != metadata_end { return Err(-22); }
            let state: TextSource = record(directory, r.state as usize)?;
            if state.bytes == 0 || state.offset & 7 != 0
                || state.offset > r.payload_bytes || state.bytes > r.payload_bytes - state.offset
            { return Err(-22); }
            metadata_end = metadata_end.checked_add(size_of::<TextSource>() as u64).ok_or(-22)?;
            state
        };
        let text = if r.text == 0 {
            TextSource::default()
        } else {
            if u64::from(r.text) != metadata_end { return Err(-22); }
            let text: TextSource = record(directory, r.text as usize)?;
            if text.bytes == 0
                || text.offset > r.payload_bytes
                || text.bytes > r.payload_bytes - text.offset
            {
                return Err(-22);
            }
            metadata_end = metadata_end.checked_add(size_of::<TextSource>() as u64).ok_or(-22)?;
            text
        };
        let prompt = if r.prompt == 0 {
            TextSource::default()
        } else {
            if u64::from(r.prompt) != metadata_end { return Err(-22); }
            let prompt: TextSource = record(directory, r.prompt as usize)?;
            if prompt.bytes == 0 || prompt.offset & 7 != 0
                || prompt.offset > r.payload_bytes || prompt.bytes > r.payload_bytes-prompt.offset
            { return Err(-22); }
            metadata_end=metadata_end.checked_add(size_of::<TextSource>() as u64).ok_or(-22)?;
            prompt
        };
        let catalog = if r.catalog == 0 {
            TextSource::default()
        } else {
            if u64::from(r.catalog) != metadata_end { return Err(-22); }
            let catalog: TextSource = record(directory, r.catalog as usize)?;
            if catalog.bytes == 0 || catalog.offset & 7 != 0
                || catalog.offset > r.payload_bytes || catalog.bytes > r.payload_bytes-catalog.offset
            { return Err(-22); }
            metadata_end=metadata_end.checked_add(size_of::<TextSource>() as u64).ok_or(-22)?;
            catalog
        };
        let live_end=if r.experts==0 {r.name} else {r.experts};
        let live = if r.live == 0 {TextSource::default()} else {
            if u64::from(r.live)!=metadata_end || r.live&7!=0 || live_end<=r.live {return Err(-22);}
            metadata_end=u64::from(live_end);
            TextSource{offset:loc.offset.checked_add(u64::from(r.live)).ok_or(-22)?,bytes:u64::from(live_end-r.live)}
        };
        let experts = if r.experts==0 {TextSource::default()} else {
            if u64::from(r.experts)!=metadata_end || r.experts&7!=0 || r.name<=r.experts {return Err(-22);}
            metadata_end=u64::from(r.name);
            TextSource{offset:loc.offset.checked_add(u64::from(r.experts)).ok_or(-22)?,bytes:u64::from(r.name-r.experts)}
        };
        if u64::from(r.name) != metadata_end { return Err(-22); }
        let strings = directory.get(r.name as usize..).ok_or(-22)?;
        let end = strings.iter().position(|&b| b == 0).ok_or(-22)?;
        if end == 0 || end + 1 != strings.len() {
            return Err(-22);
        }
        let image = Self {
            root: r,
            directory,
            name: &strings[..end],
            tensors,
            controls,
            graphs,
            text,
            prompt,
            state,
            catalog,
            live,
            experts,
        };
        let mut cursor = 0u64;
        let mut alias_cursor = 0u32;
        for n in 0..r.bank_count {
            let bank = image.bank(n)?;
            if bank.source != cursor
                || bank.bytes == 0
                || bank.bytes & 4095 != 0
                || bank.first != alias_cursor
                || bank.count == 0
                || bank.count > r.map_count - alias_cursor
            {
                return Err(-22);
            }
            cursor = cursor.checked_add(bank.bytes).ok_or(-22)?;
            for i in bank.first..bank.first + bank.count {
                let alias = image.alias(i)?;
                if alias.bank != n
                    || alias.reserved != 0
                    || alias.va == 0
                    || alias.va & 4095 != 0
                    || alias.va >= (1u64 << 47)
                    || bank.bytes > (1u64 << 47) - alias.va
                {
                    return Err(-22);
                }
                for j in 0..i {
                    let other = image.alias(j)?;
                    let other_bank = image.bank(other.bank)?;
                    if alias.va < other.va + other_bank.bytes && other.va < alias.va + bank.bytes {
                        return Err(-22);
                    }
                }
            }
            alias_cursor += bank.count;
        }
        if cursor != r.program_bytes || alias_cursor != r.map_count {
            return Err(-22);
        }
        for group in [&image.tensors, &image.controls] {
            for n in 0..group.maps() {
                let alias = group.alias(n)?;
                let bank = group.bank(alias.bank)?;
                for i in 0..r.map_count {
                    let program = image.alias(i)?;
                    let program_bank = image.bank(program.bank)?;
                    if alias.va < program.va + program_bank.bytes
                        && program.va < alias.va + bank.bytes
                    {
                        return Err(-22);
                    }
                }
            }
        }
        Ok(image)
    }
    fn bank(&self, index: u32) -> Result<ProgramBank, i32> {
        if index >= self.root.bank_count {
            return Err(-22);
        }
        record(
            self.directory,
            self.root.banks as usize + index as usize * size_of::<ProgramBank>(),
        )
    }
    fn alias(&self, index: u32) -> Result<Alias, i32> {
        if index >= self.root.map_count {
            return Err(-22);
        }
        record(
            self.directory,
            self.root.maps as usize + index as usize * size_of::<Alias>(),
        )
    }
    fn description(&self) -> Description {
        Description {
            name: self.name.as_ptr().cast(),
            context: self.root.context,
            vocab: self.root.vocab,
            key: self.root.key,
        }
    }
    fn owner(&self, prefix: u64, bank_stride: u32, map_stride: u32, abi: Abi) -> Result<OwnerBinding, i32> {
        if bank_stride == 0
            || map_stride == 0
            || bank_stride & 7 != 0
            || map_stride & 7 != 0
            || self.directory.as_ptr() as usize & 7 != 0
        {
            return Err(-22);
        }
        let banks_offset = align(prefix, 8)?;
        let banks_bytes = u64::from(self.root.bank_count)
            .checked_mul(u64::from(bank_stride))
            .ok_or(-22)?;
        let maps_offset = banks_offset.checked_add(banks_bytes).ok_or(-22)?;
        let maps_bytes = u64::from(self.root.map_count)
            .checked_mul(u64::from(map_stride))
            .ok_or(-22)?;
        let control = tensors::workspace(
            self.controls.source()?,
            maps_offset.checked_add(maps_bytes).ok_or(-22)?,
            bank_stride,
            map_stride,
        )?;
        let graphs = self.graphs.workspace(control.bytes, abi)?;
        Ok(OwnerBinding {
            source: ProgramSource {
                bytes: self.root.program_bytes,
                banks: self.directory[self.root.banks as usize..].as_ptr().cast(),
                aliases: self.directory[self.root.maps as usize..].as_ptr().cast(),
                count: self.root.bank_count,
                maps: self.root.map_count,
            },
            controls: control.source,
            owner_bytes: graphs.end,
            banks_offset,
            maps_offset,
            control_banks_offset: control.banks_offset,
            control_maps_offset: control.maps_offset,
            graphs,
        })
    }
}
unsafe fn input<'a>(raw: *const c_void, bytes: u64) -> Result<Directory<'a>, i32> {
    if raw.is_null() || bytes > isize::MAX as u64 {
        return Err(-22);
    }
    Directory::parse(slice::from_raw_parts(raw.cast(), bytes as usize))
}
/// # Safety
/// Input is readable immutable RAM, retained through every borrower. Output
/// names a disjoint writable ABI record; failure leaves it unchanged.
#[no_mangle]
pub unsafe extern "C" fn mos_image_directory_describe(
    raw: *const c_void,
    bytes: u64,
    context_capacity: u64,
    vocab: u32,
    out: *mut Description,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    match input(raw, bytes) {
        Ok(image) => {
            if image.root.context > context_capacity || image.root.vocab != vocab {
                return -95;
            }
            ptr::write(out, image.description());
            0
        }
        Err(e) => e,
    }
}
/// # Safety
/// The original immutable input remains readable through the text consumer.
#[no_mangle]
pub unsafe extern "C" fn mos_image_directory_text(
    raw: *const c_void,
    bytes: u64,
    out: *mut TextSource,
) -> i32 {
    if out.is_null() {
        return -22;
    }
    match input(raw, bytes) {
        Ok(image) => {
            out.write(image.text);
            0
        }
        Err(e) => e,
    }
}
/// # Safety
/// Input remains immutable and readable through the Memory schema borrower.
/// Image validates only this extent; the Memory module admits its contents.
#[no_mangle]
pub unsafe extern "C" fn mos_image_directory_state(
    raw: *const c_void, bytes: u64, out: *mut TextSource,
) -> i32 {
    if out.is_null() { return -22; }
    match input(raw, bytes) {
        Ok(image) => { out.write(image.state); 0 }
        Err(e) => e,
    }
}
/// # Safety
/// Same immutable borrowed input contract as describe. prefix and strides
/// describe the caller's actual owner ABI, not model-selected object sizes.
/// No allocation occurs here; output is published only after complete checks.
#[no_mangle]
pub unsafe extern "C" fn mos_image_owner_layout(
    raw: *const c_void,
    bytes: u64,
    prefix: u64,
    bank_stride: u32,
    map_stride: u32,
    abi: *const Abi,
    out: *mut OwnerBinding,
) -> i32 {
    if out.is_null() || abi.is_null() {
        return -22;
    }
    match input(raw, bytes).and_then(|image| image.owner(prefix, bank_stride, map_stride, *abi)) {
        Ok(binding) => {
            out.write(binding);
            0
        }
        Err(e) => e,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disk_and_borrowed_program_abi_sizes_are_explicit() {
        assert_eq!(size_of::<Root>(), ROOT_BYTES);
        assert_eq!(size_of::<Locator>(), LOCATOR_BYTES);
        assert_eq!(size_of::<ProgramBank>(), 24);
        assert_eq!(size_of::<Alias>(), 16);
        assert_eq!(size_of::<ProgramSource>(), 32);
        assert_eq!(size_of::<OwnerBinding>(), 192);
        assert_eq!(size_of::<Description>(), 32);
        assert_eq!(size_of::<TextSource>(), 16);
    }
    #[test]
    fn truncated_and_overflowing_directory_ranges_are_rejected() {
        assert!(Directory::parse(&[0; 31]).is_err());
        assert_eq!(align(u64::MAX, 8), Err(-22));
        let mut raw = [0u8; 512];
        let locator = Locator {
            magic: *b"MOSFLEND",
            offset: u64::MAX,
            bytes: 96,
            version: 1,
            reserved: 0,
        };
        unsafe {
            ptr::write_unaligned(raw[480..].as_mut_ptr().cast(), locator);
        }
        assert!(Directory::parse(&raw).is_err());
    }
}

/// # Safety
/// The immutable Image input outlives its architecture catalogue borrower.
#[no_mangle]
pub unsafe extern "C" fn mos_image_directory_prompt(
    raw:*const c_void, bytes:u64, out:*mut TextSource,
)->i32 {
    if out.is_null() {return -22;}
    match input(raw,bytes) {Ok(image)=>{out.write(image.prompt);0},Err(e)=>e}
}


/// # Safety
/// Input remains immutable and readable through its source-catalogue borrower.
/// Image admits the opaque extent; the source catalogue reader owns its ABI.
#[no_mangle]
pub unsafe extern "C" fn mos_image_directory_catalog(
    raw:*const c_void, bytes:u64, out:*mut TextSource,
)->i32 {
    if out.is_null() {return -22;}
    match input(raw,bytes) {Ok(image)=>{out.write(image.catalog);0},Err(e)=>e}
}

/// # Safety
/// The opaque live-role bytes borrow this immutable Image through retirement.
#[no_mangle]
pub unsafe extern "C" fn mos_image_directory_live(
    raw:*const c_void, bytes:u64, out:*mut TextSource,
)->i32 {
    if out.is_null() {return -22;}
    match input(raw,bytes) {Ok(image)=>{out.write(image.live);0},Err(e)=>e}
}

/// # Safety
/// The model owns this opaque Expert schema through its final reader fence.
#[no_mangle]
pub unsafe extern "C" fn mos_image_directory_experts(raw:*const c_void,bytes:u64,out:*mut TextSource)->i32 {
    if out.is_null() {return -22;}
    match input(raw,bytes) {Ok(image)=>{out.write(image.experts);0},Err(e)=>e}
}
