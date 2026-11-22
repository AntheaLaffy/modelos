// SPDX-License-Identifier: MIT
//! CPU admission only. No real NVMe/GPT DMA, firmware boot or GPU execution.
use modelos_core::image::{checksum::Crc32, gpt::Header};
fn crc(b: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(b);
    c.value()
}
fn w32(b: &mut [u8], n: usize, x: u32) {
    b[n..n + 4].copy_from_slice(&x.to_le_bytes());
}
fn w64(b: &mut [u8], n: usize, x: u64) {
    b[n..n + 8].copy_from_slice(&x.to_le_bytes());
}
fn update(h: &mut [u8], e: &[u8]) {
    w32(h, 88, crc(e));
    w32(h, 16, 0);
    w32(h, 16, crc(&h[..92]));
}
fn fixture(count: usize, stride: usize) -> (Vec<u8>, Vec<u8>) {
    let mut h = vec![0; 512];
    let mut e = vec![0; count * stride];
    h[..8].copy_from_slice(b"EFI PART");
    w32(&mut h, 8, 0x10000);
    w32(&mut h, 12, 92);
    w64(&mut h, 24, 1);
    w64(&mut h, 32, 32767);
    w64(&mut h, 40, 2048);
    w64(&mut h, 48, 30719);
    h[56] = 1;
    w64(&mut h, 72, 2);
    w32(&mut h, 80, count as u32);
    w32(&mut h, 84, stride as u32);
    e[..16].copy_from_slice(&[
        0xb5, 0xd9, 0xf9, 0xc8, 0x23, 0x13, 0x19, 0x4b, 0xa3, 0xa8, 0x4d, 0x4f, 0x53, 0x49, 0x4d,
        0x47,
    ]);
    e[16] = 2;
    w64(&mut e, 32, 4096);
    w64(&mut e, 40, 8191);
    update(&mut h, &e);
    (h, e)
}
#[test]
fn declared_dynamic_table_selects_one_original_extent_and_keeps_metadata_reads_bounded() {
    let (h, e) = fixture(137, 256);
    let h = Header::parse(&h, 16 << 20, 512).unwrap();
    assert_eq!(h.entry_bytes(), 35072);
    assert_eq!(h.entry_read().bytes, 35328);
    let p = h.image(&e).unwrap();
    assert_eq!((p.range().address, p.range().bytes), (2 << 20, 2 << 20));
    assert_eq!((p.extent().logical, p.extent().physical), (0, 2 << 20));
    assert_eq!(p.translate(512, 512), Ok((2 << 20) + 512));
    assert_eq!(
        p.translate(2 << 20, 1),
        Err(modelos_core::image::Error::Invalid)
    );
    assert_eq!(
        p.translate(u64::MAX, 2),
        Err(modelos_core::image::Error::Invalid)
    );
}
#[test]
fn corrupt_header_array_or_namespace_geometry_never_admits_a_partition() {
    let (h, e) = fixture(128, 128);
    let mut bad = h.clone();
    bad[40] ^= 1;
    assert!(Header::parse(&bad, 16 << 20, 512).is_err());
    let mut e = e.clone();
    e[200] ^= 1;
    assert!(Header::parse(&h, 16 << 20, 512).unwrap().image(&e).is_err());
    assert!(Header::parse(&h, (16 << 20) - 512, 512).is_err());
    assert!(Header::parse(&h, 16 << 20, 4096).is_err());
    assert!(Header::parse(&h[..91], 16 << 20, 512).is_err());
}
#[test]
fn overlap_duplicate_type_guid_and_missing_image_are_refused() {
    for mode in 0..4 {
        let (mut h, mut e) = fixture(128, 128);
        if mode < 3 {
            let original = e[..128].to_vec();
            e[128..256].copy_from_slice(&original);
            if mode == 0 {
                e[128] = 3;
                e[144] = 3;
            }
            if mode == 1 {
                w64(&mut e, 160, 9000);
                w64(&mut e, 168, 10000);
                e[144] = 3;
            }
            if mode == 2 {
                w64(&mut e, 160, 9000);
                w64(&mut e, 168, 10000);
                e[128] = 3;
            }
        } else {
            e[..16].fill(0);
        }
        update(&mut h, &e);
        assert!(
            Header::parse(&h, 16 << 20, 512).unwrap().image(&e).is_err(),
            "mode {mode}"
        );
    }
}
#[test]
fn incremental_payload_checksum_covers_only_original_logical_bytes() {
    let mut c = Crc32::new();
    c.update(b"1234");
    let first = c.value();
    c.update(b"56789");
    assert_ne!(first, c.value());
    assert_eq!(c.value(), 0xcbf43926);
}
