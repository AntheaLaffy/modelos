// SPDX-License-Identifier: MIT
//! Host inspection of the common Image and its model-owned opaque metadata.
#[path = "support/hybrid_input.rs"]
mod hybrid_input;
use hybrid_input::source_input::InputHeader;
use modelos_models::qwen3_5::image::Schema;
#[test]
#[ignore = "set MODELOS_HYBRID_PREVIEW to a source plan's small metadata directory"]
fn deployed_schema_checks_every_view_layer_and_mtp_record() {
    let (page, directory, data) = hybrid_input::input();
    let bytes = u64::from_le_bytes(page[16..24].try_into().unwrap());
    let h = InputHeader::parse(&page, bytes).unwrap();
    let d = h.bind(&directory).unwrap();
    let s = Schema::parse(&data, d).unwrap();
    assert!(s.count() > 0);
    assert!(s.mtp().count() > 0);
    assert_eq!(u32::from_le_bytes(data[8..12].try_into().unwrap()), 4);
    assert_eq!(&data[76..88], &[0; 12]);
    let mut old = data.clone();
    old[8..12].copy_from_slice(&3u32.to_le_bytes());
    assert!(Schema::parse(&old, d).is_err());
    for i in 0..s.count() {
        let view = s.view(i).unwrap();
        let t = d.tensor(i);
        assert_eq!((view.offset, view.bytes), (t.offset, t.bytes));
    }
    assert!(Schema::parse(&data[..data.len() - 1], d).is_err());
    println!(
        "original model schema views={} layers={} mtp_projections={} differences=0; metadata only",
        s.count(),
        s.facts().layers,
        s.mtp().count()
    );
}
