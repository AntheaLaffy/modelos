//! Binding/decoder ownership with the upstream WordLevel fixture, not model
//! arithmetic or a checkpoint qualification. Global FFI state is serialized.
use super::*;
static SERIAL: Mutex<()> = Mutex::new(());
fn input(word: &str) -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "version":"1.0", "truncation":null, "padding":null,
        "added_tokens":[], "normalizer":null,
        "pre_tokenizer":{"type":"Whitespace"},
        "post_processor":null, "decoder":null,
        "model":{"type":"WordLevel","vocab":{"<unk>":0,(word):1},"unk_token":"<unk>"}
    })).unwrap()
}
fn bind(json: &[u8], binding:usize, slots:usize) {
    let name=b"fixture";
    assert_eq!(unsafe { mos_text_init(json.as_ptr(),json.len(),slots,binding,name.as_ptr(),name.len()) },0);
}
#[test]
fn identical_owned_bytes_share_a_tokenizer_without_truncating_live_slots() {
    let _guard=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
    let mut caller=input("same");
    bind(&caller,1,4);
    let first=tokenizer(1).unwrap();
    let held=tokenizers().lock().unwrap()[0].as_ref().unwrap().clone();
    assert_ne!(held.source.as_ptr(),caller.as_ptr());
    caller.fill(0); // The FFI buffer no longer belongs to this component.
    assert_eq!(mos_text_reset(3,1),0);
    let original=input("same");
    bind(&original,2,1);
    assert!(std::ptr::eq(first,tokenizer(2).unwrap()));
    assert_eq!(held.source.as_ref(),original);
    assert!(REQUESTS.lock().unwrap()[3].is_some());
    mos_text_http_drop(4);
}
#[test]
fn a_rebind_cannot_change_an_open_requests_final_vocabulary() {
    let _guard=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
    bind(&input("before"),1,4);
    let old=tokenizer(1).unwrap();
    assert_eq!(mos_text_reset(0,1),0);
    bind(&input("after"),1,4);
    assert!(!std::ptr::eq(old,tokenizer(1).unwrap()));
    let mut output=[0u8;64];
    let count=unsafe { mos_text_step(0,1,1,output.as_mut_ptr(),output.len()) };
    assert_eq!(count,6);
    assert_eq!(&output[..count as usize],b"before");
    assert_eq!(mos_text_reset(1,1),0);
    let count=unsafe { mos_text_step(1,1,1,output.as_mut_ptr(),output.len()) };
    assert_eq!(count,5);
    assert_eq!(&output[..count as usize],b"after");
    mos_text_http_drop(1);mos_text_http_drop(2);
}
