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

#[test]
fn serving_growth_preserves_live_decoders_and_exposes_the_entire_cohort_demand() {
    let _guard=SERIAL.lock().unwrap_or_else(|e|e.into_inner());
    {
        let mut requests=REQUESTS.lock().unwrap();
        assert!(requests.iter().all(Option::is_none));
        requests.clear();
    }
    bind(&input("same"),1,32);
    let bound=tokenizer(1).unwrap();
    let body=serde_json::to_vec(&serde_json::json!({
        "text": std::iter::repeat_n("same",128).collect::<Vec<_>>().join(" "),
        "stream":true,"sampling_params":{"max_new_tokens":128}
    })).unwrap();
    let mut wires=Vec::new();
    let mut demand=0;
    for index in 0..169 {
        if index==32 {
            // This is the physical run's missing edge: without the serving
            // owner's reservation no further body can enter encoded Adopt.
            assert_eq!(mos_text_http_available(),0);
            assert_eq!(mos_text_http_reserve(289),0);
            assert_eq!(mos_text_http_available(),257);
            let requests=REQUESTS.lock().unwrap();
            assert!(requests[..32].iter().all(|r|r.as_ref().is_some_and(|r|std::ptr::eq(r.tokenizer,bound))));
        }
        let mut wire=vec![0u32;256];
        let bytes=unsafe{mos_text_http_prepare(body.as_ptr(),body.len(),wire.as_mut_ptr().cast(),wire.len()*4,1)};
        assert!(bytes>0);
        assert_eq!(unsafe{mos_text_http_adopt(wire.as_mut_ptr().cast(),bytes as usize,1)},bytes);
        assert_eq!(wire[4],index+1);
        assert_eq!((wire[5],wire[6]),(128,128));
        demand+=wire[5]+wire[6];
        wires.push(wire);
    }
    assert_eq!(demand,43264);
    assert_eq!(mos_text_http_available(),289-169);
    assert_eq!(mos_text_http_reserve(32),0); // Never shrink another owner's IDs.
    assert_eq!(mos_text_http_reserve(0),-7);
    assert_eq!(mos_text_http_reserve(usize::MAX),-7);
    assert_eq!(mos_text_http_available(),289-169);
    // Old slots decode through their exact retained tokenizer after growth.
    let mut output=[0u8;1024];
    for index in [0,128,168] {
        assert!(unsafe{mos_text_http_event(wires[index][4],16,1,1,output.as_mut_ptr(),output.len())}>0);
    }
    for wire in wires {mos_text_http_drop(wire[4]);}
    assert_eq!(mos_text_http_available(),289);
}

#[test]
fn cumulative_frames_report_actual_size_and_retries_keep_one_publication() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    bind(&input("same"), 1, 4);
    assert_eq!(mos_text_reset(0, 1), 0);
    REQUESTS.lock().unwrap()[0].as_mut().unwrap().budget = 1148;
    let mut output = vec![0u8; 4096];
    let mut grew = false;
    for sequence in 1..=1148 {
        let mut bytes = unsafe {
            mos_text_http_event(1, 16, sequence, 1, output.as_mut_ptr(), output.len())
        };
        assert!(bytes > 0);
        if bytes as usize > output.len() {
            grew = true;
            output.resize(bytes as usize, 0);
            bytes = unsafe {
                mos_text_http_event(1, 18, sequence, 1, output.as_mut_ptr(), output.len())
            };
            // Retry after a physical allocation refusal also names the same
            // engine sequence; even the token op must not append it twice.
            assert_eq!(unsafe {
                mos_text_http_event(1, 16, sequence, 1, output.as_mut_ptr(), output.len())
            }, bytes);
        }
        let row: serde_json::Value =
            serde_json::from_slice(&output[6..bytes as usize - 2]).unwrap();
        assert_eq!(row["meta_info"]["completion_tokens"], sequence);
        assert_eq!(row["output_ids"].as_array().unwrap().len(), sequence as usize);
    }
    assert!(grew);
    let required = unsafe {
        mos_text_http_event(1, 17, 1148, 0, output.as_mut_ptr(), output.len())
    };
    assert!(required > 0);
    output.resize(required as usize, 0);
    let bytes = unsafe {
        mos_text_http_event(1, 19, 1148, 0, output.as_mut_ptr(), output.len())
    };
    assert_eq!(bytes, required);
    let row: serde_json::Value =
        serde_json::from_slice(&output[6..bytes as usize - 2]).unwrap();
    assert_eq!(row["meta_info"]["finish_reason"]["length"], 1148);
    assert_eq!(row["output_ids"].as_array().unwrap().len(), 1148);
    mos_text_http_drop(1);
}
