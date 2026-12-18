// SPDX-License-Identifier: MIT
extern crate std;

use super::*;
use crate::engine::Sampling;
use std::{vec, vec::Vec};

fn storage() -> [Request<'static>; MAX_REQUESTS] {
    [Request { id: 0, budget: 0, sampling: Sampling::GREEDY, prompt: &[] }; MAX_REQUESTS]
}

fn body(rows: &[(u32, u32, &[u32])]) -> Vec<u32> {
    let mut words = vec![MAGIC, VERSION, 0, rows.len() as u32];
    for &(id, budget, prompt) in rows {
        words.extend([id, prompt.len() as u32, budget, 0, 1.0f32.to_bits(), 0, 0]);
        words.extend_from_slice(prompt);
    }
    words[2] = ((words.len() - HEADER_WORDS) * 4) as u32;
    words
}

#[test]
fn a_body_decodes_into_its_requests() {
    let words = body(&[(7, 8, &[1, 2, 3]), (9, 4, &[5])]);
    let mut storage = storage();
    let rows = decode(&words, None, &mut storage).unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0], Request { id: 7, budget: 8, sampling: Sampling::GREEDY, prompt: &[1, 2, 3] });
    assert_eq!(rows[1].prompt, &[5]);
}

#[test]
fn the_word_decoder_refuses_invalid_request_layouts() {
    let words = body(&[(1, 1, &[1])]);
    for (index, value) in [
        (0, 0xdead_beef), (1, VERSION - 1), (2, 4), (3, 0),
        (5, 0), (5, 4), (6, 0), (7, f32::NAN.to_bits()), (8, 0), (8, 2.0f32.to_bits()),
    ] {
        let mut bad = words.clone();
        bad[index] = value;
        assert_eq!(decode(&bad, None, &mut storage()), Err(Error::Invalid));
    }
    for end in 0..words.len() {
        assert_eq!(decode(&words[..end], None, &mut storage()), Err(Error::Invalid));
    }
    let mut trailing = words;
    trailing.push(0);
    trailing[2] += 4;
    assert_eq!(decode(&trailing, None, &mut storage()), Err(Error::Invalid));
    assert_eq!(decode(&body(&[(7, 1, &[1]), (7, 1, &[2])]), None, &mut storage()), Err(Error::Invalid));
}
