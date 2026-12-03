// SPDX-License-Identifier: MIT
extern crate std;
use super::*;
use std::vec::Vec;

fn wide(out: &mut Vec<u32>, value: i64) {
    out.push(value as u64 as u32);
    out.push(((value as u64) >> 32) as u32);
}

fn name(out: &mut Vec<u32>, text: &[u8]) {
    let mut padded = text.to_vec();
    padded.resize(text.len().div_ceil(4) * 4, 0);
    out.extend(padded.chunks(4).map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap())));
}

/// A frame of two arguments, one entry constant and one frame constant.
/// Registers: 0 and 1 are the arguments, 2 the entry constant, 3 the frame
/// constant, 4 is `a + own`, 5 is `ceil(b / constant)`.
fn frame() -> Vec<u32> {
    let program: [[u32; 5]; 2] = [[0, 4, 0, 2, 0], [3, 5, 1, 3, 0]];
    let fields: [[u32; 3]; 2] = [[0, 4, 4], [4, 0x101, 0]];
    let mut out = std::vec![0, 16, 2, 1, 1, 2, 2, 1, 1, 5, 9, 9, 3, 9, 9, 2, 4, u32::MAX];
    wide(&mut out, 4);
    out.extend(program.as_flattened());
    out.extend(fields.as_flattened());
    out.extend([0, 8]);
    out.push(3);
    out[0] = out.len() as u32;
    out
}

fn entry(text: &[u8], frame: u32, constants: &[i64]) -> Vec<u32> {
    let mut out = std::vec![0, text.len() as u32, frame, constants.len() as u32];
    constants.iter().for_each(|value| wide(&mut out, *value));
    name(&mut out, text);
    out[0] = out.len() as u32;
    out
}

/// Candidates cost `own` plus `ceil(n / splits)`; splits above the core count are skipped.
/// Registers: 0 is `n`, 1 the cores, 2 the splits, 3 the candidate cost, 4 the limit.
fn selector(text: &[u8], candidates: &[(u32, i64)]) -> Vec<u32> {
    let program: [[u32; 5]; 3] = [[3, 5, 0, 2, 0], [0, 5, 5, 3, 0], [12, 8, 1, 2, 0]];
    let mut out = std::vec![0, text.len() as u32, 1, candidates.len() as u32, 1, 3, 1, 4, 8, 5, 10, 11, 12, 1];
    wide(&mut out, 4);
    out.extend(program.as_flattened());
    out.push(4);
    for (index, cost) in candidates {
        out.push(*index);
        wide(&mut out, *cost);
    }
    name(&mut out, text);
    out[0] = out.len() as u32;
    out
}

/// A stage of inputs a and b and one operand. Registers: 0 and 1 are the
/// inputs, 2 the operand, 3 the constant 0 and 4 the constant 1. It runs the
/// first entry on (a, b) and the operand, copies b bytes from the operand to
/// itself and runs a launch whose condition is false.
fn stage() -> Vec<u32> {
    let mut out = std::vec![0, 2, 2, 1, 2, 0, 3];
    [0, 1].iter().for_each(|value| wide(&mut out, *value));
    out.extend([12, 0, 4, 3, 0, 2, 1, 0, 0, 1, 2, 0]);
    out.extend([12, 2, 4, 0, 0, 1, 2, 0, 1, 2, 2, 0]);
    out.extend([12, 0, 3, 3, 0, 2, 1, 0, 0, 1, 2, 0]);
    for input in [b"a", b"b"] {
        out.push(1);
        name(&mut out, input);
    }
    name(&mut out, b"go");
    out[0] = out.len() as u32;
    out
}

fn record() -> Vec<u8> {
    let entries = [entry(b"first", 0, &[10]), entry(b"second", 0, &[1])];
    let frames = frame();
    let selectors = selector(b"pick", &[(7, 10), (9, 3)]);
    let stages = stage();
    let entries_at = 7 + frames.len();
    let selectors_at = entries_at + entries.iter().map(Vec::len).sum::<usize>();
    let mut words = std::vec![0, 0, 1, 2, 1, entries_at as u32, selectors_at as u32];
    words.extend(&frames);
    entries.iter().for_each(|item| words.extend(item));
    words.extend(&selectors);
    words.push(1);
    words.extend(&stages);
    let mut bytes = b"MOSRCP01".to_vec();
    bytes.extend(words[2..].iter().flat_map(|word| word.to_le_bytes()));
    bytes
}

#[test]
fn a_record_needs_the_magic_whole_words_and_a_header() {
    let good = record();
    assert!(Recipe::parse(&good).is_ok());
    let mut wrong = good.clone();
    wrong[0] = b'X';
    assert!(matches!(Recipe::parse(&wrong), Err(Error::Invalid)));
    assert!(matches!(Recipe::parse(&good[..good.len() - 1]), Err(Error::Invalid)));
    assert!(matches!(Recipe::parse(&good[..24]), Err(Error::Invalid)));
    let words: Vec<_> = good.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let (e, s) = (words[5] as usize, words[6] as usize);
    let stage = s + words[s] as usize + 1;
    let launch = stage + 7 + 2*words[stage + 4] as usize + 5*words[stage + 5] as usize;
    for (at, value) in [(5, u32::MAX), (7, 0), (7 + 5, u32::MAX), (e, 0), (e + 1, u32::MAX),
        (s + 3, u32::MAX), (s + 13, u32::MAX), (stage, 6), (launch, 7), (launch + 7, u32::MAX),
        (launch + 11, u32::MAX), (stage + 7 + 4 + 36, u32::MAX)] {
        let mut malformed = good.clone();
        malformed[at*4..at*4 + 4].copy_from_slice(&value.to_le_bytes());
        assert!(matches!(Recipe::parse(&malformed), Err(Error::Invalid)), "word {at}");
    }
    for end in (28..good.len()).step_by(4) {
        if end != (stage - 1)*4 { assert!(Recipe::parse(&good[..end]).is_err(), "length {end}"); }
    }
}

#[test]
fn entries_are_found_by_name_and_listed_by_index() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    assert_eq!(recipe.entry(b"first").unwrap(), 0);
    assert_eq!(recipe.entry(b"second").unwrap(), 1);
    assert!(matches!(recipe.entry(b"third"), Err(Error::Missing)));
    assert_eq!(recipe.entry_name(1).unwrap(), b"second");
    assert!(matches!(recipe.entry_name(2), Err(Error::Invalid)));
}

#[test]
fn a_launch_evaluates_the_frame_and_writes_fields_and_addresses() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    let launch = recipe.launch_frame::<MAX_PARAMETERS>(0, &[-3, 9], &[0x1122_3344_5566_7788]).unwrap();
    // a + own = -3 + 10, ceil(9 / 4) = 3; register 4 also sizes the workspace.
    assert_eq!(launch.bytes, 16);
    assert_eq!(launch.parameters[..4], 7u32.to_le_bytes());
    assert_eq!(launch.parameters[4], 0xfd);
    assert_eq!(launch.parameters[8..16], 0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!(launch.grid, [3, 0, 0]);
    assert_eq!(launch.block, [4, 0, 0]);
    assert_eq!(launch.shared, 10);
    assert_eq!(launch.workspace_bytes, 7);
    assert_eq!(launch.semaphore_bytes, 0);
    // The second entry only differs in its constant.
    assert_eq!(recipe.launch_frame::<MAX_PARAMETERS>(1, &[3, 9], &[0]).unwrap().shared, 1);
}

#[test]
fn a_launch_rejects_wrong_arguments_addresses_and_out_of_range_fields() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    assert!(matches!(recipe.launch_frame::<MAX_PARAMETERS>(0, &[1], &[0]), Err(Error::Invalid)));
    assert!(matches!(recipe.launch_frame::<MAX_PARAMETERS>(0, &[1, 2], &[]), Err(Error::Invalid)));
    assert!(matches!(recipe.launch_frame::<MAX_PARAMETERS>(2, &[1, 2], &[0]), Err(Error::Invalid)));
    // 200 does not fit the signed byte field.
    assert!(matches!(recipe.launch_frame::<MAX_PARAMETERS>(0, &[200, 9], &[0]), Err(Error::Bounds)));
}

#[test]
fn a_selector_picks_the_lowest_key_among_candidates_and_splits() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    // Two cores: splits 1 and 2 only; ceil(100 / 2) + 3 = 53 is lowest.
    assert_eq!(recipe.select(b"pick", &[100], 2).unwrap(), (9, 2));
    // Eight cores: the limit of four splits is reached.
    assert_eq!(recipe.select(b"pick", &[100], 8).unwrap(), (9, 4));
    // Ties keep the first split.
    assert_eq!(recipe.select(b"pick", &[1], 8).unwrap(), (9, 1));
}

#[test]
fn a_selector_reports_missing_names_and_wrong_argument_counts() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    assert!(matches!(recipe.select(b"other", &[1], 1), Err(Error::Missing)));
    assert!(matches!(recipe.select(b"pick", &[1, 2], 1), Err(Error::Invalid)));
}

#[test]
fn a_selector_with_every_split_skipped_is_unsupported() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    // Zero cores skips every split, including the first.
    assert!(matches!(recipe.select(b"pick", &[1], 0), Err(Error::Unsupported)));
}

#[test]
fn a_stage_runs_its_true_launches_in_order_over_inputs_and_operands() {
    let bytes = record();
    let recipe = Recipe::parse(&bytes).unwrap();
    let input = |name: &[u8]| Ok(if name == b"a" { -3 } else { 9 });
    let mut seen = std::vec![];
    recipe
        .stage(b"go", 8, input, &[0x40], &mut |step| {
            seen.push(match step {
                Step::Kernel { role, grid, .. } => (role.to_vec(), grid[0], 0, 0),
                Step::Copy { source, destination, bytes } => (std::vec![], 0, source + destination, bytes),
            });
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, [(b"first".to_vec(), 3, 0, 0), (std::vec![], 0, 0x80, 9)]);
    assert!(matches!(recipe.stage(b"none", 8, input, &[0x40], &mut |_| Ok(())), Err(Error::Missing)));
    assert!(matches!(recipe.stage(b"go", 8, input, &[], &mut |_| Ok(())), Err(Error::Invalid)));
}
