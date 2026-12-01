// SPDX-License-Identifier: MIT
//! The activation request queue: published Images, selection, de-duplication and operation states.
use super::loading::{Queue, Select, State};
use crate::engine::policy::schedule::Class;
use crate::Error;

fn queue() -> Queue {
    let mut queue = Queue::new();
    queue.publish(10, 100, b"first").unwrap();
    queue.publish(20, 200, b"second").unwrap();
    queue
}

#[test]
fn publishing_rejects_empty_fields_and_a_conflicting_republish_but_accepts_an_identical_one() {
    let mut queue = Queue::new();
    assert_eq!(queue.publish(0, 1, b"n"), Err(Error::Invalid));
    assert_eq!(queue.publish(1, 0, b"n"), Err(Error::Invalid));
    assert_eq!(queue.publish(1, 1, b""), Err(Error::Invalid));
    queue.publish(1, 1, b"n").unwrap();
    queue.publish(1, 1, b"n").unwrap();
    assert_eq!(queue.publish(1, 2, b"n"), Err(Error::Invalid));
    assert_eq!(queue.publish(1, 1, b"m"), Err(Error::Invalid));
}

#[test]
fn a_load_selects_the_first_image_or_the_one_with_the_key_or_name_and_refuses_an_unknown_one() {
    let mut queue = queue();
    assert_eq!(queue.load(Select::First).unwrap().source, 10);
    assert_eq!(queue.load(Select::Key(200)).unwrap().source, 20);
    assert_eq!(queue.load(Select::Name(b"second")).unwrap().source, 20);
    assert_eq!(queue.load(Select::Key(300)).err(), Some(Error::Invalid));
    assert_eq!(queue.load(Select::Name(b"third")).err(), Some(Error::Invalid));
    assert_eq!(Queue::new().load(Select::First).err(), Some(Error::Invalid));
}

#[test]
fn a_repeated_load_returns_the_pending_operation_until_it_finishes_and_then_posts_a_new_one() {
    let mut queue = queue();
    let first = queue.load(Select::First).unwrap();
    assert_eq!((first.operation, first.state, first.copy), (1, State::Queued, false));
    assert_eq!(queue.load(Select::First).unwrap().operation, 1);
    queue.begin(1).unwrap();
    assert_eq!(queue.load(Select::Key(100)).unwrap().operation, 1);
    queue.fail(1, Error::Capacity).unwrap();
    let again = queue.load(Select::First).unwrap();
    assert_eq!((again.operation, again.state), (2, State::Queued));
    assert_eq!(queue.load(Select::Key(200)).unwrap().operation, 3);
}

#[test]
fn a_copy_never_merges_with_a_load_and_carries_its_class_and_share() {
    let mut queue = queue();
    let load = queue.load(Select::First).unwrap();
    let copy = queue.copy_configured(None, Class::Batch, Some(7)).unwrap();
    assert_ne!(copy.operation, load.operation);
    assert_eq!((copy.source, copy.copy, copy.class, copy.vram_share), (10, true, Class::Batch, Some(7)));
    assert_eq!((load.class, load.vram_share), (Class::Latency, None));
    assert_eq!(queue.copy_configured(Some(20), Class::Latency, None).unwrap().source, 20);
    assert_eq!(queue.copy_configured(Some(30), Class::Latency, None).err(), Some(Error::Invalid));
    assert_eq!(Queue::new().copy_configured(None, Class::Latency, None).err(), Some(Error::Invalid));
}

#[test]
fn operations_are_looked_up_by_id_and_served_oldest_queued_first() {
    let mut queue = queue();
    assert_eq!(queue.next(), None);
    queue.load(Select::First).unwrap();
    queue.load(Select::Key(200)).unwrap();
    assert_eq!(queue.get(2).unwrap().source, 20);
    assert_eq!(queue.get(0).err(), Some(Error::Invalid));
    assert_eq!(queue.get(3).err(), Some(Error::Invalid));
    assert_eq!(queue.begin(3).err(), Some(Error::Invalid));
    assert_eq!(queue.next().unwrap().operation, 1);
    queue.begin(1).unwrap();
    assert_eq!(queue.get(1).unwrap().state, State::Loading);
    assert_eq!(queue.next().unwrap().operation, 2);
    queue.fail(2, Error::Capacity).unwrap();
    let failed = queue.get(2).unwrap();
    assert_eq!((failed.state, failed.status), (State::Failed, Error::Capacity as u32));
    assert_eq!(queue.next(), None);
}

#[test]
fn state_names_are_the_management_words() {
    let names = [State::Queued, State::Loading, State::Ready, State::Failed].map(State::name);
    assert_eq!(names, ["queued", "loading", "ready", "failed"]);
}
