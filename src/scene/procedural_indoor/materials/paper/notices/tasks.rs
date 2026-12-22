//! One project can occupy a few columns of a shared board. Keep the slips
//! short enough to read as handwritten actions, including a mix of open and
//! completed tasks. An occasional unrelated reminder can still turn up.
use super::*;

// Preparing a small event works in a kitchen, classroom, shop or workplace.
const ACTIONS: [copy::Topic; 24] = [
    ("BOOK", "THE ROOM"),
    ("TEST", "SOUND"),
    ("ORDER", "COFFEE"),
    ("PRINT", "FOLDERS"),
    ("CHECK", "PROJECTOR"),
    ("PICK UP", "NAME TAGS"),
    ("POST", "FLYERS"),
    ("CHECK", "CHAIRS"),
    ("PLAN", "SEATING"),
    ("CALL", "SUPPLIER"),
    ("DELIVER", "POSTERS"),
    ("CLEAN", "BOARDS"),
    ("DRAFT", "PROGRAMME"),
    ("CONFIRM", "GUESTS"),
    ("SET UP", "TABLES"),
    ("RETURN", "KEYS"),
    ("CHECK", "BUDGET"),
    ("SEND", "INVITES"),
    ("SHARE", "PHOTOS"),
    ("WRITE", "INTRO"),
    ("REVIEW", "COSTS"),
    ("SET UP", "LIGHTING"),
    ("UPDATE", "WEBSITE"),
    ("PACK", "SUPPLIES"),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Task {
    pub(super) action: copy::Topic,
    pub(super) color: usize,
    pub(super) done: bool,
}

pub(super) fn assignments(seed: u64) -> impl FnMut() -> Option<Task> {
    const { assert!(pinups::MAX_POSTINGS <= ACTIONS.len()) }
    let mut r = stream(seed, u64::from_le_bytes(*b"TeamPlan"));
    let mut agenda = ACTIONS;
    let mut left = agenda.len();
    let stock = [r.random_range(0..6), r.random_range(0..6)];
    let progress = r.random_range(0.08..0.81);
    move || {
        if r.random_bool(0.16) {
            return None;
        }
        let next = r.random_range(0..left);
        left -= 1;
        agenda.swap(next, left);
        let done = r.random_bool(progress);
        Some(Task {
            action: agenda[left],
            color: if r.random_bool(0.72) {
                stock[usize::from(done)]
            } else {
                r.random_range(0..6)
            },
            done,
        })
    }
}
