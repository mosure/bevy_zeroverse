//! Printed event subjects and short handwritten messages for a room.
use super::{artwork::Month, IndoorLayout};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

pub(super) type Topic = (&'static str, &'static str);

// First six in each list are the original catalogue for older rooms.
const NEIGHBOURHOOD: [Topic; 10] = [
    ("COMMUNITY", "WEEKEND WALK"),
    ("MEET UP", "LUNCH CLUB"),
    ("VOLUNTEERS", "CLEAN UP DAY"),
    ("SWAP DAY", "BOOKS AND RECORDS"),
    ("OPEN AFTERNOON", "COMMUNITY GARDEN"),
    ("LOST AND FOUND", "COLLECTION HOURS"),
    ("POP UP SHOP", "MAKERS MARKET"),
    ("FUNDRAISER", "WINTER COATS"),
    ("BRING AND FIX", "REPAIR CAFE"),
    ("NEW ROUTE", "TOWN SHUTTLE"),
];

fn local(layout: IndoorLayout) -> &'static [Topic; 10] {
    use IndoorLayout::*;
    match layout {
        Classroom | LectureHall | Training | Library => &[
            ("OPEN STUDIO", "STUDY GROUP"),
            ("BOOK CLUB", "READING HOUR"),
            ("WORKSHOP", "VISITING SPEAKER"),
            ("NOTICE", "LIBRARY HOURS"),
            ("DROP IN", "WRITING CIRCLE"),
            ("SIGN UP", "FIELD TRIP"),
            ("CAMPUS NEWS", "PHOTO CONTEST"),
            ("OPEN LAB", "SCIENCE WEEK"),
            ("PEER SUPPORT", "DROP IN TUTORING"),
            ("READING LIST", "SHORT STORIES"),
        ],
        Studio | Gallery | Showroom | RehearsalRoom => &[
            ("OPEN HOUSE", "STUDIO TOUR"),
            ("IN CONCERT", "LIVE SESSION"),
            ("EXHIBITION", "ARTIST TALK"),
            ("OPEN CALL", "LOCAL ARTISTS"),
            ("WORKSHOP", "LIFE DRAWING"),
            ("LISTENING CLUB", "NEW RECORDS"),
            ("STAGE CREW", "LIGHTING CALL"),
            ("NEW WORK", "PRINT EXCHANGE"),
            ("BOOKINGS", "PORTRAIT DAY"),
            ("PANEL TALK", "SOUND AND COLOUR"),
        ],
        FitnessRoom | Gymnasium | CyclingStudio | YogaStudio | LockerRoom => &[
            ("OPEN CLASS", "GROUP FITNESS"),
            ("CLUB MEET", "TEAM PRACTICE"),
            ("SIGN UP", "MORNING CLASS"),
            ("CLUB WALK", "RIVERSIDE TRAIL"),
            ("WORKSHOP", "BIKE REPAIR"),
            ("OPEN COURT", "DOUBLES NIGHT"),
            ("TOURNAMENT", "JUNIOR LEAGUE"),
            ("WARM UP", "STRETCH CLASS"),
            ("SIGN IN", "CHARITY RUN"),
            ("STAFF CLINIC", "FIRST AID"),
        ],
        Cafe | Cafeteria | Restaurant | Kitchen | Kitchenette | GroceryStore => &[
            ("LOCAL MARKET", "FRESH PRODUCE"),
            ("TASTING", "MEET THE TEAM"),
            ("COMMUNITY", "SUPPER CLUB"),
            ("MARKET DAY", "LOCAL GROWERS"),
            ("WORKSHOP", "BREAD MAKING"),
            ("LUNCH CLUB", "SEASONAL MENU"),
            ("TODAY ONLY", "COFFEE TASTING"),
            ("PANTRY DRIVE", "CANNED GOODS"),
            ("BAKE SALE", "FRESH PASTRIES"),
            ("DROP IN", "GROWER TALK"),
        ],
        _ => &[
            ("OPEN HOUSE", "MEET THE TEAM"),
            ("TEAM FORUM", "DESIGN REVIEW"),
            ("WORKSHOP", "PROJECT GROUP"),
            ("LUNCH AND LEARN", "LIGHTING DESIGN"),
            ("DROP IN", "IT HELP DESK"),
            ("SKILLS EXCHANGE", "MEET A MENTOR"),
            ("OPEN CALL", "PROJECT PITCHES"),
            ("STUDIO VISIT", "PRINT WORKS"),
            ("SHOW AND TELL", "NEW PROTOTYPES"),
            ("IDEAS BOARD", "STAFF SURVEY"),
        ],
    }
}

pub(super) fn legacy_topic(layout: IndoorLayout, r: &mut ChaCha8Rng) -> Topic {
    let source = if r.random_bool(0.24) {
        &NEIGHBOURHOOD
    } else {
        local(layout)
    };
    source[r.random_range(0..6_usize)]
}

/// One small partial shuffle per physical board. The second stock of flyers
/// stays available even in a room devoted to a single activity.
pub(super) fn topics(layout: IndoorLayout, mut r: ChaCha8Rng) -> impl FnMut() -> Topic {
    let mut stock = [*local(layout), NEIGHBOURHOOD];
    let mut left = [10, 10];
    const { assert!(super::pinups::MAX_POSTINGS <= 20) }
    move || {
        let mut source = usize::from(r.random_bool(0.24));
        if left[source] == 0 {
            source = 1 - source;
        }
        let pick = r.random_range(0..left[source]);
        left[source] -= 1;
        stock[source].swap(pick, left[source]);
        stock[source][left[source]]
    }
}

fn pick<'a>(words: &[&'a str], r: &mut ChaCha8Rng) -> &'a str {
    words[r.random_range(0..words.len())]
}

pub(super) fn hour(r: &mut ChaCha8Rng) -> String {
    let h = r.random_range(8..=20);
    let period = if h < 12 { "AM" } else { "PM" };
    format!("{} {period}", (h - 1) % 12 + 1)
}

fn supplies(layout: IndoorLayout) -> &'static [&'static str] {
    use IndoorLayout::*;
    match layout {
        Classroom | LectureHall | Training | Library => {
            &["HANDOUTS", "THE BOOKS", "MARKERS", "FOLDERS", "NAME TAGS"]
        }
        Studio | Gallery | Showroom | RehearsalRoom => &[
            "SWATCHES",
            "PENCILS",
            "SKETCHBOOKS",
            "THE PRINTS",
            "SAMPLES",
        ],
        FitnessRoom | Gymnasium | CyclingStudio | YogaStudio | LockerRoom => {
            &["TOWELS", "WATER", "THE MATS", "CLUB PASSES", "THE BIBS"]
        }
        Cafe | Cafeteria | Restaurant | Kitchen | Kitchenette | GroceryStore => &[
            "THE MENUS",
            "APRONS",
            "LABELS",
            "CLEAN TOWELS",
            "ORDER FORMS",
        ],
        _ => &[
            "BADGES",
            "THE KEYS",
            "THE NOTES",
            "THE PLANS",
            "NAME TAGS",
            "PASSES",
        ],
    }
}

pub(super) fn reminder(
    layout: IndoorLayout,
    month: Month,
    r: &mut ChaCha8Rng,
) -> (&'static str, String) {
    match r.random_range(0..7) {
        0 => (
            pick(&["BACK AT", "HERE UNTIL", "FREE AFTER", "OUT UNTIL"], r),
            hour(r),
        ),
        1 => {
            let heading = pick(&["MEET IN", "NOW IN", "MOVED TO", "FIND US IN"], r);
            let destination = match r.random_range(0..4) {
                0 | 1 => format!(
                    "ROOM {}",
                    r.random_range(1..=3) * 100 + r.random_range(1..=29)
                ),
                2 => format!("ROOM {}", pick(&["A", "B", "C", "D", "E"], r)),
                _ => pick(&["THE LOBBY", "THE LOUNGE", "THE OFFICE"], r).into(),
            };
            (heading, destination)
        }
        2 => (
            pick(&["CALL", "ASK FOR", "CHECK WITH", "MESSAGE"], r),
            pick(
                &[
                    "MORGAN", "KIM", "JAMIE", "SAM", "ALEX", "ROWAN", "JO", "TAYLOR", "CHARLIE",
                    "ROBIN",
                ],
                r,
            )
            .into(),
        ),
        3 => (
            pick(&["BRING", "PICK UP", "REMEMBER", "COLLECT"], r),
            pick(supplies(layout), r).into(),
        ),
        4 => (
            pick(&["SIGN UP BY", "RETURN BY", "REPLY BY", "DUE ON"], r),
            month.date(r),
        ),
        5 => {
            let heading = pick(
                &[
                    "RETURN KEYS",
                    "DROP BY",
                    "CALL BACK",
                    "LEAVE COPIES",
                    "CHECK MAIL",
                ],
                r,
            );
            let when = if r.random_bool(0.46) {
                format!("BY {}", hour(r))
            } else {
                pick(
                    &[
                        "AFTER LUNCH",
                        "BEFORE NOON",
                        "THIS FRIDAY",
                        "ON MONDAY",
                        "TOMORROW AM",
                    ],
                    r,
                )
                .into()
            };
            (heading, when)
        }
        _ => (
            pick(&["MEET BY", "WAIT BY", "LEAVE IT AT"], r),
            pick(
                &[
                    "THE FRONT DESK",
                    "RECEPTION",
                    "THE LIFTS",
                    "THE STAIRS",
                    "THE ENTRANCE",
                    "THE SIGN",
                ],
                r,
            )
            .into(),
        ),
    }
}
