//! Printed event subjects and short handwritten messages for a room.
use super::{artwork::Month, IndoorLayout};
use rand::Rng;
use rand_chacha::ChaCha8Rng;

// These are paired headings and subjects. A room may post both community and activity-specific notices.
pub(super) fn subject(layout: IndoorLayout, r: &mut ChaCha8Rng) -> (&'static str, &'static str) {
    use IndoorLayout::*;
    let local: &[(&str, &str)] = match layout {
        Classroom | LectureHall | Training | Library => &[
            ("OPEN STUDIO", "STUDY GROUP"),
            ("BOOK CLUB", "READING HOUR"),
            ("WORKSHOP", "VISITING SPEAKER"),
            ("NOTICE", "LIBRARY HOURS"),
            ("DROP IN", "WRITING CIRCLE"),
            ("SIGN UP", "FIELD TRIP"),
        ],
        Studio | Gallery | Showroom | RehearsalRoom => &[
            ("OPEN HOUSE", "STUDIO TOUR"),
            ("IN CONCERT", "LIVE SESSION"),
            ("EXHIBITION", "ARTIST TALK"),
            ("OPEN CALL", "LOCAL ARTISTS"),
            ("WORKSHOP", "LIFE DRAWING"),
            ("LISTENING CLUB", "NEW RECORDS"),
        ],
        FitnessRoom | Gymnasium | CyclingStudio | YogaStudio | LockerRoom => &[
            ("OPEN CLASS", "GROUP FITNESS"),
            ("CLUB MEET", "TEAM PRACTICE"),
            ("SIGN UP", "MORNING CLASS"),
            ("CLUB WALK", "RIVERSIDE TRAIL"),
            ("WORKSHOP", "BIKE REPAIR"),
            ("OPEN COURT", "DOUBLES NIGHT"),
        ],
        Cafe | Cafeteria | Restaurant | Kitchen | Kitchenette | GroceryStore => &[
            ("LOCAL MARKET", "FRESH PRODUCE"),
            ("TASTING", "MEET THE TEAM"),
            ("COMMUNITY", "SUPPER CLUB"),
            ("MARKET DAY", "LOCAL GROWERS"),
            ("WORKSHOP", "BREAD MAKING"),
            ("LUNCH CLUB", "SEASONAL MENU"),
        ],
        _ => &[
            ("OPEN HOUSE", "MEET THE TEAM"),
            ("TEAM FORUM", "DESIGN REVIEW"),
            ("WORKSHOP", "PROJECT GROUP"),
            ("LUNCH AND LEARN", "LIGHTING DESIGN"),
            ("DROP IN", "IT HELP DESK"),
            ("SKILLS EXCHANGE", "MEET A MENTOR"),
        ],
    };
    if r.random_bool(0.24) {
        let community = [
            ("COMMUNITY", "WEEKEND WALK"),
            ("MEET UP", "LUNCH CLUB"),
            ("VOLUNTEERS", "CLEAN UP DAY"),
            ("SWAP DAY", "BOOKS AND RECORDS"),
            ("OPEN AFTERNOON", "COMMUNITY GARDEN"),
            ("LOST AND FOUND", "COLLECTION HOURS"),
        ];
        return community[r.random_range(0..community.len())];
    }
    local[r.random_range(0..local.len())]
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
