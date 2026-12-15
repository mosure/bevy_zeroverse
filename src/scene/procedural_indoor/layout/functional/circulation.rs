use super::*;
use crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION;

/// Move a proposed straight aisle just far enough to clear structural
/// obstacles below head height. The nearest legal center to the original draw
/// preserves its continuous distribution and room-specific left/right bias.
pub(super) fn aisle_coordinate(
    scene: &IndoorManifest,
    min: Vec2,
    max: Vec2,
    axis: usize,
    proposed: f32,
    half: f32,
) -> f32 {
    let along = 1 - axis;
    let mut intervals: Vec<_> = scene
        .columns()
        .into_iter()
        .filter_map(|(a, b)| {
            let (l, h) = (a.xz(), b.xz());
            (a.y < 1.94 && b.y > 0.001 && l[along] < max[along] && h[along] > min[along])
                .then_some((l[axis] - half - 0.025, h[axis] + half + 0.025))
        })
        .collect();
    intervals.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut first = min[axis] + half + 0.10;
    let last = max[axis] - half - 0.10;
    let mut nearest = None::<f32>;
    let mut consider = |l: f32, h: f32| {
        if l <= h {
            let v = proposed.clamp(l, h);
            if nearest.is_none_or(|n| (v - proposed).abs() < (n - proposed).abs()) {
                nearest = Some(v);
            }
        }
    };
    for (l, h) in intervals {
        consider(first, last.min(l));
        first = first.max(h);
    }
    consider(first, last);
    nearest.unwrap_or(proposed)
}

/// Some stock rooms have a packing bench and a single side aisle. Leave
/// metric space for both the bench and its operator before offering that layout.
pub(super) fn stock_aisle(
    scene: &IndoorManifest,
    zone: usize,
    min: Vec2,
    max: Vec2,
    axis: usize,
    center: f32,
    aisle: f32,
) -> f32 {
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"PackLane") ^ zone as u64);
    let spare = max[axis] - min[axis] - 2. * aisle - 1.70;
    if spare <= 0.12 || !rng.random_bool(0.72) {
        return center;
    }
    let gap = rng.random_range(0.06..spare.min(0.40));
    if rng.random_bool(0.5) {
        min[axis] + aisle + gap
    } else {
        max[axis] - aisle - gap
    }
}

/// Keep space for both banks. Where the public entrance falls in this bay it
/// can draw the circulation line toward its actual arrival point.
pub(super) fn longitudinal_aisle(
    scene: &IndoorManifest,
    zone: usize,
    min: Vec2,
    max: Vec2,
    parameters: &ProgramParameters,
) -> Reservation {
    let half = parameters.aisle_metres * 0.5;
    let mid = (min.x + max.x) * 0.5;
    let mut axis = mid;
    let mut setback = 2.7;
    if scene.generator_version >= LOCAL_ACTIVITY_VERSION {
        let mut rng = stream(scene.seed, u64::from_le_bytes(*b"BayAisle") ^ zone as u64);
        let width = max.x - min.x;
        // A shared lecture desk needs two usable stations even at the short end
        // of its sampled length. Keep that bank width on both sides of the aisle.
        let minimum_bank =
            if scene.layout == IndoorLayout::LectureHall && parameters.table_rows.lecture_tables {
                parameters
                    .table_rows
                    .minimum_shared_bank_width(parameters.seat_pitch_metres)
            } else {
                1.65
            };
        let slack = (width * 0.5 - half - minimum_bank).clamp(0., width * 0.21);
        let door_bias = if (min.x..max.x).contains(&scene.door_x) {
            (scene.door_x - mid) * rng.random_range(0.18..0.72)
        } else {
            0.
        };
        axis += (door_bias + slack * rng.random_range(-1.0..1.0)).clamp(-slack, slack);
        setback = rng.random_range(2.40..3.05);
        // Some lecture halls are built around two equal banks even when the
        // entrance is off-center. A front or rear landing serves both banks.
        if scene.layout == IndoorLayout::LectureHall && rng.random_bool(0.32) {
            axis = mid;
        }
        // A bay in a suite can inherit a peripheral column from the larger shell.
        // Fit the actual aisle segment before placing either bank of furniture.
        if scene.layout == IndoorLayout::PublicSuite
            || scene
                .program
                .as_ref()
                .is_some_and(|p| p.has_public_side_room())
        {
            axis = aisle_coordinate(scene, Vec2::new(min.x, min.y + setback), max, 0, axis, half);
        }
    }
    Reservation {
        role: ReservationRole::Circulation,
        min: Vec2::new(axis - half, min.y + setback),
        max: Vec2::new(axis + half, max.y),
    }
}

/// Wide exhibition floors can be approached from the entry and explored along
/// a transverse gallery. Reserve both legs of that route before fitting exhibits.
pub(super) fn exhibition_cross_aisle(
    scene: &IndoorManifest,
    zone: usize,
    min: Vec2,
    max: Vec2,
    half: f32,
) -> Option<(Reservation, Reservation)> {
    if scene.generator_version < LOCAL_ACTIVITY_VERSION
        || !matches!(scene.layout, IndoorLayout::Gallery | IndoorLayout::Showroom)
        || !(min.x + half..=max.x - half).contains(&scene.door_x)
    {
        return None;
    }
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"CrossArt") ^ zone as u64);
    let size = max - min;
    if size.x < size.y * rng.random_range(0.78..1.42) || size.y < 6.5 {
        return None;
    }
    let axis = min.y + size.y * rng.random_range(0.40..0.63);
    let cross = Reservation {
        role: ReservationRole::Circulation,
        min: Vec2::new(min.x, axis - half),
        max: Vec2::new(max.x, axis + half),
    };
    let approach = Reservation {
        role: ReservationRole::Circulation,
        min: Vec2::new(scene.door_x - half, axis + half),
        max: Vec2::new(scene.door_x + half, max.y),
    };
    let obstructed = scene.columns().into_iter().any(|(lo, hi)| {
        hi.y > 0.001 && lo.y < 1.94 && (cross.overlaps(lo, hi) || approach.overlaps(lo, hi))
    });
    (!obstructed).then_some((cross, approach))
}

pub(super) struct SideAisle {
    pub spine: Reservation,
    pub turn: Reservation,
    pub arrival: Option<Reservation>,
    /// Lower landing linking the flat perimeter route to the foot of the lecture stairs.
    pub foot: Option<Reservation>,
}

/// Turn from the actual public door into an aisle beside the audience or dining
/// group. Tier construction and furnishing must agree on the same clear path.
pub(super) fn side_entry(
    scene: &IndoorManifest,
    zone: usize,
    min: Vec2,
    max: Vec2,
    parameters: &ProgramParameters,
) -> Option<SideAisle> {
    use IndoorLayout::*;
    if scene.generator_version < 433
        || !matches!(
            scene.layout,
            Cafe | Cafeteria | Restaurant | Classroom | LectureHall
        )
        || scene.program.as_ref()?.zones[zone].activity != scene.layout
    {
        return None;
    }
    let half = parameters.aisle_metres * 0.5;
    let size = max - min;
    let door = scene.door_x;
    if size.x < 7.6
        || size.y < 6.4
        || !(min.x + half..=max.x - half).contains(&door)
        || scene.room_size.z * 0.5 - max.y > 1.65
    {
        return None;
    }
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"TurnAisl") ^ zone as u64);
    if size.x < size.y * rng.random_range(0.86..1.14) || !rng.random_bool(0.60) {
        return None;
    }
    let bank = if scene.layout == LectureHall && parameters.table_rows.lecture_tables {
        parameters
            .table_rows
            .minimum_shared_bank_width(parameters.seat_pitch_metres)
    } else {
        1.65
    };
    let lecture = scene.layout == LectureHall;
    let guard_gap = 0.14;
    let inset = half
        + bank
        + rng.random_range(0.12..0.68)
        + if lecture { 2. * half + guard_gap } else { 0. };
    if size.x * 0.5 - inset < 0.65 {
        return None;
    }
    let first_left = rng.random_bool(0.5);
    let back = if matches!(scene.layout, Classroom | LectureHall) {
        max.y
    } else {
        min.y + size.y * rng.random_range(0.62..0.82)
    };
    let front = match scene.layout {
        Restaurant => min.y,
        LectureHall => min.y + 2.16,
        _ => min.y + 2.75,
    };
    let lane = |min, max| Reservation {
        role: ReservationRole::Circulation,
        min,
        max,
    };
    // During architecture sampling the tiers do not exist yet. Furniture must
    // replay the same plan after their guards have been installed. Lecture
    // shells have no partitions, mezzanine or soffits; their columns are fixed.
    let spine_end = if lecture {
        parameters.lecture_rows(min.y + 3., max.y - 1.).last()?[1] - guard_gap
    } else {
        back
    };
    let columns = if lecture {
        let shell = scene.envelope.as_ref()?;
        shell
            .pillars
            .iter()
            .map(|p| p.obstacle_bounds(shell, scene.room_size))
            .collect()
    } else {
        scene.columns()
    };
    for left in [first_left, !first_left] {
        let x = if left { min.x + inset } else { max.x - inset };
        let edge = if left { min.x + half } else { max.x - half };
        let joined = if lecture { edge } else { x };
        if (door - joined).abs() < 2. * half + 0.5 {
            continue;
        }
        let spine = lane(Vec2::new(x - half, front), Vec2::new(x + half, spine_end));
        let turn = lane(
            Vec2::new(
                joined.min(door) - half,
                back - if lecture { 0.90 } else { half * 2. },
            ),
            Vec2::new(joined.max(door) + half, back),
        );
        let arrival = match scene.layout {
            LectureHall => Some(lane(
                Vec2::new(edge - half, front),
                Vec2::new(edge + half, max.y),
            )),
            Classroom => None,
            _ => Some(lane(
                Vec2::new(door - half, turn.min.y),
                Vec2::new(door + half, max.y),
            )),
        };
        let foot = lecture.then(|| {
            lane(
                Vec2::new(edge.min(x) - half, front),
                Vec2::new(edge.max(x) + half, front + 2. * half),
            )
        });
        let blocked = [&spine, &turn]
            .into_iter()
            .chain(&arrival)
            .chain(&foot)
            .any(|r| {
                columns
                    .iter()
                    .any(|&(lo, hi)| hi.y > 0.001 && lo.y < 1.94 && r.overlaps(lo, hi))
            });
        if !blocked {
            return Some(SideAisle {
                spine,
                turn,
                arrival,
                foot,
            });
        }
    }
    None
}
