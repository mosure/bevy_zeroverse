//! Outdoor club seats and compact loveseats. The frame, foam and fit of the
//! cover come from a purchase lot. Each cover keeps its own cut of the cloth.
use super::*;
use crate::scene::procedural_indoor::{materials::exterior, objects::tables::garden};

pub(crate) const CLUB: u32 = 0x4245_4e4c;

pub(super) fn product(o: &IndoorObject) -> BenchProgram {
    let mut r = stream(
        o.finish_seed.unwrap_or(o.seed),
        u64::from_le_bytes(*b"DeckFoam"),
    );
    let timber = r.random_bool(0.46);
    let divisions = if r.random_bool(0.27) {
        1
    } else {
        (o.size.x / r.random_range(0.63..0.84))
            .round()
            .clamp(1., 3.) as usize
    };
    BenchProgram {
        seat_height: r.random_range(0.407..0.469),
        seat_thickness: r.random_range(0.073..0.112),
        base: if timber {
            r.random_range(0..=3)
        } else {
            r.random_range(0..=1)
        },
        span: Vec2::new(r.random_range(0.31..0.365), r.random_range(0.26..0.36)),
        splay: r.random_range(0.012..0.049),
        rail: if timber {
            r.random_range(0.033..0.051)
        } else {
            r.random_range(0.022..0.035)
        },
        slats: false,
        longitudinal: false,
        divisions,
        gap_fraction: if divisions > 1 {
            r.random_range(0.012..0.033)
        } else {
            0.
        },
        backed: true,
        back_tilt: r.random_range(0.075..0.22),
        arms: r.random_bool(0.55),
        frame: if timber {
            Surface::Wood
        } else {
            Surface::Metal
        },
        seat: Surface::FabricAlt,
        roundness: r.random_range(3.4..7.2),
    }
}

pub(super) fn fabric(o: &IndoorObject) -> Option<String> {
    (o.variant == CLUB)
        .then(|| exterior::patio_cushion(o.finish_seed.unwrap_or(o.seed), o.kind.class_name()))
}

/// The guest looks towards the table. Allow oblique and end seating, but
/// keep foot room between the front rail and the nearest edge of the top.
pub(crate) fn paired(bank: &IndoorObject, table: &IndoorObject) -> bool {
    if bank.kind != ObjectKind::Bench
        || bank.variant != CLUB
        || !garden::low_table(table)
        || bank.interaction_target != Some(table.id)
        || bank.finish_seed != table.finish_seed
        || bank.support.is_some()
        || table.support.is_some()
        || (bank.position.y - table.position.y).abs() > 0.002
    {
        return false;
    }
    let local = bank.transform().rotation.inverse() * (table.position - bank.position);
    let (s, c) = (table.yaw - bank.yaw).sin_cos();
    let reach = (s.abs() * table.size.x + c.abs() * table.size.z) * 0.5;
    let gap = local.z - reach - bank.size.z * 0.5;
    (0.385..0.87).contains(&gap) && local.x.abs() < 0.38 * local.z
}
