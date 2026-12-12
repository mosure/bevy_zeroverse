//! Through circulation, one-sided returns and two-sided waiting alcoves.
use super::*;

impl AdjoiningSpace {
    pub(in crate::scene::procedural_indoor::layout) fn sample(
        seed: u64,
        width: f32,
        layout: IndoorLayout,
        entry_x: f32,
    ) -> Self {
        use IndoorLayout::*;
        // Public arrival areas more often have a deep waiting bay. Every use
        // can still realize a simple corridor or a furnished one-sided return.
        let (alcove_share, compact_share) = match layout {
            Reception | ElevatorLanding | StairHall | PublicSuite => (0.52, 0.29),
            Hallway | Cafe | Cafeteria | LectureHall | Gallery | Library => (0.37, 0.38),
            OpenOffice | Coworking | Conference | Training | Classroom => (0.25, 0.48),
            Kitchen | Kitchenette | LockerRoom | Workshop | Laundromat => (0.12, 0.67),
            _ => (0.24, 0.46),
        };
        // A fixed-seed comparison of different room uses should share the
        // building finish without assigning all those rooms the same footprint.
        let profile = (layout as u64) << 56;
        let mut r = stream(seed, profile | u64::from_le_bytes(*b"bayplan\0"));
        let depth_m = if r.random_bool(compact_share) {
            r.random_range(2.30..3.60)
        } else {
            r.random_range(2.95..5.35)
        };
        let mut lobby = stream(seed, profile | u64::from_le_bytes(*b"baynook\0"));
        let alcove = lobby
            .random_bool(alcove_share)
            .then(|| sample_alcove(width, entry_x, &mut lobby))
            .flatten();
        let side_return = (alcove.is_none() && r.random_bool(0.46)).then(|| {
            let positive_x = r.random();
            // Broad wings and compact end bays overlap in smaller rooms.
            let span = if r.random_bool(0.37) {
                r.random_range(1.85_f32..3.9)
            } else {
                width * r.random_range(0.32..0.78)
            }
            .min(width - 1.0);
            let split = width * 0.5 - span;
            AdjoiningReturn {
                split_x_m: if positive_x { split } else { -split },
                positive_x,
                extra_depth_m: r.random_range(0.80..2.55),
            }
        });
        let floor = if stream(seed, 0x4241_5946_494e_4953).random_bool(0.29) {
            AdjoiningFloor::Concrete
        } else {
            AdjoiningFloor::Continuous
        };
        Self {
            depth_m,
            side_return,
            alcove,
            floor,
        }
    }
}

fn sample_alcove(width: f32, entry_x: f32, r: &mut ChaCha8Rng) -> Option<AdjoiningAlcove> {
    let shoulder = r.random_range(0.90..1.25);
    let capacity = (width - 2. * shoulder).min(6.3);
    if capacity < 1.9 {
        return None;
    }
    let span = r.random_range(1.85..=capacity);
    let reach = ((width - span) * 0.5 - shoulder).max(0.);
    let mut lo = -reach;
    let mut hi = reach;
    if r.random_bool(0.56) {
        // Admit a direct approach where the entry fits. Sample the feasible
        // interval itself to avoid accumulating centers at a clamped endpoint.
        let tolerance = span * 0.5 - 0.42;
        let near = lo.max(entry_x - tolerance);
        let far = hi.min(entry_x + tolerance);
        if near <= far {
            (lo, hi) = (near, far);
        }
    }
    let center = r.random_range(lo..=hi);
    Some(AdjoiningAlcove {
        min_x_m: center - span * 0.5,
        max_x_m: center + span * 0.5,
        extra_depth_m: r.random_range(0.9..(0.85 * span).min(2.85)),
    })
}
