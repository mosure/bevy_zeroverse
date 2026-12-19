//! Bring light to seating well beyond the covered walks. The fit is the
//! same in daylight. The photocell only controls the source's power.
use super::*;
use crate::scene::procedural_indoor::{
    layout::segment_hits_box,
    objects::{standing_lamp::path, tables::bistro as cafe},
};

fn reach(roof: CourtyardRoof, size: Vec3, at: Vec2) -> f32 {
    let sides = [
        at.y - roof.min.y,
        roof.max.x - at.x,
        roof.max.y - at.y,
        at.x - roof.min.x,
    ];
    sides
        .into_iter()
        .zip(roof.walk_depths(size))
        .filter_map(|(distance, cover)| (cover > 0.).then_some(distance))
        .fold(f32::MAX, f32::min)
}

pub(super) fn install(
    scene: &mut IndoorManifest,
    roof: CourtyardRoof,
    structure: &PlacementStructure,
) {
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"WalkPost"));
    let optional = r.random_bool(0.79);
    let half = scene.room_size.xz() * 0.5;
    let mut seats = Vec::new();
    let mut remote_dining = false;
    for o in scene.objects.iter().filter(|o| !o.neighbor) {
        let weight = match o.kind {
            ObjectKind::Table | ObjectKind::CoffeeTable => 1.,
            ObjectKind::Bench if o.interaction_target.is_none() => 0.68,
            _ => continue,
        };
        let d = reach(roof, scene.room_size, o.position.xz());
        if d > 1.55 {
            remote_dining |= d > 4. && o.kind == ObjectKind::Table;
            seats.push((o.position.xz(), weight * d * r.random_range(0.77..1.23)));
        }
    }
    // A dining area beyond the normal spill of the gallery lights should
    // always be considered. Actual installation still needs a clear site.
    if seats.is_empty() || !(optional || remote_dining) {
        return;
    }
    seats.sort_by(|a, b| b.1.total_cmp(&a.1));
    let lot = r.random();
    let size = Vec3::new(
        r.random_range(0.235..0.425),
        r.random_range(1.76..2.52),
        r.random_range(0.49..0.78),
    );
    let mut installed: Option<Vec2> = None;
    let mut attempts = 24;
    for (seat, _) in seats {
        if installed.is_some_and(|p| seat.distance(p) < 3.25) {
            continue;
        }
        // Try the site's closest verge first, then seats next to planting
        // or a different edge. A post never stands in the middle of a path.
        let gap = half - seat.abs();
        let near = usize::from(gap.y < gap.x);
        for trial in 0..10 {
            if attempts == 0 {
                return;
            }
            attempts -= 1;
            let at = if trial < 5 {
                let axis = if trial < 3 { near } else { 1 - near };
                let mut p = seat;
                p[axis] = (half[axis] - r.random_range(0.45..0.89)) * seat[axis].signum();
                p[1 - axis] += r.random_range(-1.32..1.32);
                p
            } else {
                let p =
                    seat + Vec2::from_angle(r.random_range(-PI..PI)) * r.random_range(1.71..2.98);
                if (half - p.abs()).min_element() > 1.08
                    && !scene.objects.iter().any(|o| {
                        matches!(o.kind, ObjectKind::Plant | ObjectKind::PlantingBed)
                            && p.distance(o.position.xz()) < o.size.xz().max_element() * 0.5 + 1.
                    })
                {
                    continue;
                }
                p
            };
            let aim = seat - at;
            if !(1.5..=3.18).contains(&aim.length())
                || installed.is_some_and(|p| p.distance(at) < 4.)
                || !roof.contains(at)
            {
                continue;
            }
            let yaw = (-aim.x).atan2(-aim.y);
            let mut o = scene.floor_candidate(
                ObjectKind::FloorLamp,
                at.extend(0.).xzy(),
                size,
                yaw,
                &mut r,
            );
            o.variant = path::VARIANT;
            o.finish_seed = Some(lot);
            let (lo, hi) = o.bounds();
            let margin = cafe::CANOPY_CLEARANCE;
            if !scene.placement_clear_with_structure(&o, 0.09, false, structure)
                || cafe::installations(scene).any(|(t, shade)| {
                    let (a, b) = shade.obstacles(t)[2];
                    (lo - margin).cmplt(b).all() && (hi + margin).cmpgt(a).all()
                })
            {
                continue;
            }
            let beam = path::Head::sample(&o).beam(&o);
            let target = seat.extend(1.05).xzy();
            if (target - beam.position).normalize().dot(beam.direction) < (beam.outer * 0.82).cos()
                || scene
                    .objects
                    .iter()
                    .filter(|other| other.solid)
                    .any(|other| {
                        let (a, b) = other.bounds();
                        segment_hits_box(beam.position, target, a, b)
                    })
            {
                continue;
            }
            scene.assembly_diagnostics.programs[0].members.push(o.id);
            scene.objects.push(o);
            if installed.replace(at).is_some() {
                return;
            }
            break;
        }
    }
}
