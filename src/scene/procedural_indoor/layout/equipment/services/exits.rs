//! Fit exit signs to the real entry header or ceiling above its approach.
//! Bounded alternatives fall back to a wall fixture, never to floating supports.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::ceiling::CeilingGrid, envelope::polygon, layout::segment_hits_box,
};
use signals::exit::{self, ExitMount, ExitProgram};

/// Both pads must land on continuous finished tile, at the same elevation.
/// A paired cable mount may use adjacent tiles but may not straddle a runner.
fn grid_contact(
    scene: &IndoorManifest,
    grid: &CeilingGrid,
    o: &IndoorObject,
    p: &ExitProgram,
) -> Option<f32> {
    let frame = o.transform();
    let axes = Mat3::from_quat(frame.rotation).abs();
    let mut pads = p.contacts(o.size).map(|(center, size)| {
        grid.fixture_support_box(
            scene,
            frame.transform_point(center).xz(),
            (axes * size).xz() * 0.5,
        )
    });
    let roof = pads.next()??;
    pads.all(|y| y == Some(roof)).then_some(roof)
}

/// Orient a suspended face toward an actual clear aisle. This depends only on
/// the fixed room, never on the sampled training cameras.
fn visible_from(
    scene: &IndoorManifest,
    o: &IndoorObject,
    face: Vec3,
    direction: Vec3,
    structure: &[(Vec3, Vec3)],
) -> bool {
    let view = face + direction * 2.;
    let eye = view.with_y(scene.floor_height(view.xz()) + 1.55);
    if !scene.envelope.as_ref().map_or_else(
        || {
            eye.xz()
                .abs()
                .cmplt(scene.room_size.xz() * 0.5 - 0.20)
                .all()
        },
        |e| e.segment_clear(scene.room_size, eye, face, 0.02),
    ) {
        return false;
    }
    let feet = eye - Vec3::new(0.18, 1.47, 0.18);
    let head = eye + Vec3::splat(0.18);
    let blocks = |(lo, hi)| {
        (feet.cmplt(hi).all() && head.cmpgt(lo).all()) || segment_hits_box(eye, face, lo, hi)
    };
    !structure.iter().copied().any(blocks)
        && !scene
            .objects
            .iter()
            .any(|p| p.id != o.id && blocks(p.bounds()) && p.obstacle_bounds().any(blocks))
}

fn aisle_clear(scene: &IndoorManifest, o: &IndoorObject, structure: &[(Vec3, Vec3)]) -> bool {
    let direction = o.transform().rotation * Vec3::Z;
    let face = o.position + exit::parameters(o).center;
    visible_from(scene, o, face, direction, structure)
        && (direction.z.abs() > 0.001 || visible_from(scene, o, face, -direction, structure))
}

pub(super) fn mounted(scene: &IndoorManifest, o: &IndoorObject) -> bool {
    let Some(d) = &scene.entry_door else {
        return false;
    };
    let (lo, hi) = o.bounds();
    let wall = exit::mount(o) == ExitMount::Wall;
    let suspended = scene.generator_version >= ENTRY_APPROACH_VERSION && !wall;
    let facing = (o.transform().rotation * Vec3::Z).dot(Vec3::NEG_Z);
    let half = if suspended {
        (hi.x - lo.x) * 0.5
    } else {
        o.size.x * 0.5
    };
    if !o.yaw.is_finite()
        || (o.position.x - d.center.x).abs() + half >= d.width * 0.5 - 0.03
        || (!suspended && facing < 0.99999)
        || (suspended && (facing < -1e-5 || hi.z > d.center.z - 0.05))
        || lo.y <= d.center.y + d.height + 0.035
    {
        return false;
    }
    let corners = [
        lo.xz(),
        hi.xz(),
        Vec2::new(lo.x, hi.z),
        Vec2::new(hi.x, lo.z),
    ];
    if wall {
        return (o.position.z - (d.center.z - o.size.z * 0.5 - 0.001)).abs() < 0.001
            && corners
                .into_iter()
                .all(|q| hi.y < scene.ceiling_height(q) - 0.06);
    }
    let inward = d.center.z - o.position.z;
    if !(0.20..=0.75).contains(&inward) {
        return false;
    }
    // The entry can open into a vestibule outside the reconstruction zone.
    // The actual walls, door returns and beams are tested by mounted_clear_against.
    let inside = if suspended {
        scene.envelope.as_ref().map_or_else(
            || {
                lo.xz()
                    .abs()
                    .max(hi.xz().abs())
                    .cmple(scene.room_size.xz() * 0.5 - 0.05)
                    .all()
            },
            |e| polygon::box_inside(&e.footprint, lo.xz(), hi.xz(), 0.05),
        )
    } else {
        corners
            .into_iter()
            .all(|q| scene.in_primary_room(Vec3::new(q.x, lo.y, q.y), 0.05))
    };
    // A courtyard has a nominal ceiling height even under open sky. Keep
    // the entire suspension under an actual gallery, including angled signs.
    if scene
        .envelope
        .as_ref()
        .and_then(|e| e.courtyard)
        .is_some_and(|roof| roof.overlaps(lo.xz(), hi.xz()))
    {
        return false;
    }
    let grid = CeilingGrid::for_scene(scene).filter(|_| suspended);
    if !inside
        || (grid.is_none()
            && corners
                .into_iter()
                .any(|q| hi.y > scene.ceiling_height(q) + 0.003))
        || lo.y
            <= architecture::ceiling::highest_floor(scene, lo.xz(), hi.xz()) + SUSPENDED_HEADROOM
    {
        return false;
    }
    let p = exit::parameters(o);
    if let Some(grid) = grid {
        return grid_contact(scene, grid, o, &p).is_some_and(|y| (hi.y - y).abs() < 0.0002);
    }
    let tf = o.transform();
    p.contacts(o.size).all(|(c, s)| {
        [-1., 1.].into_iter().all(|x| {
            [-1., 1.].into_iter().all(|z| {
                let q = tf.transform_point(c + s * Vec3::new(x, 1., z) * 0.5);
                (q.y - scene.ceiling_height(q.xz()) + 0.001).abs() < 0.004
            })
        })
    })
}

pub(super) fn furnish(scene: &mut IndoorManifest, r: &mut ChaCha8Rng, structure: &[(Vec3, Vec3)]) {
    let Some(door) = scene.entry_door.as_ref() else {
        return;
    };
    let width = r.random_range(0.28..0.53_f32).min(door.width - 0.12);
    if width < 0.24 {
        return;
    }
    let depth = r.random_range(0.025..0.065);
    let shift = ((door.width - width) * 0.5 - 0.045).max(0.);
    let x = door.center.x + r.random_range(-1_f32..=1.) * shift * 0.65;
    let mut o = scene.candidate(ObjectKind::ExitSign, Vec3::ZERO, Vec3::ONE, PI, r);
    o.solid = false;
    let preferred = r.random_range(0..4);
    let mut orientation = sampling::Domain::ExitSigns.proposal(scene.seed, 0);
    let yaw = match orientation.random_range(0..10) {
        0..=2 => PI,
        3..=4 => PI * 0.5,
        _ => {
            let angle = orientation.random_range(18_f32..66.).to_radians();
            if orientation.random_bool(0.5) {
                PI - angle
            } else {
                PI + angle
            }
        }
    };
    // A small legend at the roof of a tall hall is hard to read from the
    // approach. Keep it near the header, varying the drop with the available headroom.
    let header = door.center.y + door.height;
    let target = header + orientation.random_range(0.54..1.34);

    // Try the preferred support at two nearby positions; wall fallback remains
    // possible under sloping/obstructed ceilings. No unbounded placement search.
    for attempt in 0..3 {
        o.variant = if attempt < 2 { preferred } else { 0 };
        o.yaw = PI;
        if o.variant == 0 {
            o.size = Vec3::new(width, r.random_range(0.14..0.23), depth);
            o.position = Vec3::new(
                x,
                door.center.y + door.height + r.random_range(0.055..0.10),
                door.center.z - depth * 0.5 - 0.001,
            );
        } else {
            if attempt == 0 {
                o.yaw = yaw;
            }
            let min_inset = if o.yaw == PI { 0.23 } else { 0.36 };
            let z = door.center.z - r.random_range(min_inset..0.68);
            let roof = scene.ceiling_height(Vec2::new(x, z));
            let (nominal, limit): (f32, f32) = match exit::mount(&o) {
                ExitMount::CeilingCanopy => (r.random_range(0.22..0.36), 0.36),
                ExitMount::PendantRods => (r.random_range(0.34..0.90), 1.60),
                ExitMount::PendantCables => (r.random_range(0.34..0.90), 2.50),
                ExitMount::Wall => unreachable!(),
            };
            let height = nominal.max(roof - target).min(roof - header - 0.055);
            if !(0.20..=limit).contains(&height) {
                continue;
            }
            o.size = Vec3::new(width, height, depth);
            o.position = Vec3::new(x, roof - height - 0.001, z);
            if o.yaw != PI && !aisle_clear(scene, &o, structure) {
                o.yaw = PI;
            }
            if let Some(grid) = CeilingGrid::for_scene(scene) {
                let Some(contact) = grid_contact(scene, grid, &o, &exit::parameters(&o)) else {
                    continue;
                };
                o.position.y = contact - height;
            }
        }
        if mounted_clear_against(scene, &o, structure) {
            scene.objects.push(o);
            return;
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
