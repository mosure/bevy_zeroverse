//! The placing side and the validating side use identical body envelopes. Only
//! candidates near a person need to build that person's articulated capsules.
mod knees;
#[cfg(test)]
mod near_tests;
use super::*;
use crate::scene::procedural_indoor::layout::IndoorObject;

pub(super) fn capsule_bounds(body: &[(Vec3, Vec3, f32)]) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &(a, b, r) in body {
        lo = lo.min(a.min(b) - Vec3::splat(r));
        hi = hi.max(a.max(b) + Vec3::splat(r));
    }
    (lo, hi)
}

/// A single wall column or frame may have many component solids. Reject
/// distant ones against the actual articulated body before the segment tests.
/// Placed floor bounds alone do not include the undersides of foot capsules.
pub(super) fn intersects_columns(body: &[(Vec3, Vec3, f32)], columns: &[(Vec3, Vec3)]) -> bool {
    if columns.is_empty() {
        return false;
    }
    let (lo, hi) = capsule_bounds(body);
    let pad = Vec3::splat(0.0001);
    columns.iter().any(|&(a, b)| {
        (lo - pad).cmple(b).all()
            && (hi + pad).cmpge(a).all()
            && body.iter().any(|&(p, q, r)| box_hit(p, q, r, a, b))
    })
}

#[test]
fn fitted_people_clear_the_same_columns_including_tangent_and_below_grade_capsules() {
    let mut r = stream(54, 2001);
    let mut random = || {
        Vec3::new(
            r.random_range(-2.0..2.),
            r.random_range(-2.0..2.),
            r.random_range(-2.0..2.),
        )
    };
    let mut hits = [0; 2];
    for i in 0..2048 {
        let body = std::array::from_fn::<_, 8, _>(|_| {
            let c = random();
            (c, c + random() * 0.3, 0.125)
        });
        let columns = std::array::from_fn::<_, 16, _>(|j| {
            let lo = if i % 4 == 0 && j == 2 {
                body[0].0 + Vec3::X * 0.125
            } else {
                random() * 2.
            };
            (lo, lo + Vec3::new(0.5, 1., 0.3))
        });
        let expected = body
            .iter()
            .any(|&(a, b, r)| columns.iter().any(|&(p, q)| box_hit(a, b, r, p, q)));
        assert_eq!(intersects_columns(&body, &columns), expected);
        hits[usize::from(expected)] += 1;
    }
    assert!(*hits.iter().min().unwrap() > 256);
}

fn capsule_meets_triangle(a: Vec3, b: Vec3, radius: f32, tri: [Vec3; 3]) -> bool {
    use crate::scene::procedural_indoor::objects::equipment::wires::segment_distance_squared;
    let [u, v, w] = tri;
    let edges = [(u, v), (v, w), (w, u)];
    let normal = (v - u).cross(w - u).normalize_or_zero();
    let d0 = (a - u).dot(normal);
    let d1 = (b - u).dot(normal);
    if d0.min(d1) > radius || d0.max(d1) < -radius {
        return false;
    }
    // The closest point is on an edge, a projected endpoint in the face,
    // or the point where the segment crosses the triangle's plane.
    if normal != Vec3::ZERO {
        let inside = |p: Vec3| {
            edges
                .iter()
                .all(|&(x, y)| (y - x).cross(p - x).dot(normal) >= 0.)
        };
        if (d0.abs() <= radius && inside(a))
            || (d1.abs() <= radius && inside(b))
            || (d0 * d1 < 0. && inside(a.lerp(b, d0 / (d0 - d1))))
        {
            return true;
        }
    }
    edges
        .into_iter()
        .any(|(x, y)| segment_distance_squared(a, b, x, y) <= f64::from(radius).powi(2))
}

#[cfg(test)]
#[test]
fn chair_frame_capsule_contacts_use_faces_edges_and_corners() {
    let tri = [Vec3::ZERO, Vec3::X, Vec3::Y];
    let hit = |a: Vec3, b: Vec3| capsule_meets_triangle(a, b, 0.05, tri);
    assert!(hit(Vec3::new(0.2, 0.2, -0.2), Vec3::new(0.2, 0.2, 0.15)));
    assert!(hit(
        Vec3::new(0.22, 0.21, 0.04),
        Vec3::new(0.32, 0.21, 0.11)
    ));
    assert!(hit(Vec3::new(-0.2, 0.2, 0.02), Vec3::new(1.1, 0.2, 0.02)));
    assert!(hit(Vec3::new(-0.03, -0.02, 0.), Vec3::new(-0.2, -0.2, 0.)));
    assert!(!hit(
        Vec3::new(0.88, 0.88, -0.1),
        Vec3::new(0.88, 0.88, 0.1)
    ));
    assert!(!hit(Vec3::new(0.2, 0.2, 0.06), Vec3::new(0.4, 0.2, 0.06)));
}

/// Chair and supported person share an origin and yaw. Test the actual frame
/// under the seat, where a caster, floor runner or crossbar can block a heel.
pub(in super::super) fn drawn_feet_clear_chair(
    person: &IndoorHuman,
    chair: &IndoorObject,
    version: u32,
) -> bool {
    if chair.kind != super::super::layout::ObjectKind::Chair
        || person.joints.len() != HUMAN_BONE_NAMES.len()
    {
        return false;
    }
    let Some(pan) = person.fitted_pan_height() else {
        return false;
    };
    let shoes = footwear::seated_soles(person);
    let ease = person.appearance.as_ref().map_or(0., |a| {
        0.035 * a.garment.leg_straightness + a.garment.trouser_ease
    });
    let shins = [14, 18].map(|knee| {
        (
            person.joints[knee],
            person.joints[knee + 1],
            0.075 * person.build + ease + poses::SEAT_FIT_TRAVEL_M,
        )
    });
    let frame = super::super::objects::build_object_at_version(chair, None, version);
    frame.parts.values().all(|g| {
        g.indices.as_chunks::<3>().0.iter().all(|tri| {
            let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]));
            let lo = a.min(b).min(c);
            if lo.y >= pan - 0.075 {
                return true;
            }
            let hi = a.max(b).max(c);
            !shoes.iter().chain(&shins).any(|&(start, end, r)| {
                box_hit(start, end, r, lo, hi) && capsule_meets_triangle(start, end, r, [a, b, c])
            })
        })
    })
}

pub(super) fn at_workstation(person: &IndoorHuman, object: &IndoorObject) -> bool {
    person
        .workstation
        .is_some_and(|id| object.id == id || object.support == Some(id))
}

/// The upper body can settle vertically by at most `travel`. Two translated
/// capsules cover that sweep: at the midpoint the worst radial distance is
/// hypot(radius, travel), and beyond either endpoint its own endcap suffices.
/// Knees also bend in depth. Shoes stay planted at their original locations.
pub(super) fn reserve_seat_fit(parts: &mut Vec<(Vec3, Vec3, f32)>, first_leg: usize) {
    let travel = poses::SEAT_FIT_TRAVEL_M;
    let dy = Vec3::Y * travel;
    let original = parts.len();
    parts.reserve(original - 6);
    for i in 0..original {
        let (a, b, r) = parts[i];
        if (first_leg..first_leg + 6).contains(&i) {
            if (i - first_leg) % 3 != 2 {
                parts[i].2 += travel;
            }
        } else {
            let radius = (r * r + travel * travel).sqrt();
            parts[i] = (a - dy, b - dy, radius);
            parts.push((a + dy, b + dy, radius));
        }
    }
}

/// The fitted shell and buttons project beyond the underlying body.
/// An elbow fitted between a desk chair and the chest has to leave
/// the same space for cloth as the leading edge of the desk.
pub(super) fn chest_ease_m(person: &IndoorHuman) -> f32 {
    person.appearance.as_ref().map_or(0.028, |a| {
        a.garment_ease + a.garment.torso_ease_m * (person.stature / 1.75) + 0.005
    })
}

pub(super) struct Worktop {
    pub parts: Vec<(Vec3, Vec3, f32)>,
    first_seated_leg: Option<usize>,
}

pub(super) fn worktop_capsules(
    person: &IndoorHuman,
    tf: Transform,
    shape: Option<&workstation::Shape>,
) -> Worktop {
    // The chest is broad across the shoulders, not equally deep front-to-back.
    // Five overlapping longitudinal capsules bound that elliptical volume and
    // let an abdomen approach a desk edge without shrinking the lateral envelope.
    let map = |(a, b, r)| (tf.transform_point(a), tf.transform_point(b), r);
    let mut table_capsules: Vec<_> = match shape {
        Some(local) => local.at_table(person).iter().copied().map(map).collect(),
        None => collision_capsules_inner(person, true)
            .into_iter()
            .map(map)
            .collect(),
    };
    let (waist, chest, width) = table_capsules.remove(1);
    let first_leg = table_capsules.len() - 6;
    // Anny's weight anchor does not shrink the chest/bust linearly with `build`.
    // Draped cloth also bridges the chest-to-waist profile instead of following
    // the abdomen inward. Retain an adult torso-depth floor scaled by stature.
    let depth = (0.145 * person.build.max(person.stature / 1.75) + chest_ease_m(person)).min(width);
    let right = tf.rotation * (person.joints[9] - person.joints[5]).normalize_or(Vec3::X);
    // Discrete capsule centres leave scalloped gaps between neighbouring ribs.
    // Bound the continuous elliptical torso with the half-spacing hypotenuse,
    // rather than admitting cuffs/abdomen into one of those small gaps at a
    // curved or oblique tabletop. No body mesh/model is needed during placement.
    let half_spacing = (width - depth) * 0.25;
    let radius = depth.hypot(half_spacing);
    for fraction in [-1., -0.5, 0., 0.5, 1.] {
        let offset = (width - depth) * fraction;
        table_capsules.push((waist + right * offset, chest + right * offset, radius));
    }
    // The wider circulation skeleton is not a superset of the anatomical arm
    // positions: it moves wrists sideways. Include the actual limbs at close
    // worktops, with room for the skin's sole-grounding offset and finger tips.
    let s = person.stature / 1.75;
    let ground = Vec3::Y * (0.025 * s);
    for base in [5, 9] {
        if person
            .worktop_contact
            .as_ref()
            .is_some_and(|c| c.palms[(base - 5) / 4])
        {
            continue;
        }
        let p = &person.joints;
        let tip = p[base + 3] + (p[base + 3] - p[base + 2]).normalize_or(Vec3::NEG_Y) * 0.095 * s;
        for (a, b, r) in [
            (p[base], p[base + 1], 0.095 * person.build + 0.025 * s),
            (p[base + 1], p[base + 2], 0.065 * person.build + 0.025 * s),
            (p[base + 2], tip, 0.080 * s),
        ] {
            table_capsules.push((
                tf.transform_point(a - ground),
                tf.transform_point(b - ground),
                r,
            ));
        }
    }
    let fitted = person
        .pose_program
        .as_ref()
        .is_some_and(|p| p.chair_seat_height_m.is_some());
    if fitted {
        reserve_seat_fit(&mut table_capsules, first_leg);
    }
    Worktop {
        parts: table_capsules,
        first_seated_leg: fitted.then_some(first_leg),
    }
}

const DESK_CLEARANCE_VERSION: u32 = 517;

/// Use the same hand envelope whether the person or the prop comes first.
pub(super) fn reserve_thumbs(
    version: u32,
    h: &IndoorHuman,
    tf: Transform,
    body: &mut Vec<(Vec3, Vec3, f32)>,
) {
    if version < DESK_CLEARANCE_VERSION {
        return;
    }
    if let Some(contact) = &h.worktop_contact {
        body.extend(
            contact
                .thumbs(&h.joints, h.stature / 1.75)
                .map(|(a, b, r)| (tf.transform_point(a), tf.transform_point(b), r)),
        );
    }
}

/// A worktop separates the equipment from the sitter's legs. The usual
/// segment test pads all three box axes by the capsule radius. Near the
/// bottom edge of a keyboard that square corner can reach a knee even
/// though the complete capsule clears the device.
///
/// Both endpoints are in the prop's local frame. The distance between
/// the two bounding boxes is a *lower* bound on the true segment-to-box
/// distance. Keep the full fitted radius, plus the usual worktop margin.
fn clear_below(a: Vec3, b: Vec3, r: f32, size: Vec3) -> bool {
    let top = a.max(b);
    if top.y >= -poses::SEAT_FIT_TRAVEL_M {
        return false;
    }
    let min = Vec3::new(-size.x * 0.5, 0., -size.z * 0.5);
    let gap = (min - top).max(a.min(b) - (min + size)).max(Vec3::ZERO);
    gap.length_squared() > (r + 0.008).powi(2)
}

pub(super) fn hits_prop(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    prop: &IndoorObject,
    a: Vec3,
    b: Vec3,
    radius: f32,
) -> bool {
    if !local_box_hit(a, b, radius, prop.size) {
        return false;
    }
    if scene.generator_version < DESK_CLEARANCE_VERSION || !clear_below(a, b, radius, prop.size) {
        return true;
    }
    // Only resolve this corner for a seated user's own desk. Keep the
    // broader reserves around the hands, structure and adjacent users.
    let Some(desk) = prop.support.and_then(|i| scene.objects.get(i)) else {
        return true;
    };
    !(desk.kind == ObjectKind::Desk
        && h.chair
            .and_then(|i| scene.objects.get(i))
            .is_some_and(|seat| seat.interaction_target == Some(desk.id))
        && (prop.position.y - (desk.position.y + desk.size.y)).abs() < 0.001)
}

/// Use the same broad phase during furniture adjustments and final validation.
const FURNITURE_MARGIN: f32 = 0.01;

/// A rotated object can be inside the padded capsule test even when its world
/// bounds miss the person's bounds by a few millimetres.
pub(in super::super) fn near_furniture(
    (lo, hi): (Vec3, Vec3),
    (object_lo, object_hi): (Vec3, Vec3),
) -> bool {
    let pad = Vec3::splat(FURNITURE_MARGIN);
    lo.cmplt(object_hi + pad).all() && hi.cmpgt(object_lo - pad).all()
}

/// Reject distant candidates before rotating all eight body corners on every
/// pose retry. The corner of a yawed square reaches at most sqrt(2) times its
/// half-width along either axis. Round outwards and keep the full padding.
#[inline]
fn separated(p: Vec3, half_width: f32, (lo, hi): (Vec3, Vec3)) -> bool {
    let r = 1.5 * half_width + FURNITURE_MARGIN;
    p.x + r < lo.x || p.x - r > hi.x || p.z + r < lo.z || p.z - r > hi.z
}

pub(super) fn person_near(h: &IndoorHuman, bounds: (Vec3, Vec3)) -> Option<(Vec3, Vec3)> {
    // Exercise supports can displace the root and pitch the local bounds.
    // Ordinary poses, including asymmetric reaches, rotate around position.
    let half = |v: Vec3| v.x.abs().max(v.z.abs());
    let radius = half(h.bounds_min).max(half(h.bounds_max));
    if separated(h.position, radius, bounds) && h.exercise_support().is_none() {
        return None;
    }
    Some(h.bounds())
}

/// Ordinary bottom-centred furniture only. Service access, floor sockets
/// and rugs keep their wider, installation-specific tests before this point.
pub(super) fn fixture_near(object: &IndoorObject, person: (Vec3, Vec3)) -> Option<(Vec3, Vec3)> {
    if separated(
        object.position,
        0.5 * object.size.x.max(object.size.z),
        person,
    ) {
        return None;
    }
    let bounds = object.bounds();
    near_furniture(person, bounds).then_some(bounds)
}

/// The same capsule test as final placement for a simple, oriented box.
/// A worker's actual reach differs from the broader walking skeleton.
fn box_hits_body(scene: &IndoorManifest, h: &IndoorHuman, prop: &IndoorObject) -> bool {
    let tf = h.transform();
    let mut capsules = if at_workstation(h, prop) {
        worktop_capsules(h, tf, None).parts
    } else {
        collision_capsules(h)
            .into_iter()
            .map(|(a, b, r)| (tf.transform_point(a), tf.transform_point(b), r))
            .collect()
    };
    reserve_thumbs(scene.generator_version, h, tf, &mut capsules);
    let inverse = prop.transform().compute_affine().inverse();
    capsules.into_iter().any(|(a, b, r)| {
        hits_prop(
            scene,
            h,
            prop,
            inverse.transform_point3(a),
            inverse.transform_point3(b),
            r,
        )
    })
}

/// A moving chair must respect the existing space around other occupants.
/// Also test the narrow band where the padded capsule check can still hit.
pub(super) fn chair_blocks(
    scene: &IndoorManifest,
    person: &IndoorHuman,
    chair: &IndoorObject,
    (lo, hi): (Vec3, Vec3),
) -> bool {
    let Some((a, b)) = person_near(person, (lo, hi)) else {
        return false;
    };
    (a.cmplt(hi).all() && b.cmpgt(lo).all())
        || (person.neighbor == chair.neighbor
            && near_furniture((a, b), (lo, hi))
            && box_hits_body(scene, person, chair))
}

/// Test a rectangular prop against people already placed in its room.
pub(crate) fn supported_prop_clear(scene: &IndoorManifest, prop: &IndoorObject) -> bool {
    if scene.humans.is_empty() {
        return true;
    }
    let bounds = prop.bounds();
    scene
        .humans
        .iter()
        .filter(|h| h.neighbor == prop.neighbor)
        .all(|h| {
            !person_near(h, bounds).is_some_and(|a| near_furniture(a, bounds))
                || !box_hits_body(scene, h, prop)
        })
}

#[test]
fn diagonal_clearance_below_a_desk_keeps_the_full_knee_reserve() {
    let size = Vec3::new(0.457, 0.025, 0.141);
    let radius = 0.197;
    for side in [-1., 1.] {
        let hip = Vec3::new(0.08, -0.224, 0.61 * side);
        let knee = Vec3::new(-0.011, -0.195, 0.252 * side);
        assert!(local_box_hit(hip, knee, radius, size));
        assert!(clear_below(hip, knee, radius, size));
        assert!(clear_below(knee, hip, radius, size));
        // Endpoints alone would incorrectly clear a segment crossing
        // under the middle of the device.
        let across = knee.with_y(-0.14);
        assert!(!clear_below(across, across.with_z(-across.z), radius, size));
        let tangent = Vec3::new(0., -radius, 0.);
        assert!(!clear_below(hip, tangent, radius, size));
        assert!(!clear_below(hip, tangent - Vec3::Y * 0.007, radius, size));
        assert!(!clear_below(hip, knee.with_y(0.01), radius, size));
    }
}
