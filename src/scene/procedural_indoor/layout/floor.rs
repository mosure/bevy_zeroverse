//! Floor outlets precede cable routing. Entrance mats are fitted afterward so
//! they can clear installed leads as well as occupants, steps and door hardware.
use super::*;
mod accent;
pub mod area;
pub(crate) mod entry;

pub(super) const DETAIL_CLEARANCE_M: f32 = 0.025;
const FOOT_MARGIN: Vec3 = Vec3::new(0.03, 0.005, 0.03);

fn outlet_yaw(furniture_yaw: f32, r: &mut impl Rng) -> f32 {
    if r.random_bool(0.28) {
        r.random_range(-std::f32::consts::PI..std::f32::consts::PI)
    } else {
        furniture_yaw
            + r.random_range(0..4) as f32 * std::f32::consts::FRAC_PI_2
            + r.random_range(-0.16..0.16)
    }
}

pub(crate) fn detail_clear(scene: &IndoorManifest, o: &IndoorObject) -> bool {
    // Loose entrance mats register their walking surface after other objects
    // settle. They still require the full loose-item furniture and foot checks.
    if let Some(support) = scene.rug_supports.iter().find(|s| {
        s.object == o.id
            && super::super::objects::floor::rug::entry::Stock::of(o).is_none()
            && **s == area::RugSupport::from_object(o)
    }) {
        return scene.placement_clear_internal(o, DETAIL_CLEARANCE_M, true)
            && scene.floor_support_clear(o.bounds().0, o.bounds().1)
            && support.ceiling_clear(scene);
    }
    if o.solid || o.support.is_some() || o.neighbor || !scene.placement_clear(o, DETAIL_CLEARANCE_M)
    {
        return false;
    }
    let (lo, hi) = o.bounds();
    if !scene.floor_support_clear(lo, hi) {
        return false;
    }
    let pad = FOOT_MARGIN;
    if scene
        .objects
        .iter()
        .filter(|p| p.id != o.id && matches!(p.kind, ObjectKind::Rug | ObjectKind::FloorOutlet))
        .any(|p| {
            let (a, b) = p.bounds();
            lo.cmplt(b + pad).all() && hi.cmpgt(a - pad).all()
        })
    {
        return false;
    }
    scene.humans.iter().all(|h| {
        clear_of_person(o, (lo, hi), h.bounds(), || {
            let tf = h.transform();
            super::super::humans::collision_capsules(h)
                .into_iter()
                .map(move |(a, b, r)| (tf.transform_point(a), tf.transform_point(b), r))
        })
    })
}

/// Use the same gap when installing the cover and when a person turns
/// after installation. The broad phase includes the arms, so defer building
/// the world-space capsules and check their actual height above the floor.
pub(in super::super) fn clear_of_person<I: Iterator<Item = (Vec3, Vec3, f32)>>(
    o: &IndoorObject,
    (lo, hi): (Vec3, Vec3),
    (a, b): (Vec3, Vec3),
    capsules: impl FnOnce() -> I,
) -> bool {
    let outlet = o.kind == ObjectKind::FloorOutlet;
    let broad = if outlet {
        FOOT_MARGIN.with_y(0.01)
    } else {
        FOOT_MARGIN
    };
    if !lo.cmplt(b + broad).all() || !hi.cmpgt(a - broad).all() {
        return true;
    }
    // On a rotated outlet either padded box can extend past the other.
    // Check both the room-space foot clearance and the cover in its own axes.
    let inv = outlet.then(|| o.transform().compute_affine().inverse());
    !capsules().any(|(a, b, r)| {
        let padding = FOOT_MARGIN + Vec3::splat(r);
        segment_hits_box(a, b, lo - padding, hi + padding)
            || inv.is_some_and(|inv| {
                super::super::humans::local_box_hit(
                    inv.transform_point3(a),
                    inv.transform_point3(b),
                    r,
                    o.size,
                )
            })
    })
}

impl IndoorManifest {
    pub(super) fn finish_floor_outlets(&mut self) {
        let used: std::collections::BTreeSet<_> = self
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Cable)
            .filter_map(|o| o.cable_target)
            .collect();
        let candidates: Vec<_> = self
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::FloorOutlet && !used.contains(&o.id))
            .cloned()
            .collect();
        for mut o in candidates {
            o.variant |= 8;
            o.size.y = 0.006;
            // A nearby lead may cross the recessed, open service box. Closing
            // that cover must not invalidate an already accepted wire route.
            if equipment::cables_clear_proposed_prop(self, &o) {
                let id = o.id;
                self.objects[id] = o;
            }
        }
    }
    pub(super) fn furnish_floor_details(&mut self) {
        let mut rng = stream(self.seed, 7330);
        let anchors: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && matches!(
                        o.kind,
                        ObjectKind::Sofa
                            | ObjectKind::Bench
                            | ObjectKind::CoffeeTable
                            | ObjectKind::Desk
                            | ObjectKind::Table
                    )
            })
            .cloned()
            .collect();
        let mut rugs = 0;
        for anchor in &anchors {
            if rugs >= 3
                || !rng.random_bool(
                    if matches!(anchor.kind, ObjectKind::Sofa | ObjectKind::CoffeeTable) {
                        0.80
                    } else {
                        0.12
                    },
                )
            {
                continue;
            }
            for _ in 0..10 {
                // Log-scale sampling retains small mats, long runners and broad
                // accent rugs without concentrating proposals on large areas.
                let width = rng.random_range(0.60_f32.ln()..3.8_f32.ln()).exp();
                let aspect = rng
                    .random_range((0.45 / width).max(0.28).ln()..(2.8 / width).min(1.35).ln())
                    .exp();
                let size = Vec3::new(width, rng.random_range(0.004..0.011), width * aspect);
                let (p, yaw) = accent::beside(anchor, size.xz(), &mut rng);
                let mut rug = self.floor_candidate(ObjectKind::Rug, p, size, yaw, &mut rng);
                rug.solid = false;
                if detail_clear(self, &rug) {
                    self.objects.push(rug);
                    rugs += 1;
                    break;
                }
            }
        }
        // Only powered work surfaces request service outlets; no random sockets
        // in circulation paths. Wider boxes can accept two independently routed plugs.
        let powered: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && o.support.is_some()
                    && matches!(
                        o.kind,
                        ObjectKind::Monitor | ObjectKind::PowerStrip | ObjectKind::Projector
                    )
            })
            .map(|o| o.support.unwrap())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        if powered.is_empty() {
            return;
        }
        let standard = super::decor::electrical_standard(self.seed);
        // Changing a loose mat's admission attempts must not resample socket proposals.
        let mut rng = stream(self.seed, 0x464c_4f52_504f_5752);
        let mut installed = 0;
        for id in powered {
            if installed >= 4 || !rng.random_bool(0.66) {
                continue;
            }
            let parent = self.objects[id].clone();
            let first_side = rng.random_range(0..4);
            let direction = if rng.random_bool(0.5) { 1 } else { 3 };
            for attempt in 0..16 {
                // Stratify all sides without always favoring the desk's rear.
                let side = (first_side + attempt * direction) % 4;
                let size = Vec3::new(
                    rng.random_range(0.16..0.24),
                    rng.random_range(0.07..0.12),
                    rng.random_range(0.16..0.24),
                );
                let gap = rng.random_range(0.14..0.30);
                let along = rng.random_range(-0.42..0.42);
                let local = match side {
                    0 => Vec3::new(along * parent.size.x, 0., -parent.size.z * 0.5 - gap),
                    1 => Vec3::new(-parent.size.x * 0.5 - gap, 0., along * parent.size.z),
                    2 => Vec3::new(parent.size.x * 0.5 + gap, 0., along * parent.size.z),
                    _ => Vec3::new(along * parent.size.x, 0., parent.size.z * 0.5 + gap),
                };
                let p = parent.transform().transform_point(local).with_y(0.);
                let mut o = self.floor_candidate(
                    ObjectKind::FloorOutlet,
                    p,
                    size,
                    outlet_yaw(parent.yaw, &mut rng),
                    &mut rng,
                );
                o.solid = false;
                o.variant = super::super::objects::floor::service::installed_variant(
                    rng.random_range(0..3),
                    standard,
                );
                if detail_clear(self, &o) {
                    self.objects.push(o);
                    installed += 1;
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_turn_keeps_both_feet_clear_of_the_installed_cover() {
        fn check(s: &IndoorManifest) {
            let mut outlets = s
                .objects
                .iter()
                .filter(|o| o.kind == ObjectKind::FloorOutlet)
                .peekable();
            assert!(
                !s.humans.is_empty() && outlets.peek().is_some(),
                "{}",
                s.seed
            );
            assert!(outlets.all(|o| detail_clear(s, o)), "{}", s.seed);
        }
        // Preserve the original fitted covers. The new conference seating
        // in 1659287 has no floor outlets, so exercise a second occupied
        // conference room with two service boxes in the live layout.
        check(&IndoorManifest::furnished_557(
            1659287,
            IndoorLayout::Mixed,
            0.65,
            0.45,
        ));
        for seed in [372806, 1655002, 1655874, 1659307, 1662953] {
            let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.45)
                .unwrap();
            check(&s);
            crate::scene::procedural_indoor::validation::validate_layout(&s).unwrap();
        }
    }

    #[test]
    fn later_furniture_cannot_cover_an_accepted_floor_detail() {
        let mut scene =
            IndoorManifest::generate_with_humans(29, IndoorLayout::Lounge, 0.5, 0, 0.).unwrap();
        // Isolate the floor fixture while retaining the room's real slab and portals.
        scene.objects.clear();
        scene.rug_supports.clear();
        let mut mat = super::super::super::objects::audit::fixture(ObjectKind::Rug, 29);
        mat.id = 0;
        mat.size = Vec3::new(0.65, 0.006, 0.46);
        mat.solid = false;
        let mut prop = mat.clone();
        prop.id = 1;
        prop.kind = ObjectKind::Plant;
        prop.solid = true;
        prop.size = Vec3::new(0.08, 0.15, 0.08);
        let mut sites = (-4..=4).flat_map(|x| (-4..=4).map(move |z| Vec2::new(x as f32, z as f32)));
        assert!(sites.any(|p| {
            mat.position = Vec3::new(p.x, scene.floor_height(p), p.y);
            prop.position = mat.position;
            detail_clear(&scene, &mat) && scene.placement_clear(&prop, 0.025)
        }));
        scene.objects.push(mat);
        assert!(!scene.placement_clear(&prop, 0.025));
        scene.objects.pop();
        assert!(scene.placement_clear(&prop, 0.025));
    }
    #[test]
    fn floor_details_have_support_clearance_and_routable_ports() {
        let mut rugs = 0;
        let mut outlets = 0;
        let mut wired = 0;
        for seed in 0..96 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.75, 0, 0.35)
                    .unwrap();
            for o in &scene.objects {
                if !matches!(o.kind, ObjectKind::Rug | ObjectKind::FloorOutlet) {
                    continue;
                }
                if o.kind == ObjectKind::Rug {
                    rugs += 1;
                } else {
                    outlets += 1;
                }
                assert!(detail_clear(&scene, o), "seed {seed} {:?} {}: layout {:?}, solid {}, support {:?}, neighbor {}, placement {}, floor {}, bounds {:?}, people {:?}", o.kind, o.id, scene.layout, o.solid, o.support, o.neighbor, scene.placement_clear(o,0.025),scene.floor_support_clear(o.bounds().0,o.bounds().1),o.bounds(),scene.humans.iter().map(|h|(h.id,h.bounds())).collect::<Vec<_>>());
                let a = super::super::super::objects::build_object(o);
                let (lo, hi) = a.bounds();
                assert!(
                    lo.y.abs() < 0.001 && hi.y <= o.size.y + 0.001,
                    "mesh/support mismatch {lo}..{hi}"
                );
            }
            for cable in scene.objects.iter().filter(|o| o.kind == ObjectKind::Cable) {
                if scene.objects[cable.cable_target.unwrap()].kind == ObjectKind::FloorOutlet {
                    wired += 1;
                    let target = &scene.objects[cable.cable_target.unwrap()];
                    let socket = cable.cable_target_socket.expect("fitted floor outlet");
                    let p =
                        super::super::super::objects::floor::service::parameters(target).unwrap();
                    assert!(p.open && usize::from(socket) < p.socket_count);
                    assert_eq!(
                        scene
                            .objects
                            .iter()
                            .filter(|o| o.cable_target == Some(target.id)
                                && o.cable_target_socket == Some(socket))
                            .count(),
                        1
                    );
                    assert!(equipment::cable_route_clear(&scene, cable));
                    let mut invalid = scene.clone();
                    invalid.objects[cable.cable_target.unwrap()].variant |= 8;
                    assert!(
                        !equipment::cable_route_clear(&invalid, cable),
                        "a closed lid cannot accept a plug"
                    );
                }
            }
        }
        assert!(
            rugs >= 15 && outlets >= 35,
            "sparse floor detail: rugs={rugs} outlets={outlets}"
        );
        assert!(
            wired >= 10,
            "floor cables are not reaching their real sockets: {wired}"
        );
    }
}

#[cfg(test)]
mod closure_regression {
    use super::*;
    #[test]
    fn rotated_service_box_respects_seated_diner_clearance() {
        use super::super::super::{
            humans, items::distribution::ClutterSettings, objects, validation,
        };
        let mut scene = IndoorManifest::generate_with_clutter(
            452069,
            IndoorLayout::Cafe,
            0.90,
            0,
            0.35,
            ClutterSettings {
                probability: 1.,
                minimum: 0.8,
                maximum: 1.,
                ..default()
            },
        )
        .unwrap();
        validation::validate_layout(&scene).unwrap();

        // Reoffer the exact closed cover from the failure, independently of
        // the replacement outlet and downstream wire routing.
        let mut cover = objects::audit::fixture(ObjectKind::FloorOutlet, 91);
        cover.solid = false;
        cover.position = Vec3::new(4.0004864, 0., 0.40877765);
        cover.yaw = -0.722842;
        cover.size = Vec3::new(0.1610216, 0.006, 0.20485105);
        cover.id = 0;
        scene.objects.clear();
        scene.rug_supports.clear();
        let diners = std::mem::take(&mut scene.humans);
        assert!(detail_clear(&scene, &cover));

        // Keep the measured cover, but anchor the near miss to the actual
        // seated anatomy. Moving tables must not turn this into an empty test.
        let mut diner = diners.into_iter().find(|h| h.pose.seated()).unwrap();
        diner.chair = None;
        let capsules = humans::collision_capsules(&diner);
        let rot = diner.transform().rotation;
        let (foot, radius) = capsules
            .iter()
            .flat_map(|&(a, b, r)| [(a, r), (b, r)])
            .filter(|(p, r)| p.y <= cover.size.y + *r)
            .max_by(|(a, r), (b, s)| ((rot * *a).z + *r).total_cmp(&((rot * *b).z + *s)))
            .unwrap();
        // Two millimetres inside the expanded, rotated corner. The previous
        // world-space box test (even with its margin) misses the entire leg.
        let corner = (-0.5 * cover.size - Vec3::splat(radius - 0.002)).with_y(0.);
        diner.position = (cover.transform().transform_point(corner) - rot * foot).with_y(0.);
        let tf = diner.transform();
        let (lo, hi) = cover.bounds();
        for (a, b, r) in capsules {
            let pad = Vec3::new(0.03, 0.005, 0.03) + Vec3::splat(r);
            assert!(!segment_hits_box(
                tf.transform_point(a),
                tf.transform_point(b),
                lo - pad,
                hi + pad
            ));
        }
        assert!(humans::placement_clear(&scene, &diner));
        scene.humans.push(diner);
        assert!(!detail_clear(&scene, &cover));
        scene.objects.push(cover);
        assert!(scene
            .humans
            .iter()
            .any(|h| !humans::placement_clear(&scene, h)));
    }

    #[test]
    fn floor_box_orientation_includes_aligned_quarter_turns_and_free_installations() {
        let mut quadrants = std::collections::BTreeSet::new();
        let mut unaligned = 0;
        let yaw = 0.73;
        for seed in 0..512 {
            let a = outlet_yaw(yaw, &mut stream(seed, 9123));
            assert_eq!(a, outlet_yaw(yaw, &mut stream(seed, 9123)));
            let quarter = (a - yaw) / std::f32::consts::FRAC_PI_2;
            quadrants.insert((quarter.round() as i32).rem_euclid(4));
            unaligned += usize::from((quarter - quarter.round()).abs() > 0.15);
        }
        assert_eq!(quadrants.len(), 4);
        assert!(unaligned > 50 && unaligned < 200, "{unaligned}");
    }
    #[test]
    fn closing_unused_floor_boxes_preserves_adjacent_wire_clearance() {
        let scene = IndoorManifest::generate(98, IndoorLayout::Conference, 1., 0).unwrap();
        super::super::super::validation::validate_layout(&scene).unwrap();
        for wire in scene.objects.iter().filter(|o| o.kind == ObjectKind::Cable) {
            assert!(equipment::cable_route_clear(&scene, wire));
        }
    }
}
