//! Sparse ceiling assemblies are optical surfaces, not solid reservation boxes.
//! Reuse the coverage BVH; build once per search, with no GPU or material work.
use super::*;

pub(super) fn append_ceiling(scene: &IndoorManifest, colliders: &mut Vec<Collider>) {
    let Some(ceiling) = &scene.ceiling_installation else {
        return;
    };
    let framing = ceiling.framing.as_ref().map(|f| f.geometry());
    for assembly in ceiling
        .modules
        .iter()
        .map(|module| module.geometry(scene))
        .chain(framing)
    {
        for geometry in assembly.parts.into_values() {
            append_geometry(&geometry, "ceiling", colliders);
        }
    }
}

pub(super) fn append_stair(
    stair: &crate::scene::procedural_indoor::envelope::Mezzanine,
    colliders: &mut Vec<Collider>,
) {
    use crate::scene::procedural_indoor::{envelope::mezzanine, objects::Assembly};
    let mut assembly = Assembly::default();
    mezzanine::build_for_visibility(&mut assembly, stair);
    for ((_, part), geometry) in assembly.parts {
        let label = if part == "floor" {
            "floor"
        } else {
            "other_structure"
        };
        append_geometry(&geometry, label, colliders);
    }
}

fn append_geometry(
    geometry: &crate::scene::procedural_indoor::geometry::Geometry,
    label: &'static str,
    colliders: &mut Vec<Collider>,
) {
    for indices in geometry.indices.as_chunks::<3>().0 {
        let p = indices.map(|i| Vec3::from_array(geometry.positions[i as usize]));
        colliders.push(Collider::triangle(p, label));
    }
}

pub(super) fn append_washbasin(
    o: &crate::scene::procedural_indoor::layout::IndoorObject,
    colliders: &mut Vec<Collider>,
) {
    use crate::scene::procedural_indoor::objects::public::washbasin::Washbasin;
    let p = Washbasin::for_object(o);
    let tf = o.transform();
    p.sight_triangles(o.size, |v| {
        colliders.push(Collider::triangle(v.map(|v| tf.transform_point(v)), "sink"));
    });
    p.sight_boxes(o.size, |part, half, label| {
        colliders.push(Collider {
            shape: ColliderShape::Box,
            center: tf.transform_point(part.translation),
            half,
            inverse: (tf.rotation * part.rotation).inverse(),
            label,
        });
    });
}

impl Collider {
    fn triangle(p: [Vec3; 3], label: &'static str) -> Self {
        let lo = p[0].min(p[1]).min(p[2]);
        let hi = p[0].max(p[1]).max(p[2]);
        Self {
            center: (lo + hi) * 0.5,
            half: (hi - lo) * 0.5,
            inverse: Quat::IDENTITY,
            label,
            shape: ColliderShape::Triangle(p),
        }
    }

    pub(super) fn hit(&self, origin: Vec3, ray: Vec3) -> Option<f32> {
        let [a, b, c] = match &self.shape {
            ColliderShape::Box => {
                return ray_box(
                    self.inverse * (origin - self.center),
                    self.inverse * ray,
                    self.half,
                )
            }
            ColliderShape::Louver(bank) => {
                return bank.sight_hit(
                    self.inverse * (origin - self.center),
                    self.inverse * ray,
                    self.half,
                )
            }
            ColliderShape::Triangle(points) => *points,
        };
        let ab = b - a;
        let ac = c - a;
        let p = ray.cross(ac);
        let det = ab.dot(p);
        if det.abs() < 1e-9 {
            return None;
        }
        let t = origin - a;
        let u = t.dot(p) / det;
        let q = t.cross(ab);
        let v = ray.dot(q) / det;
        if !(0.0..=1.).contains(&u) || v < 0. || u + v > 1. {
            return None;
        }
        let distance = ac.dot(q) / det;
        (distance > 0.0002).then_some(distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    mod stair_treads;
    use crate::scene::procedural_indoor::{
        architecture::ceiling::{
            CeilingDetail, CeilingInstallation, CeilingModule, CeilingShape, CeilingSystem,
        },
        layout::IndoorLayout,
    };

    #[test]
    fn washbasin_visibility_preserves_the_open_knee_space_and_recessed_bowl() {
        use crate::scene::procedural_indoor::{
            layout::ObjectKind,
            objects::{audit, public::washbasin::Washbasin},
        };
        for seed in 0..36 {
            let mut o = audit::fixture(ObjectKind::HandwashBasin, seed);
            o.position = Vec3::new(0.9, 0.48, -1.6);
            o.yaw = 0.17 + seed as f32 * 0.55;
            let tf = o.transform();
            let p = Washbasin::for_object(&o);
            let mut colliders = Vec::new();
            append_washbasin(&o, &mut colliders);
            assert!(colliders.len() < 310);
            let bvh = index::Index::new(&colliders);
            let trace = |from, dir| {
                bvh.closest(
                    &colliders,
                    tf.transform_point(from),
                    tf.rotation * dir,
                    3.,
                    false,
                )
                .map(|(id, t)| (colliders[id].label, t))
            };
            assert!(trace(Vec3::new(0., 0.012, o.size.z), Vec3::NEG_Z).is_none());
            let start = Vec3::new(p.waste_center_m.x, p.deck_m, p.waste_center_m.y);
            let (label, t) = trace(start, Vec3::NEG_Y).unwrap();
            assert_eq!(label, "sink");
            assert!((p.depth_m - t).abs() < 0.001);
            let mount = p.tap_mount(o.size, 0);
            let (label, t) = trace(mount + Vec3::new(0., 0.022, 0.15), Vec3::NEG_Z).unwrap();
            assert_eq!(label, "faucet");
            assert!(t < 0.149);
        }
    }

    #[test]
    fn stair_hall_coverage_sees_open_air_below_treads_and_their_actual_top() {
        use crate::scene::procedural_indoor::envelope::mezzanine::{
            stair_hall::Section, StairStructure,
        };
        let stair = (0..64)
            .map(|s| Section::sample(s).flight(s, bevy_zeroverse_capture::GENERATOR_VERSION))
            .find(|m| {
                m.construction.as_ref().unwrap().stair_structure == StairStructure::OpenStringer
            })
            .unwrap();
        let mut colliders = vec![];
        append_stair(&stair, &mut colliders);
        let (lo, hi) = stair.treads().nth(3).unwrap();
        let middle = (lo + hi) * 0.5;
        let mut cross = Vec3::X;
        if stair.stair_axis == 0 {
            cross = Vec3::Z;
        }
        // Same vertical half-space the collision prisms deliberately reserve.
        // A horizontal ray between landing columns and well below the tread is open.
        let start = middle.with_y(0.16) - cross * (stair.stair_width() * 0.5 + 0.25);
        assert!(colliders.iter().all(|c| c
            .hit(start, cross)
            .is_none_or(|d| d > stair.stair_width() + 0.5)));
        let origin = middle.with_y(hi.y + 0.50);
        let (distance, label) = colliders
            .iter()
            .filter_map(|c| c.hit(origin, Vec3::NEG_Y).map(|d| (d, c.label)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        assert_eq!(label, "floor");
        assert!((distance - 0.50).abs() < 1e-4);
    }

    #[test]
    fn actual_ceiling_geometry_occludes_but_empty_reservation_space_does_not() {
        let mut scene =
            IndoorManifest::generate_with_humans(3, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let module = CeilingModule {
            suspension: None,
            system: CeilingSystem::Conduit,
            center: Vec3::new(0., 2.7, 0.),
            size: Vec3::new(3., 0.15, 0.8),
            support_top_m: 3.,
            pitch_m: 0.5,
            thickness_m: 0.01,
            seed: 3,
            detail: Some(CeilingDetail {
                finish: 0,
                shape: CeilingShape::Conduit {
                    count: 1,
                    radius_m: 0.012,
                    bend: 0.,
                    rise: 0.,
                    junction_pitch_m: 0.75,
                },
            }),
        };
        let bounds = module.bounds();
        scene.ceiling_installation = Some(CeilingInstallation {
            room_grid: None,
            framing: None,
            exposed_slab: true,
            modules: vec![module],
        });
        let mut colliders = Vec::new();
        append_ceiling(&scene, &mut colliders);
        let index = index::Index::new(&colliders);
        // Both rays cross the conservative reservation; only one hits the pipe.
        for (origin, occupied) in [
            (Vec3::new(0.1, 2., 0.), true),
            (Vec3::new(0.1, 2., 0.3), false),
        ] {
            assert!(ray_box(
                origin - (bounds.0 + bounds.1) * 0.5,
                Vec3::Y,
                (bounds.1 - bounds.0) * 0.5
            )
            .is_some());
            let hit = index.closest(&colliders, origin, Vec3::Y, 2., false);
            assert_eq!(hit.is_some(), occupied, "origin={origin:?}");
        }
        // BVH decisions must match a direct all-triangle oracle, including thin
        // suspension rods, grazing rays and the backsides seen by a ceiling lens.
        for x in 0..24 {
            for z in 0..17 {
                for y in [2., 4.] {
                    let origin =
                        Vec3::new((x as f32 / 23. - 0.5) * 3.4, y, (z as f32 / 16. - 0.5) * 1.);
                    let ray = if y < 3. { Vec3::Y } else { Vec3::NEG_Y };
                    let scalar = colliders
                        .iter()
                        .enumerate()
                        .filter_map(|(i, c)| c.hit(origin, ray).filter(|&d| d < 3.).map(|d| (i, d)))
                        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                    assert_eq!(index.closest(&colliders, origin, ray, 3., false), scalar);
                }
            }
        }
    }

    #[test]
    fn roof_frame_visibility_uses_open_web_triangles_from_both_sides() {
        use crate::scene::procedural_indoor::{
            architecture::ceiling::framing::{
                CeilingFraming, FrameMember, FrameRole, FrameSection,
            },
            materials::Surface,
        };
        let mut scene =
            IndoorManifest::generate_with_humans(3, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let member = FrameMember {
            top: [
                Vec3::new(-2., 4., -0.15),
                Vec3::new(2., 4., -0.15),
                Vec3::new(2., 4., 0.15),
                Vec3::new(-2., 4., 0.15),
            ],
            depth: 0.5,
            role: FrameRole::Rafter,
            section: FrameSection::OpenWeb,
            material: Surface::Metal,
            finish: 0,
            web_pitch: 1.,
        };
        scene.ceiling_installation = Some(CeilingInstallation {
            room_grid: None,
            exposed_slab: true,
            modules: vec![],
            framing: Some(CeilingFraming {
                roof_material: Surface::Metal,
                members: vec![member.clone()],
            }),
        });
        let mut colliders = Vec::new();
        append_ceiling(&scene, &mut colliders);
        assert!(!colliders.is_empty());
        let index = index::Index::new(&colliders);
        for (t, u, occupied) in [(0.37, 0.5, false), (0.37, 0.22, true), (-0.002, 0.22, true)] {
            for (y, ray) in [(2., Vec3::Y), (5., Vec3::NEG_Y)] {
                let origin = member.point(t, u, 0.).with_y(y);
                let hit = index.closest(&colliders, origin, ray, 4., false);
                assert_eq!(hit.is_some(), occupied, "origin={origin:?}");
                let oracle = colliders
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| c.hit(origin, ray).map(|d| (i, d)))
                    .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                assert_eq!(hit, oracle);
            }
        }
    }
}
