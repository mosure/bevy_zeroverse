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

pub(super) fn append_shades(scene: &IndoorManifest, colliders: &mut Vec<Collider>) {
    use crate::scene::procedural_indoor::objects::{tables::bistro, Assembly};
    if let Some(cover) =
        crate::scene::procedural_indoor::envelope::courtyard::Overhead::for_scene(scene)
    {
        let mut assembly = Assembly::default();
        cover.build(&mut assembly);
        for ((_, label), geometry) in assembly.parts {
            let class = match crate::scene::procedural_indoor::objects::part_label(&label) {
                "window" => "window",
                "blinds" => "blinds",
                _ => "other_structure",
            };
            append_geometry(&geometry, class, colliders);
        }
    }
    for (table, shade) in bistro::installations(scene) {
        let mut assembly = Assembly::default();
        shade.install(&mut assembly, table);
        for geometry in assembly.parts.into_values() {
            append_geometry(&geometry, "other_structure", colliders);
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

/// Pierced and bent pieces are mostly air. Trace the same faces as the
/// renderer, including the bore lining and foot, once per placement search.
pub(super) fn append_sculpture(
    scene: &IndoorManifest,
    o: &crate::scene::procedural_indoor::layout::IndoorObject,
    colliders: &mut Vec<Collider>,
) {
    use crate::scene::procedural_indoor::objects;
    let tf = o.transform();
    let mut assembly = objects::Assembly::default();
    objects::public::sculpture::build(&mut assembly, o, scene.generator_version);
    for mut g in assembly.parts.into_values() {
        for pos in &mut g.positions {
            *pos = tf.transform_point(Vec3::from(*pos)).to_array();
        }
        append_geometry(&g, o.kind.class_name(), colliders);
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
            ColliderShape::AxisAlignedBox => return ray_box(origin - self.center, ray, self.half),
            ColliderShape::Box => {
                return ray_box(
                    self.inverse * (origin - self.center),
                    self.inverse * ray,
                    self.half,
                )
            }
            ColliderShape::Section(cut) => {
                let p = self.inverse * (origin - self.center);
                let d = self.inverse * ray;
                return cut.first_surface(p, d, self.half, box_interval(p, d, self.half)?);
            }
            ColliderShape::Partition(cut) => {
                let p = origin - self.center;
                return cut.first_surface(p, ray, self.half, box_interval(p, ray, self.half)?);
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
    fn courtyard_upper_window_rays_reach_the_recessed_panes_and_mullions() {
        use crate::scene::procedural_indoor::{
            envelope::{courtyard::Overhead, ray_triangle},
            materials::Surface,
            objects::Assembly,
        };
        let mut glass = 0;
        let mut frame = 0;
        let mut wall = 0;
        let mut blinds = 0;
        for seed in 0..48 {
            let s =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                    .unwrap();
            let Some(cover @ Overhead::Wing(w)) = Overhead::for_scene(&s) else {
                continue;
            };
            let mut a = Assembly::default();
            cover.build(&mut a);
            let coverage = Coverage::new(&s);
            let ray = -w.normal;
            for k in 0..69 {
                let x = ((k as f32 + 0.255) / 69. - 0.5) * w.width;
                let from =
                    w.origin + w.normal * 0.042 + Vec3::Y * 1.68 + Vec3::Y.cross(w.normal) * x;
                let (d, surface, part) = a
                    .parts
                    .iter()
                    .filter_map(|((m, key), g)| {
                        let d = g
                            .indices
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .filter_map(|&t| {
                                ray_triangle(
                                    from,
                                    ray,
                                    t.map(|i| Vec3::from(g.positions[i as usize])),
                                )
                            })
                            .min_by(f32::total_cmp)?;
                        Some((
                            d,
                            *m,
                            crate::scene::procedural_indoor::objects::part_label(key),
                        ))
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .expect("unsealed upper facade");
                let measured = coverage.first_hit(from, ray, 0.5).unwrap();
                assert!(
                    (d - measured).abs() < 1e-4,
                    "seed {seed}: {d} vs {measured}"
                );
                match (part, surface) {
                    ("window", Surface::Glass) => glass += 1,
                    ("window", Surface::Metal) => frame += 1,
                    ("blinds", Surface::Metal | Surface::FabricAlt) => blinds += 1,
                    ("other_structure", _) => wall += 1,
                    _ => panic!("seed {seed}: unexpected {part} with {surface:?}"),
                }
                assert_eq!(coverage.content_label(from, ray), part, "seed {seed}");
            }
        }
        eprintln!(
            "courtyard upper rays: {glass} panes {frame} mullions {wall} masonry {blinds} blinds"
        );
        assert!(glass > 100 && frame > 5 && wall > 50 && blinds > 20);
    }

    #[test]
    fn courtyard_open_shades_block_rays_only_on_the_installed_geometry() {
        use crate::scene::procedural_indoor::{
            envelope::{courtyard::Overhead, ray_triangle},
            objects::Assembly,
        };
        let mut covered = [0; 2];
        let mut open = [0; 2];
        for seed in 0..96 {
            let s =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                    .unwrap();
            let Some(shade) = Overhead::for_scene(&s) else {
                continue;
            };
            let index = match shade {
                Overhead::Sail(_) => 0,
                Overhead::Louvers(_) => 1,
                Overhead::Wing(_) => continue,
            };
            let roof = s.envelope.as_ref().unwrap().courtyard.unwrap();
            let mut a = Assembly::default();
            shade.build(&mut a);
            let coverage = Coverage::new(&s);
            let triangles = a
                .parts
                .values()
                .flat_map(|g| {
                    g.indices
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .map(move |ids| ids.map(|i| Vec3::from(g.positions[i as usize])))
                })
                .collect::<Vec<_>>();
            for k in 0..196 {
                let uv = Vec2::new((k % 14) as f32 + 0.43, (k / 14) as f32 + 0.62) / 14.;
                let p = roof.min + uv * (roof.max - roof.min);
                let from = Vec3::new(p.x, s.room_size.y - 0.021, p.y);
                if s.objects.iter().any(|o| {
                    let (lo, hi) = o.bounds();
                    hi.y >= from.y && p.cmpge(lo.xz() - 0.05).all() && p.cmple(hi.xz() + 0.05).all()
                }) {
                    continue;
                }
                let expected = triangles
                    .iter()
                    .filter_map(|&t| ray_triangle(from, Vec3::Y, t))
                    .min_by(f32::total_cmp);
                let hit = coverage.first_hit(from, Vec3::Y, 2.5);
                match (expected, hit) {
                    (Some(a), Some(b)) if (a - b).abs() < 0.001 => covered[index] += 1,
                    (None, None) => open[index] += 1,
                    pair => panic!("shade seed {seed}, from {from}, {pair:?}"),
                }
            }
        }
        eprintln!("courtyard sail and louver optical rays: {covered:?} blocked {open:?} clear");
        assert!(covered.into_iter().all(|n| n > 45) && open.into_iter().all(|n| n > 300));
    }
    #[test]
    fn courtyard_sight_lines_cross_the_canopy_box_only_at_the_actual_fabric() {
        use crate::scene::procedural_indoor::{
            envelope::ray_triangle,
            objects::{tables::bistro, Assembly},
        };
        let mut compared = 0;
        for seed in 0..96 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                    .unwrap();
            let Some((table, shade)) = bistro::installations(&scene).next() else {
                continue;
            };
            let mut mesh = Assembly::default();
            shade.install(&mut mesh, table);
            let coverage = Coverage::new(&scene);
            let r = shade.radius;
            let mut clear = 0;
            let mut shaded = 0;
            for iz in -7..=7 {
                for ix in -7..=7 {
                    let xz = Vec2::new(ix as f32 + 0.21, iz as f32 - 0.13) * (r / 7.4);
                    let from = table.position + Vec3::new(xz.x, 1.95, xz.y);
                    let expected = mesh
                        .parts
                        .values()
                        .flat_map(|g| {
                            g.indices.as_chunks::<3>().0.iter().filter_map(|f| {
                                ray_triangle(
                                    from,
                                    Vec3::Y,
                                    f.map(|idx| Vec3::from_array(g.positions[idx as usize])),
                                )
                            })
                        })
                        .min_by(f32::total_cmp);
                    let actual =
                        coverage.first_hit(from, Vec3::Y, shade.edge + shade.rise + 0.04 - from.y);
                    if let Some(t) = expected {
                        assert!(
                            actual.is_some_and(|v| (v - t).abs() < 0.0001),
                            "{seed}, {from}, {t} vs {actual:?}"
                        );
                        shaded += 1;
                    } else {
                        assert!(actual.is_none(), "blocked sky at {seed} {from}");
                        clear += 1;
                    }
                }
            }
            assert!(clear > 10 && shaded > 100);
            compared += 1;
            if compared == 4 {
                break;
            }
        }
        assert_eq!(compared, 4);
    }

    #[test]
    fn courtyard_art_allows_sight_lines_through_open_work() {
        use crate::scene::procedural_indoor::{
            envelope::ray_triangle, layout::ObjectKind, objects,
        };
        let mut pieces = 0;
        let mut through = 0;
        let mut solid = 0;
        for seed in 0..120 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                    .unwrap();
            let Some(o) = scene.objects.iter().find(|o| {
                o.kind == ObjectKind::Sculpture && o.variant == objects::public::sculpture::OUTDOOR
            }) else {
                continue;
            };
            let mesh = objects::build_manifest_object(&scene, o);
            let tf = o.transform();
            let coverage = Coverage::new(&scene);
            let direction = tf.rotation * Vec3::Z;
            let mut faces = Vec::new();
            for g in mesh.parts.values() {
                for face in g.indices.as_chunks::<3>().0 {
                    faces.push(
                        face.map(|i| tf.transform_point(Vec3::from(g.positions[i as usize]))),
                    );
                }
            }
            for j in 0..11 {
                for i in 0..11 {
                    let local = Vec3::new(
                        (i as f32 + 0.43) / 11. - 0.5,
                        (j as f32 + 0.57) / 11.,
                        -0.51,
                    );
                    let from = tf.transform_point(local * o.size);
                    let distance = o.size.z * 1.02;
                    let t = faces
                        .iter()
                        .filter_map(|f| ray_triangle(from, direction, *f))
                        .filter(|t| *t < distance)
                        .min_by(f32::total_cmp);
                    let result = coverage.first_hit(from, direction, distance);
                    if let Some(t) = t {
                        assert!(
                            result.is_some_and(|d| (t - d).abs() < 1e-4),
                            "seed {seed} ray {local} {t} vs {result:?}"
                        );
                        solid += 1;
                    } else {
                        assert!(result.is_none(), "seed {seed} blocked opening at {local}");
                        through += 1;
                    }
                }
            }
            pieces += 1;
            if pieces == 12 {
                break;
            }
        }
        eprintln!("courtyard sculptures {pieces}, {through} open and {solid} occupied rays");
        assert_eq!(pieces, 12);
        assert!(through > 150 && solid > 150);
    }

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
