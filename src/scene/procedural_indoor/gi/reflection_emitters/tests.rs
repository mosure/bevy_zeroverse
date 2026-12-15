use super::*;
use crate::scene::procedural_indoor::photometry::source_color;
use architecture::fixtures::{parameters_at, FixtureShape};

fn scene(shape: FixtureShape) -> IndoorManifest {
    let mut scene = IndoorManifest::generate_with_humans(
        6,
        super::super::super::layout::IndoorLayout::Mixed,
        0.65,
        0,
        0.,
    )
    .unwrap();
    scene.program.as_mut().unwrap().fixture_size = Vec2::splat(0.6);
    scene.seed = (0..256)
        .find(|&seed| {
            scene.seed = seed;
            let first = architecture::fixture_positions(&scene)[0];
            parameters_at(&scene, first).shape == shape
        })
        .unwrap();
    scene
}

// Independent f64 triangle oracle, using the actual submitted fixture indices.
fn hit(points: [Vec3; 3], origin: Vec3, direction: Vec3, max: f64) -> Option<f64> {
    let [a, b, c] = points.map(|p| p.as_dvec3());
    let origin = origin.as_dvec3();
    let direction = direction.as_dvec3();
    let (ab, ac) = (b - a, c - a);
    let p = direction.cross(ac);
    let det = ab.dot(p);
    if det <= 1e-9 {
        return None;
    }
    let delta = origin - a;
    let u = delta.dot(p) / det;
    let q = delta.cross(ab);
    let v = direction.dot(q) / det;
    let distance = ac.dot(q) / det;
    (u >= 0. && v >= 0. && u + v <= 1. && distance > 0.0002 && distance < max).then_some(distance)
}

#[test]
fn visible_reflection_selects_the_nearest_front_face_and_keeps_opaque_ties() {
    let face = |height, material| Triangle {
        a: Vec3::new(-1., height, -1.),
        ab: Vec3::X * 3.,
        ac: Vec3::Z * 3.,
        normal: Vec3::NEG_Y,
        uv: [Vec2::ZERO; 3],
        material,
    };
    let mut emitters = ReflectionEmitters {
        triangles: vec![face(3., 0), face(2., 1)],
        nodes: Vec::new(),
        emission: vec![Vec3::Z * 80., Vec3::X * 40.],
    };
    emitters.nodes = bvh::build_probe_tree(&mut emitters.triangles);
    let mut scene = super::super::tests::empty();
    scene.materials.push(DiffuseMaterial {
        albedo: Vec3::ZERO,
        emission: Vec3::Y * 2.,
        uv_transform: Affine2::IDENTITY,
        base_map: None,
        emission_map: EmissionMap::Uniform,
    });
    for (height, expected) in [(1., Vec3::Y * 2.), (2., Vec3::Y * 2.), (4., Vec3::X * 40.)] {
        scene.triangles = vec![face(height, 0)];
        drop(scene.build_bvh());
        assert_eq!(
            scene.visible_reflection(Vec3::ZERO, Vec3::Y, 0., &emitters),
            expected
        );
    }
}

#[test]
fn all_fixture_reflections_match_emissive_meshes_and_photometry() {
    for shape in [
        FixtureShape::Panel,
        FixtureShape::Louver,
        FixtureShape::Downlight,
        FixtureShape::Drum,
        FixtureShape::Ring,
        FixtureShape::Tube,
    ] {
        let scene = scene(shape);
        let emitters = ReflectionEmitters::new(&scene);
        let positions = architecture::fixture_positions(&scene);
        let mut reference = Vec::new();
        for (i, p) in positions.iter().copied().enumerate() {
            let (color, lumens) = architecture::fixture_photometry(&scene, i);
            let expected = linear(source_color(&scene, color))
                * (lumens / (PI * architecture::fixtures::emitting_area_at(&scene, p)));
            for ((surface, _), geometry) in architecture::fixtures::geometry(&scene, i, p).parts {
                if surface != Surface::Light {
                    continue;
                }
                for t in geometry.indices.as_chunks::<3>().0 {
                    reference.push((
                        std::array::from_fn(|j| {
                            Vec3::from_array(geometry.positions[t[j] as usize])
                        }),
                        expected,
                    ));
                }
            }
        }
        assert!(emitters.triangles.len() < positions.len() * 1000);
        let mut hits = 0;
        for y in 0..19 {
            for x in 0..19 {
                let origin = positions[0]
                    + Vec3::new(
                        (x as f32 + 0.173) * 0.04 - 0.36,
                        -0.5,
                        (y as f32 + 0.291) * 0.04 - 0.36,
                    );
                for ray in [Vec3::Y, Vec3::new(0.07, 1., -0.03).normalize()] {
                    let expected = reference
                        .iter()
                        .filter_map(|(t, color)| hit(*t, origin, ray, 1.).map(|d| (d, *color)))
                        .min_by(|a, b| a.0.total_cmp(&b.0));
                    let actual = emitters.radiance(origin, ray, 1.);
                    assert_eq!(
                        actual,
                        expected.map(|v| v.1),
                        "{shape:?} {origin:?} {ray:?}"
                    );
                    hits += usize::from(actual.is_some());
                    assert!(
                        emitters.radiance(origin, ray, 0.1).is_none(),
                        "occluder limit"
                    );
                }
            }
        }
        assert!(hits > 0, "{shape:?} never emitted");
    }
}

#[test]
fn ring_hole_and_legacy_twin_tube_gap_stay_dark() {
    for shape in [FixtureShape::Ring, FixtureShape::Tube] {
        let mut scene = scene(shape);
        if shape == FixtureShape::Tube {
            scene.generator_version = 246;
        }
        let p = architecture::fixture_positions(&scene)[0];
        let emitters = ReflectionEmitters::new(&scene);
        assert!(
            emitters.radiance(p - Vec3::Y * 0.5, Vec3::Y, 1.).is_none(),
            "{shape:?} filled its unlit center"
        );
        let s = architecture::fixtures::size(&scene, p);
        let lit = if shape == FixtureShape::Ring {
            Vec3::X * (s.x.min(s.z) * 0.46 * 0.9)
        } else {
            let across = if s.x >= s.z { Vec3::Z } else { Vec3::X };
            across * (s.x.min(s.z) * 0.22)
        };
        let lit = architecture::fixtures::rotation(&scene, p) * lit;
        assert!(emitters
            .radiance(p + lit - Vec3::Y * 0.5, Vec3::Y, 1.)
            .is_some());
        if shape == FixtureShape::Ring {
            assert!(
                emitters
                    .radiance(p + lit + Vec3::Y * 0.5, -Vec3::Y, 1.)
                    .is_none(),
                "ring back faces must match rendered culling"
            );
        }
    }
}

#[test]
fn linear_reflections_resolve_each_emitting_strip_and_each_gap() {
    let mut room = scene(FixtureShape::Tube);
    let mut forms = [false; 3];
    let mut saw_gap = false;
    for seed in 0..128 {
        room.seed = seed;
        let p = architecture::fixture_positions(&room)[0];
        if parameters_at(&room, p).shape != FixtureShape::Tube {
            continue;
        }
        let f = architecture::fixtures::linear_at(&room, p).unwrap();
        let s = architecture::fixtures::size(&room, p);
        let rotation = architecture::fixtures::rotation(&room, p);
        let along = if s.x >= s.z { Vec3::X } else { Vec3::Z };
        let across = Vec3::new(along.z, 0., along.x);
        let emitters = ReflectionEmitters::new(&room);
        let visible = |offset| {
            let origin = p + rotation
                * (along * (f.lit_length_m * 0.07) + across * offset - Vec3::Y * (s.y + 0.08));
            emitters
                .radiance(origin, rotation * Vec3::Y, 2. * s.y + 0.09)
                .is_some()
        };
        for i in 0..f.strips {
            let center = (i as f32 - (f.strips - 1) as f32 * 0.5) * f.pitch_m;
            for offset in [-0.42, 0., 0.42] {
                assert!(visible(center + offset * f.strip_width_m));
            }
            if i + 1 < f.strips {
                assert!(!visible(center + f.pitch_m * 0.5));
                saw_gap = true;
            }
        }
        assert!(!visible(
            ((f.strips - 1) as f32 * f.pitch_m + f.strip_width_m) * 0.5 + 0.002
        ));
        forms[f.form as usize] = true;
        if saw_gap && forms.iter().all(|v| *v) {
            return;
        }
    }
    panic!("insufficient optical coverage: {forms:?}, gap={saw_gap}");
}

#[test]
fn practical_string_reflections_hit_the_real_aperture_once_and_respect_occlusion() {
    let mut room = scene(FixtureShape::Panel);
    let o = (0..128)
        .map(|seed| {
            let mut o = objects::audit::fixture(ObjectKind::StringLights, seed);
            o.variant = 3;
            o.id = 0;
            o.yaw = 0.8;
            o.position = Vec3::new(20., 3., 0.);
            o
        })
        .find(|o| objects::equipment::signals::string_program(o).shape == 4)
        .unwrap();
    for ((surface, label), _) in objects::build_object(&o).parts {
        if surface == Surface::Light {
            assert!(decorative_emitter_slot(&label).is_none());
        }
    }
    let mut micro = o.clone();
    micro.variant = 1;
    assert!(objects::build_object(&micro)
        .parts
        .keys()
        .filter(|(s, _)| *s == Surface::Light)
        .all(|(_, label)| decorative_emitter_slot(label).is_some()));
    room.objects = vec![o];
    let emitters = ReflectionEmitters::new(&room);
    for (_, _, light) in objects::equipment::signals::strings::practical_lights(&room) {
        let front = light.position + 0.10 * light.axis;
        let rgb = emitters.radiance(front, -light.axis, 0.12).unwrap();
        assert!(
            rgb.max_element() > 0.
                && rgb
                    .normalize()
                    .abs_diff_eq(linear(light.color).normalize(), 1e-5)
        );
        assert!(emitters.radiance(front, -light.axis, 0.09).is_none());
        assert!(emitters
            .radiance(light.position - 0.1 * light.axis, light.axis, 0.12)
            .is_none());
    }
}

#[test]
fn static_task_lamp_reflects_from_its_real_diffuser_and_honors_occlusion() {
    let mut room = scene(FixtureShape::Panel);
    let mut lamp = objects::audit::fixture(super::super::super::layout::ObjectKind::DeskLamp, 0);
    lamp.position = Vec3::new(0.3, 0.8, -0.4);
    lamp.yaw = 0.7;
    room.objects.clear();
    let mut seen = [false; 4];
    for seed in 0..64 {
        lamp.seed = seed;
        let power = super::super::super::photometry::lamp(&room, &lamp);
        let head = objects::accessories::lamp_parameters(&lamp).head as usize;
        if seen[head] || power.lumens <= 0. {
            continue;
        }
        seen[head] = true;
        room.objects = vec![lamp.clone()];
        let beam = objects::accessories::lamps::beam(&lamp);
        let eye = beam.position + beam.direction * 0.04;
        let emitters = ReflectionEmitters::new(&room);
        let observed = emitters.radiance(eye, -beam.direction, 0.06).unwrap();
        let area = objects::accessories::lamps::emitting_area(&lamp);
        let material = super::super::super::photometry::lamp_emission(&room, power, area);
        assert_eq!(
            observed,
            Vec3::new(material.red, material.green, material.blue)
        );
        assert!(emitters.radiance(eye, -beam.direction, 0.03).is_none());
        assert!(emitters
            .radiance(beam.position - beam.direction * 0.03, beam.direction, 0.05)
            .is_none());
    }
    assert_eq!(seen, [true; 4]);
}

#[test]
fn pendant_and_hood_reflections_match_mesh_flux_switch_and_generator_version() {
    let mut room = scene(FixtureShape::Panel);
    let mut covered = std::collections::BTreeSet::new();
    for kind in [ObjectKind::CeilingPendant, ObjectKind::ExtractionHood] {
        for seed in 0..48 {
            let mut o = objects::audit::fixture(kind, seed);
            o.position = Vec3::new(0.25, 1.3, -0.4);
            o.yaw = 0.67;
            room.objects = vec![o.clone()];
            room.generator_version = photometry::TASK_APERTURES;
            let power = photometry::lamp(&room, &o);
            let assembly = objects::build_manifest_object(&room, &o);
            let g = assembly
                .parts
                .iter()
                .find(|((s, _), _)| *s == Surface::Light)
                .unwrap()
                .1;
            let mut area = 0.;
            let mut ray = None;
            for t in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                let cross = (b - a).cross(c - a);
                area += cross.length() * 0.5;
                if cross.y < -1e-10 && ray.is_none() {
                    let normal = o.transform().rotation * cross.normalize();
                    let p = o.transform().transform_point((a + b + c) / 3.);
                    ray = Some((p + 0.012 * normal, -normal));
                }
            }
            let (eye, dir) = ray.expect("outward emitting face");
            let emitters = ReflectionEmitters::new(&room);
            let actual = emitters.radiance(eye, dir, 0.024);
            if power.lumens > 0. {
                let c = photometry::lamp_emission(&room, power, area);
                let expected = Vec3::new(c.red, c.green, c.blue);
                assert!(actual
                    .unwrap()
                    .abs_diff_eq(expected, expected.max_element() * 2e-5));
            } else {
                assert!(actual.is_none());
            }
            assert!(emitters.radiance(eye, dir, 0.008).is_none());
            if kind == ObjectKind::ExtractionHood {
                let d = objects::public::service::hood::FilterDeck::installed(&o);
                covered.insert(format!("hood/{:?}/{}", d.lamp, power.lumens > 0.));
                if d.lamps > 1 {
                    let gap = o
                        .transform()
                        .transform_point((d.lens_center(0) + d.lens_center(1)) * 0.5);
                    assert!(emitters
                        .radiance(gap - Vec3::Y * 0.025, Vec3::Y, 0.05)
                        .is_none());
                }
                assert!(emitters.radiance(eye + 0.024 * dir, -dir, 0.024).is_none());
            } else {
                let p = objects::equipment::pendant::parameters(&o);
                covered.insert(format!(
                    "pendant/{}/{}",
                    p.lens.optic.name(),
                    power.lumens > 0.
                ));
            }
            room.generator_version = photometry::TASK_APERTURES - 1;
            assert!(ReflectionEmitters::new(&room)
                .radiance(eye, dir, 0.024)
                .is_none());
        }
    }
    assert!(covered.len() >= 9, "{covered:?}");
}

#[test]
fn wall_light_reflects_only_its_outward_lens_while_lit() {
    use objects::equipment::sconce;
    let mut room = scene(FixtureShape::Panel);
    let mut states = std::collections::BTreeSet::new();
    for seed in 0..64 {
        let mut o = objects::audit::fixture(ObjectKind::WallSconce, seed);
        o.position = Vec3::new(0.12, 1.65, -0.83);
        o.yaw = -0.88;
        room.objects = vec![o.clone()];
        room.generator_version = sconce::FITTED;
        let p = sconce::parameters(&o);
        let beam = objects::equipment::fixture_beam(&o);
        let power = photometry::lamp(&room, &o);
        let tangent = o.transform().rotation * (p.mount_rotation * Vec3::X);
        let eye = beam.position + 0.035 * beam.direction + tangent * (p.diffuser_radius * 0.31);
        let emitters = ReflectionEmitters::new(&room);
        let actual = emitters.radiance(eye, -beam.direction, 0.05);
        states.insert((beam.direction.y > 0., power.lumens > 0.));
        if power.lumens > 0. {
            let c = photometry::lamp_emission(&room, power, p.emitting_area_m2());
            assert_eq!(actual, Some(Vec3::new(c.red, c.green, c.blue)));
        } else {
            assert!(actual.is_none());
        }
        assert!(emitters.radiance(eye, -beam.direction, 0.030).is_none());
        let behind = eye - beam.direction * 0.050;
        assert!(emitters.radiance(behind, beam.direction, 0.04).is_none());
        assert!(emitters
            .radiance(eye + tangent * p.diffuser_radius, -beam.direction, 0.05)
            .is_none());
        room.generator_version -= 1;
        assert!(ReflectionEmitters::new(&room)
            .radiance(eye, -beam.direction, 0.05)
            .is_none());
    }
    assert_eq!(states.len(), 4);
}
