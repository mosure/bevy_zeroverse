use super::*;
use crate::scene::procedural_indoor::{
    architecture::facade::glazing_at, materials::glazing::GlazingProgram,
};

fn bank(seed: u64, kind: Shade) -> Facade {
    let mut f = facade(seed, kind, Vec2::new(1.52, 1.65), 0.7);
    let first = f.openings[0].clone();
    for i in 1..4 {
        let dx = Vec2::X * (1.84 * i as f32);
        let mut o = first.clone();
        o.min += dx;
        o.max += dx;
        f.openings.push(o);
    }
    f
}

#[test]
fn wands_sample_shared_and_independent_banks_at_the_same_lift() {
    for kind in [Shade::Venetian, Shade::Vertical] {
        let mut linked = 0;
        let mut wide = 0;
        let mut opposite = 0;
        for seed in 0..192 {
            let mut f = bank(seed, kind);
            f.shade_tilt = 0.52;
            let p = f.treatment.as_mut().unwrap();
            p.deployment_spread = None;
            let span = p.tilt_spread_rad.unwrap();
            let angles: Vec<_> = f.openings.iter().map(|o| f.shade_tilt_at(o)).collect();
            let lo = angles.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = angles.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if span == 0. {
                linked += 1;
                assert!(angles.iter().all(|a| *a == f.shade_tilt));
            }
            wide += usize::from(hi - lo > 0.6);
            opposite += usize::from(lo < -0.2 && hi > 0.2);
            let mut reordered: Facade =
                serde_json::from_slice(&serde_json::to_vec(&f).unwrap()).unwrap();
            reordered.openings.reverse();
            for (o, angle) in f.openings.iter().zip(angles) {
                assert_eq!(reordered.shade_tilt_at(o), angle);
                assert_eq!(f.shade_coverage_at(o), 0.7);
                if kind == Shade::Venetian {
                    assert!(angle.abs() <= 1.2);
                    for draw in [0., 0.15, 0.56, 1.] {
                        assert_eq!(
                            f.treatment.as_ref().unwrap().venetian_angle(angle, draw),
                            angle
                        );
                    }
                } else {
                    assert!(
                        (VerticalStock::MIN_TILT..=VerticalStock::MAX_TILT).contains(&angle.abs())
                    );
                }
            }
        }
        assert!(
            linked > 30 && wide > 60 && opposite > 22,
            "{kind:?}: {linked} {wide} {opposite}"
        );
    }
}

#[test]
fn framed_and_fritted_venetians_meter_the_same_clear_area_as_the_mesh() {
    let frit = (0..512)
        .map(|seed| GlazingProgram::sample(seed, 0, false))
        .find(|g| g.treatment == 6)
        .unwrap();
    let mut worst = 0_f32;
    for i in 0..3 {
        let mut f = bank(i, Shade::Venetian);
        let p = f.treatment.as_mut().unwrap();
        p.tilt_spread_rad = Some(1.7);
        let o = &mut f.openings[1];
        o.columns = 2;
        o.transoms = vec![0.31, 0.72];
        o.glazing = (i == 1).then(|| frit.clone());
        o.operable = false;
        for draw in [0., 0.16, 0.53, 0.89, 1.] {
            f.shade_coverage = draw;
            for wand in [-1.13, 0.06, 1.19] {
                f.shade_tilt = wand;
                let o = &f.openings[1];
                let area = slats::visible_area(&f, o, f.shade_coverage_at(o)).unwrap() / o.area();
                let mut a = Assembly::default();
                glazing_at(&mut a, Transform::IDENTITY, &f);
                let measured = frontal_clear::<461, 307>(&a, o.min, o.max - o.min);
                let error = (measured - area).abs();
                worst = worst.max(error);
                assert!(error < 0.025, "{i}/{draw}/{wand}: {measured} versus {area}");
            }
        }
    }
    eprintln!("45 blind, pane and rail projections; maximum absolute clear-area error {worst:.6}");
}

#[test]
fn archived_controls_and_invalid_tilt_spreads() {
    let mut f = bank(19, Shade::Venetian);
    let p = f.treatment.as_mut().unwrap();
    for invalid in [f32::NAN, -0.1, 2.3] {
        p.tilt_spread_rad = Some(invalid);
        assert!(p.validate().is_err());
    }
    let mut wire = serde_json::to_value(f).unwrap();
    wire["treatment"]
        .as_object_mut()
        .unwrap()
        .remove("tilt_spread_rad");
    let old: Facade = serde_json::from_value(wire).unwrap();
    let p = old.treatment.as_ref().unwrap();
    p.validate().unwrap();
    for o in &old.openings {
        assert_eq!(old.shade_tilt_at(o), old.shade_tilt);
        assert_eq!(p.venetian_angle(old.shade_tilt, 0.25), old.shade_tilt * 0.5);
        assert!(slats::visible_area(&old, o, 0.25).is_none());
    }
}

#[test]
fn timber_blades_have_separate_cuts_per_opening_and_stable_cuts_through_a_lift() {
    let mut f = bank(41, Shade::Venetian);
    f.shade_tilt = 0.47;
    let p = f.treatment.as_mut().unwrap();
    p.slat_material = Surface::WoodEdge;
    p.slats = Some(SlatStock::sample(&mut stream(41, 133), Surface::WoodEdge));
    p.slat_pitch = p.slats.unwrap().depth_m * 0.9;
    p.tilt_spread_rad = Some(0.);
    let mut cuts = BTreeSet::new();
    for o in &f.openings {
        let mut a = Assembly {
            motion_policy: Some(IndoorMotionConfig {
                covering_fraction: 1.,
                ..default()
            }),
            ..default()
        };
        build(&mut a, Transform::IDENTITY, &f, o);
        let joint = a.joints.first().expect("move the blind");
        let (key, end) = joint
            .morph
            .iter()
            .find(|(k, _)| k.0 == Surface::WoodEdge)
            .expect("moving timber blades");
        let start = &a.parts[key];
        assert_eq!(end.indices, start.indices);
        assert_eq!(end.uvs, start.uvs);
        assert_eq!(end.normals, start.normals);
        assert!(cuts.insert(start.uvs[0].map(f32::to_bits)));
        assert!(start
            .positions
            .iter()
            .zip(&end.positions)
            .any(|(s, e)| (s[1] - e[1]).abs() > 0.12));
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires native graphics, including software Vulkan"]
fn neighboring_blind_wands_match_their_optical_depth_and_labels() {
    use crate::{
        app::BevyZeroverseConfig,
        render::{depth::DepthFormat, RenderMode},
        scene::{
            procedural_indoor::{
                layout::{IndoorLayout, IndoorManifest},
                motion::capture_tests::{
                    aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
                },
            },
            ZeroverseSceneType,
        },
    };
    let _session = SAMPLER.lock().unwrap();
    fn pair(room: &IndoorManifest) -> Option<(usize, usize, usize)> {
        let e = room.envelope.as_ref()?;
        for w in &e.walls {
            let Some(f) = &w.facade else { continue };
            if f.shade != Shade::Venetian {
                continue;
            }
            for (i, o) in f.openings.iter().enumerate() {
                for (j, b) in f.openings.iter().enumerate().skip(i + 1) {
                    let c = f.shade_coverage_at(o);
                    let d = f.shade_coverage_at(b);
                    let t = f.shade_tilt_at(o);
                    let u = f.shade_tilt_at(b);
                    if (c - d).abs() < 0.08
                        && c.min(d) > 0.4
                        && t.abs().min(u.abs()) < 0.18
                        && t.abs().max(u.abs()) > 0.84
                    {
                        return Some((w.edge, i, j));
                    }
                }
            }
        }
        None
    }
    let seed = 4_390_090;
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::Mixed,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        initialize_scene: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        rotation_augmentation: false,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        num_cameras: 2,
        playback_steps: 1,
        width: 320.,
        height: 320.,
        render_modes: modes.clone(),
        ..default()
    });
    let (edge, i, j) = pair(&room).unwrap();
    let e = room.envelope.as_ref().unwrap();
    let f = e
        .walls
        .iter()
        .find(|w| w.edge == edge)
        .unwrap()
        .facade
        .as_ref()
        .unwrap();
    let tf = e.wall_transform(edge);
    let openings = [&f.openings[i], &f.openings[j]];
    let distance = openings
        .iter()
        .map(|o| (o.max - o.min).min_element())
        .fold(1.4, f32::min)
        .clamp(0.5, 1.4);
    let shots = openings.map(|o| {
        let p = Vec3::new(
            (o.min.x + o.max.x) * 0.5,
            o.max.y - (o.max.y - o.min.y) * 0.28,
            0.105,
        );
        (
            tf.transform_point(p + Vec3::new(0.07, -0.25 * distance, distance)),
            tf.transform_point(p),
        )
    });
    aim(&mut app, &shots, 56.);
    let sample = capture(&mut app, vec![], modes);
    assert_eq!(sample.views.len(), 2);
    save_color_gallery(&sample, 2, &[0], "ZV_BLIND_GALLERY");
    let label = SemanticLabel::Blinds.color().to_linear().to_f32_array();
    for (o, view) in openings.into_iter().zip(&sample.views) {
        let mut a = Assembly::default();
        build(&mut a, tf, f, o);
        let triangles: Vec<_> = a
            .parts
            .values()
            .flat_map(|g| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| t.map(|k| Vec3::from_array(g.positions[k as usize])))
            })
            .collect();
        let errors = labeled_depth_errors(view, &triangles, label);
        assert!(
            errors.len() >= 35,
            "seed={seed} edge={edge}, only {} interior blind pixels",
            errors.len()
        );
        let p95 = errors[errors.len() * 19 / 20];
        eprintln!("blind optical seed={seed} edge={edge} draw={} angle_deg={} matched={} p95_depth_m={p95}",f.shade_coverage_at(o),f.shade_tilt_at(o).to_degrees(),errors.len());
        assert!(p95 < 0.012, "seed={seed}, p95={p95}");
    }
}
