use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            layout::IndoorLayout,
            motion::capture_tests::{
                aim, capture, labeled_depth_errors, load, save_color_gallery, SAMPLER,
            },
            objects::build_manifest_object,
        },
        ZeroverseSceneType,
    },
};

#[test]
#[ignore = "native lossless RGB, linear depth and semantic capture"]
fn three_installed_casters_match_calibrated_views() {
    let _guard = SAMPLER.lock().unwrap();
    let modes = vec![RenderMode::Color, RenderMode::Depth, RenderMode::Semantic];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: IndoorLayout::OpenOffice,
        indoor_seed: Some(446018),
        indoor_density: 0.65,
        indoor_human_density: 0.15,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        indoor_appearance: Some(r#"{"sensor":{"probability":0}}"#.into()),
        num_cameras: 2,
        width: 384.,
        height: 288.,
        playback_steps: 1,
        render_modes: modes.clone(),
        z_depth: true,
        depth_format: DepthFormat::Linear,
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        ..default()
    });
    for (id, gallery) in [
        (3, "ZV_ROLLER_VIEWS"),
        (7, "ZV_OPEN_TWIN_VIEWS"),
        (10, "ZV_HOOD_VIEWS"),
    ] {
        let o = room.objects.iter().find(|o| o.id == id).unwrap();
        let stock = parameters(o)
            .caster_stock(o, room.generator_version)
            .unwrap();
        assert!(matches!(
            (id, stock),
            (3, CasterStock::ForkRoller { .. })
                | (7, CasterStock::OpenTwin { .. })
                | (10, CasterStock::HoodedTwin { .. })
        ));
        let mesh = build_manifest_object(&room, o);
        let tyre = &mesh.parts[&(Surface::Rubber, "chair".into())];
        let tf = o.transform();
        let outward = o
            .interaction_target
            .and_then(|id| room.objects.iter().find(|item| item.id == id))
            .map_or(tf.rotation * Vec3::Z, |table| {
                (o.position - table.position).with_y(0.).normalize()
            });
        let outward = tf.rotation.inverse() * outward;
        let floor: Vec<_> = tyre
            .positions
            .iter()
            .map(|p| Vec3::from(*p))
            .filter(|p| p.y.abs() < 1e-5)
            .collect();
        let leading = *floor
            .iter()
            .max_by(|a, b| a.dot(outward).total_cmp(&b.dot(outward)))
            .unwrap();
        let group: Vec<_> = floor
            .iter()
            .copied()
            .filter(|p| p.distance(leading) < 0.08)
            .collect();
        let farthest = |p: Vec3| {
            *group
                .iter()
                .max_by(|a, b| a.distance_squared(p).total_cmp(&b.distance_squared(p)))
                .unwrap()
        };
        let left = farthest(leading);
        let right = farthest(left);
        let mut side = (right - left).normalize();
        if side.dot(outward) < 0. {
            side = -side;
        }
        let mut along = side.cross(Vec3::Y);
        if along.dot(outward) < 0. {
            along = -along;
        }
        let set = CasterSet::sample(&mut stream(o.seed, u64::from_le_bytes(*b"CastorAx")));
        let center = (left + right) * 0.5 + Vec3::Y * (set.radius + 0.005);
        let target = tf.transform_point(center);
        let shots = [
            side * 0.95 + along * 0.34 + Vec3::Y * 0.39,
            side * 0.40 + along * 0.86 + Vec3::Y * 0.64,
        ]
        .map(|d| (target + tf.rotation * d.normalize() * 0.23, target));
        aim(&mut app, &shots, 42.);
        let sample = capture(&mut app, vec![], modes.clone());
        assert_eq!(sample.views.len(), 2);
        save_color_gallery(&sample, 2, &[0], gallery);
        let local_tris = |g: &Geometry| {
            g.indices
                .as_chunks::<3>()
                .0
                .iter()
                .filter_map(|ids| {
                    let tri = ids.map(|i| Vec3::from(g.positions[i as usize]));
                    tri.iter()
                        .any(|p| (p.xz() - center.xz()).length() < 0.16 && p.y < 0.19)
                        .then(|| tri.map(|p| tf.transform_point(p)))
                })
                .collect::<Vec<_>>()
        };
        let base: Vec<_> = mesh.parts.values().flat_map(local_tris).collect();
        let tread = local_tris(tyre);
        let label = SemanticLabel::Chair.color().to_linear().to_f32_array();
        for (view, frame) in sample.views.iter().enumerate() {
            let errors = labeled_depth_errors(frame, &base, label);
            let matches = labeled_depth_errors(frame, &tread, label)
                .into_iter()
                .filter(|e| *e < 0.00065)
                .count();
            assert!(
                errors.len() > 160 && matches > 35,
                "{id}/{view}: {} base hits, {matches} visible tyre hits",
                errors.len()
            );
            let p95 = errors[errors.len() * 95 / 100];
            eprintln!(
                "caster {id}/{view}: {} base hits, {matches} visible tyre hits, p95 {p95:.7} m",
                errors.len()
            );
            assert!(p95 < 0.0008, "{id}/{view}: {p95}");
        }
    }
}
