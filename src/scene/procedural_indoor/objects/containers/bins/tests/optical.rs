use super::*;
use crate::{
    app::BevyZeroverseConfig,
    render::{depth::DepthFormat, RenderMode},
    scene::{
        procedural_indoor::{
            envelope::ray_triangle,
            layout::{IndoorLayout, IndoorManifest},
            motion::capture_tests::{aim, capture, load, save_color_gallery, SAMPLER},
            objects::{build_manifest_object, part_label},
        },
        ZeroverseSceneType,
    },
};

fn visible_bin(room: &IndoorManifest, station: bool) -> Option<&IndoorObject> {
    room.objects.iter().find(|o| {
        if o.kind != ObjectKind::TrashCan || o.neighbor || o.size.y > 0.85 {
            return false;
        }
        let p = parameters(o);
        if let Some(inlet) = p.inlet {
            if !station
                || p.waste_stream != WasteStream::Recycling
                || !p.contents.iter().any(|v| {
                    ((v.center_xz_m - inlet.offset_m) / (0.5 * inlet.width_depth_m)).length() < 0.72
                })
            {
                return false;
            }
        } else if station
            || !matches!(p.lid, 0 | 4)
            || !p.contents.iter().any(|v| v.kind == DiscardKind::CrushedCan)
            || !p.contents.iter().any(|v| v.kind != DiscardKind::CrushedCan)
        {
            return false;
        }
        let (lo, hi) = o.bounds();
        room.objects.iter().filter(|v| v.id != o.id).all(|v| {
            let (a, b) = v.bounds();
            !(a.xz().cmplt(hi.xz() + 0.035).all()
                && b.xz().cmpgt(lo.xz() - 0.035).all()
                && a.y < hi.y + 1.
                && b.y > lo.y + 0.03)
        })
    })
}

#[test]
#[ignore = "native lossless RGB, depth, normals and semantic capture of furnished rooms"]
fn contents_are_visible_at_calibrated_bin_depth_in_two_views() {
    let _guard = SAMPLER.lock().unwrap();
    let station = std::env::var_os("BIN_STATION").is_some();
    let layout = if station {
        IndoorLayout::Cafeteria
    } else {
        IndoorLayout::OpenOffice
    };
    let seed = (8040..8540)
        .find(|&seed| {
            IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.)
                .is_ok_and(|room| visible_bin(&room, station).is_some())
        })
        .expect("fixture includes a furnished, visible container");
    let modes = vec![
        RenderMode::Color,
        RenderMode::Semantic,
        RenderMode::Depth,
        RenderMode::Normal,
    ];
    let (mut app, room) = load(BevyZeroverseConfig {
        scene_type: ZeroverseSceneType::ProceduralIndoor,
        indoor_layout: layout,
        indoor_seed: Some(seed),
        indoor_density: 0.65,
        indoor_human_density: 0.,
        num_cameras: 3,
        playback_steps: 1,
        width: 512.,
        height: 384.,
        indoor_camera: Some(
            r#"{"motion_fraction":0,"lenses":{"probability":0},"ceiling_mount":{"probability":0}}"#
                .into(),
        ),
        initialize_scene: false,
        rotation_augmentation: false,
        headless: true,
        editor: false,
        gizmos: false,
        keybinds: false,
        image_copiers: true,
        z_depth: true,
        depth_format: DepthFormat::Linear,
        render_modes: modes.clone(),
        ..default()
    });
    let o = visible_bin(&room, station).unwrap();
    let p = parameters(o);
    let tf = o.transform();
    let q = p.inlet.map_or(Vec2::ZERO, |v| v.offset_m);
    let target = tf.transform_point(Vec3::new(q.x, 0.45 * o.size.y, q.y));
    // A standing view and a near-vertical second view, both outside the rim.
    let reach = o.size.x.max(o.size.z);
    let (lo, hi) = room.primary_room_bounds();
    let inward = ((lo + hi) * 0.5 - o.position.xz()).normalize_or(Vec2::X);
    let away = Vec3::new(inward.x, 0., inward.y);
    let shots = if let Some(inlet) = p.inlet {
        let item = p
            .contents
            .iter()
            .min_by(|a, b| {
                let distance = |v: &Discard| {
                    ((v.center_xz_m - inlet.offset_m) / inlet.width_depth_m).length_squared()
                };
                distance(a).total_cmp(&distance(b))
            })
            .unwrap();
        let focus = tf.transform_point(Vec3::new(
            item.center_xz_m.x,
            p.floor + 0.48 * item.size_m.y,
            item.center_xz_m.y,
        ));
        let port = tf.transform_point(Vec3::new(q.x, o.size.y, q.y));
        let dir = (port - focus).normalize();
        [
            (
                port + dir * 0.90 + away * (0.15 * inlet.width_depth_m.min_element()),
                focus,
            ),
            (
                port + dir * (0.64 * reach) - away * (0.12 * inlet.width_depth_m.min_element()),
                focus,
            ),
        ]
    } else {
        [
            (
                target + away * (0.34 * reach) + Vec3::Y * (0.8 + 0.45 * o.size.y),
                target,
            ),
            (
                target + away * (0.065 * reach) + Vec3::Y * (0.58 * o.size.y + 0.64 * reach),
                target,
            ),
        ]
    };
    let context = if station {
        let tray = room
            .objects
            .iter()
            .filter(|v| v.kind == ObjectKind::TrayReturn)
            .min_by(|a, b| {
                a.position
                    .distance_squared(o.position)
                    .total_cmp(&b.position.distance_squared(o.position))
            })
            .unwrap();
        let focus = (tray.position + Vec3::Y * (0.46 * tray.size.y)).lerp(target, 0.44);
        (
            focus + tray.transform().rotation * Vec3::Z * 1.85 + Vec3::Y * 1.03,
            focus,
        )
    } else {
        (target + away * 1.08 + Vec3::Y * 1.05, target)
    };
    aim(&mut app, &[shots[0], shots[1], context], 49.);
    let result = capture(&mut app, vec![], modes);
    assert_eq!(result.views.len(), 3);
    save_color_gallery(&result, 3, &[0], "BIN_VIEWS");
    let contextual = bytemuck::cast_slice::<u8, [f32; 4]>(&result.views[2].semantic);
    let labeled = |class: SemanticLabel| {
        contextual
            .iter()
            .filter(|&&v| v == class.color().to_linear().to_f32_array())
            .count()
    };
    assert!(labeled(SemanticLabel::TrashCan) > 100);
    if station {
        assert!(labeled(SemanticLabel::TrayReturn) > 100);
    }
    let bin_mesh = build_manifest_object(&room, o);
    let triangles = bin_mesh
        .parts
        .iter()
        .flat_map(|((_, label), g)| {
            let class = SemanticLabel::from_label(part_label(label))
                .unwrap()
                .color()
                .to_linear()
                .to_f32_array();
            g.indices.as_chunks::<3>().0.iter().map(move |tri| {
                (
                    tri.map(|i| tf.transform_point(Vec3::from_array(g.positions[i as usize]))),
                    class,
                )
            })
        })
        .collect::<Vec<_>>();
    let paper = SemanticLabel::Paper.color().to_linear().to_f32_array();
    let drink = SemanticLabel::DrinkContainer
        .color()
        .to_linear()
        .to_f32_array();
    for (index, view) in result.views.iter().take(2).enumerate() {
        let k = view.calibration.as_ref().unwrap();
        let world = Mat4::from_cols_array_2d(&view.world_from_view);
        let view_from_world = world.inverse();
        let eye = world.w_axis.truncate();
        let semantic = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
        let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
        let normals = bytemuck::cast_slice::<u8, [f32; 4]>(&view.normal);
        let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
        let [w, h] = k.image_size.map(|v| v as usize);
        let mut probes = [0; 2];
        let mut errors = vec![];
        let mut aligned = 0;
        for y in (2..h - 2).step_by(3) {
            for x in (2..w - 2).step_by(3) {
                let i = y * w + x;
                let label = semantic[i];
                if ![paper, drink].contains(&label)
                    || [i - 1, i + 1, i - w, i + w]
                        .iter()
                        .any(|&v| semantic[v] != label)
                {
                    continue;
                }
                let ray = k.unproject([x as f32 + 0.5, y as f32 + 0.5], 1.).unwrap();
                let dir = world.transform_vector3(Vec3::from_array(ray)).normalize();
                let Some((t, (tri, expected))) = triangles
                    .iter()
                    .filter_map(|record| ray_triangle(eye, dir, record.0).map(|d| (d, record)))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                else {
                    continue;
                };
                let actual = k
                    .unproject([x as f32 + 0.5, y as f32 + 0.5], depth[i][0])
                    .unwrap();
                let error = (Vec3::from_array(actual).length() - t).abs();
                assert!(rgb[i].iter().all(|v| v.is_finite()) && depth[i][0] > 0.);
                let n = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
                let view_normal = view_from_world.transform_vector3(n);
                aligned += usize::from(
                    *expected == label
                        && (Vec3::from_slice(&normals[i]) * 2. - Vec3::ONE).dot(view_normal) > 0.93,
                );
                probes[usize::from(label == drink)] += 1;
                errors.push(error);
            }
        }
        errors.sort_by(f32::total_cmp);
        assert!(
            errors.len() >= 12 && (station || probes.iter().all(|n| *n >= 4)),
            "seed {seed} view {index} {probes:?}"
        );
        let p95 = errors[errors.len() * 95 / 100];
        assert!(
            p95 < 0.004 && aligned * 100 >= errors.len() * 90,
            "{seed}/{index} {probes:?} p95={p95} aligned={aligned}"
        );
        eprintln!("{layout:?} seed={seed} view={index} paper/can rays={probes:?} depth p95_mm={:.3} aligned_normals={aligned}/{}",p95*1000.,errors.len());
    }
}
