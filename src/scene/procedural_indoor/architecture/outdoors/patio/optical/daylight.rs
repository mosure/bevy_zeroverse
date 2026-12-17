//! Keep the metric ground continuous across different materials and out to
//! the finite sky. A single pinhole in the slab can replace a nearby floor
//! depth with one tens of metres away and flicker as the camera moves.
use super::*;

#[test]
#[ignore = "calibrated courtyard RGB, depths and sky labels on Vulkan"]
fn courtyard_oblique_views_stop_at_the_floor_and_receive_exterior_light() {
    let _guard = SAMPLER.lock().unwrap();
    let (mut floor, mut sky, mut streets, mut dark) = (0, 0, 0, 0);
    for seed in [118, 190, 480, 133] {
        let mut cfg = camera_config(seed, IndoorLayout::Courtyard);
        cfg.width = 576.;
        cfg.height = 384.;
        cfg.indoor_human_density = 0.45;
        let modes = cfg.render_modes.clone();
        let (mut app, s) = load(cfg);
        let size = s.room_size;
        let a = Vec3::new(0.295 * size.x, 1.64, 0.426 * size.z);
        let b = Vec3::new(-0.402 * size.x, 2.17, -0.398 * size.z);
        let c = Vec3::new(-0.06 * size.x, 1.20, -0.09 * size.z);
        aim(&mut app, &[(a, c), (b, -c + 2.70 * Vec3::Y)], 72.);
        let sample = capture(&mut app, vec![], modes);
        let keys = [
            SemanticLabel::Sky,
            SemanticLabel::Floor,
            SemanticLabel::OtherStructure,
        ]
        .map(|l| l.color().to_linear().to_f32_array());
        assert_eq!(sample.views.len(), 2);
        for view in &sample.views {
            let semantic = bytemuck::cast_slice::<u8, [f32; 4]>(&view.semantic);
            let depth = bytemuck::cast_slice::<u8, [f32; 4]>(&view.depth);
            let rgb = bytemuck::cast_slice::<u8, [f32; 4]>(&view.color);
            let k = view.calibration.as_ref().unwrap();
            let t = Mat4::from_cols_array_2d(&view.world_from_view);
            let [w, h] = k.image_size;
            assert_eq!([w, h], [576, 384]);
            for i in 0..w * h {
                let index = i as usize;
                let [r, g, b, _] = rgb[index];
                let luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                assert!(luminance.is_finite());
                let label = semantic[index];
                if !keys.contains(&label) {
                    continue;
                }
                let pixel = [(i % w) as f32 + 0.5, (i / w) as f32 + 0.5];
                let p =
                    t.transform_point3(Vec3::from(k.unproject(pixel, depth[index][0]).unwrap()));
                if label == keys[0] {
                    assert!(
                        p.y >= -0.09,
                        "seed {seed}, sky below grade at {pixel:?}: {p}"
                    );
                    sky += 1;
                } else if label == keys[1] {
                    floor += 1;
                } else if seed == 133 && p.xz().abs().cmpgt(size.xz() * 0.5 + 0.4).any() {
                    // Diffuse overcast, outdoors beyond the room probe volume.
                    streets += 1;
                    dark += usize::from(luminance < 0.01);
                }
            }
        }
    }
    eprintln!(
        "courtyard pixels: {sky} sky, {floor} floor, {streets} overcast structures, {dark} dark"
    );
    assert!(sky > 10_000 && floor > 10_000 && streets > 2_000 && dark * 10 < streets);
}
