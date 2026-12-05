use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    objects::{audit, build_object, part_label},
};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn nearest(a: &Assembly, eye: Vec3, direction: Vec3) -> Option<(f32, &str)> {
    a.parts
        .iter()
        .flat_map(|((_, label), mesh)| {
            mesh.indices.as_chunks::<3>().0.iter().filter_map(move |t| {
                let vertices = t.map(|i| Vec3::from_array(mesh.positions[i as usize]));
                ray_triangle(eye, direction, vertices).map(|d| (d, label.as_str()))
            })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

#[test]
fn product_lots_have_closed_optics_two_acoustic_wings_and_a_wall_contact() {
    let mut combinations = std::collections::BTreeSet::new();
    let mut shells = std::collections::BTreeSet::new();
    let mut width = [1_f32, 0_f32];
    let mut triangles = [usize::MAX, 0];
    let mut pitch = [1_f32, -1_f32];
    let lens_finish = format!("video_bar#finish{}", LidStock::Lens.slot());
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::VideoBar, seed);
        o.variant = (seed % 2) as u32 | if seed % 4 >= 2 { REFINED } else { 0 };
        o.size = dimensions_for(seed, o.variant);
        let p = Program::fit(&o);
        let tf = p.transform(&o);
        let a = build_object(&o);
        let checked = audit::check(&o, &a).unwrap();
        let (lo, hi) = a.bounds();
        assert!((lo.z + o.size.z * 0.5).abs() < 1e-5);
        assert!(lo.y >= 0. && hi.y <= o.size.y && hi.z <= o.size.z * 0.5);
        assert!((hi.x - lo.x - o.size.x).abs() < 1e-5);
        assert!(a.parts.len() <= 5 && checked.triangles < 800);
        assert!(a.parts.keys().all(
            |(_, l)| SemanticLabel::from_label(part_label(l)) == Some(SemanticLabel::VideoBar)
        ));
        assert_eq!(audit::program(&o), serde_json::to_value(p).unwrap());
        assert_eq!(p.secondary_x_m.is_some(), p.optics == Optics::Dual);
        let forward = tf.rotation * Vec3::Z;
        for (x, radius) in [(p.lens_x_m, p.aperture_radius_m)]
            .into_iter()
            .chain(p.secondary_x_m.map(|x| (x, p.aperture_radius_m * 0.72)))
        {
            let nose = tf.transform_point(Vec3::new(
                x + radius * 0.08,
                radius * 0.035,
                mesh::lens_z(&o, radius),
            ));
            let (d, front) = nearest(&a, nose + 0.033 * forward, -forward).unwrap();
            assert_eq!(front, lens_finish);
            assert!((d - 0.033).abs() < 0.0005);
        }
        for sign in [-1., 1.] {
            let edge = p.window_center_x_m + sign * p.window_width_m * 0.5;
            let midpoint = (edge + sign * o.size.x * 0.5) * 0.5;
            let start = tf.transform_point(Vec3::new(midpoint, o.size.y * 0.071, o.size.z * 0.55));
            let (d, front) = nearest(&a, start, -forward).unwrap();
            assert_eq!(front, p.facing_label());
            assert!((d - o.size.z * (0.55 - 0.27)).abs() < 2e-5);
        }
        let back = Vec3::new(o.size.x * 0.031, o.size.y * 0.53, -o.size.z * 0.5);
        let (d, plate) = nearest(&a, back - 0.02 * Vec3::Z, Vec3::Z).unwrap();
        let plate_slot = crate::scene::procedural_indoor::materials::variants::object_slot(
            Surface::Metal,
            o.seed,
            o.finish_seed,
        );
        assert_eq!(plate, format!("video_bar#finish{plate_slot}"));
        assert!((d - 0.02).abs() < 2e-5);
        shells.insert((p.shell as u8, p.alternate_grille));
        combinations.insert((p.optics as u8, p.facing, p.light_facing, o.variant));
        width = [width[0].min(o.size.x), width[1].max(o.size.x)];
        pitch = [pitch[0].min(p.pitch_rad), pitch[1].max(p.pitch_rad)];
        triangles = [
            triangles[0].min(checked.triangles),
            triangles[1].max(checked.triangles),
        ];
    }
    assert_eq!(shells.len(), 8);
    assert!(combinations.len() >= 20);
    assert!(width[0] < 0.42 && width[1] > 0.93 && pitch[0] < 0. && pitch[1] > 0.15);
    eprintln!("bar meshes n=256 widths_m={width:?} pitch_rad={pitch:?} triangles={triangles:?} optical_grille_mount_combinations={}", combinations.len());
}
