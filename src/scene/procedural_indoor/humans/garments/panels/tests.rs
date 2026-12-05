use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
use crate::scene::procedural_indoor::humans::{
    appearance::Appearance, body, sample_person, HumanPoseKind,
};

const CUTS: [PanelCut; 3] = [
    PanelCut::Raglan {
        underarm_fraction: 0.66,
        neck_fraction: 0.82,
    },
    PanelCut::Yoke {
        height_fraction: 0.80,
        pitch: 0.24,
    },
    PanelCut::ChestBand {
        height_fraction: 0.57,
        width_m: 0.041,
        pitch: -0.032,
    },
];
fn area(g: &Geometry) -> f64 {
    g.indices
        .as_chunks::<3>()
        .0
        .iter()
        .map(|tri| {
            let [a, b, c] = tri.map(|i| Vec3::from_array(g.positions[i as usize]).as_dvec3());
            (b - a).cross(c - a).length() * 0.5
        })
        .sum()
}

#[test]
fn all_panel_cuts_partition_an_actual_posed_top_and_preserve_its_boundary() {
    let mut h = sample_person(
        51,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingReading,
        None,
        false,
    );
    h.outfit = HumanOutfit::Tee;
    let a = h.appearance.as_mut().unwrap();
    a.garment.fit_top(h.seed, h.outfit);
    a.garment.binding_width_m = None;
    a.garment.upper_panels = None;
    let control = body::build(&h);
    let cloth_area = |m: &HumanAssembly| {
        [HumanSurface::Top, HumanSurface::Shirt]
            .into_iter()
            .filter_map(|s| m.parts.get(&s))
            .map(area)
            .sum::<f64>()
    };
    let plain = cloth_area(&control);
    for cut in CUTS {
        h.appearance.as_mut().unwrap().garment.upper_panels = Some(UpperPanels {
            cut,
            dye_contrast: 0.85,
        });
        let dressed = body::build(&h);
        assert_eq!(control.local_joints, dressed.local_joints);
        for (s, g) in &control.parts {
            if !matches!(s, HumanSurface::Top | HumanSurface::Shirt) {
                assert_eq!(g.positions, dressed.parts[s].positions, "{s:?}");
            }
        }
        let accent = &dressed.parts[&HumanSurface::Shirt];
        let fraction = area(accent) / plain;
        assert!(
            (0.012..0.78).contains(&fraction),
            "{cut:?} covered {fraction}"
        );
        assert!((cloth_area(&dressed) / plain - 1.).abs() < 2e-5);
        let bound: std::collections::HashSet<_> = dressed.parts[&HumanSurface::Top]
            .positions
            .iter()
            .map(|p| p.map(f32::to_bits))
            .collect();
        assert!(
            accent
                .positions
                .iter()
                .filter(|p| bound.contains(&p.map(f32::to_bits)))
                .count()
                >= 20
        );
        assert!(h.uses_knit(HumanSurface::Shirt));
        let a = h.appearance.as_ref().unwrap();
        assert_eq!(
            a.cloth_grain(HumanSurface::Top),
            a.cloth_grain(HumanSurface::Shirt)
        );
        assert_ne!(a.color(HumanSurface::Top), a.color(HumanSurface::Shirt));
        println!("{cut:?} covered {:.1}% of fitted top", 100. * fraction);
    }
}

#[test]
fn narrow_band_inside_one_triangle_preserves_area_and_pose_interpolation() {
    let mut cut = super::super::tests::test_cut();
    cut.program.upper_panels = Some(UpperPanels {
        cut: CUTS[2],
        dye_contrast: 1.,
    });
    let pose = Quat::from_rotation_z(0.45);
    let poly = [(-0.14, 1.15), (0.12, 1.14), (0.023, 1.47)].map(|(x, y)| {
        let p = Vec3::new(x, y, -0.12);
        GarmentVertex {
            rest: p,
            position: pose * p,
            normal: Vec3::NEG_Z,
            uv: p.xy(),
            skin_field: -0.1,
            binding: None,
        }
    });
    let mut mesh = HumanAssembly::default();
    cut.emit_top(&poly, &mut mesh);
    let target = (poly[1].rest - poly[0].rest)
        .cross(poly[2].rest - poly[0].rest)
        .length() as f64
        * 0.5;
    let accent = &mesh.parts[&HumanSurface::Shirt];
    assert!(area(accent) > 0.002 && area(accent) < 0.013);
    assert!((area(accent) + area(&mesh.parts[&HumanSurface::Top]) - target).abs() < 1e-7);
    for (p, uv) in accent.positions.iter().zip(&accent.uvs) {
        let rest = pose.inverse() * Vec3::from_array(*p);
        assert!(rest.xy().distance(Vec2::from_array(*uv)) < 1e-6);
        assert!((rest.y - 1.285 + 0.032 * rest.x).abs() <= 0.02051);
    }
}

#[test]
fn panel_frequencies_leave_plain_clothing_common_and_replay_archived_garments() {
    for outfit in [
        HumanOutfit::Tee,
        HumanOutfit::Polo,
        HumanOutfit::Knitwear,
        HumanOutfit::Shirt,
        HumanOutfit::Blazer,
        HumanOutfit::Cardigan,
    ] {
        let mut counts = [0; 4];
        for s in 0..1024 {
            let cut = UpperPanels::sample(s, outfit);
            assert_eq!(cut, UpperPanels::sample(s, outfit));
            if let Some(cut) = cut {
                assert!(cut.valid());
                counts[match cut.cut {
                    PanelCut::Raglan { .. } => 1,
                    PanelCut::Yoke { .. } => 2,
                    PanelCut::ChestBand { .. } => 3,
                }] += 1;
            } else {
                counts[0] += 1;
            }
        }
        if outfit.open_front() {
            assert_eq!(counts[0], 1024);
        } else if outfit == HumanOutfit::Shirt {
            assert!(counts[2] > 160 && counts[1] + counts[3] == 0);
        } else {
            assert!((510..780).contains(&counts[0]) && counts[1..].iter().all(|&n| n > 30));
        }
        println!("{outfit:?} plain/raglan/yoke/chest band {counts:?}");
    }
    let a = Appearance::sample_dressed(122, HumanOutfit::Tee);
    let mut json = serde_json::to_value(a.garment).unwrap();
    json.as_object_mut().unwrap().remove("upper_panels");
    let old: super::super::GarmentProgram = serde_json::from_value(json).unwrap();
    assert!(old.upper_panels.is_none());
}
