use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    objects::{audit, build_object_at_version},
};

#[cfg(not(target_arch = "wasm32"))]
mod optical;

fn first(a: &Assembly, origin: Vec3, dir: Vec3, opaque: bool) -> (Surface, f32) {
    a.parts
        .iter()
        .filter(|((s, _), _)| !opaque || *s != Surface::ContainerGlass)
        .flat_map(|((s, _), g)| {
            g.indices.as_chunks::<3>().0.iter().filter_map(move |ids| {
                ray_triangle(origin, dir, ids.map(|i| g.positions[i as usize].into()))
                    .map(|t| (*s, t))
            })
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .expect("ray must hit the installed product")
}

#[test]
fn manufactured_faces_remain_seated_and_the_clear_aperture_precedes_its_backing() {
    let mut sided = [0; 3];
    let mut layouts = [0; 3];
    let mut orientations = [0; 2];
    let mut radii = Vec::new();
    let mut gaps = Vec::new();
    let mut legacy_occluded = 0;
    let mut slot_probes = 0;
    for seed in 0..128 {
        let mut o = audit::fixture(ObjectKind::Projector, seed);
        let mut r = stream(seed, 442);
        o.size = Vec3::new(
            r.random_range(0.23..0.36),
            r.random_range(0.09..0.15),
            r.random_range(0.21..0.29),
        );
        let (p, panels) = construction(&o, PANEL_VERSION);
        let panels = panels.unwrap();
        let mesh = build_object_at_version(&o, None, PANEL_VERSION);
        let old = build_object_at_version(&o, None, PANEL_VERSION - 1);
        audit::check(&o, &mesh).unwrap();
        let lo_hi = mesh.bounds();
        assert!(lo_hi.0.y.abs() < 1e-6 && lo_hi.1.y <= o.size.y + 1e-6);
        let aperture = &panels.optics;
        let apex = p.optical_origin();
        for f in [0.13, 0.52, 0.94] {
            for azimuth in [0.13_f32, 1.72, 3.20, 4.82] {
                let origin = apex
                    + Vec3::Z * 0.030
                    + (Vec2::from_angle(azimuth) * aperture.clear_radius * f).extend(0.);
                let (finish, t) = first(&mesh, origin, Vec3::NEG_Z, false);
                assert_eq!(
                    finish,
                    Surface::ContainerGlass,
                    "seed {seed} radial fraction {f}"
                );
                let opaque_t = first(&mesh, origin, Vec3::NEG_Z, true).1;
                assert!(
                    opaque_t > t + 0.03 * aperture.air_gap,
                    "seed {seed} glass crossed its housing or backing"
                );
            }
        }
        let old_outer = apex + Vec3::Z * 0.030 + Vec3::X * p.lens_radius * (0.68 * 0.92);
        legacy_occluded +=
            usize::from(first(&old, old_outer, Vec3::NEG_Z, false).0 != Surface::ContainerGlass);
        let cooling = &panels.cooling;
        sided[match (cooling.left, cooling.right) {
            (Some(_), Some(_)) => 2,
            (Some(_), None) => 0,
            (None, Some(_)) => 1,
            _ => panic!("missing vent"),
        }] += 1;
        for g in [cooling.left, cooling.right].into_iter().flatten() {
            orientations[usize::from(g.orientation == casework::Slots::Vertical)] += 1;
        }
        assert_eq!(p.vents, cooling.probes().count());
        for (face, inset) in cooling.probes() {
            let n = Vec3::X * face.x.signum();
            let (finish, t) = first(&mesh, face + n * 0.020, -n, false);
            assert_eq!(finish, Surface::Ink, "closed vent, seed {seed}");
            assert!((t - 0.020 - inset).abs() < 2e-6);
            slot_probes += 1;
        }
        let keys = &panels.controls;
        layouts[match keys.layout {
            controls::Layout::Across => 0,
            controls::Layout::ForeAft => 1,
            controls::Layout::Keypad => 2,
        }] += 1;
        for xy in keys.centers() {
            let top = Vec3::new(xy.x, p.foot + p.body.y, xy.y);
            let (s, down) = first(&mesh, top + Vec3::Y * 0.008, Vec3::NEG_Y, false);
            assert!(s == Surface::Rubber && (0.006..0.008).contains(&down));
            // The key's underside enters the case. A detached cap also has
            // the right top elevation, so check the first upward intersection.
            let (s, up) = first(&mesh, top - Vec3::Y * 0.003, Vec3::Y, false);
            assert!(
                s == Surface::Rubber && up < 0.003,
                "unsupported key, seed {seed}"
            );
        }
        gaps.push(aperture.air_gap * 1000.);
        radii.push(aperture.clear_radius / p.lens_radius);
    }
    radii.sort_by(f32::total_cmp);
    gaps.sort_by(f32::total_cmp);
    assert!(radii[12] < 0.61 && radii[115] > 0.76);
    assert!(gaps[0] > 0. && legacy_occluded == 128);
    assert!(
        sided.iter().all(|&n| n >= 12)
            && layouts.iter().all(|&n| n >= 12)
            && orientations.iter().all(|&n| n >= 45)
    );
    eprintln!("projector cohort n=128 left/right/both={sided:?} across/fore-aft/keypad={layouts:?} horizontal/vertical={orientations:?} clear-radius ratio p10/50/90={:?} rear gap mm p10/50/90={:?} legacy clipped outer rays={legacy_occluded}, recessed slots={slot_probes}",[radii[12],radii[64],radii[115]],[gaps[12],gaps[64],gaps[115]]);
}
