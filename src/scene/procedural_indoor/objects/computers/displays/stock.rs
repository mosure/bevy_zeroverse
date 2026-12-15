//! A desktop monitor's active panel, border and adjustable stand are separate
//! manufactured dimensions. The desk proposal supplies the available width.
use super::*;
use crate::scene::procedural_indoor::domain::{metric_quantile, seed_unit};

pub(crate) const VERSION: u32 = 348;
pub(super) const HEIGHT_FIT_VERSION: u32 = 356;
const FITTED: u32 = 1 << 10;
const PORTRAIT: u32 = 1 << 11;

pub(super) fn fitted(o: &IndoorObject) -> bool {
    o.kind == ObjectKind::Monitor && o.variant & FITTED != 0
}

struct Stock {
    height: f32,
    bottom: f32,
    bezel: f32,
    chin: f32,
    radius: f32,
}

impl Stock {
    fn for_object(o: &IndoorObject) -> Self {
        let unit = |salt| seed_unit(o.seed ^ u64::from_le_bytes(salt)) as f32;
        let portrait = o.variant & PORTRAIT != 0;
        let draw = unit(*b"LcdGlass");
        let landscape_aspect = match draw {
            x if x < 0.08 && (portrait || o.size.x <= 0.46) => 5. / 4.,
            x if x < 0.16 && (portrait || o.size.x <= 0.52) => 4. / 3.,
            x if x < 0.38 => 16. / 10.,
            x if x > 0.79 && !portrait && o.size.x > 0.52 => 43. / 18.,
            _ => 16. / 9.,
        };
        let aspect = if portrait {
            1. / landscape_aspect
        } else {
            landscape_aspect
        };
        let bezel = metric_quantile(unit(*b"LcdRim  "), [0.0032, 0.0043, 0.0075, 0.018, 0.025])
            .min(o.size.x.min(o.size.x / aspect) * 0.08);
        let chin = metric_quantile(unit(*b"LcdChin "), [0.0015, 0.003, 0.010, 0.023, 0.030]);
        let bottom = metric_quantile(unit(*b"LcdLift "), [0.035, 0.051, 0.098, 0.166, 0.205]);
        // Pivotable portrait monitors use flat panels. Curved stock occurs
        // mostly on wide desks and ultrawides; its pixel area follows the arc.
        let bend_rate = if portrait || aspect <= 4. / 3. {
            0.
        } else if aspect > 2. {
            0.76
        } else if o.size.x > 0.56 {
            0.24
        } else {
            0.07
        };
        let width = o.size.x - 2. * bezel;
        let radius = if unit(*b"LcdBend ") < bend_rate {
            let nominal = 1.0 + 1.5 * unit(*b"LcdCurve");
            let sag = (o.size.z - (o.size.z * 0.65).min(0.060) - 0.018).max(0.);
            let half = o.size.x * 0.5;
            if sag <= 0. {
                0.
            } else if sag >= half {
                nominal.max(half)
            } else {
                nominal.max((half * half + sag * sag) / (2. * sag))
            }
        } else {
            0.
        };
        let active = if radius > 0. {
            2. * radius * (width / (2. * radius)).asin()
        } else {
            width
        };
        Self {
            height: active / aspect + 2. * bezel + chin,
            bezel,
            chin,
            bottom,
            radius,
        }
    }

    fn apply(&self, o: &IndoorObject, p: &mut DisplayProgram) {
        p.aspect = o.size.x / self.height;
        p.lift_fraction = (self.bottom / o.size.y).min(0.6);
        p.bezel_m = self.bezel;
        p.chin_fraction = self.chin / self.height;
        p.curvature_radius_m = self.radius;
    }
}

/// Fit a pivoted monitor to the available desk slot. Vary its physical
/// short edge even when several workstations have equally generous slots.
pub(crate) fn portrait_width(available: f32, u: f32) -> f32 {
    let hi = available.min(0.405);
    let lo = (0.235_f32).min(0.80 * hi);
    lo + (hi - lo) * metric_quantile(u, [0., 0.12, 0.54, 0.90, 1.])
}

pub(super) fn apply(o: &IndoorObject, p: &mut DisplayProgram) {
    if fitted(o) {
        Stock::for_object(o).apply(o, p);
    }
}

pub(crate) fn install(o: &mut IndoorObject, portrait: bool) {
    o.variant = (o.variant & !PORTRAIT) | FITTED | if portrait { PORTRAIT } else { 0 };
    let product = Stock::for_object(o);
    o.size.y = product.bottom + product.height;
    let mut p = sample_enclosure_and_mount(o);
    product.apply(o, &mut p);
    let d = panel_geometry(o, &p, bevy_zeroverse_capture::GENERATOR_VERSION);
    // Reserve the uppermost tilted corner (including the curved glass lip).
    // The original desk width and base footprint still constrain admission.
    o.size.y = o.size.y.max(d.upper_edge_m());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::{audit, build_object};

    #[test]
    fn a_resized_monitor_lowers_the_stand_to_clear_the_tilted_panel() {
        let mut o = audit::fixture(ObjectKind::Monitor, 49);
        let p = display_parameters(&o);
        let old = geometry_at_version(&o, &p, HEIGHT_FIT_VERSION - 1);
        assert_eq!(
            geometry_parameters(&o, &p).panel_transform,
            old.panel_transform
        );

        o.size *= Vec3::new(1.15, 0.80, 1.20);
        let p = display_parameters(&o);
        let old = geometry_at_version(&o, &p, HEIGHT_FIT_VERSION - 1);
        let fitted = geometry_parameters(&o, &p);
        assert!(old.upper_edge_m() > o.size.y + 0.003);
        assert!((fitted.upper_edge_m() - o.size.y).abs() < 1e-6);
        assert_eq!(
            (fitted.width_m, fitted.height_m),
            (old.width_m, old.height_m)
        );
        assert_eq!(
            fitted.panel_transform.rotation,
            old.panel_transform.rotation
        );
        audit::check(&o, &build_object(&o)).unwrap();
    }

    #[test]
    fn portrait_width_preserves_a_continuous_range_on_each_desk() {
        for slot in [0.29, 0.36, 0.56, 0.81] {
            let mut previous = 0.;
            for i in 0..=128 {
                let width = portrait_width(slot, i as f32 / 128.);
                assert!(width > previous && width <= slot.min(0.405) + 1e-6);
                previous = width;
            }
        }
    }

    #[test]
    fn mounted_desktop_stock_keeps_its_active_glass_format_on_the_finished_mesh() {
        let formats = [1.25, 4. / 3., 1.6, 16. / 9., 43. / 18.];
        let mut counts = [[0; 5]; 2];
        let mut lifts = [f32::INFINITY, f32::NEG_INFINITY];
        let mut curved = 0;
        for seed in 0..128 {
            for portrait in [false, true] {
                let mut o = audit::fixture(ObjectKind::Monitor, seed);
                o.size = Vec3::new(
                    if portrait {
                        0.31
                    } else if seed % 2 == 0 {
                        0.72
                    } else {
                        0.42
                    },
                    0.38,
                    0.19,
                );
                install(&mut o, portrait);
                let p = display_parameters(&o);
                let d = geometry_parameters(&o, &p);
                let inverse = d.panel_transform.compute_affine().inverse();
                let a = build_object(&o);
                let g = a
                    .parts
                    .iter()
                    .find(|((s, _), _)| *s == Surface::Screen)
                    .unwrap()
                    .1;
                let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
                for &vertex in &g.positions {
                    let point = inverse.transform_point3(Vec3::from_array(vertex));
                    let r = d.curvature_radius_m;
                    let across = if r > 0. {
                        r * (point.x / r).asin()
                    } else {
                        point.x
                    };
                    let metres = Vec2::new(across, point.y);
                    lo = lo.min(metres);
                    hi = hi.max(metres);
                }
                let active = hi - lo;
                let observed = if portrait {
                    active.y / active.x
                } else {
                    active.x / active.y
                };
                let i = formats
                    .iter()
                    .position(|f| (observed - f).abs() < 0.0001)
                    .unwrap_or_else(|| panic!("{seed}/{portrait}: {active:?}"));
                counts[usize::from(portrait)][i] += 1;
                let (lo, hi) = a.bounds();
                assert!(lo.y.abs() < 1e-4 && hi.y <= o.size.y + 0.001);
                assert!(lo.x >= -o.size.x * 0.5 - 0.001 && hi.x <= o.size.x * 0.5 + 0.001);
                assert!(lo.z >= -o.size.z * 0.5 - 0.003 && hi.z <= o.size.z * 0.5 + 0.003);
                let lift = p.lift_fraction * o.size.y;
                lifts = [lifts[0].min(lift), lifts[1].max(lift)];
                curved += usize::from(p.curvature_radius_m > 0.);
                assert!(!portrait || p.curvature_radius_m == 0.);
            }
        }
        assert!(counts[0].iter().all(|&n| n > 0) && counts[1][..4].iter().all(|&n| n > 0));
        assert!(counts[1][4] == 0 && curved > 6 && lifts[0] < 0.050 && lifts[1] > 0.17);
    }
}
