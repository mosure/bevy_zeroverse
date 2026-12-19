//! The admitted cylinder contains both the pot and the cut stems. The
//! selection lives on the object so a detached rebuild and a moving vase
//! do not need to find the parent table again.
use super::*;
use crate::scene::procedural_indoor::materials::exterior::{self, orchard};

mod shoots;

pub(crate) const CUT_STEMS: u32 = 511;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Kind {
    // 0..=2 remain the original empty vessels.
    Daisies = 3,
    Tulips,
    Eucalyptus,
    Grasses,
}

pub(crate) fn dress(o: &mut IndoorObject, support: ObjectKind) {
    use ObjectKind::*;
    let chance = match support {
        CoffeeTable => 0.78,
        Table => 0.64,
        Cabinet | DrawerUnit | WallShelf => 0.48,
        Desk => 0.38,
        _ => return,
    };
    if o.kind != Vase || !fits(o) {
        return;
    }
    let mut rng = stream(o.seed, u64::from_le_bytes(*b"Cuttings"));
    if rng.random_bool(chance) {
        let kind = match rng.random_range(0..100) {
            0..31 => Kind::Daisies,
            31..54 => Kind::Tulips,
            54..80 => Kind::Eucalyptus,
            _ => Kind::Grasses,
        };
        o.variant = kind as u32;
    }
}

fn fits(o: &IndoorObject) -> bool {
    let d = o.size.x.min(o.size.z);
    d >= 0.075 && o.size.y >= (0.92 * d).max(0.145)
}

pub(crate) struct Arrangement {
    pub kind: Kind,
    pub vessel: IndoorObject,
}

impl Arrangement {
    pub(crate) fn sample(o: &IndoorObject, version: u32) -> Option<Self> {
        if version < CUT_STEMS || o.kind != ObjectKind::Vase || !fits(o) {
            return None;
        }
        let kind = match o.variant {
            3 => Kind::Daisies,
            4 => Kind::Tulips,
            5 => Kind::Eucalyptus,
            6 => Kind::Grasses,
            _ => return None,
        };
        let mut rng = stream(o.seed, u64::from_le_bytes(*b"CutVases"));
        let mut vessel = o.clone();
        let diameter = o.size.x.min(o.size.z);
        let h = o.size.y
            * match kind {
                Kind::Grasses => rng.random_range(0.38..0.56),
                Kind::Tulips => rng.random_range(0.48..0.64),
                _ => rng.random_range(0.42..0.61),
            };
        let width = (h * rng.random_range(0.48..1.25)).clamp(diameter * 0.50, diameter * 0.88);
        vessel.size = Vec3::new(width, h, width);
        Some(Self { kind, vessel })
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject, floor: f32, bore: f32) {
        let mut rng = stream(o.seed, u64::from_le_bytes(*b"Stemwork"));
        let mut foliage = Geometry::default();
        let mut tips = Geometry::default();
        let mut centres = Geometry::default();
        let radius = o.size.x.min(o.size.z) * 0.48;
        let rim = self.vessel.size.y;
        let rise = o.size.y - rim;
        let spread = (0.60 * bore).min(radius * 0.24);
        let count = match self.kind {
            Kind::Grasses => rng.random_range(4..=8),
            Kind::Daisies => rng.random_range(2..=6),
            _ => rng.random_range(1..=5),
        };
        // Separate stems even at the narrowest neck. Each start angle has
        // at most 0.12 of a pitch of jitter. Single stems lean off centre.
        let count = count.min(1 + (spread / 0.00085) as u32);
        let pitch = TAU / count as f32;
        let gauge = if count == 1 {
            bore * 0.28
        } else {
            (spread * (0.38 * pitch).sin() * 0.88).min(0.30 * bore)
        };
        let phase = rng.random_range(0.0..TAU);
        let reach = rng.random_range(0.40..0.76);
        let shoot = shoots::Shoot::new(self.kind, radius, rise, &mut rng);
        for i in 0..count {
            let angle = phase + (i as f32 + rng.random_range(-0.12..0.12)) * pitch;
            let radial = Vec3::new(angle.cos(), 0., angle.sin());
            let start = radial * spread;
            let step = if i == 0 {
                1.
            } else {
                rng.random_range(0.53..1.)
            };
            let width = gauge.min(rng.random_range(0.00125..0.0026))
                * if self.kind == Kind::Grasses { 0.68 } else { 1. };
            let bend = radius * reach * rng.random_range(0.58..1.08);
            let tip = radial * bend + Vec3::Y * (rim + rise * step);
            // Remain straight up to the mouth. A small embed hides the cut
            // end against the inside floor, including through coloured glass.
            let low = start + Vec3::Y * (floor - 0.0003);
            let knee = start + Vec3::Y * (rim + 0.003);
            let sway = radial.cross(Vec3::Y) * rng.random_range(-0.15..0.15) * radius;
            let mid = knee.lerp(tip, 0.48) + sway - radial * (bend * 0.14);
            foliage.tapered_tube(&[low, knee, mid, tip], width, width * 0.64, 5);
            shoot.grow(
                &mut foliage,
                &mut tips,
                &mut centres,
                [knee, mid, tip],
                &mut rng,
            );
        }
        // Fit the meshes together. Keep everything below the lip vertical
        // and at its original height. Otherwise a tall flower on a short
        // vase can pull the first bend down through the throat.
        let mut top = 0.0_f32;
        let mut reach_sq = radius * radius;
        for &[x, y, z] in foliage
            .positions
            .iter()
            .chain(&tips.positions)
            .chain(&centres.positions)
        {
            reach_sq = reach_sq.max(x * x + z * z);
            top = top.max(y);
        }
        let width = radius / reach_sq.sqrt();
        let base = rim + 0.003;
        let scale = Vec3::new(width, (o.size.y - base) / (top - base), width);
        for g in [&mut foliage, &mut tips, &mut centres] {
            for (p, n) in g.positions.iter_mut().zip(&mut g.normals) {
                p[0] *= width;
                p[2] *= width;
                if p[1] > base {
                    p[1] = (p[1] - base) * scale.y + base;
                    *n = (Vec3::from_array(*n) / scale).normalize().to_array();
                }
            }
        }
        let label = o.kind.class_name();
        let mut dye = stream(o.seed, u64::from_le_bytes(*b"Florists"));
        let (stock, pigment) = match self.kind {
            Kind::Eucalyptus => {
                let stem = if dye.random_bool(0.68) {
                    orchard::SILVER
                } else {
                    orchard::REED
                };
                let flush = if dye.random_bool(0.16) {
                    orchard::WINE
                } else {
                    orchard::SILVER
                };
                (Some(stem), flush)
            }
            Kind::Grasses => match dye.random_range(0..100) {
                0..34 => (Some(orchard::OAT), orchard::OAT),
                34..62 => (Some(orchard::REED), orchard::OAT),
                62..79 => (Some(orchard::REED), orchard::REED),
                79..91 => (Some(orchard::OAT), orchard::AMBER),
                _ => (Some(orchard::REED), orchard::WINE),
            },
            _ => (
                dye.random_bool(0.46).then_some(orchard::REED),
                exterior::petal_slot(o.seed),
            ),
        };
        let stems = stock.map_or_else(|| label.to_owned(), |slot| format!("{label}#finish{slot}"));
        a.append_part(Surface::Leaf, stems, foliage);
        a.append_part(Surface::LeafLight, format!("{label}#finish{pigment}"), tips);
        if self.kind == Kind::Daisies {
            let disc = if dye.random_bool(0.78) {
                orchard::AMBER
            } else {
                orchard::WINE
            };
            a.append_part(Surface::Leaf, format!("{label}#finish{disc}"), centres);
        }
    }
}
