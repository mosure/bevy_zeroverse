//! Fabric shading across one corner of an open-air court. The three feet
//! bolt into two adjacent gallery roofs. Nothing hangs from empty space or
//! extends into the occupied volume below the gallery ceiling.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::polygon, geometry::patch::append_patch, layout::IndoorManifest, materials::exterior,
};
mod cloth;
#[cfg(test)]
mod tests;

const GAUGE: f32 = 0.006;
const TOP_CLEARANCE: f32 = 0.08;
const FOOT: f32 = 0.094;

#[derive(Clone, Copy)]
pub(crate) struct Sail {
    slab_top: f32,
    masts: [Vec3; 3],
    tips: [Vec3; 3],
    cut: f32,
    dip: f32,
    stock: u64,
}

impl Sail {
    pub(crate) fn for_scene(scene: &IndoorManifest) -> Option<Self> {
        if scene.generator_version < OPEN_EDGE_VERSION || scene.layout != IndoorLayout::Courtyard {
            return None;
        }
        let roof = scene.envelope.as_ref()?.courtyard?;
        let seed = scene.seed;
        let mut r = stream(seed, u64::from_le_bytes(*b"CourtFly"));
        if !r.random_bool(0.37) {
            return None;
        }
        let edges = roof.walk_depths(scene.room_size);
        let pts = corners(roof.min, roof.max);
        let slab_top = scene.room_size.y + roof.slab_m;
        // Missed lots retain open sky. A change to one conflicting tree
        // cannot advance another corner's geometry or paint stream.
        for i in installation_order(&mut r) {
            let prev = (i + 3) % 4;
            if edges[i] < 0.42 || edges[prev] < 0.42 {
                continue;
            }
            let u = pts[(i + 1) % 4] - pts[i];
            let v = pts[prev] - pts[i];
            let mut rig = stream(seed, u64::from_le_bytes(*b"SailPins") + i as u64);
            let len = |x: Vec2| x.length() - 0.32;
            let a = (len(u) * rig.random_range(0.67..0.99)).min(rig.random_range(5.4..8.7));
            let b = (len(v) * rig.random_range(0.52..0.98)).min(rig.random_range(4.4..7.9));
            let near = rig.random_range(0.35..0.76);
            if a - near < 2.4 || b < 2.2 || (a - near).hypot(b) > 10.4 {
                continue;
            }
            let x = u.normalize();
            let z = v.normalize();
            let mounts = [
                pts[i] + near * x - 0.18 * z,
                pts[i] + a * x - 0.18 * z,
                pts[i] + b * z - 0.18 * x,
            ];
            let high = rig.random_range(0..3);
            let masts = std::array::from_fn(|j| {
                let p = mounts[j];
                let lift = if high == j {
                    rig.random_range(0.80..1.28)
                } else {
                    rig.random_range(0.26..0.68)
                };
                Vec3::new(p.x, slab_top + lift, p.y)
            });
            let center = (masts[0] + masts[1] + masts[2]) / 3.;
            let tips =
                masts.map(|p| p.lerp(center, rig.random_range(0.075..0.15) + 0.18 / a.min(b)));
            if tips.iter().any(|p| {
                !roof.contains(p.xz() - Vec2::splat(0.03))
                    || !roof.contains(p.xz() + Vec2::splat(0.03))
            }) {
                continue;
            }
            let lowest = tips.iter().map(|p| p.y).fold(f32::INFINITY, f32::min);
            let dip = (rig.random_range(0.036..0.093) * a.min(b))
                .min(lowest - scene.room_size.y - TOP_CLEARANCE);
            let sail = Self {
                slab_top,
                masts,
                tips,
                cut: rig.random_range(0.105..0.305),
                dip,
                stock: rig.random(),
            };
            if sail.clear(scene) {
                return Some(sail);
            }
        }
        None
    }

    fn clear(&self, scene: &IndoorManifest) -> bool {
        // Everything except tall specimen trees fits under the soffit.
        // Test the whole projected triangle, including the tension lines.
        let footprint = self.masts.map(|p| p.xz());
        for o in &scene.objects {
            if o.neighbor || o.position.y + o.size.y < scene.room_size.y {
                continue;
            }
            let (lo, hi) = o.bounds();
            if hi.y >= scene.room_size.y
                && !polygon::clip_box(&footprint, lo.xz() - 0.10, hi.xz() + 0.10).is_empty()
            {
                return false;
            }
        }
        true
    }

    pub(crate) fn build(&self, a: &mut Assembly) {
        let metal = a.part(
            Surface::Metal,
            &exterior::label(Surface::Metal, "other_structure", self.stock),
        );
        for (pole, tip) in self.masts.into_iter().zip(self.tips) {
            let base = Vec3::new(pole.x, self.slab_top, pole.z);
            // Turn the plate, shank and cap together so the mast has no
            // internal end caps. A flanged button grips the cloth corner.
            let height = pole.y - base.y + 0.042;
            metal.lathe(
                &[
                    (0., -0.007),
                    (FOOT, -0.007),
                    (FOOT, 0.027),
                    (0.032, 0.027),
                    (0.032, height),
                    (0., height),
                ],
                12,
                Transform::from_translation(base),
            );
            metal.tube(&[pole, tip], 0.010, 6);
            metal.lathe(
                &[(0., -0.014), (0.024, -0.014), (0.024, 0.014), (0., 0.014)],
                8,
                Transform::from_translation(tip),
            );
        }
        let g = a.part(Surface::FabricAlt, &exterior::shade_labels(self.stock)[0]);
        self.canvas(g);
    }
}
