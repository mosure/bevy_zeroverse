use super::*;
use crate::scene::procedural_indoor::objects::kitchen::cabinet::{bar_half_span, PULL_RADIUS};

// Sides meet at the crown. The first five cross-sections on each skirt allow
// the gathered cloth to spread below the returns without passing through them.
const WIDTH: usize = 8;
const ARC: usize = 8;

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct Drape {
    pub weave: LinenWeave,
    pub contact_width_m: f32,
    pub gather_x_m: f32,
    pub drops_m: [f32; 2],
    pub spread: [f32; 2],
    pub ply_m: f32,
    pub phase_rad: f32,
    pub scallop: f32,
    pub slant: f32,
}

impl Drape {
    pub(crate) fn sample(o: &IndoorObject, p: &KitchenProgram, pitch: f32) -> Self {
        let clear = bar_half_span(p.handles) - PULL_RADIUS - 0.002;
        let mut r = stream(o.seed, u64::from_le_bytes(*b"DryDrape"));
        let half = clear * r.random_range(0.55..0.93);
        let long = pitch * r.random_range(0.66..0.85);
        let mut drops = [long * r.random_range(0.54..0.91), long];
        if r.random_bool(0.31) {
            drops.swap(0, 1);
        }
        Self {
            weave: weave(o),
            contact_width_m: 2. * half,
            gather_x_m: (clear - half) * r.random_range(-0.92..0.92),
            drops_m: drops,
            spread: [r.random_range(1.11..1.69), r.random_range(1.19..1.96)],
            ply_m: r.random_range(0.0011..0.0020),
            phase_rad: r.random_range(0.0..TAU),
            scallop: r.random_range(0.010..0.034),
            slant: r.random_range(-0.075..0.075),
        }
    }

    pub(crate) fn build(&self, a: &mut Assembly, bar: Vec3, front_limit: f32) {
        // Compensate the chord sag so the inner skin clears the round bar
        // between angular samples, with sub-millimetre bearing at the crown.
        let radius = (PULL_RADIUS + 0.00010) / (PI / (2. * ARC as f32)).cos() + 0.5 * self.ply_m;
        // Reserve the outer skin inside the same clearance envelope used for
        // admission. Deep pleats on a shallow cabinet can fall towards the bar.
        let front_relief =
            (front_limit - bar.z - radius - 0.5 * self.ply_m - 0.0002).clamp(0., 0.017);
        let along = |j: usize| 2. * j as f32 / (WIDTH - 1) as f32 - 1.;
        let x = |u: f32| self.gather_x_m + u * self.contact_width_m * 0.5;
        let mut rows = Vec::with_capacity(ARC + 9);
        let skirt = |t: f32, side: usize| {
            std::array::from_fn::<_, WIDTH, _>(|j| {
                let u = along(j);
                let sign = if side == 0 { -1. } else { 1. };
                let ripple = (self.phase_rad + u * 5.7 + sign * (0.37 + 0.63 * t)).sin();
                let relief = if side == 0 {
                    0.0008 + 0.0045 * (1. + ripple)
                } else {
                    -0.0035 + (front_relief + 0.0035) * 0.5 * (1. + ripple)
                };
                let flare = t * t * (3. - 2. * t);
                let spread = self.contact_width_m * 0.5 * (self.spread[side] - 1.);
                let drop = self.drops_m[side] * (1. + self.slant * u + self.scallop * ripple);
                bar + Vec3::new(
                    x(u) + flare * spread * (u + sign * self.slant),
                    -drop * t,
                    sign * (radius + t * (2. - t) * relief),
                )
            })
        };
        for t in [1., 0.65, 0.33, 0.10] {
            rows.push(skirt(t, 0));
        }
        for k in 0..=ARC {
            let (sn, cs) = (PI * k as f32 / ARC as f32).sin_cos();
            rows.push(std::array::from_fn(|j| {
                bar + Vec3::new(x(along(j)), radius * sn, -radius * cs)
            }));
        }
        for t in [0.10, 0.33, 0.65, 1.] {
            rows.push(skirt(t, 1));
        }
        sheet::cut(
            a.part(Surface::Fabric, self.weave.towel_label()),
            &rows,
            self.ply_m,
        );
    }
}
