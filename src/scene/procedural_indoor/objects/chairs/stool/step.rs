//! A structural stretcher under the seat can be too far back to be a
//! footrest. Let a high stool carry a separate front stirrup, or a larger
//! ring around a pedestal. The pose and the mesh use the same contact line.
use super::super::runners::{rounded_side, PATH_NODES};
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Step {
    pub depth: f32,
    span: f32,
    tube: f32,
    root: Vec2,
}

pub(super) fn needs_step(seat: f32) -> bool {
    // The shortest supported wearer can just reach the floor below here.
    seat > 0.51 * (1.50 / 1.75)
}

impl StoolProgram {
    pub(super) fn step(&self, o: &IndoorObject, version: u32) -> Option<Step> {
        if version < fit::RIM_VERSION || !needs_step(self.seat_height_m) {
            return None;
        }
        let mut style = stream(o.seed, u64::from_le_bytes(*b"FootRung"));
        let room = o.size.x.min(o.size.z) * 0.5;
        // At counter height the rail can project further without
        // crowding a diner who rests their heels on the floor.
        let rise = ((self.seat_height_m - 0.48) / 0.13).clamp(0., 1.);
        let reach = style.random_range(0.197..0.219) + rise * style.random_range(0.025..0.046);
        if self.base == 1 {
            let r = (room - style.random_range(0.014..0.035)).min(reach.min(0.252));
            return Some(Step {
                depth: r,
                span: r,
                tube: 0.009,
                root: Vec2::ZERO,
            });
        }
        let base = self.brace(o);
        let root = if base.curved_rail {
            let x = base.rail_half_width_m * 0.71;
            Vec2::new(x, (base.rail_depth_m.powi(2) - x.powi(2)).sqrt())
        } else {
            Vec2::new(base.rail_half_width_m, base.rail_depth_m)
        };
        let tube = style.random_range(0.013..0.016);
        let span = style
            .random_range(0.151..0.190_f32)
            .min(room - tube - 0.004);
        let depth = (o.size.z * 0.5 - tube - style.random_range(0.002..0.014))
            .min(reach.max(root.y + 0.098));
        Some(Step {
            depth,
            span,
            tube,
            root,
        })
    }
}

impl Step {
    pub(super) fn support(self, p: &StoolProgram) -> SeatedSupport {
        let round = p.base == 1;
        SeatedSupport {
            seat_height_m: p.seat_height_m,
            rail_top_m: p.footrest_height_m + self.tube,
            rail_half_width_m: if round { self.span } else { self.span - 0.045 },
            rail_depth_m: self.depth,
            curved_rail: round,
            frame_front_m: Some(if round { 0.034 } else { self.root.y + 0.016 }),
        }
    }

    fn path(self, height: f32) -> [Vec3; PATH_NODES] {
        let end = Vec3::new(self.root.x, height, -self.root.y);
        let toe = Vec3::new(self.span, height, -self.depth);
        rounded_side(
            [end.with_x(-end.x), toe.with_x(-toe.x), toe, end],
            2.05 * self.tube,
            f32::INFINITY,
        )
    }

    pub(super) fn build(self, a: &mut Assembly, p: &StoolProgram) {
        if p.base != 1 {
            a.part(p.frame, "chair").planar_tube(
                &self.path(p.footrest_height_m),
                self.tube,
                8,
                Vec3::Y,
            );
        }
    }

    pub(super) fn view_boxes(self, p: &StoolProgram, add: &mut impl FnMut(Vec3, Vec3)) {
        let y = p.footrest_height_m;
        let r = self.tube;
        if p.base == 1 {
            let bars = 8;
            let radius = self.depth;
            let pt = |j| {
                let t = TAU * (j as f32 / bars as f32);
                Vec3::new(radius * t.cos(), y, radius * t.sin())
            };
            for k in 0..bars {
                let a = pt(k);
                let b = pt(k + 1);
                add(a.midpoint(b), (a - b).abs() * 0.5 + Vec3::splat(r));
            }
        } else {
            let toe = Vec3::new(self.span, y, -self.depth);
            add(toe.with_x(0.), Vec3::new(self.span + r, r, r));
            for side in [-1., 1.] {
                let end = Vec3::new(self.root.x, y, -self.root.y);
                add(
                    toe.midpoint(end) * Vec3::new(side, 1., 1.),
                    (toe - end).abs() * 0.5 + Vec3::splat(r),
                );
            }
        }
    }
}
