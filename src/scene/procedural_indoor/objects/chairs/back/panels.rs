//! Slats, lumbar pads and split backs share the same shell tooling. Their
//! supporting frames follow the layout of the pieces they actually carry.
use super::*;

#[derive(Clone, Copy)]
struct Panel {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    profile: [f32; 6],
}

fn panels(p: &ChairProgram, width: f32, height: f32, mut emit: impl FnMut(Panel)) {
    let kind = p.back_construction;
    if kind <= 5 {
        let count = match kind {
            3 => (height / p.slat_pitch_m).round().clamp(2., 6.) as usize,
            4 => 2,
            _ => (height / p.slat_pitch_m).round().clamp(3., 9.) as usize,
        };
        let gap = if count == 2 {
            height * p.back_aperture
        } else {
            height / count as f32 * p.back_gap_fraction
        };
        let h = (height - gap * (count - 1) as f32) / count as f32;
        for i in 0..count {
            let y = i as f32 * (h + gap);
            emit(Panel {
                x: 0.,
                y,
                width: width * (1. - p.back_waist * (PI * (y + h * 0.5) / height).sin()),
                height: h,
                profile: [
                    p.curvature * 0.45,
                    p.taper * 0.35,
                    0.13,
                    p.shell_thickness,
                    0.,
                    p.shoulder_flare * 0.25,
                ],
            });
        }
        return;
    }
    let mut cut = |x, y, w: f32, h: f32, curve: f32| {
        emit(Panel {
            x,
            y,
            width: w,
            height: h,
            profile: [
                curve.min(w * 0.14),
                p.taper * 0.25,
                0.13,
                p.shell_thickness.min(w * 0.10).min(h * 0.12),
                (p.lumbar * 0.3).min(h * 0.035),
                p.shoulder_flare * 0.3,
            ],
        })
    };
    match kind {
        6 => {
            let gap = width * p.back_aperture;
            for side in [-1., 1.] {
                cut(
                    side * (width + gap) * 0.25,
                    0.,
                    (width - gap) * 0.5,
                    height,
                    p.curvature * 0.45,
                );
            }
        }
        7 => {
            let gap = height * p.back_gap_fraction;
            let lower = height * p.back_panel_fraction;
            cut(0., 0., width, lower, p.curvature);
            cut(0., lower + gap, width, height - lower - gap, p.curvature);
        }
        8 => {
            let count = (height / (p.slat_pitch_m * 1.7)).round().clamp(3., 6.) as usize;
            let pitch = height / count as f32;
            for i in 0..count {
                cut(
                    0.,
                    i as f32 * pitch,
                    width,
                    pitch * 0.83,
                    p.curvature * 0.75,
                );
            }
        }
        _ => {
            let count = (width / p.slat_pitch_m).round().clamp(4., 8.) as usize;
            let pitch = width / count as f32;
            for i in 0..count {
                cut(
                    (i as f32 - (count - 1) as f32 * 0.5) * pitch,
                    0.014,
                    pitch * 0.68,
                    height - 0.028,
                    p.curvature * 0.25,
                );
            }
        }
    }
}

impl Panel {
    fn draw<'a>(
        self,
        a: &'a mut Assembly,
        p: &ChairProgram,
        tf: Transform,
    ) -> (&'a Geometry, ChairBackGrid) {
        let origin = tf.transform_point(Vec3::new(self.x, self.y, self.y * 0.13));
        let g = a.part(p.back_surface, "chair");
        let grid = shell(
            g,
            p,
            self.width,
            self.height,
            self.profile,
            tf.with_translation(origin),
        );
        (g, grid)
    }

    /// Upper bound on z - 0.13*y in back-local space. Cup depth decreases
    /// quadratically towards the sides; crest rounding scales as u^4 <= u².
    fn rear_bound(self, p: &ChairProgram) -> f32 {
        let [cup, taper, rake, gauge, _, flare] = self.profile;
        let span = (1. + (-taper).max(0.)) * (1. + flare.max(0.));
        gauge + cup.max(rake * self.height * p.crest_rounding * span.powi(4))
    }
}

pub(in crate::scene::procedural_indoor::objects::chairs) fn build(
    a: &mut Assembly,
    p: &ChairProgram,
    width: f32,
    height: f32,
    tf: Transform,
    version: u32,
) -> Joints {
    if version < FITTED_FRAME_VERSION {
        return archived(a, p, width, height, tf);
    }
    let kind = p.back_construction;
    let bars = slats::Stock::from_back(p, width, height, version);
    let split = kind == 6;
    let slats = kind == 9;
    let mut half_span = if split {
        width * (1. + p.back_aperture) * 0.25
    } else if slats {
        0.
    } else {
        width * 0.25
    };
    let radius = (p.shell_thickness * 0.30).clamp(0.006, 0.0085);
    let mut rear = 0.0_f32;
    panels(p, width, height, |panel| {
        rear = rear.max(panel.rear_bound(p));
        // Register the two stiles behind real slats. A fixed span can put
        // a full-length upright in the middle of an open slot.
        if slats && (panel.x - width * 0.30).abs() < (half_span - width * 0.30).abs() {
            half_span = panel.x;
        }
    });
    let rail = |x, y| tf.transform_point(Vec3::new(x, y, y * 0.13 + rear + 1.01 * radius + 0.0015));
    let mut top_y = 0.0_f32;
    let mut crown = [Vec3::ZERO; 2];
    let mut nearest = [f32::INFINITY; 2];
    let mut ties = [None; 2];
    let inverse = tf.rotation.inverse();
    let local_y = |v: Vec3| (inverse * (v - tf.translation)).y;
    let aft = tf.rotation * Vec3::Z;
    panels(p, width, height, |panel| {
        let (g, grid) = if let Some(stock) = bars {
            let g = a.part(p.back_surface, "chair");
            let grid = stock.draw(g, panel.y, panel.height, panel.profile, tf);
            (&*g, grid)
        } else {
            panel.draw(a, p, tf)
        };
        if slats {
            // Carry all vertical slats on the same two rails. The centre of
            // each slat's rear skin is the rearmost point at this station.
            for (tier, row) in [2, 6].into_iter().enumerate() {
                let point = grid.point(g, row, 6, 1.);
                ties[tier].get_or_insert([point, point])[1] = point;
            }
            for (i, side) in [-1., 1.].into_iter().enumerate() {
                let distance = (panel.x - side * width * 0.20).abs();
                if distance < nearest[i] {
                    nearest[i] = distance;
                    crown[i] = grid.point(g, 8, 6, 0.5);
                }
            }
        } else {
            let fittings = if split {
                let i = usize::from(panel.x > 0.);
                crown[i] = grid.point(g, 8, 6, 0.5);
                [2, 6].map(|row| (panel.x, grid.point(g, row, 6, 1.)))
            } else {
                crown = [4, 8].map(|col| grid.point(g, 8, col, 0.5));
                [3, 9].map(|col| {
                    (
                        if col < 6 { -half_span } else { half_span },
                        grid.point(g, 4, col, 1.),
                    )
                })
            };
            let g = a.part(p.frame_surface, "chair");
            for (x, contact) in fittings {
                let y = local_y(contact);
                top_y = top_y.max(y);
                let pin = (panel.profile[3] * 0.32).min(0.007);
                g.tube(&[contact - aft * (pin * 0.17), rail(x, y)], pin, 8);
            }
        }
    });
    let g = a.part(p.frame_surface, "chair");
    if slats {
        for [left, right] in ties.into_iter().flatten() {
            let offset = aft * (radius - 0.0007);
            g.tube(&[left + offset, right + offset], radius, 10);
            let y = local_y(left);
            top_y = top_y.max(y);
            let left_x = (inverse * (left - tf.translation)).x;
            let span = (inverse * (right - left)).x;
            for x in [-half_span, half_span] {
                let tie = left.lerp(right, (x - left_x) / span) + offset;
                let foot = rail(x, y);
                // The two 10-sided tubes can weld directly wherever their
                // sections overlap. Bridge only the wider stand-offs.
                if tie.distance(foot) > 1.8 * radius {
                    g.tube(&[tie, foot], radius * 0.70, 8);
                }
            }
        }
    }
    let feet = [-half_span, half_span].map(|x| rail(x, 0.));
    for (x, foot) in [-half_span, half_span].into_iter().zip(feet) {
        g.tube(&[foot, rail(x, (top_y + radius).min(height))], radius, 10);
    }
    Joints { feet, crown }
}

/// Replay of the original straight rails and diagonal ties for archived rooms.
fn archived(a: &mut Assembly, p: &ChairProgram, w: f32, h: f32, tf: Transform) -> Joints {
    let segmented = p.back_construction <= 5;
    let depth = if segmented { 0.020 } else { 0.024 };
    let span = if segmented { 0.31 } else { 0.32 };
    let rail = |x, y| tf.transform_point(Vec3::new(x, y, y * 0.13 + depth));
    let feet = [-1., 1.].map(|side| rail(side * w * span, 0.));
    for (side, foot) in [-1., 1.].into_iter().zip(feet) {
        let x = side * w * span;
        let top = if segmented {
            tf.transform_point(Vec3::new(x, h - 0.025, h * 0.13 + depth))
        } else {
            rail(x, h - 0.018)
        };
        a.part(p.frame_surface, "chair").rod(foot, top, 0.012);
    }
    if !segmented {
        for y in [0.025, h - 0.028] {
            a.part(p.frame_surface, "chair")
                .rod(rail(-w * 0.45, y), rail(w * 0.45, y), 0.012);
        }
    }
    panels(p, w, h, |panel| {
        panel.draw(a, p, tf);
        if segmented {
            return;
        }
        let mid = panel.y + panel.height * 0.5;
        for side in [-1., 1.] {
            if panel.x.abs() > 1e-5 && panel.x.signum() != side {
                continue;
            }
            let end = tf.transform_point(Vec3::new(
                panel.x,
                mid,
                mid * 0.13 + panel.profile[0] - panel.profile[4] + panel.profile[3] * 0.5,
            ));
            a.part(p.frame_surface, "chair")
                .rod(rail(side * w * span, mid), end, 0.009);
        }
    });
    Joints {
        feet,
        crown: [Vec3::ZERO; 2],
    }
}
