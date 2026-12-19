//! The locating holes in a chair put its backrest in the same place for
//! mesh construction, clearance tests and the person occupying it.
use super::*;
pub(super) struct Mount {
    pub padding: f32,
    pub bottom: f32,
    pub depth: f32,
}

impl Mount {
    pub(super) fn fit(
        o: &IndoorObject,
        seat: f32,
        shell: f32,
        curve: f32,
        slope: f32,
        stop: f32,
    ) -> Self {
        // Retain the two historical pan draws for manifest replay.
        let mut rng = stream(o.seed, 70);
        let _ = rng.random_range(0.43..0.52_f32);
        let _ = rng.random_range(0.42..0.49_f32);
        let family = o.variant % FAMILIES;
        let padding = if family == 4 {
            0.024
        } else {
            rng.random_range(0.044..0.075)
        };
        let bottom = if family == 5 {
            0.53
        } else {
            rng.random_range(0.56..0.65)
        } + (seat - UPRIGHT_SEAT_HEIGHT);
        let depth =
            (o.size.z * 0.5 - 0.02 - shell - curve - (o.size.y - bottom) * slope.max(0.)).min(stop);
        Self {
            padding,
            bottom,
            depth,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BackSpace {
    pub lumbar: f32,
    pub shoulder: f32,
    pub rise: f32,
    pub sides: (Vec3, Vec3),
}
impl ChairProgram {
    /// Rake and lateral cup spend the same space behind the pelvis. Two
    /// independent extreme draws on a tall, shallow chair used to move
    /// the lower edge all the way to the middle of the seat. Ease the
    /// combination into the available depth, retaining a range of cuts
    /// instead of clamping every deep chair to one pitch.
    pub(super) fn fit_shell(&mut self, o: &IndoorObject) {
        // Use spare room within the original chair footprint when a
        // narrow pan plus thick pads would crowd the hip or sleeves.
        // Keep the sampled spread of widths and both support brackets.
        if self.armrests && o.size.x > 0. {
            let width = self.pan_width(o);
            let space = width + 0.074 - self.arm_pad_width_m;
            let spare = (o.size.x - width - 0.080 - self.arm_pad_width_m).max(0.);
            let extra = (0.482 - space).clamp(0., 0.11) * spare / (spare + 0.060);
            self.seat_width_fraction += extra.min(spare) / o.size.x;
        }
        if self.back_construction == 1 {
            return;
        }
        let rise = (o.size.y - (self.seat_height_m + 0.06)).max(0.);
        let edge = (0.5 * pan_depth(o, self.seat_depth_fraction) - 0.038).clamp(0.11, 0.180);
        let lumbar = edge.min(0.112 + 0.35 * self.lumbar);
        let available =
            (o.size.z * 0.5 - 0.02 - self.shell_thickness - lumbar - 0.018 - 0.091 * rise).max(0.);
        let cup = self.curvature - 0.018;
        let rake = self.recline + 0.04;
        let demand = cup + rise * rake;
        let knee = 0.8 * available;
        if demand > knee {
            let extra = demand - knee;
            let delta = available - knee;
            let fraction = (knee + delta * extra / (delta + extra)) / demand;
            self.curvature = 0.018 + cup * fraction;
            self.recline = -0.04 + rake * fraction;
        }
    }

    /// A broad cap on a narrow seat can trap the wearer's thigh between
    /// two posts. First spend unused width on the seat, then trade some
    /// cap width for room between the rails. The mounts follow the pan.
    pub(super) fn fit_rails(&mut self, o: &IndoorObject) {
        if !self.armrests {
            return;
        }
        let width = self.pan_width(o);
        let inside = width + 0.074 - self.arm_pad_width_m;
        let need = 0.490 - inside;
        if need <= 0. {
            return;
        }
        // As a pad narrows both its inner face and its mount can
        // move outwards. Avoid a single mandatory clear width.
        let spare = (o.size.x - width - 0.080 - self.arm_pad_width_m).max(0.);
        let trim = (0.45 * (need - spare).max(0.)).min((self.arm_pad_width_m - 0.026).max(0.));
        self.arm_pad_width_m -= trim;
        self.seat_width_fraction += (0.85 * need - trim).min(spare + trim) / o.size.x;
    }

    pub(super) fn mounting(&self, o: &IndoorObject, version: u32) -> Mount {
        // Mount on the rear of the pan. Leave room for the upholstery
        // turnover and keep the crown and braces inside the original box.
        let stop = if version >= crate::scene::procedural_indoor::humans::poses::PAN_VERSION {
            let depth = 0.5 * pan_depth(o, self.seat_depth_fraction);
            // A wooden spindle meets a straight rail on the heel of the seat.
            // It has neither the shell's cup nor its extra rearward slope.
            if self.back_construction == 1 {
                return Mount::fit(
                    o,
                    self.seat_height_m,
                    0.020,
                    0.,
                    self.recline.sin(),
                    (depth - 0.014).clamp(0.11, 0.19),
                );
            }
            (depth - 0.038).clamp(0.11, 0.180)
        } else {
            0.11
        };
        Mount::fit(
            o,
            self.seat_height_m,
            self.shell_thickness,
            self.curvature,
            0.13 + self.recline.sin(),
            stop,
        )
    }

    /// A sleeve crosses the chair close to a side stile. Leave space for
    /// the bolster and the outer edge of the lumbar curve. The wrist can
    /// still pass around the side or above a short back.
    pub(crate) fn back_space(&self, o: &IndoorObject, version: u32) -> BackSpace {
        let frame = self.mounting(o, version);
        let outer = self.pan_width(o) * self.back_width_fraction * 0.5;
        let edge = outer * (1. + self.shoulder_flare.max(0.));
        let front = frame.depth
            + if self.back_construction == 1 {
                -0.018
            } else {
                0.15 * self.curvature - 0.6 * self.lumbar
            };
        let rise = o.size.y - self.seat_height_m;
        let (cup, rake) = match self.back_construction {
            1 => (-0.018, 0.),
            3..=5 => (self.curvature * 0.36, 0.13),
            6 | 9 => (self.curvature * 0.07, 0.13),
            7 | 8 => (self.curvature.min(outer * 0.2) * 0.70, 0.12),
            _ => (0.74 * self.curvature - 0.58 * self.lumbar, 0.09),
        };
        let rake = (rake + self.recline.sin()) * (self.seat_height_m + 0.405 - frame.bottom);
        let lumbar = frame.depth + cup;
        BackSpace {
            lumbar,
            shoulder: lumbar + rake,
            rise,
            sides: (
                Vec3::new(-edge, frame.bottom, front),
                Vec3::new(edge, o.size.y, o.size.z * 0.5),
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{humans::poses::PAN_VERSION, objects::audit};
    #[test]
    fn shell_and_pitch_share_the_depth_behind_a_sitter() {
        let mut moved = 0;
        let mut corners = 0;
        let mut depths = std::collections::BTreeSet::new();
        let mut rake = std::collections::BTreeSet::new();
        let mut cup = std::collections::BTreeSet::new();
        let mut clear_widths = std::collections::BTreeSet::new();
        let mut roomy = 0;
        let mut minimum = f32::INFINITY;
        for variant in [0, 1, 2, 3, 4, 5, 9] {
            for seed in 0..256 {
                let mut o = audit::fixture(ObjectKind::Chair, seed);
                o.variant = variant;
                let dims = footprint(variant, seed / 4, seed);
                o.size = Vec3::new(
                    dims.x,
                    if matches!(variant, 2..=4) { 0.8 } else { 1.15 }
                        + 0.30 * (seed % 23) as f32 / 22.,
                    dims.y,
                );
                let prior = parameters_at(&o, PAN_VERSION - 1);
                let today = parameters_at(&o, PAN_VERSION);
                let before = prior.mounting(&o, PAN_VERSION - 1);
                let after = today.mounting(&o, PAN_VERSION);
                assert_eq!(before.bottom, after.bottom);
                assert_eq!(before.padding, after.padding);
                assert!(after.depth + 0.00001 >= before.depth && after.depth <= 0.191);
                assert_eq!(prior.armrests, today.armrests);
                assert_eq!(prior.back_construction, today.back_construction);
                assert_eq!(prior.seat_height_m, today.seat_height_m);
                assert_eq!(prior.seat_depth_fraction, today.seat_depth_fraction);
                assert_eq!(prior.arm_pad_width_m, today.arm_pad_width_m);
                if today.armrests {
                    let (lo, hi) = today.arm_pad_bounds(&o, PAN_VERSION).unwrap();
                    let (old, _) = prior.arm_pad_bounds(&o, PAN_VERSION - 1).unwrap();
                    assert!(hi.x < o.size.x * 0.5, "pad extends outside {o:?}");
                    assert!(lo.x >= old.x - 1e-6);
                    roomy += usize::from(lo.x - old.x > 0.005);
                    clear_widths.insert((lo.x * 2000.).round() as i32);
                } else {
                    assert_eq!(prior.seat_width_fraction, today.seat_width_fraction);
                }
                assert!((0.018..=0.095).contains(&today.curvature));
                assert!((-0.04..=0.10).contains(&today.recline));
                if before.depth < 0.07 {
                    corners += 1;
                }
                minimum = minimum.min(after.depth);
                moved += usize::from(after.depth > before.depth + 0.02);
                depths.insert((after.depth * 1000.).round() as i32);
                rake.insert((today.recline * 1000.).round() as i32);
                cup.insert((today.curvature * 1000.).round() as i32);
            }
        }
        eprintln!("CHAIR_LUMBAR old below 7 cm {corners}, minimum {minimum:.4}, gained 2 cm {moved}, depth bins {}, pitch bins {}, cup bins {}",depths.len(),rake.len(),cup.len());
        assert!(corners > 24 && moved > 500 && minimum > 0.085);
        assert!(depths.len() > 50 && rake.len() > 112 && cup.len() > 66);
        println!(
            "CHAIR_WIDTH {roomy} gained >10 mm between pads, {} widths",
            clear_widths.len()
        );
        assert!(roomy > 100 && clear_widths.len() > 70);
    }
}
