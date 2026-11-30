//! Fit the reach to the person's two arm segments. The hips, legs and shoe
//! bindings stay at rest, including between strokes and when playback seeks.
use super::*;
use crate::scene::procedural_indoor::humans::rig::cranial_rotation;

fn smooth(t: f32, from: f32, to: f32) -> f32 {
    let x = ((t - from) / (to - from)).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

/// Wrist offsets are fractions of shoulder-to-wrist length in the chest frame.
fn hand_target(stroke: &Stroke, side: f32, flourish: f32) -> Vec3 {
    let w = stroke.width;
    let h = stroke.height;
    let (out, up, forward) = match stroke.kind {
        StrokeKind::Beat => (0.10 + 0.18 * w, -0.37 + 0.28 * h + 0.08 * flourish, 0.50),
        StrokeKind::OfferPalm => (0.14 + 0.24 * w, -0.28 + 0.25 * h, 0.55 + 0.13 * w),
        StrokeKind::OpenHands => (0.35 + 0.36 * w, -0.29 + 0.28 * h, 0.45),
        StrokeKind::WristWave => (0.26 + 0.13 * w + 0.04 * flourish, 0.22 + 0.24 * h, 0.42),
        StrokeKind::ForearmWave => (0.36 + (0.13 + 0.10 * w) * flourish, 0.14 + 0.30 * h, 0.38),
        StrokeKind::Reach => (-0.12 + 0.67 * w, -0.39 + 0.76 * h, 0.72 + 0.17 * h),
    };
    Vec3::new(side * out, up, -forward).clamp_length_max(0.94)
}

fn sightline(d: Vec3) -> Vec2 {
    Vec2::new((-d.x).atan2(-d.z), d.y.atan2(d.xz().length()))
}

impl Rig<'_> {
    pub(in super::super) fn gesture_clip(
        &self,
        take: &Take,
        program: &GestureSequence,
        frames: usize,
        stature: f32,
    ) -> Clip {
        let j = self.joints;
        let chest = cranial_rotation(j, 0.);
        let inverse_chest = chest.inverse();
        let inverse_head = self.head.inverse();
        let relative_head = inverse_chest * self.head;
        let (_, _, head_roll) = relative_head.to_euler(EulerRot::YXZ);
        let rest_gaze = sightline(relative_head * Vec3::NEG_Z);
        let audience = program.listener.map_or(program.gaze_yaw_pitch, |l| {
            sightline(inverse_chest * (l.head_local_m - j[4]))
        });
        let neck = j[4] - self.head * Vec3::Y * (0.055 * stature / 1.75);
        let arm_spans = [
            self.lengths[5] + self.lengths[6],
            self.lengths[9] + self.lengths[10],
        ];
        let forearms = [5, 9].map(|k| (j[k + 2] - j[k + 1]).normalize_or(Vec3::NEG_Y));
        let mut clip = Vec::with_capacity(frames);
        let mut rest: Option<Frame> = None;
        for index in 0..frames {
            let active = program.at(index as f32 / 20.);
            if let (None, Some(frame)) = (active, &rest) {
                clip.push(frame.clone());
                continue;
            }
            let mut frame = Frame {
                bones: [Mat4::IDENTITY; 21],
                joints: *j,
                head: self.head,
            };
            let mut offsets = [
                Vec3::new(-0.07, -0.885, -0.23),
                Vec3::new(0.07, -0.885, -0.23),
            ];
            let mut wrists = [Quat::IDENTITY; 2];
            // Stay oriented towards a listener between statements. For an
            // unaimed gesture the head gradually returns to the fitted posture.
            let mut gaze = if program.listener.is_some() {
                rest_gaze.lerp(audience, 0.85)
            } else {
                rest_gaze
            };
            let mut trunk_turn = Vec2::ZERO;
            if let Some((s, t)) = active {
                let lead = usize::from(s.right_lead);
                let sign = if s.right_lead { 1. } else { -1. };
                let aim = if s.kind == StrokeKind::Reach {
                    let peak = inverse_chest * (j[5 + 4 * lead] - j[4])
                        + offsets[lead].lerp(hand_target(s, sign, 0.), take.amplitude)
                            * arm_spans[lead];
                    sightline(peak)
                } else {
                    audience
                };
                // Acquire the sightline before moving the hands, then hold it
                // through the stroke and ease away on release.
                let focus = smooth(t, 0., 0.22) * (1. - smooth(t, 0.75, 1.));
                gaze = gaze.lerp(aim, focus * take.amplitude.sqrt());
                let accent = smooth(t, 0.12, 0.48) * (1. - smooth(t, 0.66, 1.)) * take.amplitude;
                trunk_turn = Vec2::new(
                    0.19 * aim.x.clamp(-1., 1.) - sign * (0.05 + 0.06 * s.width),
                    -0.025 - 0.045 * s.height,
                ) * accent;
                let stroke_phase = ((t - 0.18) / 0.69).clamp(0., 1.);
                let flourish = (TAU * (1.25 + 0.7 * s.width) * stroke_phase).sin()
                    * smooth(t, 0.18, 0.36)
                    * (1. - smooth(t, 0.70, 0.87));
                for (i, offset) in offsets.iter_mut().enumerate() {
                    let side = if i == 0 { -1. } else { 1. };
                    let weight = if i == lead { 1. } else { s.other_hand };
                    let delay = if i == lead { 0. } else { 0.08 };
                    let hand = take.amplitude
                        * weight
                        * smooth(t, 0.12 + delay, s.peak_fraction + delay)
                        * (1. - smooth(t, s.peak_fraction + s.hold_fraction + 0.5 * delay, 1.));
                    *offset = offset.lerp(hand_target(s, side, flourish), hand);
                    let turn = match s.kind {
                        StrokeKind::OfferPalm => 0.78 + 0.30 * s.width,
                        StrokeKind::WristWave => 0.35 + 0.40 * flourish,
                        StrokeKind::OpenHands => 0.50,
                        _ => 0.20,
                    };
                    let flex = if s.kind == StrokeKind::WristWave {
                        0.39 * flourish
                    } else {
                        0.11 * s.height
                    };
                    wrists[i] = Quat::from_axis_angle(forearms[i], side * hand * turn)
                        * Quat::from_axis_angle(chest * Vec3::Z, side * hand * flex);
                }
            }
            let trunk = chest
                * Quat::from_euler(EulerRot::YXZ, trunk_turn.x, trunk_turn.y, 0.)
                * inverse_chest;
            let upper = around(trunk, j[1], j[1]);
            for (k, &joint) in j.iter().enumerate().take(13).skip(1) {
                frame.bones[k] = upper;
                frame.joints[k] = upper.transform_point3(joint);
            }
            let gaze = gaze.clamp(Vec2::new(-1.05, -0.57), Vec2::new(1.05, 0.45));
            frame.head = chest * Quat::from_euler(EulerRot::YXZ, gaze.x, gaze.y, head_roll);
            frame.bones[4] = around(
                frame.head * inverse_head,
                neck,
                upper.transform_point3(neck),
            );
            frame.joints[4] = frame.bones[4].transform_point3(j[4]);
            for i in 0..2 {
                let k = 5 + 4 * i;
                let side = if i == 0 { -1. } else { 1. };
                let shoulder = frame.joints[k];
                limb(
                    &mut frame,
                    self,
                    k,
                    Limb {
                        root: shoulder,
                        target: shoulder + trunk * (chest * (arm_spans[i] * offsets[i])),
                        pole: trunk * (chest * Vec3::new(side * 0.82, -0.56, 0.35)),
                        basis: trunk,
                        end: wrists[i],
                    },
                );
            }
            if active.is_none() {
                rest = Some(frame.clone());
            }
            clip.push(frame);
        }
        Clip(clip)
    }
}
