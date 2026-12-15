//! Fit the reach to the person's two arm segments. The hips, legs and shoe
//! bindings stay at rest, including between strokes and when playback seeks.
use super::*;
use crate::scene::procedural_indoor::humans::rig::cranial_rotation;

pub(super) use super::super::gesture::smooth;

/// Wrist offsets are fractions of shoulder-to-wrist length in the chest frame.
fn hand_target(stroke: &Stroke, side: f32, t: f32, flourish: f32) -> Vec3 {
    let w = stroke.width;
    let h = stroke.height;
    let (mut out, mut up, mut forward) = match stroke.kind {
        StrokeKind::HandStretch => {
            let roll = smooth(t, 0.32, 0.73);
            (
                -0.21 + 0.24 * w + 0.08 * roll,
                0.04 + 0.21 * h,
                0.59 + 0.09 * w - 0.05 * roll,
            )
        }
        StrokeKind::Beat => (0.10 + 0.18 * w, -0.37 + 0.28 * h + 0.08 * flourish, 0.50),
        StrokeKind::OfferPalm => (0.14 + 0.24 * w, -0.28 + 0.25 * h, 0.55 + 0.13 * w),
        StrokeKind::OpenHands => (0.35 + 0.36 * w, -0.29 + 0.28 * h, 0.45),
        StrokeKind::WristWave => (0.26 + 0.13 * w + 0.04 * flourish, 0.22 + 0.24 * h, 0.42),
        StrokeKind::ForearmWave => (0.36 + (0.13 + 0.10 * w) * flourish, 0.14 + 0.30 * h, 0.38),
        StrokeKind::Reach => (-0.12 + 0.67 * w, -0.39 + 0.76 * h, 0.72 + 0.17 * h),
        StrokeKind::Point => (0.07 + 0.45 * w, -0.20 + 0.54 * h, 0.67 + 0.16 * w),
        StrokeKind::Count => (0.32 + 0.17 * w, 0.08 + 0.31 * h, 0.45 + 0.07 * w),
        StrokeKind::TraceLoop => {
            let angle = TAU * smooth(t, 0.27, 0.80);
            let (sin, cos) = angle.sin_cos();
            (
                0.28 + (0.15 + 0.11 * w) * sin,
                0.05 + 0.32 * h - (0.09 + 0.07 * h) * (1. - cos),
                0.61 + 0.10 * w + 0.035 * sin,
            )
        }
        StrokeKind::Sweep => {
            let arc = smooth(t, 0.25, 0.77);
            (
                0.02 + (0.40 + 0.32 * w) * arc,
                -0.16 + 0.34 * h + 0.10 * (PI * arc).sin(),
                0.67 - 0.16 * arc,
            )
        }
        StrokeKind::Measure => {
            let open = smooth(t, 0.31, 0.67);
            (
                -0.12 + (0.36 + 0.43 * w) * open,
                -0.27 + 0.37 * h,
                0.54 + 0.10 * open,
            )
        }
        StrokeKind::RaiseHand => (0.18 + 0.17 * w, 0.72 + 0.17 * h, 0.26 + 0.12 * w),
        StrokeKind::Beckon => (0.22 + 0.16 * w, 0.04 + 0.26 * h, 0.61 - 0.12 * flourish),
        StrokeKind::Greeting => (0.40 + (0.10 + 0.12 * w) * flourish, 0.46 + 0.28 * h, 0.34),
    };
    if let Some(arc) = stroke.wave_arc {
        let radius = match stroke.kind {
            StrokeKind::Greeting => 0.10 + 0.12 * w,
            StrokeKind::ForearmWave => 0.13 + 0.10 * w,
            _ => 0.04,
        };
        // Swing on an inclined arc about the elbow. At either extreme the
        // hand also draws slightly closer to the shoulder.
        let (sin, cos) = arc.incline_rad.sin_cos();
        out += radius * flourish * (cos - 1.);
        up += radius * flourish * sin;
        forward -= 0.32 * radius * flourish * flourish;
    }
    Vec3::new(side * out, up, -forward).clamp_length_max(0.94)
}

/// A shoulder-relative wrist goal and rotation applied after the fitted
/// forearm. Shared by planted speakers and by the free hand of a walker.
pub(super) struct HandStroke {
    pub offset: Vec3,
    pub weight: f32,
    pub turn: f32,
    pub flex: f32,
}

/// Bring the palm into the pointing line while preserving the elbow solve
/// and the wrist attachment. The forearm sets the comfortable direction.
pub(super) fn align_point(frame: &mut Frame, wrist: usize, weight: f32) {
    if weight <= 0.001 {
        return;
    }
    let pivot = frame.joints[wrist];
    let palm = frame.joints[wrist + 1] - pivot;
    let forearm = (pivot - frame.joints[wrist - 1]).normalize_or(Vec3::NEG_Z);
    let reach = (pivot - frame.joints[wrist - 2]).normalize_or(forearm);
    let toward = direction(palm, forearm + reach);
    let angle = toward.angle_between(Quat::IDENTITY);
    let align = Quat::IDENTITY.slerp(toward, weight * (0.64 / angle.max(0.001)).min(0.94));
    frame.bones[wrist] = around(align, pivot, pivot) * frame.bones[wrist];
    frame.joints[wrist + 1] = pivot + align * palm;
}

impl Stroke {
    fn wave_timing(&self, t: f32) -> (f32, f32, f32, f32) {
        let start = self.peak_fraction - 0.14;
        let release = self.peak_fraction + self.hold_fraction;
        let elapsed = (t - start).max(0.) * self.duration_s;
        let span = (0.94 - start) * self.duration_s;
        (
            elapsed,
            span,
            smooth(t, start, start + 0.12),
            1. - smooth(t, release, 0.94),
        )
    }

    fn curl(&self, t: f32) -> f32 {
        let elapsed = (t - self.peak_fraction + 0.05).max(0.) * self.duration_s;
        0.5 - 0.5 * (TAU * (1.15 + 0.50 * self.width) * elapsed).cos()
    }

    pub(super) fn flourish(&self, t: f32) -> f32 {
        if self.kind == StrokeKind::Beckon {
            return self.curl(t);
        }
        if let Some(wave) = self.wave_arc {
            let (seconds, span, attack, release) = self.wave_timing(t);
            wave.sweep(seconds, span) * attack * release
        } else if self.kind == StrokeKind::Greeting {
            let seconds = (t - 0.22).max(0.) * self.duration_s;
            (TAU * (1.28 + 0.68 * self.width) * seconds).sin()
                * smooth(t, 0.20, 0.32)
                * (1. - smooth(t, 0.76, 0.87))
        } else {
            let phase = ((t - 0.18) / 0.69).clamp(0., 1.);
            (TAU * (1.25 + 0.7 * self.width) * phase).sin()
                * smooth(t, 0.18, 0.36)
                * (1. - smooth(t, 0.70, 0.87))
        }
    }

    pub(super) fn hand(&self, i: usize, t: f32, amplitude: f32, flourish: f32) -> HandStroke {
        let side = if i == 0 { -1. } else { 1. };
        let lead = i == usize::from(self.right_lead);
        let weight = if lead { 1. } else { self.other_hand };
        let delay = if lead { 0. } else { 0.08 };
        let amp = if self.kind == StrokeKind::Greeting {
            amplitude.sqrt()
        } else {
            amplitude
        };
        let release = self.peak_fraction + self.hold_fraction;
        let weight = amp
            * weight
            * smooth(t, 0.12 + delay, self.peak_fraction + delay)
            * (1. - smooth(t, release + 0.5 * delay, 1.));
        let turn = match self.kind {
            StrokeKind::HandStretch => 0.17 + 0.68 * smooth(t, 0.30, 0.72),
            StrokeKind::Count => 0.55,
            StrokeKind::RaiseHand => 0.42,
            StrokeKind::Beckon => 0.80 + 0.11 * flourish,
            StrokeKind::TraceLoop => 0.24 + 0.15 * smooth(t, 0.33, 0.71),
            StrokeKind::OfferPalm => 0.78 + 0.30 * self.width,
            StrokeKind::WristWave => 0.35 + 0.40 * flourish,
            StrokeKind::OpenHands => 0.50,
            StrokeKind::Measure => 0.30 - 0.40 * smooth(t, 0.31, 0.67),
            StrokeKind::Sweep => 0.45 + 0.44 * smooth(t, 0.25, 0.77),
            StrokeKind::Greeting => 0.62 + 0.18 * flourish,
            _ => 0.20,
        };
        let flex = match self.kind {
            StrokeKind::HandStretch => 0.17 - 0.34 * smooth(t, 0.34, 0.71),
            StrokeKind::WristWave => 0.39 * flourish,
            StrokeKind::Greeting => 0.32 * flourish,
            _ => 0.11 * self.height,
        };
        HandStroke {
            offset: hand_target(self, side, t, flourish),
            weight,
            turn: side * weight * turn,
            flex: side * weight * flex,
        }
    }

    pub(super) fn finish_hand(
        &self,
        frame: &mut Frame,
        rig: &Rig,
        i: usize,
        t: f32,
        weight: f32,
        strength: Option<f32>,
    ) {
        let lead = i == usize::from(self.right_lead);
        let wrist = 7 + 4 * i;
        if lead && matches!(self.kind, StrokeKind::Point | StrokeKind::TraceLoop) {
            align_point(frame, wrist, weight);
        }
        let (Some(hands), Some(strength)) = (rig.hands, strength) else {
            return;
        };
        if lead
            && weight > 0.001
            && (matches!(
                self.kind,
                StrokeKind::Count | StrokeKind::Beckon | StrokeKind::RaiseHand
            ) || self.wave_arc.is_some())
        {
            // Share pronation between the lower sleeve and the palm. Projecting
            // both directions onto the forearm plane gives a bounded twist
            // which stays continuous even as the wrist passes the sightline.
            let elbow = frame.joints[wrist - 1];
            let pivot = frame.joints[wrist];
            let axis = (pivot - elbow).normalize_or(Vec3::Y);
            let dorsal = frame.bones[wrist].transform_vector3(hands[i].dorsal);
            let toward = if self.kind == StrokeKind::Beckon {
                Vec3::NEG_Y
            } else {
                frame.head * Vec3::Z
            };
            let angle = 0.84 * weight * axis.dot(dorsal.cross(toward));
            let turn = Quat::from_axis_angle(axis, angle);
            frame.bones[wrist - 1] = around(turn, elbow, elbow) * frame.bones[wrist - 1];
            frame.bones[wrist] = around(turn, pivot, pivot) * frame.bones[wrist];
            frame.joints[wrist + 1] = pivot + turn * (frame.joints[wrist + 1] - pivot);
        }
        self.pose_fingers(frame, &hands[i], i, t, weight * strength);
    }

    pub(super) fn pose_fingers(
        &self,
        frame: &mut Frame,
        hand: &digits::FittedHand,
        i: usize,
        t: f32,
        strength: f32,
    ) {
        let wrist = 7 + 4 * i;
        let kind = if i != usize::from(self.right_lead)
            && matches!(
                self.kind,
                StrokeKind::Count | StrokeKind::TraceLoop | StrokeKind::Beckon
            ) {
            StrokeKind::OfferPalm
        } else {
            self.kind
        };
        let digit_phase = if kind == StrokeKind::Beckon {
            self.curl(t)
        } else {
            t
        };
        let curls = if kind == StrokeKind::HandStretch {
            // Gently close, then spread the fingers, with the little finger
            // leading the curl and the index leading the release.
            Some(std::array::from_fn(|i| {
                let lag = i as f32 * 0.028;
                let close = smooth(t + lag, 0.37, 0.57);
                let open = smooth(t - lag, 0.56, 0.74);
                (0.32 + self.width * 0.36) * close * (1. - open)
            }))
        } else {
            self.wave_arc
                .filter(|w| {
                    i == usize::from(self.right_lead)
                        && w.rhythm.is_some_and(|r| r.finger_roll != 0.)
                })
                .and_then(|wave| {
                    let (seconds, span, attack, release) = self.wave_timing(t);
                    wave.finger_curls(seconds, span, attack * release)
                })
        };
        frame.fingers[i] = hand.pose(
            frame.bones[wrist],
            kind,
            strength,
            self.width,
            digit_phase,
            curls,
        );
    }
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
        let neck = super::speech_pivot(j[4], self.head, stature);
        let arm_spans = [
            self.lengths[5] + self.lengths[6],
            self.lengths[9] + self.lengths[10],
        ];
        let forearms = [5, 9].map(|k| (j[k + 2] - j[k + 1]).normalize_or(Vec3::NEG_Y));
        let mut clip = Vec::with_capacity(frames);
        let mut rest: Option<Frame> = None;
        for index in 0..frames {
            let (active, ready) = program.standing_at(index as f32 / 20.);
            let at_rest = active.is_none() && ready == [0.; 2];
            if let (true, Some(frame)) = (at_rest, &rest) {
                clip.push(frame.clone());
                continue;
            }
            let mut frame = Frame {
                face: None,
                fingers: Default::default(),
                bones: [Mat4::IDENTITY; 21],
                joints: *j,
                head: self.head,
            };
            let mut offsets = [
                Vec3::new(-0.07, -0.885, -0.23),
                Vec3::new(0.07, -0.885, -0.23),
            ];
            let mut wrists = [Quat::IDENTITY; 2];
            for (i, &carry) in ready.iter().enumerate().filter(|(_, v)| **v > 0.) {
                let sign = [-1., 1.][i];
                let weight = carry * take.amplitude;
                offsets[i] = offsets[i].lerp(Vec3::new(sign * 0.20, -0.31, -0.57), weight);
                wrists[i] = Quat::from_axis_angle(forearms[i], sign * 0.42 * weight);
            }
            let mut digit_weights = [0.; 2];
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
                let checking_hand = s.kind == StrokeKind::HandStretch;
                let aim = if checking_hand
                    || s.kind == StrokeKind::Reach
                    || (matches!(s.kind, StrokeKind::Point | StrokeKind::TraceLoop)
                        && program.listener.is_none())
                {
                    let peak = inverse_chest * (j[5 + 4 * lead] - j[4])
                        + offsets[lead].lerp(hand_target(s, sign, t, 0.), take.amplitude)
                            * arm_spans[lead];
                    // Aim just beyond the wrist toward the knuckles.
                    sightline(if checking_hand {
                        peak + Vec3::Y * (0.11 * arm_spans[lead])
                    } else {
                        peak
                    })
                } else {
                    audience
                };
                // Acquire the sightline before moving the hands, then hold it
                // through the stroke and ease away on release.
                let focus = if checking_hand {
                    smooth(t, 0., 0.34) * (1. - smooth(t, 0.68, 1.))
                } else {
                    smooth(t, 0., 0.22) * (1. - smooth(t, 0.75, 1.))
                };
                gaze = gaze.lerp(aim, focus * take.amplitude.sqrt());
                let accent = smooth(t, 0.12, 0.48) * (1. - smooth(t, 0.66, 1.)) * take.amplitude;
                trunk_turn = Vec2::new(
                    0.19 * aim.x.clamp(-1., 1.) - sign * (0.05 + 0.06 * s.width),
                    -0.025 - 0.045 * s.height,
                ) * accent;
                let flourish = s.flourish(t);
                for (i, offset) in offsets.iter_mut().enumerate() {
                    let hand = s.hand(i, t, take.amplitude, flourish);
                    digit_weights[i] = hand.weight;
                    *offset = offset.lerp(hand.offset, hand.weight);
                    let carry_turn =
                        [-0.42, 0.42][i] * ready[i] * take.amplitude * (1. - hand.weight);
                    wrists[i] = Quat::from_axis_angle(forearms[i], hand.turn + carry_turn)
                        * Quat::from_axis_angle(chest * Vec3::Z, hand.flex);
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
                if let Some((s, u)) = active {
                    s.finish_hand(
                        &mut frame,
                        self,
                        i,
                        u,
                        digit_weights[i],
                        program.finger_expression,
                    );
                }
            }
            if at_rest {
                rest = Some(frame.clone());
            }
            clip.push(frame);
        }
        Clip(clip)
    }
}
