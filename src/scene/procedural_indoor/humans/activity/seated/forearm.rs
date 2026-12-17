use super::*;
use crate::scene::procedural_indoor::humans::rig::cranial_rotation;

impl HumanAssembly {
    /// A sleeve or palm already touching the front of the shirt must keep its
    /// fitted shape when the shoulder is fixed. Joint centres alone miss this
    /// on folded arms and thick garments. Measure the dressed body once.
    pub(crate) fn tucked_forearms(&self) -> [bool; 2] {
        self.forearm_fit().tucked
    }

    fn forearm_fit(&self) -> ForearmFit {
        *self.tucked_forearms.get_or_init(|| {
            let Some(skin) = &self.activity_skin else {
                return ForearmFit {
                    tucked: [false; 2],
                    front: f32::INFINITY,
                    back: f32::NEG_INFINITY,
                };
            };
            let j = &self.local_joints;
            let width = j[5].distance(j[9]);
            let height = j[0].distance(j[2]);
            let chest = cranial_rotation(j, 0.).inverse();
            let sites = || {
                self.parts
                    .iter()
                    .filter(|(s, _)| {
                        matches!(
                            s,
                            HumanSurface::Skin | HumanSurface::Top | HumanSurface::Shirt
                        )
                    })
                    .flat_map(|(s, part)| part.positions.iter().zip(&skin.parts[s]))
                    .map(|(&p, &b)| {
                        (
                            skin.palette[b as usize].bones[0],
                            chest * (Vec3::from(p) - j[0]),
                        )
                    })
                    .filter(|(_, p)| {
                        p.x.abs() < 0.46 * width && (0.33 * height..1.08 * height).contains(&p.y)
                    })
            };
            let (front, back) = sites()
                .filter(|(b, _)| *b <= 3)
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), (_, p)| {
                    (lo.min(p.z), hi.max(p.z))
                });
            let margin = 0.025 * width;
            let mut tucked = [false; 2];
            for (b, p) in sites() {
                let b = digits::body_bone(b as usize);
                if matches!(b, 6 | 7 | 10 | 11) && (front - margin..=back + margin).contains(&p.z) {
                    tucked[usize::from(b >= 10)] = true;
                }
            }
            ForearmFit {
                tucked,
                front,
                back,
            }
        })
    }
}

impl SupportedActivity {
    /// When the chair or table rules out a shoulder-length reach, let the
    /// person acknowledge or explain from a planted elbow. Fit the available
    /// bend once, preserving their arm plane and the lengths of both segments.
    pub(in super::super) fn elbow_gesture(
        &self,
        clip: &mut Clip,
        h: &IndoorHuman,
        body: &HumanAssembly,
        side: usize,
    ) {
        let j = &body.local_joints;
        let k = 5 + 4 * side;
        let elbow = j[k + 1];
        let hinge = ElbowHinge::fitted(j[k], elbow, j[k + 2]);
        let scale = h.stature / 1.75;
        let lap = poses::lap::palm_down(h, j, side);
        let lower = j[k + 2] - elbow;
        let palm = j[k + 3] - elbow;
        let probes = [
            0.40 * lower,
            0.72 * lower,
            lower,
            palm,
            palm + (palm - lower),
        ];
        // Count the thickness of a tucked sleeve and hand against this person's
        // ribs. A wrist roll alone can deepen existing garment contact even
        // when the elbow and wrist landmarks themselves stand still.
        let chest_from_actor = cranial_rotation(j, 0.).inverse();
        let height = j[2].distance(j[0]);
        let sleeve = 0.048 * scale * h.build.sqrt();
        let width = 0.5 * body.body_measurements.rest_torso_width_metres + sleeve;
        let depth = 0.65 * body.body_measurements.rest_torso_depth_metres + sleeve;
        let near_ribs = |p: Vec3| {
            let p = chest_from_actor * (p - j[0]);
            (0.38 * height - sleeve..1.02 * height + sleeve).contains(&p.y)
                && (p.x / width).powi(2) + (p.z / depth).powi(2) < 1.
        };
        let fit = body.forearm_fit();
        if fit.tucked[side] || probes.iter().any(|v| near_ribs(elbow + *v)) {
            for f in &mut clip.0 {
                f.bones[k + 2] = Mat4::IDENTITY;
                f.joints[k + 3] = j[k + 3];
                f.fingers[side] = None;
            }
            return;
        }
        // The undressed torso ellipse can miss the flank of a turned sitter.
        // Use the shirt's actual front and back (measured in the same pass
        // as the tucked sleeves). Keep the distal sleeve and rotating thumb
        // clear of the central panel without stopping the whole gesture.
        let fitted = h
            .appearance
            .as_ref()
            .is_some_and(|a| a.garment.sleeves.is_some());
        let half_panel = 0.36 * j[5].distance(j[9]);
        let shirt = |p: Vec3, radius: f32| {
            if !fitted {
                return false;
            }
            let p = chest_from_actor * (p - j[0]);
            let beyond = Vec3::new(
                p.x.abs() - half_panel,
                (0.40 * height - p.y).max(p.y - 0.99 * height),
                (fit.front - p.z).max(p.z - fit.back),
            );
            beyond.max(Vec3::ZERO).length_squared() < radius * radius
        };
        let spine = j[2] - j[1];
        let torso_distance = |p: Vec3| {
            let t = ((p - j[1]).dot(spine) / spine.length_squared().max(1e-6)).clamp(0., 1.);
            p.distance(j[1] + t * spine)
        };
        let max_bend = hinge.flex.min(0.97);
        let mut bend = 0.;
        for i in 1..=10 {
            let angle = max_bend * i as f32 / 10.;
            let q = hinge.rotation(angle);
            if probes.iter().any(|&v| {
                let rest = elbow + v;
                let p = elbow + q * v;
                let clearance = if lap {
                    0.32 * p.xz().distance(rest.xz())
                } else {
                    0.
                };
                near_ribs(p)
                    || shirt(p, sleeve)
                    || p.y < rest.y + clearance - 0.003 * scale
                    || p.distance(j[4]) < rest.distance(j[4]).min(0.245 * scale) - 0.0001
                    || torso_distance(p)
                        < torso_distance(rest).min(0.215 * scale * h.build.sqrt()) - 0.0001
            }) {
                break;
            }
            bend = angle;
        }
        let end = clip.0.len() - 1;
        let effort_at = |i: usize| {
            let phase = (i + 1) as f32 / end as f32;
            if let Some(p) = &self.seated_phrases {
                let t = phase * p.period_s;
                p.strokes
                    .iter()
                    .find_map(|s| {
                        let u = (t - s.start_s) / s.duration_s;
                        (0.0..1.).contains(&u).then(|| {
                            let weight = if usize::from(s.right_lead) == side {
                                1.
                            } else {
                                s.other_hand
                            };
                            weight * (PI * u).sin().powi(2)
                        })
                    })
                    .unwrap_or(0.)
            } else {
                let (sin, cos) = (TAU * phase).sin_cos();
                let lead = (self.lead > 0.) == (side == 1);
                0.5 * (1. - cos)
                    * if lead {
                        0.91 + 0.09 * sin
                    } else {
                        0.52 - 0.27 * sin
                    }
            }
        };

        // A pronating hand is not collinear with its two arm links. Fit
        // the whole stroke to the most restrictive finger pose so the
        // elbow never flattens abruptly in the middle of a gesture.
        if let Some(hand) = body.hand_rig.as_ref().filter(|_| {
            bend > 0.
                && h.pose_program
                    .as_ref()
                    .is_some_and(|p| p.palm_pose.is_some())
        }) {
            for (i, f) in clip.0[1..end].iter().enumerate() {
                let effort = effort_at(i);
                if effort <= 0. {
                    continue;
                }
                let tips = hand[side].fingertips(f, side);
                let blocked = |limit| {
                    let q = hinge.rotation(limit * effort * self.amplitude);
                    tips.iter().any(|&p| {
                        let tip = elbow + q * (p - elbow);
                        near_ribs(tip) || shirt(tip, 0.016 * scale)
                    })
                };
                if blocked(bend) && !blocked(0.) {
                    let (mut lo, mut hi) = (0., bend);
                    for _ in 0..5 {
                        let mid = (lo + hi) * 0.5;
                        if blocked(mid) {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    bend = lo;
                }
            }
        }
        for (i, f) in clip.0[1..end].iter_mut().enumerate() {
            let rot = hinge.rotation(bend * effort_at(i) * self.amplitude);
            let m = pose::around(rot, elbow, elbow);
            f.bones[k + 1] = m;
            // Carry the free hand's wrist and finger articulation with the
            // elbow. A hand resting over the thigh keeps its fitted palm.
            f.bones[k + 2] = m * f.bones[k + 2];
            f.joints[k + 2] = elbow + rot * lower;
            f.joints[k + 3] = m.transform_point3(f.joints[k + 3]);
            if let Some(digits) = &mut f.fingers[side] {
                for bone in digits.iter_mut() {
                    *bone = m * *bone;
                }
            }
        }
    }
}
