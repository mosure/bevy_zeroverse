//! Clearance for the middle of a dressed torso. Resting an arm on the lap
//! can take a shortcut through the belly, particularly when the pelvis and
//! shoulders are turned relative to the desk. Work in the wearer's frame.
use super::*;
mod back;
mod rest;
mod writing;
use crate::scene::procedural_indoor::{humans::activity::SEATED_REACH_VERSION, layout::SeatFit};

/// Always reserve the middle of the shirt. Prefer a generous sleeve
/// and cushion gap, with a smaller allowance in a tight workstation.
#[derive(Clone, Copy)]
struct Allowance {
    ribs: f32,
    sleeve_m: f32,
    full_pan_travel: bool,
}

impl Allowance {
    const fn loose(ribs: f32) -> Self {
        Self {
            ribs,
            sleeve_m: 0.058,
            full_pan_travel: false,
        }
    }

    const fn close(ribs: f32) -> Self {
        Self {
            ribs,
            sleeve_m: 0.035,
            full_pan_travel: false,
        }
    }
}

#[derive(Clone, Copy)]
struct Clearance {
    from_person: Quat,
    pelvis: Vec3,
    scale: f32,
    girth: f32,
    pad: Option<(Vec3, Vec3)>,
    back: Option<(Vec3, Vec3)>,
}

impl Clearance {
    const RIB_RADIUS_M: f32 = 0.20;

    fn for_seat(
        h: &IndoorHuman,
        pad: Option<(Vec3, Vec3)>,
        back: Option<(Vec3, Vec3)>,
    ) -> Option<Self> {
        let pose = h.pose_program.as_ref()?;
        let scale = h.stature / 1.75;
        let mass = h.build.sqrt();
        Some(Self {
            pad,
            back,
            from_person: pose.torso_rotation().inverse(),
            pelvis: h.joints[0],
            scale,
            // Lean people still have room across the clavicles and a sleeve.
            // The skeleton's shoulder span is independent of body mass.
            girth: mass.max(0.5 * (mass + h.shoulder_width / (0.37 * scale))),
        })
    }

    fn distance_squared(&self, joints: &[Vec3], arm: usize) -> f32 {
        let index = 6 + 4 * arm;
        let local = |point: Vec3| {
            let p = self.from_person * (point - self.pelvis) / self.scale;
            Vec3::new(
                p.x / (Self::RIB_RADIUS_M * self.girth),
                p.y,
                (p.z + 0.045) / (0.213 * self.girth),
            )
        };
        let [elbow, wrist, palm] = [index, index + 1, index + 2].map(|i| local(joints[i]));
        // Clip the forearm and hand to the height of the abdomen and ribs,
        // then find the nearest point to the axis of the expanded ellipse.
        [(elbow, wrist), (wrist, palm + (palm - wrist) * 0.78)]
            .into_iter()
            .map(|(u, v)| {
                let (a, b) = if u.y < v.y { (u, v) } else { (v, u) };
                if a.y > 0.39 || b.y < 0.09 {
                    return f32::INFINITY;
                }
                let e = b - a;
                let clip = |y: f32| (a + e * ((y - a.y) / e.y.max(1e-6)).clamp(0., 1.)).xz();
                let p = clip(0.09);
                let d = clip(0.39) - p;
                let t = (-p.dot(d) / d.length_squared().max(1e-8)).clamp(0., 1.);
                (p + t * d).length_squared()
            })
            .fold(f32::INFINITY, f32::min)
    }

    /// Use the axes of the chair even when the shoulders turn.
    fn reach_goal(&self, pass: usize, side: f32, shoulder: Vec3, rng: &mut impl Rng) -> Vec3 {
        if let Some((lo, hi)) = self.pad.filter(|_| pass > 8) {
            // At an inside corner two desks can block every
            // forward reach. Fold the forearm up beside the
            // shoulder, just outside the pad on the free side.
            let clearance = if pass == 9 { 0.064 } else { 0.084 };
            Vec3::new(
                side * (hi.x + clearance * self.scale * self.girth),
                shoulder.y + rng.random_range(0.006..0.022) * self.scale,
                lo.z.lerp(hi.z, rng.random_range(0.15..0.30)),
            )
        } else {
            let (x, y, z) = match pass {
                1..=2 => (0.12..0.17, 0.118..0.19, 0.334..0.412),
                3..=4 => (0.098..0.16, 0.168..0.222, 0.410..0.482),
                5..=6 => (0.096..0.19, 0.232..0.315, 0.315..0.408),
                _ => (0.12..0.213, 0.334..0.426, 0.22..0.36),
            };
            self.pelvis
                + Vec3::new(
                    side * rng.random_range(x),
                    rng.random_range(y),
                    -rng.random_range(z),
                ) * self.scale
        }
    }

    fn clear_elbow(&self, joints: &mut [Vec3], i: usize, allowance: Allowance) -> bool {
        if !self.crowded(joints, i, allowance) {
            return true;
        }
        let k = 6 + 4 * i;
        let elbow = joints[k];
        [0.18, -0.18, 0.36, -0.36, 0.55, -0.55, 0.76]
            .into_iter()
            .any(|angle| {
                joints[k] = elbow;
                swivel(joints, i, angle) && !self.crowded(joints, i, allowance)
            })
    }

    fn crowded(&self, joints: &[Vec3], arm: usize, allowance: Allowance) -> bool {
        let mut ribs = allowance.ribs;
        if self.back.is_some() {
            // A folded forearm brings the thumb in towards the breast and
            // gathers the sleeve at the elbow. The hand and cuff do not
            // shrink as much as the rib cage on a slender wearer. Reserve
            // the extra space only as the forearm turns upright.
            let e = 6 + arm * 4;
            let rise = (self.from_person * (joints[e + 1] - joints[e])).y / self.scale;
            let fold = ((rise - 0.09) / 0.07).clamp(0., 1.);
            let folded = (1.14 / self.girth).min(1.22).max(ribs);
            ribs += fold * (folded - ribs);
        }
        if self.distance_squared(joints, arm) < ribs * ribs {
            return true;
        }
        if let Some((lo, hi)) = self.back {
            let [s, e, w] = std::array::from_fn(|k| joints[5 + arm * 4 + k]);
            // A sleeve can rest against the top of a pad. The same
            // elbow drawn back past the edge of a narrow support needs
            // space for the outer fold, even in the close fit.
            let sleeve = allowance.sleeve_m.max(0.046);
            let r = self.scale * self.girth * sleeve;
            let fold = Vec3::X * ((0.077 - sleeve) * self.scale * self.girth);
            // An already supported shoulder cannot move with the wrist.
            // If it lies inside the sleeve allowance, let the upper arm
            // leave the cushion towards the front. Keep the full test for
            // a buried joint, a backward reach or an elbow near the back.
            let gap = lo.z - s.z;
            let start = if gap >= 0.024 * self.scale && gap < r && e.z < s.z {
                s.lerp(e, 0.24)
            } else {
                s
            };
            if box_hit(start, e, r, lo - fold, hi + fold) || box_hit(e, w, r, lo - fold, hi + fold)
            {
                return true;
            }
        }
        self.hits_pad(joints, arm, allowance)
    }

    fn hits_pad(&self, joints: &[Vec3], arm: usize, allowance: Allowance) -> bool {
        let Some((lo, hi)) = self.pad else {
            return false;
        };
        // Fitting the loaded seat pan can settle both shoulders below
        // their estimated height. Leave relief on top of the pad where
        // that drop would otherwise drive the cuff into the cushion.
        let drop = if allowance.full_pan_travel {
            poses::SEAT_FIT_TRAVEL_M
        } else {
            0.018 * self.scale
        };
        let hi = hi + Vec3::Y * drop;
        let sign = [-1., 1.][arm];
        let [s, e, w, h] = std::array::from_fn(|k| {
            let p = joints[5 + arm * 4 + k];
            p.with_x(sign * p.x)
        });
        let r = self.scale * self.girth * allowance.sleeve_m;
        let hits = |lo, hi| {
            box_hit(s, e, r, lo, hi)
                || box_hit(e, w, r, lo, hi)
                || box_hit(w, h + (h - w) * 0.8, 0.032 * self.scale, lo, hi)
        };
        hits(lo, hi)
            || (self.back.is_some() && {
                let middle = (lo.x + hi.x) * 0.5;
                hits(
                    Vec3::new(middle - 0.016, lo.y - 0.155, lo.z * 0.7),
                    Vec3::new(middle + 0.016, lo.y, hi.z * 0.7),
                )
            })
    }
}

#[derive(Clone, Copy, Default)]
struct Support {
    pad: Option<(Vec3, Vec3)>,
    back: Option<crate::scene::procedural_indoor::objects::chairs::BackSpace>,
}
fn support(scene: &IndoorManifest, h: &IndoorHuman) -> Option<Support> {
    let seat = scene.objects.get(h.chair?)?;
    use crate::scene::procedural_indoor::objects::{chairs, seating};
    if seat.kind != ObjectKind::Chair {
        return None;
    }
    if seat.variant == 7
        && scene.generator_version >= chairs::OCCUPIED_LOUNGE
        && !chairs::is_backless(seat)
    {
        let p = chairs::stool::parameters_at(seat, scene.generator_version);
        return Some(Support {
            pad: None,
            back: Some(p.back_space(seat, scene.generator_version)),
        });
    }
    if seat.variant == 8 && scene.generator_version >= chairs::OCCUPIED_LOUNGE {
        let p = seating::parameters_at(seat, scene.generator_version);
        return Some(Support {
            pad: p.armchair_pad(seat),
            back: p.armchair_back(seat),
        });
    }
    if !matches!(seat.variant, 0..=5 | 9) {
        return None;
    }
    let p = chairs::parameters_at(seat, scene.generator_version);
    Some(Support {
        pad: p.arm_pad_bounds(seat, scene.generator_version),
        back: (scene.generator_version >= poses::PAN_VERSION)
            .then(|| p.back_space(seat, scene.generator_version)),
    })
}

/// Detached chairs and linked audience banks can be so close that
/// stretching one elbow first prevents the neighbour clearing their torso.
fn free_row(scene: &IndoorManifest, h: &IndoorHuman) -> bool {
    h.chair
        .and_then(|id| scene.objects.get(id))
        .is_some_and(|seat| {
            seat.kind == ObjectKind::Chair
                && seat.variant >= 10
                && seat.interaction_target.is_none()
        })
}

fn fit(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    Support { pad, back }: Support,
) -> Option<IndoorHuman> {
    let support = h.chair.and_then(|chair| {
        let id = scene.objects[chair].interaction_target?;
        matches!(scene.objects[id].kind, ObjectKind::Table | ObjectKind::Desk)
            .then(|| SeatFit::new(chair, id))
    });
    let original = h.position;
    let shifted =
        back.and_then(|space| back::settle(scene, h, columns, support.as_ref(), space, pad));
    let h = shifted.as_ref().unwrap_or(h);
    let chest = Clearance::for_seat(h, pad, back.map(|s| s.sides))?;
    let active = [0, 1].map(|i| {
        !h.worktop_contact.as_ref().is_some_and(|w| w.palms[i])
            && chest.crowded(&h.joints, i, Allowance::loose(1.115))
    });
    let try_arms = |person: &IndoorHuman, arms| {
        propose(scene, person, columns, support.as_ref(), &chest, arms)
    };
    let candidate = match active {
        [false, false] => None,
        [true, true] => try_arms(h, active).or_else(|| {
            // Two usable wrists can require different poses. Keep the
            // first fit while trying the other side independently.
            let left = chest.distance_squared(&h.joints, 0) < chest.distance_squared(&h.joints, 1);
            let other = [!left, left];
            if let Some(first) = try_arms(h, [left, !left]) {
                try_arms(&first, other).or(Some(first))
            } else {
                try_arms(h, other)
            }
        }),
        _ => try_arms(h, active),
    };
    let candidate = support
        .as_ref()
        .and_then(|fit| {
            rest::relax(
                scene,
                candidate.as_ref().unwrap_or(h),
                columns,
                fit,
                &chest,
                rest::Round::Seating,
            )
        })
        .or(candidate);
    let candidate =
        if scene.generator_version >= activity::ARM_CLEARANCE_VERSION && !free_row(scene, h) {
            let seated = candidate.as_ref().unwrap_or(h);
            relieve(scene, seated, columns, support.as_ref(), chest, None).or(candidate)
        } else {
            candidate
        };
    let wearer = candidate.as_ref().unwrap_or(h);
    // A planted hand or a close desktop can still hold the elbow against
    // the back. Move the chair once at most, never the contact target.
    if wearer.position == original {
        if let (Some(space), Some(fit)) = (back, support.as_ref()) {
            if let Some(relieved) = back::elbow_room(scene, wearer, columns, fit, space) {
                return Some(relieved);
            }
        }
    }
    candidate.or(shifted)
}

/// When the shoulders are turned, the shortest path to a hand over the
/// thigh can pass through the shirt. An upright forearm can also bring
/// the thumb inside the ribs even though the wrist itself clears them.
fn relieve(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    table: Option<&SeatFit>,
    chest: Clearance,
    cuffs: Option<[Option<Allowance>; 2]>,
) -> Option<IndoorHuman> {
    let seat = scene.objects.get(h.chair?)?;
    let waiting = h.waiting_seat();
    let tablet = if seat.kind == ObjectKind::Chair {
        crate::scene::procedural_indoor::objects::chairs::TeachingSeat::writing_support(
            seat,
            scene.generator_version,
        )
    } else if cuffs.is_some() && waiting.is_some() {
        None
    } else {
        return None;
    };
    let mut better: Option<IndoorHuman> = None;
    'arms: for (arm, side) in [-1., 1.].into_iter().enumerate() {
        let h = better.as_ref().unwrap_or(h);
        if h.worktop_contact.as_ref().is_some_and(|c| c.palms[arm]) {
            continue;
        }
        let k = 5 + 4 * arm;
        let reserve = match cuffs {
            Some(limits) => {
                let Some(need) = limits[arm] else { continue };
                need
            }
            None => Allowance::loose(0.),
        };
        let risk = |j: &[Vec3], supported: bool| {
            let local = |p: Vec3| chest.from_person * (p - chest.pelvis) / chest.scale;
            let elbow = local(j[k + 1]);
            let palm = local(j[k + 3]);
            let low = elbow.y < 0.22 && elbow.z > -0.185;
            // A listener turned toward a writing shelf can put the other
            // hand over the correct knee in chair space but across their
            // belly in torso space. Reserve room for the inside of the
            // sleeve as the free wrist comes down towards the midline.
            let mut ribs: f32 = if low { 1.18 } else { 1.075 };
            if tablet.as_ref().is_some_and(|t| t.left != (arm == 0)) {
                let wrist = local(j[k + 2]);
                let inside = (1. - wrist.x.abs() / 0.124).max(0.);
                let down = ((0.32 - wrist.y) / 0.10).clamp(0., 1.);
                ribs = ribs.max(1.075 + 0.145 * inside * down);
            }
            // A short reach to the very back of a thigh folds a sleeve
            // between the wearer's abdomen and armrest. Settling the skin
            // on the knee can lower that elbow even further. Test the
            // dressed wrist as well as the palm before accepting a swivel.
            let wrist = local(j[k + 2]);
            let folded = chest.pad.is_some()
                && elbow.z > 0.
                && wrist.z > -0.158
                && wrist.y < 0.30
                && wrist.x.abs() < 0.256 * chest.girth
                && palm.z < wrist.z;
            let margin = Allowance {
                ribs: ribs.max(reserve.ribs),
                ..reserve
            };
            folded
                || (palm.x.abs() < 0.241 && palm.z > -0.164 && (0.22..0.43).contains(&palm.y))
                || (elbow.z > 0.023 && elbow.x.abs() < 0.217 * chest.girth)
                || chest.crowded(j, arm, margin)
                || matches!(seat.variant, 10..=12) && j[k + 1].z > 0.157
                || !supported
                    && tablet.as_ref().is_some_and(|t| {
                        let [s, e, w, p] = std::array::from_fn(|i| j[k + i]);
                        let girth = chest.scale * chest.girth;
                        t.blocks(s, e, 0.082 * girth)
                            || t.blocks(e, w, 0.064 * girth)
                            || t.blocks(w, p + (p - w) * 0.94, 0.054 * chest.scale)
                    })
        };
        if !risk(&h.joints, false) {
            continue;
        }
        let mut trial = h.clone();
        if let Some(t) = tablet.as_ref().filter(|t| t.left == (arm == 0)) {
            let mut rest = stream(h.seed, u64::from_le_bytes(*b"ArmShelf"));
            let mut gesture = stream(h.seed, u64::from_le_bytes(*b"PadSweep"));
            let lift = if gesture.random_bool(if h.pose == HumanPoseKind::SeatedTalking {
                0.53
            } else {
                0.19
            }) {
                gesture.random_range(0.23_f32..0.92)
            } else {
                0.
            };
            let (lower_xz, upper_xz) = t.bounds();
            let anchor = poses::TabletArm {
                left_handed: t.left,
                height_m: t.height(),
                lower_xz,
                upper_xz,
            };
            if (0..14).any(|pass| {
                if !writing::rest(&mut trial, &chest, anchor, pass, lift, &mut rest)
                    || risk(&trial.joints, true)
                {
                    return false;
                }
                update_bounds(&mut trial);
                placement_clear_at_seat(scene, &trial, columns, table)
            }) {
                better = Some(trial);
                continue;
            }
            trial.clone_from(h);
        }
        // A pad can rule out an outward swivel while there is still
        // space along the same thigh. Try that before raising the hand.
        if scene.generator_version >= 539
            && cuffs.is_some()
            && poses::lap::palm_down(h, &h.joints, arm)
        {
            for (angle, across) in [(0.07, false), (0.14, false), (0.07, true), (0.14, true)] {
                if !rest::slide_along_lap(&mut trial, h, arm, angle, across)
                    || risk(&trial.joints, false)
                {
                    continue;
                }
                update_bounds(&mut trial);
                if waiting.is_none_or(|w| super::waiting::valid(scene, seat, &trial, w))
                    && placement_clear_at_seat(scene, &trial, columns, table)
                {
                    better = Some(trial);
                    continue 'arms;
                }
            }
            trial.clone_from(h);
        }
        let mut rng = stream(h.seed, u64::from_le_bytes(*b"KneeRest") ^ arm as u64);
        // Work in the chair axes. Reach toward the same knee before
        // trying a higher gesture. Keep the torso, the opposite hand and
        // the shoulder-to-wrist lengths unchanged. A larger elbow swivel
        // can move the cuff forwards in the space between linked chairs.
        let last = if table.is_some() && chest.pad.is_some() {
            10
        } else {
            8
        };
        for pass in 0..=last {
            if pass > 0 {
                let target = chest.reach_goal(pass, side, h.joints[k], &mut rng);
                let pose = trial.pose_program.as_mut()?;
                let target = if let Some(t) = tablet.as_ref().filter(|t| t.left == (arm == 0)) {
                    let above = match pass {
                        1..=3 => 0.074..0.106,
                        4..=6 => 0.11..0.19,
                        _ => 0.18..0.30,
                    };
                    target.with_y(t.height() + rng.random_range(above) * chest.scale)
                } else {
                    target
                };
                pose.aim_wrist(arm, chest.from_person * (target - h.joints[k]), h.stature);
                let j = pose.solve(h.stature, h.build, h.shoulder_width, true);
                // Don't fold the forearm back on the upper arm to fit a
                // narrow seat. Elbow swivels preserve this angle.
                if pass > 8 {
                    let upper = j[k + 1] - j[k];
                    let lower = j[k + 2] - j[k + 1];
                    if upper.dot(lower) < -0.81 * upper.length() * lower.length() {
                        continue;
                    }
                }
                trial.joints[k + 1..k + 4].copy_from_slice(&j[k + 1..k + 4]);
            }
            let elbow = trial.joints[k + 1];
            for angle in [0., 0.20, 0.40, 0.62, 0.82, 1.01, 1.20, 1.36, -0.21, -0.43] {
                trial.joints[k + 1] = elbow;
                if (angle != 0. && !swivel(&mut trial.joints, arm, angle))
                    || risk(&trial.joints, false)
                {
                    continue;
                }
                update_bounds(&mut trial);
                // A second sleeve adjustment can swivel an elbow away from
                // the writing tablet accepted on the first pass. Keep that
                // support valid or leave the original pose in place.
                if trial
                    .pose_program
                    .as_ref()
                    .and_then(|p| p.tablet_arm)
                    .is_some_and(|support| !support.matches_seat(scene, &trial))
                {
                    continue;
                }
                // Shared rows have separate cushion bays, arm dividers
                // and through aisles. A swivel must still fit its own bay.
                if waiting.is_none_or(|w| super::waiting::valid(scene, seat, &trial, w))
                    && placement_clear_at_seat(scene, &trial, columns, table)
                {
                    better = Some(trial);
                    continue 'arms;
                }
            }
        }
        if cuffs.is_some() && waiting.is_none() {
            if let Some(adjusted) = table
                .and_then(|fit| rest::corner::clear(scene, h, columns, fit, &chest, arm, reserve))
            {
                better = Some(adjusted);
            }
        }
    }
    better
}

/// Rotate a free elbow about the fixed shoulder-to-wrist line. Both bones
/// keep their length. Leave a hand undisturbed on a thigh when the sleeve
/// is what needs room; abandon the swivel if it would kink the wrist.
fn swivel(joints: &mut [Vec3], i: usize, angle: f32) -> bool {
    let k = 5 + 4 * i;
    let [root, elbow, wrist, hand] = std::array::from_fn(|j| joints[k + j]);
    let Some(axis) = (wrist - root).try_normalize() else {
        return false;
    };
    let turn = Quat::from_axis_angle(axis, angle * [1., -1.][i]);
    let next = root + turn * (elbow - root);
    let along = (wrist - next).normalize_or_zero();
    if along.dot((hand - wrist).normalize_or_zero()) < 0.74 {
        return false;
    }
    joints[k + 1] = next;
    true
}

/// Candidate goals in the torso frame, before restoring stature.
fn wrist_target(proposal: usize, old: Vec3, sign: f32, girth: f32, r: &mut ChaCha8Rng) -> Vec3 {
    match proposal {
        0 => Vec3::new(
            sign * (old.x.abs() + r.random_range(0.04..0.09)).clamp(0.16, 0.24),
            old.y,
            old.z.min(-0.234 * girth),
        ),
        1 | 2 => Vec3::new(
            sign * r.random_range(0.215..0.278) * girth,
            r.random_range(0.158..0.24),
            -r.random_range(0.08..0.19),
        ),
        3 => Vec3::new(
            sign * r.random_range(0.106..0.19),
            r.random_range(0.095..0.15),
            -r.random_range(0.27..0.345),
        ),
        // If there is a keyboard, divider or table edge immediately
        // in front of the wearer, keep the depth of the hand and
        // relax beside the waist. Swivel about the shoulder-wrist
        // axis without shortening either arm segment.
        4..=6 => Vec3::new(
            sign * r.random_range(0.224..0.256) * girth,
            old.y.clamp(0.156, 0.245),
            old.z.clamp(-0.172, -0.07),
        ),
        7 => Vec3::new(
            sign * r.random_range(0.206..0.242) * girth,
            r.random_range(0.16..0.23),
            -r.random_range(0.18..0.26),
        ),
        // At a close worktop a tall person may have almost no
        // forward reach below the lip. Fold the elbow back with
        // the hand beside the ribs before gesturing over the top.
        8 | 9 => Vec3::new(
            sign * r.random_range(0.227..0.258) * girth,
            r.random_range(0.258..0.361),
            -r.random_range(0.056..0.108),
        ),
        // An armrest on a narrow chair limits lateral travel even
        // when the wearer has broad shoulders or a loose shirt.
        11 => Vec3::new(
            sign * r.random_range(0.215..0.235),
            r.random_range(0.204..0.246),
            -r.random_range(0.173..0.222),
        ),
        // In the last few fits a short, close desk can block an entire
        // forearm. Let the hand fall beyond the armrest, or bring the
        // forearm in toward the chest while the other hand stays planted.
        12 => Vec3::new(
            sign * r.random_range(0.292..0.322),
            r.random_range(0.044..0.080),
            -r.random_range(0.138..0.179),
        ),
        13 => Vec3::new(
            sign * r.random_range(269.0 / 1000.0..318.0 / 1000.0),
            r.random_range(0.375..0.422),
            -r.random_range(0.150..0.186),
        ),
        14 => Vec3::new(
            sign * r.random_range(0.070..0.108),
            r.random_range(0.37..0.42),
            -r.random_range(0.284..0.327),
        ),
        // On a deep chair a short forearm can be trapped between the
        // worktop and the inside of the pad. Turn the elbow back and
        // lower the free hand beside the thigh. If a stretcher blocks
        // that route, try one high reach with the wrist over the table.
        16 | 17 => Vec3::new(
            sign * girth * r.random_range(0.206..0.232),
            r.random_range(0.012..0.048),
            -if proposal == 16 {
                r.random_range(0.145..0.188)
            } else {
                r.random_range(0.075..0.123)
            },
        ),
        18 => Vec3::new(
            sign * r.random_range(0.128..0.191),
            r.random_range(0.408..0.442),
            -r.random_range(0.298..0.373),
        ),
        _ => Vec3::new(
            sign * r.random_range(0.17..0.25) * girth,
            r.random_range(0.30..0.415),
            -r.random_range(0.21..0.32),
        ),
    }
}

/// Last resorts for a hand trapped between the chair, the body and
/// furniture. Each wrist goal needs a compatible elbow direction. Use
/// body-relative metres at 1.75 m stature, mirrored by the caller.
/// These remain subject to the same body and room clearance tests.
const TIGHT_REACHES: [(Vec3, f32); 5] = [
    // Lower the wrist between the thigh and the inside of the armrest.
    (Vec3::new(0.210, 0.030, -0.105), 0.88),
    // Clear the desktop with the forearm facing forward, then outwards.
    (Vec3::new(0.180, 0.380, -0.275), 0.10),
    (Vec3::new(0.320, 0.360, -0.225), 0.00),
    // If the worktop is too close, tuck the elbow and raise the hand
    // near the chin, or alongside the shoulder.
    (Vec3::new(0.100, 0.510, -0.245), 0.83),
    (Vec3::new(0.330, 0.380, -0.080), 0.82),
];

fn propose(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    columns: &PlacementStructure,
    support: Option<&SeatFit>,
    chest: &Clearance,
    active: [bool; 2],
) -> Option<IndoorHuman> {
    let pose = h.pose_program.as_ref()?;
    let mut r = stream(h.seed, u64::from_le_bytes(*b"RibSweep"));
    let mut next = h.clone();
    let clear = |next: &mut IndoorHuman| {
        update_bounds(next);
        // A waiting bench's shared arms and aisle reservations still apply.
        if let Some(place) = next.waiting_seat() {
            let Some(bank) = next.chair.and_then(|id| scene.objects.get(id)) else {
                return false;
            };
            if !super::waiting::valid(scene, bank, next, place) {
                return false;
            }
        }
        placement_clear_at_seat(scene, next, columns, support)
    };
    // A change of wrist goal can bring the sleeve back through the pad.
    // Resolve each swivel independently, then test the two arms together.
    let attempt = |next: &mut IndoorHuman, allowance: Allowance| {
        for (i, &needed) in active.iter().enumerate() {
            if needed && !chest.clear_elbow(&mut next.joints, i, allowance) {
                return false;
            }
        }
        clear(next)
    };
    if attempt(&mut next, Allowance::loose(1.13)) {
        return Some(next);
    }
    let upright = chest.pad.is_some() && chest.back.is_some();
    let attempts = if upright { 19 } else { 12 };
    let end = attempts + usize::from(chest.back.is_some()) * TIGHT_REACHES.len();
    let mut snug = None;
    for proposal in 0..end {
        if proposal == attempts && snug.is_some() {
            break;
        }
        let p = next.pose_program.as_mut()?;
        for (i, &needed) in active.iter().enumerate() {
            if !needed {
                continue;
            }
            let sign = [-1., 1.][i];
            let shoulder = h.joints[5 + 4 * i];
            let old = chest.from_person * (h.joints[7 + 4 * i] - chest.pelvis) / chest.scale;
            // Keep a hand on its own side of the body. Try a slightly more
            // open elbow, the armrest, then a higher hold over the surface.
            let target = if proposal >= attempts {
                let (at, pole) = TIGHT_REACHES[proposal - attempts];
                p.elbow_pole[i] = pole + r.random_range(-0.04..0.04);
                let offset =
                    Vec3::from_array(std::array::from_fn(|_| r.random_range(-0.006..0.006)));
                let target = at + offset;
                target.with_x(sign * target.x)
            } else {
                p.elbow_pole[i] = match proposal {
                    16 | 17 => r.random_range(0.66..0.80),
                    12 => -0.42,
                    13.. => 0.38,
                    4..8 => r.random_range(-0.55..0.23),
                    _ => pose.elbow_pole[i],
                };
                wrist_target(proposal, old, sign, chest.girth, &mut r)
            };
            p.aim_wrist(
                i,
                target * chest.scale - chest.from_person * (shoulder - chest.pelvis),
                h.stature,
            );
        }
        let points = p.solve(h.stature, h.build, h.shoulder_width, true);
        let mut test = |allowance| {
            for (i, &needed) in active.iter().enumerate() {
                if needed {
                    let k = 6 + 4 * i;
                    next.joints[k..k + 3].copy_from_slice(&points[k..k + 3]);
                }
            }
            attempt(&mut next, allowance)
        };
        let allowance = if proposal < 9 {
            Allowance::loose(1.14)
        } else if upright {
            Allowance {
                ribs: 1.07,
                sleeve_m: if proposal < 12 { 0.050 } else { 0.047 },
                full_pan_travel: false,
            }
        } else {
            Allowance::close(1.07)
        };
        if test(allowance) {
            return Some(next);
        }
        // Save the first viable close contact until all roomier fits have
        // failed. Discarding it can put the sleeve back inside the pad.
        if proposal >= 12 && snug.is_none() && test(Allowance::close(1.07)) {
            snug = Some(next.clone());
        }
    }
    if snug.is_some() {
        return snug;
    }
    next.clone_from(h);
    attempt(&mut next, Allowance::close(1.02)).then_some(next)
}

pub(in crate::scene::procedural_indoor) fn settle_task_poses(
    scene: &mut IndoorManifest,
    columns: &PlacementStructure,
) {
    super::desk::settle_desk_hands(scene, columns);
    if scene.generator_version < 490 {
        return;
    }
    // A chair can slide during fitting. Its local pad and back stay
    // the same, so retain just those bounds for the final arm pass.
    let mut occupied = Vec::new();
    for i in 0..scene.humans.len() {
        let person = &scene.humans[i];
        if !person.pose.seated() || person.exercise_support().is_some() {
            continue;
        }
        let shape = support(scene, person).unwrap_or_default();
        if scene.generator_version >= SEATED_REACH_VERSION {
            occupied.push((i, shape));
        }
        if let Some(person) = fit(scene, person, columns, shape) {
            if person.position != scene.humans[i].position {
                let id = person.chair.unwrap();
                scene.objects[id].position = person.position;
            }
            scene.humans[i] = person;
        }
    }
    // In tight rows, settle the essential reaches of both neighbours
    // before one listener takes the last few centimetres of elbow room.
    for i in 0..scene.humans.len() {
        let person = &scene.humans[i];
        if scene.generator_version >= activity::ARM_CLEARANCE_VERSION
            && person.pose.seated()
            && person.exercise_support().is_none()
            && free_row(scene, person)
        {
            if let Some(person) = Clearance::for_seat(person, None, None)
                .and_then(|chest| relieve(scene, person, columns, None, chest, None))
            {
                scene.humans[i] = person;
            }
        }
    }
    // An optional gesture can take the last bit of elbow room in a
    // shared bay. Give every neighbour their seat and essential reaches
    // before filling that space. These adjustments cannot move a chair.
    for (i, shape) in occupied {
        if let Some(adjusted) = rest::finish(scene, &scene.humans[i], columns, shape) {
            scene.humans[i] = adjusted;
        }
    }
    super::focus::attend(scene, columns);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitting_a_sleeve_keeps_the_elbow_at_the_writing_tablet() {
        use crate::scene::procedural_indoor::validation::{validate_geometry, validate_layout};
        for (density, people) in [(0.65, 0.55), (0.95, 0.85)] {
            let scene = IndoorManifest::generate_with_humans(
                107_591,
                IndoorLayout::Mixed,
                density,
                0,
                people,
            )
            .unwrap();
            let mut supports = 0;
            for h in &scene.humans {
                if let Some(arm) = h.pose_program.as_ref().and_then(|p| p.tablet_arm) {
                    assert!(arm.matches_seat(&scene, h), "person {}", h.id);
                    supports += 1;
                }
            }
            assert!(supports > 0);
            validate_layout(&scene).unwrap();
            validate_geometry(&scene).unwrap();
        }
    }

    #[test]
    fn a_reposed_passenger_still_fits_their_own_bay() {
        let scene =
            IndoorManifest::generate_with_humans(343, IndoorLayout::Mixed, 0.65, 0, 0.25).unwrap();
        let mut occupied = 0;
        for h in &scene.humans {
            if let Some(seat) = h.waiting_seat() {
                let bank = &scene.objects[h.chair.unwrap()];
                assert!(super::super::waiting::valid(&scene, bank, h, seat));
                occupied += usize::from(bank.kind == ObjectKind::BeamSeating);
            }
        }
        assert!(occupied > 0);
        super::super::super::validate(&scene).unwrap();
    }

    #[test]
    fn circulation_and_seat_bounds_cover_the_final_elbow_swivel() {
        for arm in 0..2 {
            let mut h = sample_person(
                71,
                0,
                Vec3::ZERO,
                0.,
                HumanPoseKind::SeatedListening,
                Some(0),
                false,
            );
            // Start with a free wrist. A palm already resting on a thigh
            // can have no remaining swivel in this direction.
            let pose = h.pose_program.as_mut().unwrap();
            pose.free_hands = None;
            h.joints = pose.solve(h.stature, h.build, h.shoulder_width, true);
            let k = 5 + arm * 4;
            let before = collision_capsules(&h);
            assert!(swivel(&mut h.joints, arm, 0.55));
            let fitted = collision_capsules(&h);
            assert!(before.iter().all(|part| fitted.contains(part)));
            for index in [k, k + 1] {
                assert!(fitted.iter().any(|&(a, b, r)| a == h.joints[index]
                    && b == h.joints[index + 1]
                    && r >= 0.065 * h.build));
            }
            update_bounds(&mut h);
            let elbow = h.joints[k + 1];
            let gap = (elbow - h.bounds_min).min(h.bounds_max - elbow);
            assert!(gap.min_element() >= 0.095 * h.build);
        }
    }

    #[test]
    fn swivel_preserves_lengths_and_hand_contact_and_rejects_a_kink() {
        for (arm, side) in [-1.0, 1.0].into_iter().enumerate() {
            let k = 5 + arm * 4;
            let mut joints = [Vec3::ZERO; 13];
            joints[k] = Vec3::new(side * 0.21, 1.0, 0.);
            joints[k + 1] = Vec3::new(side * 0.23, 0.70, -0.025);
            joints[k + 2] = Vec3::new(side * 0.19, 0.71, -0.282);
            joints[k + 3] = joints[k + 2] + Vec3::NEG_Z * 0.094;
            let before = joints;
            assert!(swivel(&mut joints, arm, 0.36));
            for i in [k, k + 2] {
                assert_eq!(joints[i], before[i]);
                assert!(
                    (before[i].distance(before[k + 1]) - joints[i].distance(joints[k + 1])).abs()
                        < 1e-6
                );
            }
            assert_eq!(joints[k + 3], before[k + 3]);
            assert!(joints[k + 1].distance(before[k + 1]) > 0.05);
            joints[k + 3] = joints[k + 2] + Vec3::Z * 0.094;
            let before = joints;
            assert!(!swivel(&mut joints, arm, 0.18));
            assert_eq!(joints, before);
        }
    }

    #[test]
    fn segments_can_cross_the_shirt_even_when_the_joints_are_clear() {
        let chest = Clearance {
            from_person: Quat::from_rotation_y(0.68),
            pelvis: Vec3::new(0.03, 0.55, -0.09),
            scale: 0.935,
            girth: 1.12,
            pad: None,
            back: None,
        };
        let place = |x, y, z| {
            chest.pelvis
                + chest.from_person.inverse()
                    * (Vec3::new(x * chest.girth, y, z * chest.girth - 0.045) * chest.scale)
        };
        let mut joints = [Vec3::ZERO; 13];
        // The nearest point is between the two endpoints.
        joints[6] = place(-0.24, 0.16, -0.02);
        joints[7] = place(-0.04, 0.21, -0.225);
        joints[8] = place(-0.04, 0.21, -0.29);
        assert!(chest.crowded(&joints, 0, Allowance::close(1.)));
        joints[6] = place(-0.24, 0.16, -0.18);
        assert!(!chest.crowded(&joints, 0, Allowance::close(1.)));
        // Only the fingers pass the front of the shirt.
        joints[6] = place(-0.28, 0.17, -0.26);
        joints[7] = place(-0.14, 0.21, -0.253);
        joints[8] = place(-0.08, 0.21, -0.211);
        assert!(chest.crowded(&joints, 0, Allowance::close(1.)));
        // A low resting hand may cross the lap.
        for p in &mut joints[6..9] {
            p.y = chest.pelvis.y + 0.05;
        }
        assert!(!chest.crowded(&joints, 0, Allowance::close(1.)));
    }
}
