//! A clear worktop and chair do not imply a clear path past the wearer.
//! A half turn of the wrist can bring the thumb through the shirt even if
//! both arm joints remain a few centimetres outside it.
mod seam;
use super::super::{binding::Binding, ribs::Ribs};
use super::*;
use crate::scene::procedural_indoor::humans::rig::cranial_rotation;
use seam::SideSeam;

#[derive(Clone, Copy)]
struct Probe {
    p: Vec3,
    skin: Binding,
    rest: f32,
}

/// Measure the fitted sleeve and hand at a few cross sections. Keep the
/// outermost actual vertices, including their blend weights. An axis-aligned
/// bounding box around a rolled sleeve is too large in a bent pose.
fn probes(body: &HumanAssembly, chest: Mat4, ribs: &Ribs, version: u32) -> [Vec<Probe>; 2] {
    // A palm turned across the body can graze the shirt at the base of
    // the thumb while both the wrist and fingertips are clear. Keep
    // cross sections along the fitted hand as well as the sleeve.
    const FOREARM: usize = 3;
    const PALM: usize = 2;
    const DIGITS: usize = FOREARM + PALM;
    const SITES: usize = DIGITS + digits::HAND_BONES / 2;
    let mut limits = [[[[f32::NEG_INFINITY; 2]; 7]; SITES]; 2];
    let mut rings = [[[[None; 2]; 7]; SITES]; 2];
    let Some(skin) = body.activity_skin.as_ref() else {
        return Default::default();
    };
    let j = &body.local_joints;
    let sleeves = [6, 10].map(|k| {
        let d = j[k + 1] - j[k];
        d * (FOREARM as f32 / d.length_squared().max(1e-6))
    });
    let split = version >= super::super::SEATED_REACH_VERSION;
    let hands = [7, 11].map(|k| j[k + 1] - j[k]);
    for surface in [HumanSurface::Skin, HumanSurface::Top, HumanSurface::Shirt] {
        let Some(part) = body.parts.get(&surface) else {
            continue;
        };
        for (&p, &index) in part.positions.iter().zip(&skin.parts[&surface]) {
            let binding = skin.palette[index as usize];
            let bone = usize::from(binding.bones[0]);
            let key = digits::body_bone(bone);
            if !matches!(key, 6..=8 | 10..=12) {
                continue;
            }
            let side = usize::from(key >= 10);
            let p = Vec3::from(p);
            let site = if bone >= digits::BODY_BONES {
                DIGITS + ((bone - digits::BODY_BONES) % digits::HAND_BONES) / 2
            } else if key == 6 + 4 * side {
                let dist = p - j[key];
                (dist.dot(sleeves[side]) as usize).min(FOREARM - 1)
            } else {
                // Split at the fitted palm joint, perpendicular to the
                // wrist-to-palm axis. A splayed thumb can be the nearest
                // part of either half, depending on the wrist roll.
                let offset = p - j[8 + 4 * side];
                FOREARM + usize::from(split && offset.dot(hands[side]) > 0.)
            };
            let Vec3 { x, y, z } = p;
            for (axis, d) in [x, y, z, x + y + z, x + y - z, x - y + z, x - y - z]
                .into_iter()
                .enumerate()
            {
                for (edge, v) in [d, -d].into_iter().enumerate() {
                    let limit = &mut limits[side][site][axis][edge];
                    if v > *limit {
                        *limit = v;
                        rings[side][site][axis][edge] = Some((p, index));
                    }
                }
            }
        }
    }
    rings.map(|arm| {
        let mut points = Vec::with_capacity(8 * SITES);
        for ring in arm {
            let first = points.len();
            for (p, index) in ring.into_iter().flatten().flatten() {
                if points[first..].iter().any(|v: &Probe| v.p == p) {
                    continue;
                }
                points.push(Probe {
                    p,
                    skin: skin.palette[index as usize],
                    rest: ribs.depth(chest.transform_point3(p)),
                });
            }
        }
        points
    })
}

/// Build once, only for a seated motion that has already cleared furniture.
/// Reuse through the existing amplitude, forearm and wrist retries. No per
/// frame collider or additional scene asset survives admission.
pub(crate) struct ArmSweep {
    ribs: Ribs,
    chest: Mat4,
    arms: [Vec<Probe>; 2],
    seams: [Option<SideSeam>; 2],
}

impl ArmSweep {
    pub(crate) fn turns_beside_leg(
        body: &HumanAssembly,
        version: u32,
        turn: Option<TableAttention>,
    ) -> bool {
        version >= super::super::SEATED_DRAPE_VERSION
            && turn.is_some_and(|look| look.torso_share > 0.)
            && (0..2).any(|side| SideSeam::beside_leg(body, side))
    }

    pub(crate) fn fit(body: &HumanAssembly, version: u32) -> Self {
        let j = &body.local_joints;
        let rotation = cranial_rotation(j, 0.);
        let ribs = Ribs::fit(body, j, rotation);
        let chest = Mat4::from_rotation_translation(rotation, j[0]).inverse();
        let arms = probes(body, chest, &ribs, version);
        let seams = if version >= super::super::SEATED_DRAPE_VERSION {
            [0, 1].map(|side| SideSeam::fit(body, &arms[side], side))
        } else {
            [None; 2]
        };
        Self {
            arms,
            seams,
            chest,
            ribs,
        }
    }
    pub(crate) fn blocked(&self, clip: &Clip, hands: [SeatedHandMotion; 2]) -> [bool; 2] {
        let mut blocked = [false; 2];
        for frame in &clip.0 {
            let chest = if frame.bones[2] == Mat4::IDENTITY {
                self.chest
            } else {
                self.chest * frame.bones[2].inverse()
            };
            for (i, points) in self.arms.iter().enumerate() {
                if blocked[i] || (hands[i] == SeatedHandMotion::Still && self.seams[i].is_none()) {
                    continue;
                }
                let k = 6 + 4 * i;
                if frame.bones[k] == Mat4::IDENTITY
                    && frame.bones[k + 1] == Mat4::IDENTITY
                    && frame.fingers[i].is_none()
                {
                    continue;
                }
                let mut separation = 0b1111;
                blocked[i] = points.iter().any(|v| {
                    let p = v.skin.matrix(frame).transform_point3(v.p);
                    if let Some(seam) = self.seams[i] {
                        // At least one axis must separate the whole hand
                        // and sleeve, not just individual fingertips.
                        separation &= seam.clear_axes(p);
                        if separation == 0 {
                            return true;
                        }
                    }
                    self.ribs.depth(chest.transform_point3(p)) > v.rest + 0.004
                });
            }
        }
        blocked
    }
}
