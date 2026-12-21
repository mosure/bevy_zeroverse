//! A curved chair back can lie inside the box enclosing a turning head
//! or a gesturing sleeve. Refine a disputed box using the same
//! triangles and blend palette as the optical and annotation meshes.
use super::*;

const TORSO: u32 = 1 << 2;
const HEAD: u32 = 1 << 4;
const DIGIT: u32 = 1 << digits::BODY_BONES;
const HEIGHT: usize = 16;
const WIDTH: usize = 8;
const DEPTH: usize = 7;
const CELLS: usize = HEIGHT * WIDTH * DEPTH;

#[derive(Clone, Copy, Default)]
struct Influence {
    mask: u32,
    travel: f32,
    // Largest torso and joint fractions on any corner of this patch.
    torso: u8,
    share: u8,
}
impl Influence {
    fn add(&mut self, other: Self) {
        self.mask |= other.mask;
        self.torso = self.torso.max(other.torso);
        self.share = self.share.max(other.share);
        self.travel = self.travel.max(other.travel);
    }
}

#[derive(Clone, Copy)]
struct Region {
    influence: Influence,
    source: Bounds,
}

pub(crate) struct JointRegions {
    joint: usize,
    cells: Vec<Region>,
}

impl Skin {
    /// Collect once per disputed sitter. A region includes each *entire*
    /// triangle, including adjacent torso vertices and hair bound to the back.
    /// Cell boundaries only affect tightness, never coverage.
    pub(crate) fn joint_regions(&self, body: &HumanAssembly, joint: usize) -> JointRegions {
        debug_assert!(matches!(joint, 4 | 5 | 9));
        let bit = 1u32 << joint;
        let origin = body.local_joints[joint];
        // Cover the nape and ends of long hair or center on the upper arm.
        // A large outer cell on either side can enclose a curved backrest.
        let offset = if joint == 4 {
            Vec3::new(0., 0.17, -0.09)
        } else {
            (origin - body.local_joints[joint + 1]) * 0.5
        };
        let mut regions = vec![
            Region {
                influence: Influence::default(),
                source: extent(),
            };
            CELLS
        ];
        let palette: Vec<_> = self
            .palette
            .iter()
            .zip(&self.bounds)
            .map(|(b, &source)| {
                let mut f = Influence::default();
                for (&index, weight) in b.bones.iter().zip(b.weights) {
                    if weight == 0 {
                        continue;
                    }
                    let i = usize::from(index);
                    if i >= facial::START {
                        f.mask |= HEAD;
                        if joint == 4 {
                            f.share = 255;
                        }
                        if let Some(rig) = body.facial_rig.as_deref() {
                            f.travel = f.travel.max(rig.travel(i - facial::START, source));
                        }
                    } else {
                        f.mask |= 1 << i.min(digits::BODY_BONES);
                        if i == 2 {
                            f.torso = weight;
                        }
                        if i == joint {
                            f.share = f.share.max(weight);
                        }
                    }
                }
                f
            })
            .collect();
        for (surface, slots) in &self.parts {
            if !slots
                .iter()
                .any(|&s| palette[usize::from(s)].mask & bit != 0)
            {
                continue;
            }
            let g = &body.parts[surface];
            for tri in g.indices.as_chunks::<3>().0 {
                let mut f = Influence::default();
                for &i in tri {
                    f.add(palette[usize::from(slots[i as usize])]);
                }
                if f.mask & bit == 0 {
                    continue;
                }
                if f.mask & DIGIT != 0 {
                    return JointRegions {
                        joint,
                        cells: Vec::new(),
                    };
                }
                let points = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let mid = points.into_iter().sum::<Vec3>() / 3. - origin + offset;
                let band = |v: f32, n: usize| ((v / 0.04 + n as f32 * 0.5) as usize).min(n - 1);
                let group =
                    (band(mid.y, HEIGHT) * WIDTH + band(mid.x, WIDTH)) * DEPTH + band(mid.z, DEPTH);
                let region = &mut regions[group];
                region.influence.add(f);
                for p in points {
                    region.source.0 = region.source.0.min(p);
                    region.source.1 = region.source.1.max(p);
                }
            }
        }
        JointRegions {
            joint,
            cells: regions
                .into_iter()
                .filter(|r| r.influence.mask != 0)
                .collect(),
        }
    }
}

impl JointRegions {
    /// Skin weights, pose interpolation and the triangle's barycentric
    /// coordinates are all convex. Sweep the contributing bones, padding
    /// for the independently timed mouth, eyes and brows. Pre-animated face
    /// clips retain the original whole-box check.
    pub(crate) fn clear(&self, clip: &Clip, mut blocked: impl FnMut(Bounds) -> bool) -> bool {
        if self.cells.is_empty() || clip.0.iter().any(|f| f.face.is_some()) {
            return false;
        }
        let moving = clip.moving_bones();
        self.cells.iter().all(|r| {
            let (lo, hi) = r.source;
            let center = (hi + lo) * 0.5;
            let half = (hi - lo) * 0.5;
            let mut bb = r.source;
            let mut bones = r.influence.mask;
            // Long hair on the back is almost entirely supported by
            // the torso. Sweeping those ends as rigidly head-bound can
            // project them well past the backrest. All two-bone blends
            // lie between the lightest and heaviest joint influence.
            if bones == (1 << self.joint) | TORSO {
                let low = 255 - r.influence.torso;
                let high = r.influence.share;
                for k in &clip.0 {
                    let mix = |weight: u8| {
                        let w = f32::from(weight) / 255.;
                        k.bones[self.joint] * w + k.bones[2] * (1. - w)
                    };
                    include_box(&mut bb, mix(low), center, half);
                    if high != low {
                        include_box(&mut bb, mix(high), center, half);
                    }
                }
                bones = 0;
            } else if self.joint != 4 && r.influence.share < 255 {
                // A trace of sleeve weight can extend onto the back of
                // the shirt. Let the remaining bones vary freely. Their
                // hull and its blend at the largest sleeve weight enclose
                // every intermediate blend, including stitched triangles.
                let w = f32::from(r.influence.share) / 255.;
                bones &= !(1 << self.joint);
                let mut others = bones;
                while others != 0 {
                    let i = others.trailing_zeros() as usize;
                    others &= others - 1;
                    for k in &clip.0 {
                        let mix = k.bones[self.joint] * w + k.bones[i] * (1. - w);
                        include_box(&mut bb, mix, center, half);
                    }
                }
            }
            while bones != 0 {
                let i = bones.trailing_zeros() as usize;
                bones &= bones - 1;
                if moving[i] {
                    for key in &clip.0 {
                        include_box(&mut bb, key.bones[i], center, half);
                    }
                }
            }
            let pad = Vec3::splat(r.influence.travel + 0.0001);
            !blocked((bb.0 - pad, bb.1 + pad))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_hair_neck_and_speaking_face_remain_in_swept_regions() {
        check_regions(4);
    }
    #[test]
    fn gesturing_sleeves_and_shoulders_remain_in_swept_regions() {
        check_regions(5);
        check_regions(9);
    }
    fn check_regions(joint: usize) {
        let mut p = sample_person(
            241,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            Some(0),
            false,
        );
        p.set_hairstyle(hair::HairStyle::Bob);
        let mut body = body::build_expressive(&p);
        let rig = body.facial_rig.as_mut().unwrap();
        rig.take_seconds = Some(8.);
        let mut a = SupportedActivity::sample(&p, 1.).unwrap();
        a.seated_gesture = Some(if joint == 4 {
            SeatedGesture::Nod
        } else {
            a.action = SupportedAction::Seated {
                hands: [SeatedHandMotion::Arm; 2],
            };
            SeatedGesture::Explain
        });
        a.table_attention = Some(TableAttention {
            yaw_rad: -0.77,
            pitch_rad: -0.18,
            torso_share: 0.43,
            hold_until: 0.59,
        });
        a.facial_motion = Some(FacialMotion {
            seed: 50,
            seconds: 3.,
            speaking: true,
            articulated: true,
        });
        let clip = Clip::new(&a, &p, &body);
        let face = facial::Timeline::new(&a, &body).unwrap();
        let skin = body.activity_skin.as_ref().unwrap();
        let regions = skin.joint_regions(&body, joint);
        let mut boxes = Vec::new();
        assert!(regions.clear(&clip, |b| {
            boxes.push(b);
            false
        }));
        let mut checked = 0;
        let mut contact = None;
        for step in 0..9 {
            let t = (step as f32 + 0.37) / 9.;
            let mut frame = clip.normalized(t);
            face.apply(t, &mut frame);
            let palette: Vec<_> = skin.palette.iter().map(|b| b.matrix(&frame)).collect();
            for (surface, slots) in &skin.parts {
                let g = &body.parts[surface];
                for tri in g.indices.as_chunks::<3>().0.iter().step_by(23) {
                    if !tri.iter().any(|&id| {
                        let b = skin.palette[usize::from(slots[id as usize])];
                        b.bones.iter().zip(b.weights).any(|(&i, w)| {
                            w != 0
                                && (usize::from(i) == joint
                                    || joint == 4 && usize::from(i) >= facial::START)
                        })
                    }) {
                        continue;
                    }
                    let points = tri.map(|id| {
                        palette[usize::from(slots[id as usize])]
                            .transform_point3(g.positions[id as usize].into())
                    });
                    assert!(
                        boxes.iter().any(|&(lo, hi)| points
                            .iter()
                            .all(|&v| v.cmpge(lo).all() && v.cmple(hi).all())),
                        "{surface:?} {points:?}"
                    );
                    if joint != 4 || *surface == HumanSurface::Hair {
                        contact = Some(points[0]);
                    }
                    checked += 1;
                }
            }
        }
        assert!(
            checked > if joint == 4 { 500 } else { 50 },
            "{joint}: {checked}"
        );
        let p = contact.unwrap();
        assert!(!regions.clear(&clip, |(lo, hi)| p.cmpge(lo).all() && p.cmple(hi).all()));
    }
}
