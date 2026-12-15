//! A fitted collar and a high chair back can both lie inside the box
//! enclosing a turning head. Refine that one disputed box using the same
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
    // Largest torso and head fractions on any corner of this patch.
    torso: u8,
    head: u8,
}
impl Influence {
    fn add(&mut self, other: Self) {
        self.mask |= other.mask;
        self.torso = self.torso.max(other.torso);
        self.head = self.head.max(other.head);
        self.travel = self.travel.max(other.travel);
    }
}

#[derive(Clone, Copy)]
struct Region {
    influence: Influence,
    source: Bounds,
}

pub(crate) struct HeadRegions(Vec<Region>);

impl Skin {
    /// Collect once per disputed sitter. A region includes each *entire*
    /// triangle, including adjacent torso vertices and hair bound to the back.
    /// Cell boundaries only affect tightness, never coverage.
    pub(crate) fn head_regions(&self, body: &HumanAssembly) -> HeadRegions {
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
                        f.head = 255;
                        if let Some(rig) = body.facial_rig.as_deref() {
                            f.travel = f.travel.max(rig.travel(i - facial::START, source));
                        }
                    } else {
                        f.mask |= 1 << i.min(digits::BODY_BONES);
                        if i == 2 {
                            f.torso = weight;
                        }
                        if i == 4 {
                            f.head = f.head.max(weight);
                        }
                    }
                }
                f
            })
            .collect();
        for (surface, slots) in &self.parts {
            if !slots
                .iter()
                .any(|&s| palette[usize::from(s)].mask & HEAD != 0)
            {
                continue;
            }
            let g = &body.parts[surface];
            for tri in g.indices.as_chunks::<3>().0 {
                let mut f = Influence::default();
                for &i in tri {
                    f.add(palette[usize::from(slots[i as usize])]);
                }
                if f.mask & HEAD == 0 {
                    continue;
                }
                if f.mask & DIGIT != 0 {
                    return HeadRegions(Vec::new());
                }
                let points = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let mid = points.into_iter().sum::<Vec3>() / 3. - body.local_joints[4];
                // Include the nape and the ends of a fall below the shoulders.
                // Restricting the grid to the skull leaves the entire fall in
                // one box, spanning both sides of a curved backrest.
                let band = |v: f32, n: usize| ((v / 0.04 + n as f32 * 0.5) as usize).min(n - 1);
                let group = (band(mid.y + 0.17, HEIGHT) * WIDTH + band(mid.x, WIDTH)) * DEPTH
                    + band(mid.z - 0.09, DEPTH);
                let region = &mut regions[group];
                region.influence.add(f);
                for p in points {
                    region.source.0 = region.source.0.min(p);
                    region.source.1 = region.source.1.max(p);
                }
            }
        }
        HeadRegions(
            regions
                .into_iter()
                .filter(|r| r.influence.mask != 0)
                .collect(),
        )
    }
}

impl HeadRegions {
    /// Skin weights, pose interpolation and the triangle's barycentric
    /// coordinates are all convex. Sweep the contributing bones, padding
    /// for the independently timed mouth, eyes and brows. Pre-animated face
    /// clips retain the original whole-box check.
    pub(crate) fn clear(&self, clip: &Clip, mut blocked: impl FnMut(Bounds) -> bool) -> bool {
        if self.0.is_empty() || clip.0.iter().any(|f| f.face.is_some()) {
            return false;
        }
        let moving = clip.moving_bones();
        self.0.iter().all(|r| {
            let (lo, hi) = r.source;
            let center = (hi + lo) * 0.5;
            let half = (hi - lo) * 0.5;
            let mut bb = r.source;
            let mut bones = r.influence.mask;
            // Long hair on the back is almost entirely supported by
            // the torso. Sweeping those ends as rigidly head-bound can
            // project them well past the backrest. All two-bone blends
            // lie between the lightest and heaviest head influence.
            if bones == HEAD | TORSO {
                let low = 255 - r.influence.torso;
                let high = r.influence.head;
                for k in &clip.0 {
                    let mix = |weight: u8| {
                        let w = f32::from(weight) / 255.;
                        k.bones[4] * w + k.bones[2] * (1. - w)
                    };
                    include_box(&mut bb, mix(low), center, half);
                    if high != low {
                        include_box(&mut bb, mix(high), center, half);
                    }
                }
                bones = 0;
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
        a.seated_gesture = Some(SeatedGesture::Nod);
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
        let regions = skin.head_regions(&body);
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
                        b.bones
                            .iter()
                            .zip(b.weights)
                            .any(|(&i, w)| w != 0 && (i == 4 || usize::from(i) >= facial::START))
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
                    if *surface == HumanSurface::Hair {
                        contact = Some(points[0]);
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 500);
        let p = contact.unwrap();
        assert!(!regions.clear(&clip, |(lo, hi)| p.cmpge(lo).all() && p.cmple(hi).all()));
    }
}
