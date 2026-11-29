//! Transfer the fitted Anny weights once. A palette shares deformation matrices
//! between coincident seams, garments and all the vertices with the same weights.
use super::*;
use std::collections::HashMap;
pub(crate) type Bounds = (Vec3, Vec3);
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Binding {
    pub bones: [u8; 4],
    weights: [u8; 4],
}
impl Binding {
    fn rigid(b: u8) -> Self {
        Self {
            bones: [b, 0, 0, 0],
            weights: [255, 0, 0, 0],
        }
    }
    fn from_weights(list: impl Iterator<Item = (u8, f32)>) -> Self {
        let mut sums = [0.; 21];
        for (b, w) in list {
            sums[b as usize] += w;
        }
        let mut ids = [0; 4];
        let mut raw = [0.; 4];
        for (b, &w) in sums.iter().enumerate() {
            if w <= raw[3] {
                continue;
            }
            let i = raw.iter().position(|v| *v < w).unwrap();
            raw[i..].rotate_right(1);
            ids[i..].rotate_right(1);
            raw[i] = w;
            ids[i] = b as u8;
        }
        let total = raw.iter().sum::<f32>();
        if total == 0. {
            return Self::rigid(0);
        }
        let mut weights = raw.map(|w| (255. * w / total).floor() as u8);
        weights[0] += (255 - weights.iter().map(|&v| v as usize).sum::<usize>()) as u8;
        Self {
            bones: ids,
            weights,
        }
    }
    pub fn first_moving_bone(self, active: &[bool; 21]) -> Option<usize> {
        self.bones
            .into_iter()
            .zip(self.weights)
            .find_map(|(i, w)| (w > 0 && active[i as usize]).then_some(i as usize))
    }
    pub fn matrix(self, bones: &[Mat4; 21]) -> Mat4 {
        let base = bones[self.bones[0] as usize];
        let mut m = base;
        for i in 1..4 {
            if self.weights[i] != 0 {
                m += (bones[self.bones[i] as usize] - base) * (self.weights[i] as f32 / 255.);
            }
        }
        m
    }
}
#[derive(Clone, Default)]
pub struct Skin {
    pub(crate) palette: Vec<Binding>,
    pub(crate) parts: BTreeMap<HumanSurface, Vec<u16>>,
    bounds: Vec<Bounds>,
}
fn extent() -> Bounds {
    (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY))
}
/// A box around every bound vertex at both ends contains the entire linear
/// pose interpolation. Also include stationary vertices for the carrier sweep.
impl Skin {
    pub(crate) fn envelopes(&self, clip: &Clip) -> (Bounds, [Bounds; 21]) {
        let mut all = extent();
        let mut moving = [extent(); 21];
        let active = clip.moving_bones();
        for (&b, &(lo, hi)) in self.palette.iter().zip(&self.bounds) {
            all.0 = all.0.min(lo);
            all.1 = all.1.max(hi);
            let Some(bone) = b.first_moving_bone(&active) else {
                continue;
            };
            let center = (lo + hi) * 0.5;
            let half = (hi - lo) * 0.5;
            let mut bb = (lo, hi);
            let mut changed = false;
            for f in &clip.0 {
                let m = b.matrix(&f.bones);
                if m == Mat4::IDENTITY {
                    continue;
                }
                changed = true;
                let c = m.transform_point3(center);
                let d = m.x_axis.truncate().abs() * half.x
                    + m.y_axis.truncate().abs() * half.y
                    + m.z_axis.truncate().abs() * half.z;
                bb.0 = bb.0.min(c - d);
                bb.1 = bb.1.max(c + d);
            }
            all.0 = all.0.min(bb.0);
            all.1 = all.1.max(bb.1);
            if changed {
                let v = &mut moving[bone];
                v.0 = v.0.min(bb.0);
                v.1 = v.1.max(bb.1);
            }
        }
        (all, moving)
    }
}
pub fn bone_map(names: &[String], parents: &[i64]) -> Vec<u8> {
    let mut ids = vec![0; names.len()];
    for (i, n) in names.iter().enumerate() {
        let side = usize::from(n.ends_with(".R")) * 4;
        ids[i] = if n.starts_with("neck") || n == "head" {
            4
        } else if n.starts_with("upperarm") {
            (5 + side) as u8
        } else if n.starts_with("lowerarm") {
            (6 + side) as u8
        } else if n.starts_with("wrist") {
            (7 + side) as u8
        } else if n.starts_with("upperleg") {
            (13 + side) as u8
        } else if n.starts_with("lowerleg") {
            (14 + side) as u8
        } else if n.starts_with("foot.") {
            (15 + side) as u8
        } else if parents[i] >= 0 {
            ids[parents[i] as usize]
        } else {
            0
        };
    }
    ids
}
pub fn bind(
    h: &IndoorHuman,
    mesh: &HumanAssembly,
    posed: &[Vec3],
    clothed: &[Vec3],
    weights: impl Fn(usize) -> Binding,
) -> Skin {
    let cell = |p: Vec3| (p * 25.).floor().as_ivec3();
    let key = |p: Vec3| (p * 40000.).round().as_ivec3();
    let mut exact = HashMap::new();
    let mut grid: HashMap<IVec3, Vec<(Vec3, usize)>> = HashMap::new();
    for (i, (&p, &q)) in posed.iter().zip(clothed).enumerate() {
        for x in [p, q] {
            exact.insert(key(x), i);
            grid.entry(cell(x)).or_default().push((x, i));
        }
    }
    let sources: Vec<_> = (0..posed.len()).map(weights).collect();
    let head =
        mesh.local_joints[4] - mesh.local_head_rotation * Vec3::Y * (0.055 * h.stature / 1.75);
    let feet = [mesh.local_joints[15], mesh.local_joints[19]];
    let mut skin = Skin::default();
    let mut palette = HashMap::new();
    for (&surface, g) in &mesh.parts {
        let mut ids = Vec::with_capacity(g.positions.len());
        for &p in &g.positions {
            let p = Vec3::from_array(p);
            let b = match surface {
                HumanSurface::Shoes | HumanSurface::Sole | HumanSurface::ShoeDetail => {
                    Binding::rigid(if (p.x - feet[0].x).abs() < (p.x - feet[1].x).abs() {
                        15
                    } else {
                        19
                    })
                }
                HumanSurface::Hair => {
                    let t = hair::torso_weight(h.hairstyle, head.y - p.y, h.stature);
                    Binding::from_weights([(4, 1. - t), (0, t)].into_iter())
                }
                HumanSurface::Eye
                | HumanSurface::Iris
                | HumanSurface::Lip
                | HumanSurface::Brow
                | HumanSurface::Eyewear
                | HumanSurface::Lens
                | HumanSurface::FacialHair => Binding::rigid(4),
                _ => {
                    let i = *exact.entry(key(p)).or_insert_with(|| {
                        let center = cell(p);
                        let mut best = (f32::INFINITY, 0);
                        for x in -1..=1 {
                            for y in -1..=1 {
                                for z in -1..=1 {
                                    if let Some(v) = grid.get(&(center + IVec3::new(x, y, z))) {
                                        for &(q, i) in v {
                                            let d = p.distance_squared(q);
                                            if d < best.0 {
                                                best = (d, i)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if best.0.is_finite() {
                            best.1
                        } else {
                            posed
                                .iter()
                                .enumerate()
                                .min_by(|(_, a), (_, b)| {
                                    p.distance_squared(**a).total_cmp(&p.distance_squared(**b))
                                })
                                .unwrap()
                                .0
                        }
                    });
                    sources[i]
                }
            };
            let id = *palette.entry(b).or_insert_with(|| {
                let id =
                    u16::try_from(skin.palette.len()).expect("Anny palette exceeds index range");
                skin.palette.push(b);
                skin.bounds.push(extent());
                id
            });
            ids.push(id);
            let bb = &mut skin.bounds[id as usize];
            bb.0 = bb.0.min(p);
            bb.1 = bb.1.max(p);
        }
        skin.parts.insert(surface, ids);
    }
    skin
}
pub fn source(indices: &[i64], weights: &[f64], bones: &[u8]) -> Binding {
    Binding::from_weights(
        indices
            .iter()
            .zip(weights)
            .filter(|&(i, w)| *i >= 0 && *w > 0.)
            .map(|(&i, &w)| (bones[i as usize], w as f32)),
    )
}
