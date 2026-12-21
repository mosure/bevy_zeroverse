//! Transfer the fitted Anny weights once. A palette shares deformation matrices
//! between coincident seams, garments and all the vertices with the same weights.
use super::*;
use std::collections::HashMap;
use std::sync::OnceLock;
mod nearest;
mod regions;
/// Rigid shoe vertices follow the nearer fitted ankle on the lateral axis.
pub(super) fn shoe_side(point: Vec3, ankles: [Vec3; 2]) -> usize {
    usize::from((point.x - ankles[0].x).abs() >= (point.x - ankles[1].x).abs())
}

pub(crate) type Bounds = (Vec3, Vec3);
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Binding {
    pub bones: [u8; 4],
    weights: [u8; 4],
}
impl Binding {
    /// Interpolate the influences of a cut edge or a projected cloth feature
    /// in its source triangle, before nearby limbs can become ambiguous.
    pub(in crate::scene::procedural_indoor::humans) fn blend<const N: usize>(
        corners: [(Self, f32); N],
    ) -> Self {
        let first = corners.iter().find(|(_, w)| *w > 0.).unwrap().0;
        if corners.iter().all(|&(b, w)| w <= 0. || b == first) {
            return first;
        }
        Self::from_weights(corners.into_iter().flat_map(|(b, t)| {
            b.bones
                .into_iter()
                .zip(b.weights)
                .map(move |(i, w)| (i, w as f32 * t))
        }))
    }
    /// The grooming pipeline emits one byte per vertex for the torso influence.
    fn hair(weight: u8) -> Self {
        static GROOM: OnceLock<[Binding; 256]> = OnceLock::new();
        GROOM.get_or_init(|| {
            std::array::from_fn(|w| {
                let t = w as f32 / 255.;
                Binding::from_weights([(4, 1. - t), (2, t)].into_iter())
            })
        })[usize::from(weight)]
    }
    pub(in crate::scene::procedural_indoor::humans) fn with_lid_freedom(
        self,
        bend: f32,
        side: usize,
    ) -> Self {
        if bend == 1. {
            return self;
        }
        Self::from_weights(
            self.bones
                .into_iter()
                .zip(self.weights)
                .flat_map(|(bone, w)| {
                    let movable = if facial::lid_bone(bone, side) {
                        bend
                    } else {
                        1.
                    };
                    [
                        (bone, f32::from(w) * movable),
                        (4, f32::from(w) * (1. - movable)),
                    ]
                }),
        )
    }
    pub(in crate::scene::procedural_indoor::humans) fn rigid(b: u8) -> Self {
        Self {
            bones: [b, 0, 0, 0],
            weights: [255, 0, 0, 0],
        }
    }
    fn from_weights(list: impl Iterator<Item = (u8, f32)>) -> Self {
        let mut sums = [0.; digits::SKIN_BONES];
        let mut last = 0;
        for (b, w) in list {
            sums[b as usize] += w;
            last = last.max(b as usize);
        }
        let mut ids = [0; 4];
        let mut raw = [0.; 4];
        for (b, &w) in sums[..=last].iter().enumerate() {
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
    pub fn first_moving_bone(self, active: &[bool; digits::SKIN_BONES]) -> Option<usize> {
        self.bones
            .into_iter()
            .zip(self.weights)
            .find_map(|(i, w)| (w > 0 && active[i as usize]).then_some(i as usize))
    }
    pub fn matrix(self, frame: &pose::Frame) -> Mat4 {
        let base = frame.skin_bone(self.bones[0] as usize);
        let mut m = base;
        for i in 1..4 {
            if self.weights[i] != 0 {
                m += (frame.skin_bone(self.bones[i] as usize) - base)
                    * (self.weights[i] as f32 / 255.);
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
// A fitted sleeve can have hundreds of different weight combinations on the
// same two or three bones. During a hold they all repeat their previous matrix.
// Compute one change mask per bone per 64 keys, including returns to identity.
type Changes = [u64; digits::SKIN_BONES];

fn key_changes(clip: &Clip) -> Vec<Changes> {
    let mut previous = [Mat4::IDENTITY; digits::SKIN_BONES];
    clip.0
        .chunks(64)
        .map(|chunk| {
            let mut mask = [0; digits::SKIN_BONES];
            for (key, frame) in chunk.iter().enumerate() {
                for (bone, last) in previous.iter_mut().enumerate() {
                    let matrix = frame.skin_bone(bone);
                    if matrix != *last {
                        mask[bone] |= 1 << key;
                        *last = matrix;
                    }
                }
            }
            mask
        })
        .collect()
}

/// A box around every bound vertex at both ends contains the entire linear
/// pose interpolation. Also include stationary vertices for the carrier sweep.
impl Skin {
    pub(crate) fn envelopes(
        &self,
        clip: &Clip,
        rig: Option<&facial::Rig>,
    ) -> (Bounds, [Bounds; 21]) {
        self.envelopes_impl::<true>(clip, rig)
    }

    pub(super) fn envelopes_impl<const SKIP_HOLDS: bool>(
        &self,
        clip: &Clip,
        rig: Option<&facial::Rig>,
    ) -> (Bounds, [Bounds; 21]) {
        let changes = SKIP_HOLDS.then(|| key_changes(clip));
        let mut all = extent();
        let mut moving = [extent(); 21];
        let mut active = clip.moving_bones();
        if rig.is_some() {
            active[facial::START..].fill(true);
        }
        let mut face = [extent(); facial::COUNT + 1];
        for (&b, &(lo, hi)) in self.palette.iter().zip(&self.bounds) {
            all.0 = all.0.min(lo);
            all.1 = all.1.max(hi);
            let Some(bone) = b.first_moving_bone(&active) else {
                continue;
            };
            // Every face blend lies in the convex hull of its contributing
            // bones. Group skin, pigment and brow vertices before visiting keys.
            let facial = b
                .bones
                .iter()
                .zip(b.weights)
                .any(|(&i, w)| w != 0 && usize::from(i) >= facial::START);
            if facial
                && b.bones
                    .iter()
                    .zip(b.weights)
                    .all(|(&i, w)| w == 0 || i == 4 || usize::from(i) >= facial::START)
            {
                for (&i, w) in b.bones.iter().zip(b.weights) {
                    if w > 0 {
                        let group = if i == 4 {
                            facial::COUNT
                        } else {
                            usize::from(i) - facial::START
                        };
                        face[group].0 = face[group].0.min(lo);
                        face[group].1 = face[group].1.max(hi);
                    }
                }
                continue;
            }
            let center = (lo + hi) * 0.5;
            let half = (hi - lo) * 0.5;
            let mut bb = (lo, hi);
            let mut changed = false;
            let mut include = |f: &pose::Frame| {
                let m = b.matrix(f);
                if m == Mat4::IDENTITY {
                    return;
                }
                changed = true;
                let c = m.transform_point3(center);
                let d = m.x_axis.truncate().abs() * half.x
                    + m.y_axis.truncate().abs() * half.y
                    + m.z_axis.truncate().abs() * half.z;
                bb.0 = bb.0.min(c - d);
                bb.1 = bb.1.max(c + d);
            };
            if let Some(changes) = &changes {
                let indices = b.bones.map(usize::from);
                for (block, mask) in changes.iter().enumerate() {
                    let mut keys = mask[indices[0]];
                    for j in 1..4 {
                        if b.weights[j] != 0 {
                            keys |= mask[indices[j]];
                        }
                    }
                    while keys != 0 {
                        let key = keys.trailing_zeros() as usize;
                        include(&clip.0[block * 64 + key]);
                        keys &= keys - 1;
                    }
                }
            } else {
                clip.0.iter().for_each(include);
            }
            // Mixed neck/body influences still use the exact body sweep.
            // Their additional facial displacement is a convex combination.
            if let Some(rig) = rig.filter(|_| facial) {
                let padding = b
                    .bones
                    .iter()
                    .zip(b.weights)
                    .filter_map(|(&i, w)| {
                        let index = usize::from(i).checked_sub(facial::START)?;
                        Some(rig.travel(index, (lo, hi)) * (w as f32 / 255.))
                    })
                    .sum::<f32>();
                bb.0 -= Vec3::splat(padding);
                bb.1 += Vec3::splat(padding);
                changed = true;
            }
            all.0 = all.0.min(bb.0);
            all.1 = all.1.max(bb.1);
            if changed {
                let v = &mut moving[digits::body_bone(bone)];
                v.0 = v.0.min(bb.0);
                v.1 = v.1.max(bb.1);
            }
        }
        if let Some(rig) = rig {
            // Collapse the independently moving face into one conservative
            // head-local box. Sweep that box once over the short body cycle.
            for i in 0..facial::COUNT {
                let bounds = face[i];
                if bounds.0.is_finite() {
                    let pad = Vec3::splat(rig.travel(i, bounds));
                    face[facial::COUNT].0 = face[facial::COUNT].0.min(bounds.0 - pad);
                    face[facial::COUNT].1 = face[facial::COUNT].1.max(bounds.1 + pad);
                    face[i] = extent();
                }
            }
        }
        for (i, (lo, hi)) in face
            .into_iter()
            .enumerate()
            .filter(|(_, b)| b.0.is_finite())
        {
            let bone = if i == facial::COUNT {
                4
            } else {
                facial::START + i
            };
            let (center, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
            for frame in &clip.0 {
                let m = frame.skin_bone(bone);
                let c = m.transform_point3(center);
                let d = m.x_axis.truncate().abs() * half.x
                    + m.y_axis.truncate().abs() * half.y
                    + m.z_axis.truncate().abs() * half.z;
                moving[4].0 = moving[4].0.min(c - d);
                moving[4].1 = moving[4].1.max(c + d);
            }
        }
        all.0 = all.0.min(moving[4].0);
        all.1 = all.1.max(moving[4].1);
        (all, moving)
    }
}
pub fn bone_map(names: &[String], parents: &[i64], fingers: bool, face: bool) -> Vec<u8> {
    let mut ids = vec![0; names.len()];
    for (i, n) in names.iter().enumerate() {
        let side = usize::from(n.ends_with(".R")) * 4;
        // Anny numbers the spine upwards from spine05 at the pelvis.
        // Breasts, clavicles and scapulae inherit their rib-cage transform.
        ids[i] = if matches!(n.as_str(), "spine04" | "spine03") {
            1
        } else if matches!(n.as_str(), "spine02" | "spine01") {
            2
        } else if n == "neck01" {
            3
        } else if n.starts_with("neck")
            || n == "head"
            || (face && matches!(n.as_str(), "eye.L" | "eye.R"))
        {
            4
        } else if let Some(id) = face.then(|| facial::source_bone(n)).flatten() {
            id
        } else if n.starts_with("upperarm") {
            (5 + side) as u8
        } else if n.starts_with("lowerarm") {
            (6 + side) as u8
        } else if n.starts_with("wrist") {
            (7 + side) as u8
        } else if let Some(id) = fingers.then(|| digits::source_bone(n)).flatten() {
            id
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
pub(in crate::scene::procedural_indoor::humans) type FittedSurfaces =
    BTreeMap<HumanSurface, Vec<Option<Binding>>>;

// Hair and garment triangles return to the same influences after short
// runs of other vertices. Cache only a palette index. A collision (or the
// initial zero) must match every bone and weight before it can be used.
const CACHE_BITS: u32 = 9;
struct Palette {
    ids: HashMap<Binding, u16>,
    recent: [u16; 1 << CACHE_BITS],
}

impl Default for Palette {
    fn default() -> Self {
        Self {
            ids: HashMap::new(),
            recent: [0; 1 << CACHE_BITS],
        }
    }
}

impl Palette {
    #[inline]
    fn slot(b: Binding) -> usize {
        let key = u32::from_le_bytes(b.bones) ^ u32::from_le_bytes(b.weights).rotate_left(13);
        (key.wrapping_mul(0x9e37_79b9) >> (32 - CACHE_BITS)) as usize
    }

    #[inline]
    fn intern(&mut self, b: Binding, skin: &mut Skin) -> u16 {
        let slot = Self::slot(b);
        let id = self.recent[slot];
        if skin.palette.get(usize::from(id)) == Some(&b) {
            return id;
        }
        let id = self.lookup(b, skin);
        self.recent[slot] = id;
        id
    }

    #[inline]
    fn lookup(&mut self, b: Binding, skin: &mut Skin) -> u16 {
        *self.ids.entry(b).or_insert_with(|| {
            let id = u16::try_from(skin.palette.len()).expect("Anny palette exceeds index range");
            skin.palette.push(b);
            skin.bounds.push(extent());
            id
        })
    }
}

pub fn bind(
    mesh: &HumanAssembly,
    posed: &[Vec3],
    clothed: &[Vec3],
    sources: &[Binding],
    fitted: &FittedSurfaces,
) -> Skin {
    debug_assert_eq!(sources.len(), posed.len());
    #[cfg(test)]
    nearest::tests::check_fixture_if_requested(mesh, posed, clothed);
    let mut vertices = None;
    let feet = [mesh.local_joints[15], mesh.local_joints[19]];
    let mut skin = Skin::default();
    let mut palette = Palette::default();
    for (&surface, g) in &mesh.parts {
        let attached = fitted.get(&surface).map(Vec::as_slice).unwrap_or_default();
        let mut ids = Vec::with_capacity(g.positions.len());
        for (vertex, &p) in g.positions.iter().enumerate() {
            let p = Vec3::from_array(p);
            let b = match surface {
                // The top edge of a knit cuff shares the shin's exact skin
                // weights. Soles, laces and ordinary shoes remain rigid.
                HumanSurface::ShoeDetail if let Some(Some(edge)) = attached.get(vertex) => *edge,
                HumanSurface::Shoes | HumanSurface::Sole | HumanSurface::ShoeDetail => {
                    Binding::rigid(15 + 4 * shoe_side(p, feet) as u8)
                }
                HumanSurface::Hair => Binding::hair(
                    mesh.groom_binding
                        .torso_weights
                        .get(vertex)
                        .copied()
                        .unwrap_or(0),
                ),
                HumanSurface::Brow | HumanSurface::Lip | HumanSurface::FacialHair
                    if mesh.facial_rig.is_some() =>
                {
                    attached
                        .get(vertex)
                        .copied()
                        .flatten()
                        .unwrap_or_else(|| Binding::rigid(4))
                }
                HumanSurface::Eye
                | HumanSurface::Iris
                | HumanSurface::Lip
                | HumanSurface::Brow
                | HumanSurface::Eyewear
                | HumanSurface::Lens
                | HumanSurface::FacialHair => Binding::rigid(4),
                _ => attached.get(vertex).copied().flatten().unwrap_or_else(|| {
                    let vertices =
                        vertices.get_or_insert_with(|| nearest::Vertices::new(posed, clothed));
                    sources[vertices.index(p)]
                }),
            };
            let id = palette.intern(b, &mut skin);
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

impl Skin {
    /// Each blended vertex is a convex combination of its bone images. Bound
    /// each influencing bone once, independently of skin resolution and number
    /// of distinct weight tuples. Linear key interpolation stays inside the
    /// union of the endpoint boxes, including clothing, hair and accessories.
    pub(crate) fn pose_sweeps<'a>(
        &self,
        clip: &'a Clip,
        world_from_rest: Option<Mat4>,
    ) -> impl Iterator<Item = Bounds> + 'a {
        let mut bones = [extent(); digits::SKIN_BONES];
        let active = clip.moving_bones();
        for (&b, &(lo, hi)) in self.palette.iter().zip(&self.bounds) {
            if b.first_moving_bone(&active).is_none() {
                continue;
            }
            for (&i, w) in b.bones.iter().zip(b.weights) {
                if w > 0 {
                    let bb = &mut bones[i as usize];
                    bb.0 = bb.0.min(lo);
                    bb.1 = bb.1.max(hi);
                }
            }
        }
        let occupied: Vec<_> = bones
            .iter()
            .enumerate()
            .filter(|(_, b)| b.0.is_finite())
            .map(|(i, &(lo, hi))| (i, (lo + hi) * 0.5, (hi - lo) * 0.5))
            .collect();
        let at = move |f: &super::pose::Frame| {
            let mut bb = extent();
            for &(i, center, half) in &occupied {
                let m = f.skin_bone(i);
                include_box(
                    &mut bb,
                    world_from_rest.map_or(m, |tf| tf * m),
                    center,
                    half,
                );
            }
            bb
        };
        swept_blocks(&clip.0, at)
    }
}

const SWEEP_INTERVALS: usize = 5;

impl Skin {
    /// A blended sleeve can stay clear even when the separate images of its
    /// bone bounds hit furniture. Refine only a disputed block, with the same
    /// linear skin matrices and interpolation endpoints that playback uses.
    pub(crate) fn blended_sweep(&self, clip: &Clip, block: usize) -> Bounds {
        let start = block * SWEEP_INTERVALS;
        let end = (start + SWEEP_INTERVALS + 1).min(clip.0.len());
        let mut result = extent();
        for (&b, &(lo, hi)) in self.palette.iter().zip(&self.bounds) {
            let center = (lo + hi) * 0.5;
            let half = (hi - lo) * 0.5;
            for f in &clip.0[start..end] {
                include_box(&mut result, b.matrix(f), center, half);
            }
        }
        result
    }

    /// A walk can be diagonal in the rest frame as well as in the room.
    /// Fit both boxes directly to the same skin, before the union over time.
    /// A sparse subset can rule out a fit early, but can never admit one.
    pub(crate) fn fit_walk_sweep(
        &self,
        clip: &Clip,
        block: usize,
        world_from_rest: Mat4,
        mut fits: impl FnMut(Bounds, Bounds) -> Option<Bounds>,
    ) -> Option<Bounds> {
        let start = block * SWEEP_INTERVALS;
        let keys = &clip.0[start..(start + SWEEP_INTERVALS + 1).min(clip.0.len())];
        let mut local = extent();
        let mut world = extent();
        // Bindings are stored in mesh order. Distribute the early test across
        // surfaces so an obstruction near either end of the body can stop us.
        const STRIDE: usize = 24;
        let include = |i: usize, local: &mut Bounds, world: &mut Bounds| {
            let (lo, hi) = self.bounds[i];
            let center = (lo + hi) * 0.5;
            let half = (hi - lo) * 0.5;
            for f in keys {
                let m = self.palette[i].matrix(f);
                include_box(local, m, center, half);
                include_box(world, world_from_rest * m, center, half);
            }
        };
        for i in (0..self.palette.len()).step_by(STRIDE) {
            include(i, &mut local, &mut world);
        }
        fits(local, world)?;
        for start in (0..self.palette.len()).step_by(STRIDE) {
            for i in start + 1..(start + STRIDE).min(self.palette.len()) {
                include(i, &mut local, &mut world);
            }
        }
        fits(local, world)
    }
}

fn include_box(result: &mut Bounds, m: Mat4, center: Vec3, half: Vec3) {
    let c = m.transform_point3(center);
    let d = m.x_axis.truncate().abs() * half.x
        + m.y_axis.truncate().abs() * half.y
        + m.z_axis.truncate().abs() * half.z;
    *result = (result.0.min(c - d), result.1.max(c + d));
}

/// Short blocks share their boundary pose. A rejection stops the iterator
/// before transforming any later poses.
fn swept_blocks<'a, T>(
    frames: &'a [T],
    mut at: impl FnMut(&T) -> Bounds + 'a,
) -> impl Iterator<Item = Bounds> + 'a {
    let mut boundary = at(&frames[0]);
    frames[1..].chunks(SWEEP_INTERVALS).map(move |frames| {
        let mut bb = boundary;
        for f in frames {
            boundary = at(f);
            bb = (bb.0.min(boundary.0), bb.1.max(boundary.1));
        }
        bb
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn palette_reuse_checks_every_weight_and_preserves_first_seen_order() {
        let mut palette = Palette::default();
        let mut skin = Skin::default();
        let mut reference = HashMap::new();
        let mut misses = 0;
        for i in (0..255u8).chain((0..255u8).rev()) {
            let b = Binding {
                bones: [4, 7, 0, 0],
                weights: [i, 255 - i, 0, 0],
            };
            for b in [b, b, Binding::rigid(4), b, b] {
                let id = *reference.entry(b).or_insert_with(|| {
                    misses += 1;
                    misses - 1
                });
                assert_eq!(id, palette.intern(b, &mut skin));
                assert!(skin.palette[usize::from(id)] == b);
            }
        }
        assert_eq!(skin.palette.len(), reference.len());
        assert_eq!(skin.bounds.len(), reference.len());
    }

    #[test]
    #[ignore = "interleaved CPU timing of exact palette index reconstruction"]
    fn paired_fitted_palette_replay() {
        use crate::scene::procedural_indoor::{humans::body, layout::IndoorLayout};
        use std::{hint::black_box, time::Instant};
        let mut room =
            IndoorManifest::generate_with_humans(93006, IndoorLayout::Conference, 0.65, 0, 1.)
                .unwrap();
        fast::select(
            &mut room,
            &crate::human_motion::HumanMotionConfig {
                engine: crate::human_motion::HumanMotionEngine::Procedural,
                fraction: 1.,
                locomotion_fraction: 0.,
                max_actors: 16,
                ..default()
            },
        );
        let mut times: [Vec<f64>; 2] = default();
        let (mut adjacent, mut hits, mut vertices) = (0, 0, 0);
        for a in room.supported_activities.iter().take(6) {
            let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
            let fitted = body::build_for_scene(&room, h).activity_skin.unwrap();
            let source: Vec<_> = fitted
                .parts
                .values()
                .flatten()
                .map(|&i| fitted.palette[i as usize])
                .collect();
            adjacent += source.windows(2).filter(|b| b[0] == b[1]).count();
            let mut slots = [None; 1 << CACHE_BITS];
            for &b in &source {
                hits += usize::from(slots[Palette::slot(b)].replace(b) == Some(b));
            }
            vertices += source.len();
            for trial in 0..6 {
                for path in [trial % 2, 1 - trial % 2] {
                    let mut palette = Palette::default();
                    let mut skin = Skin::default();
                    let start = Instant::now();
                    let ids: Vec<_> = if path == 0 {
                        let mut last = None;
                        source
                            .iter()
                            .map(|&b| {
                                if let Some((prev, id)) = last {
                                    if b == prev {
                                        return id;
                                    }
                                }
                                let id = palette.lookup(b, &mut skin);
                                last = Some((b, id));
                                id
                            })
                            .collect()
                    } else {
                        source
                            .iter()
                            .map(|&b| palette.intern(b, &mut skin))
                            .collect()
                    };
                    black_box(&ids);
                    times[path].push(start.elapsed().as_secs_f64() * 1e3);
                    assert!(fitted.parts.values().flatten().eq(&ids));
                    assert!(skin.palette == fitted.palette);
                }
            }
        }
        assert!(vertices > 0);
        eprintln!(
            "SKIN_PALETTE vertices={vertices} adjacent={adjacent} hits={hits} time_ms={:?}",
            times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            })
        );
    }

    #[test]
    fn held_skin_keys_keep_bounds_for_blended_joints_and_return_to_rest() {
        let mut skin = Skin::default();
        for (bones, weights) in [
            ([6, 7, 0, 0], [130, 125, 0, 0]),
            ([4, 7, 21, 31], [91, 78, 52, 34]),
            ([21, 22, 0, 0], [165, 90, 0, 0]),
        ] {
            skin.palette.push(Binding { bones, weights });
            skin.bounds
                .push((Vec3::new(-0.4, 0.5, -0.3), Vec3::new(0.1, 1.2, 0.3)));
        }
        let mut clip = Clip(Vec::new());
        for i in 0..180 {
            let mut frame = pose::Frame {
                bones: [Mat4::IDENTITY; 21],
                joints: [Vec3::ZERO; 21],
                head: Quat::IDENTITY,
                face: None,
                fingers: default(),
            };
            if (32..101).contains(&i) {
                frame.bones[7] = Mat4::from_rotation_y(-0.56);
            }
            if (63..=64).contains(&i) {
                frame.bones[6] = Mat4::from_translation(Vec3::X * 1.2);
            }
            if (64..=129).contains(&i) {
                frame.fingers[0] =
                    Some(Box::new([Mat4::from_rotation_z(0.35); digits::HAND_BONES]));
            }
            clip.0.push(frame);
            if [2, 63, 64, 65, 100, 127, 128, 129, 130, 179].contains(&i) {
                assert_eq!(
                    skin.envelopes(&clip, None),
                    skin.envelopes_impl::<false>(&clip, None)
                );
            }
        }
    }

    #[test]
    fn a_blended_sleeve_stays_in_the_refined_bound_throughout_a_sweep() {
        let skin = Skin {
            palette: vec![Binding::from_weights([(2, 0.5), (5, 0.5)].into_iter())],
            bounds: vec![(Vec3::splat(-0.04), Vec3::splat(0.04))],
            ..Default::default()
        };
        let clip = Clip(
            (0..12)
                .map(|i| {
                    let shift = Vec3::X * (0.60 + 0.02 * i as f32);
                    let mut bones = [Mat4::IDENTITY; 21];
                    bones[2] = Mat4::from_translation(shift);
                    bones[5] = Mat4::from_translation(-shift);
                    super::super::pose::Frame {
                        face: None,
                        fingers: Default::default(),
                        bones,
                        joints: [Vec3::ZERO; 21],
                        head: Quat::IDENTITY,
                    }
                })
                .collect(),
        );
        for (block, wide) in skin.pose_sweeps(&clip, None).enumerate() {
            let (lo, hi) = skin.blended_sweep(&clip, block);
            assert!(wide.1.x > 0.60 && hi.x < 0.05 && lo.x > -0.05);
            for f in &clip.0[block * SWEEP_INTERVALS
                ..=(block * SWEEP_INTERVALS + SWEEP_INTERVALS).min(clip.0.len() - 1)]
            {
                for p in [skin.bounds[0].0, Vec3::ZERO, skin.bounds[0].1] {
                    let v = skin.palette[0].matrix(f).transform_point3(p);
                    assert!(lo.cmple(v).all() && hi.cmpge(v).all());
                }
            }
        }
    }
    #[test]
    fn lazy_sweep_covers_the_same_ordered_boxes_and_stops_at_first_rejection() {
        for count in [40, 160, 1200] {
            let frames: Vec<_> = (0..count)
                .map(|i| {
                    let i = i as f32;
                    let center = Vec3::new(i.sin(), (i * 0.7).cos(), i * 0.016);
                    (center - Vec3::splat(0.05), center + Vec3::splat(0.15))
                })
                .collect();
            let calls = Cell::new(0);
            let sweeps = || {
                swept_blocks(&frames, |f| {
                    calls.set(calls.get() + 1);
                    *f
                })
            };
            assert!(sweeps().next().is_some());
            assert_eq!(calls.get(), 6);
            calls.set(0);
            let expected: Vec<_> = (0..count - 1)
                .step_by(5)
                .map(|i| {
                    frames[i..=(i + 5).min(count - 1)]
                        .iter()
                        .fold(extent(), |b, f| (b.0.min(f.0), b.1.max(f.1)))
                })
                .collect();
            assert_eq!(sweeps().collect::<Vec<_>>(), expected);
            assert_eq!(calls.get(), count);
        }
    }
}
