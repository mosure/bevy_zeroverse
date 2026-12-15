//! Fit opaque combed sections to the visible crown, forehead and upper spectacle rim.
use super::{cut::smooth, groom::Groom, FringeLay, Geometry};
use crate::scene::procedural_indoor::{
    humans::{face::projection::Patch, HumanAssembly, HumanSurface},
    layout::stream,
};
use bevy::prelude::*;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FringeHem {
    /// Higher fullness leaves fewer separations at the edge of the fringe.
    pub fullness: f32,
    /// Fraction of a section carried into its longer tips.
    pub end_width: f32,
    /// Difference in reach between the middle and sides, in forehead heights.
    pub arch: f32,
    /// Relief above the forehead in rest-space metres.
    pub loft_m: f32,
}

impl FringeHem {
    pub(super) fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"FrngHem1"));
        Self {
            fullness: r.random_range(0.78..0.992),
            end_width: r.random_range(0.26..0.88),
            arch: r.random_range(-0.15..0.18),
            loft_m: r.random_range(0.0012..0.0038),
        }
    }

    pub(super) fn valid(self) -> bool {
        (0.75..=1.).contains(&self.fullness)
            && (0.2..=0.95).contains(&self.end_width)
            && (-0.2..=0.2).contains(&self.arch)
            && (0.001..=0.004).contains(&self.loft_m)
    }
}

#[derive(Clone, Copy)]
pub(in super::super) struct ForeheadLandmarks {
    centre_x: f32,
    half_width: f32,
    minimum_y: f32,
}

impl ForeheadLandmarks {
    pub(in super::super) fn new(eyes: [Vec3; 2], mesh: &HumanAssembly, head: Mat4) -> Self {
        let inverse = head.inverse();
        let brow = [
            HumanSurface::Brow,
            HumanSurface::Eyewear,
            HumanSurface::Lens,
        ]
        .iter()
        .filter_map(|part| mesh.parts.get(part))
        .flat_map(|g| &g.positions)
        .map(|&p| inverse.transform_point3(Vec3::from_array(p)).y)
        .fold(eyes[0].y.max(eyes[1].y) + 0.013, f32::max);
        Self {
            centre_x: (eyes[0].x + eyes[1].x) * 0.5,
            half_width: (eyes[0].x - eyes[1].x).abs() * 0.95,
            minimum_y: brow + 0.0018,
        }
    }
}

mod ends;

const LANES: usize = 21;
const ROWS: usize = 9;
const COLS: usize = 5;
const SHEET: usize = ROWS * COLS;

/// Sample the attachment once per column in head space. The same
/// normals follow the head through all expressions and poses.
pub(super) struct Roots(Vec<[Vec3; COLS]>);

impl Roots {
    pub(super) fn shade(&self, normals: &mut [[f32; 3]], rotation: Quat) {
        for (panel, roots) in normals
            .as_chunks_mut::<{ 2 * SHEET }>()
            .0
            .iter_mut()
            .zip(&self.0)
        {
            // Blend only the outside of the lock. Keep its closed edge,
            // underside and tips independent of the scalp.
            for (row, strength) in panel
                .as_chunks_mut::<COLS>()
                .0
                .iter_mut()
                .zip([0.70, 0.87, 0.72, 0.30])
            {
                for (n, &root) in row.iter_mut().zip(roots) {
                    let old = Vec3::from(*n);
                    let tangent = rotation * root;
                    let w = strength * smooth((old.dot(tangent) - 0.05) * 2.);
                    *n = old.lerp(tangent, w).normalize_or(old).to_array();
                }
            }
        }
    }
}

pub(super) struct Forehead {
    skin: Patch,
    crown: Patch,
    centre_x: f32,
    half_width: f32,
    brow: f32,
    edge: [f32; LANES],
}

impl Forehead {
    pub(super) fn fit(
        groom: &Groom,
        landmarks: ForeheadLandmarks,
        project_face: impl FnOnce(&mut Patch),
        crown: impl Iterator<Item = [Vec3; 3]>,
    ) -> Option<Self> {
        let half_width = landmarks.half_width.min(groom.size.x * 0.355);
        let brow = landmarks.minimum_y;
        let top = groom.centre.y + groom.size.y * 0.5;
        if top - brow < 0.012 || half_width < 0.01 {
            return None;
        }
        let bounds = Rect::from_corners(
            Vec2::new(landmarks.centre_x - half_width, brow),
            Vec2::new(landmarks.centre_x + half_width, top),
        );
        let index = |patch: &mut Patch, tri: [Vec3; 3]| {
            if tri.iter().any(|p| p.z < groom.centre.z) {
                patch.insert(tri);
            }
        };
        let mut face = Self {
            skin: Patch::new(bounds),
            crown: Patch::new(bounds),
            centre_x: landmarks.centre_x,
            half_width,
            brow,
            edge: [brow; LANES],
        };
        project_face(&mut face.skin);
        crown.for_each(|t| index(&mut face.crown, t));

        // A narrow or recessed temple may end before the outermost proposed
        // lane. Refit the span once in that case, preserving symmetric coverage.
        for width in [half_width, half_width * 0.79] {
            face.half_width = width;
            let mut valid = true;
            for i in 0..LANES {
                let x = face.x(2. * i as f32 / (LANES - 1) as f32 - 1.);
                let Some(edge) = face.hairline(x, top, groom) else {
                    valid = false;
                    break;
                };
                face.edge[i] = edge;
            }
            if valid {
                return Some(face);
            }
        }
        None
    }

    fn x(&self, lane: f32) -> f32 {
        self.centre_x + self.half_width * lane
    }

    fn hairline(&self, x: f32, top: f32, groom: &Groom) -> Option<f32> {
        let covered = |y| {
            let xy = Vec2::new(x, y);
            let skin = self.skin.front(xy).map(|(z, _)| xy.extend(z));
            if self
                .crown
                .front(xy)
                .is_some_and(|(z, _)| skin.is_none_or(|p| z < p.z - 0.00005))
            {
                return true;
            }
            // A part can expose skin all the way to the vertex of the head.
            // Continue the cut's own hairline through that narrow opening;
            // the skin still supplies its actual depth there.
            skin.is_some_and(|p| groom.hairline_field(p) >= 0.0015)
        };
        let mut below = self.brow;
        for i in 1..=20 {
            let mut above = self.brow.lerp(top, i as f32 / 20.);
            if covered(above) {
                for _ in 0..5 {
                    let mid = (above + below) * 0.5;
                    if covered(mid) {
                        above = mid;
                    } else {
                        below = mid;
                    }
                }
                return Some(above);
            }
            below = above;
        }
        None
    }

    fn edge_y(&self, lane: f32) -> f32 {
        let u = (lane * 0.5 + 0.5).clamp(0., 1.) * (LANES - 1) as f32;
        let i = (u as usize).min(LANES - 2);
        self.edge[i].lerp(self.edge[i + 1], u - i as f32)
    }

    fn front(&self, xy: Vec2) -> Option<Vec3> {
        let skin = self.skin.front(xy);
        let crown = self.crown.front(xy);
        let z = match (skin, crown) {
            (Some((a, _)), Some((b, _))) => a.min(b),
            (Some((z, _)), _) | (_, Some((z, _))) => z,
            _ => return None,
        };
        Some(xy.extend(z))
    }

    pub(super) fn roots(&self, locks: &[[f32; 3]]) -> Roots {
        Roots(
            locks
                .as_chunks::<{ 2 * SHEET }>()
                .0
                .iter()
                .map(|panel| {
                    std::array::from_fn(|col| {
                        let xy = Vec3::from(panel[COLS + col]).xy();
                        self.crown
                            .front(xy)
                            .or_else(|| self.skin.front(xy))
                            .map_or(Vec3::ZERO, |(_, n)| n)
                    })
                })
                .collect(),
        )
    }

    pub(super) fn append(&self, groom: &Groom, hem: FringeHem, g: &mut Geometry) {
        let n = usize::from(groom.program.fringe_groups.unwrap_or(9).clamp(5, 12));
        let lay = groom.program.fringe_lay.unwrap_or(FringeLay {
            sweep: 0.,
            opening: 0.,
        });
        let mut r = stream(groom.seed, u64::from_le_bytes(*b"FrngEnds"));
        let mut ends = groom
            .program
            .root_fade_m
            .map(|_| stream(groom.seed, u64::from_le_bytes(*b"FrngTips")));
        let part = (groom.part * 0.60).clamp(-0.55, 0.55);
        let split = (((part + 1.) * 0.5 * n as f32).round() as usize).clamp(1, n - 1);
        let mut left = Boundary::outside(-1.);
        let mut locks = Vec::with_capacity(if ends.is_some() { n } else { 0 });
        let mut allowed = [1_f32; 2];
        for i in 0..n {
            let right = if i + 1 == n {
                Boundary::outside(1.)
            } else {
                let lane = -1. + 2. * (i as f32 + 1. + r.random_range(-0.22..0.22)) / n as f32;
                Boundary::sample(lane, hem, i + 1 == split && lay.opening > 0., &mut r)
            };
            let section = Section {
                edges: [left, right],
                bank: if i < split { -1. } else { 1. },
                slope: r.random_range(-0.9..0.9),
                length: r.random_range(-0.6..0.6),
                bend: r.random_range(-0.09..0.09),
                ends: ends.as_mut().map(|rng| ends::Tips::sample(hem, rng)),
            };
            let mut comb = self.comb(groom, hem, lay, &section);
            let sides = section.edges.map(|edge| edge.open_row);
            if let Some(tips) = section.ends {
                // Only a real part can separate the two banks. All other
                // neighbours must agree on their common edge, even on a bend.
                let bank = usize::from(i >= split && lay.opening > 0.);
                let limit = tips.shape(self.brow, &mut comb);
                allowed[bank] = allowed[bank].min(limit);
                locks.push((comb, sides, tips, bank));
            } else {
                self.project(groom, &comb, sides, None, g);
            }
            left = right;
        }
        for (mut comb, sides, tips, bank) in locks {
            if allowed[bank] < 1. {
                for v in &mut comb {
                    v.xy.x = v.straight.lerp(v.xy.x, allowed[bank]);
                }
            }
            self.project(groom, &comb, sides, Some(&tips), g);
        }
    }

    fn comb(&self, groom: &Groom, hem: FringeHem, lay: FringeLay, s: &Section) -> [Strand; SHEET] {
        let graduation = groom.program.fringe_graduation.unwrap_or(0.2);
        // These controls are in head widths. Compress the outer bank smoothly
        // at the temple without reversing the order of neighbouring locks.
        let widths = groom.size.x / self.half_width;
        let shift = (lay.sweep * widths).clamp(-0.78, 0.78);
        let opening = (lay.opening * widths).min(0.55);
        let tip_lane = |lane: f32| {
            let swept = (lane + shift) / (1. + shift * lane);
            swept.lerp(s.bank, opening)
        };
        let mut comb = [Strand::default(); SHEET];
        let [left, right] = s.edges;
        let span = right.lane - left.lane;
        for col in 0..COLS {
            let u = col as f32 / (COLS - 1) as f32;
            let q = 2. * u - 1.;
            // Use identical endpoints on adjacent sections. Only the two sides of
            // an actual part or cut notch separate. The roots form a single mass.
            let root_lane = if col == COLS - 1 {
                right.lane
            } else {
                left.lane.lerp(right.lane, u)
            };
            let interior = 1. - q * q;
            let longer_tip = if groom.program.root_fade_m.is_some() {
                // Even a fine section has only five sampled columns. An
                // inner plateau used to merge the central three into a
                // rectangular step. Vary the tip profile and bias its
                // longest strands into the sweep. The two ends still
                // exactly match the neighbouring lock.
                let taper = interior * (1. + 0.56 * s.slope * q);
                taper.lerp(taper * taper, 1. - hem.end_width)
            } else {
                smooth((1. - q.abs()) / (1. - hem.end_width))
            };
            let hem_offset = if col == COLS - 1 {
                right.length
            } else {
                left.length.lerp(right.length, u)
            };
            let outer = root_lane.abs();
            let reach = (0.18
                + 0.81 * groom.program.bangs
                + hem.arch * outer * outer
                + lay.sweep * root_lane * 0.46
                - lay.opening * 1.55 * (1. - outer)
                + graduation
                    * (hem_offset
                        + longer_tip * (0.28 + 0.36 * s.length)
                        + 0.25 * s.slope * q * interior))
                .clamp(0.14, 0.97);
            let end_y = self.edge_y(tip_lane(root_lane)).lerp(self.brow, reach);
            let edge = self.edge_y(root_lane);
            let root_y = edge + (0.23 * (edge - self.brow)).clamp(0.005, 0.016);
            // A swept strand can reach a higher hairline at the temple.
            // Keep a short descending lock even on the narrowest foreheads.
            let end_y = if s.ends.is_some() {
                end_y.min(root_y - 0.0045)
            } else {
                end_y
            };
            for row in 0..ROWS {
                if row == ROWS - 2 && s.ends.is_some() {
                    continue;
                }
                let t = row as f32 / (ROWS - 1) as f32;
                let inset = span * ((1. - u) * left.trim(t) - u * right.trim(t));
                let lane = root_lane + inset;
                let lane = lane.lerp(tip_lane(lane), smooth(t))
                    + s.bend
                        * span
                        * interior
                        * (1. - lane.abs())
                        * (t * std::f32::consts::PI).sin();
                let xy = Vec2::new(self.x(lane), root_y.lerp(end_y, t));
                let swell = (std::f32::consts::PI * t).sin() * (0.8 + 0.2 * interior);
                let lift = if s.ends.is_some() {
                    // Part the fibres gradually from the scalp. The first row
                    // stays buried. Ease into the crown tangent before lifting
                    // off, especially for a short lock beside the part.
                    let length = root_y - end_y;
                    let bury = 0.0015_f32.min(0.12 * length);
                    let loft = hem.loft_m.min(0.104 * length);
                    let emerge = smooth((t - 0.055) / 0.34);
                    (0.00085 + loft * swell) * emerge - bury * (1. - smooth(t / 0.25))
                } else {
                    (-0.0028_f32).lerp(0.00095 + hem.loft_m * swell, smooth(t / 0.38))
                };
                comb[row * COLS + col] = Strand {
                    xy,
                    lift,
                    straight: self.x(root_lane),
                };
            }
        }
        comb
    }

    fn project(
        &self,
        groom: &Groom,
        comb: &[Strand; SHEET],
        sides: [usize; 2],
        tips: Option<&ends::Tips>,
        g: &mut Geometry,
    ) {
        let mut points = [Vec3::ZERO; SHEET];
        let mut coords = [Vec2::ZERO; SHEET];
        // Only resolve the final samples against skin and crown. Carry the
        // same metric direction into the ends as the fibres above them.
        for (v, point) in comb.iter().zip(&mut points) {
            let Some(mut p) = self.front(v.xy) else {
                return;
            };
            p.z -= v.lift;
            *point = p;
        }
        let regular = if tips.is_some() { ends::START } else { SHEET };
        for col in 0..COLS {
            let p = points[col];
            let root = groom
                .loose_fibres
                .as_ref()
                .map_or_else(|| groom.sample(p).2, |f| f.crown(p));
            coords[col] = root;
            let mut walked = 0.;
            for i in (COLS + col..regular).step_by(COLS) {
                walked += points[i - COLS].distance(points[i]);
                coords[i] = Vec2::new(root.x, root.y + walked);
            }
        }
        if let Some(tips) = tips {
            tips.continue_fibres(&points, &mut coords);
        }
        #[cfg(test)]
        let start = (g.positions.len(), g.indices.len());
        closed_section(&points, &coords, sides, tips, g);
        #[cfg(test)]
        if tips.is_some() {
            tests::check_winding(g, start, groom.seed);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Strand {
    xy: Vec2,
    lift: f32,
    /// X of this column before combing. Heights stay fixed while fitting.
    straight: f32,
}

#[derive(Clone, Copy)]
struct Boundary {
    lane: f32,
    length: f32,
    /// First row with a free side wall. Joined neighbours share their edge.
    open_row: usize,
    inset: f32,
}
impl Boundary {
    fn outside(lane: f32) -> Self {
        Self {
            lane,
            length: -0.18,
            open_row: 0,
            inset: 0.,
        }
    }
    fn sample(lane: f32, hem: FringeHem, part: bool, r: &mut impl Rng) -> Self {
        let length = r.random_range(-0.49..0.32);
        let (open_row, inset) = if part {
            (0, 0.)
        } else if r.random_bool(f64::from(0.17 + 1.85 * (1. - hem.fullness))) {
            (
                r.random_range(5..=7),
                r.random_range(0.09..0.36) * (1. - hem.end_width),
            )
        } else {
            (ROWS - 1, 0.)
        };
        Self {
            lane,
            length,
            open_row,
            inset,
        }
    }
    fn trim(self, t: f32) -> f32 {
        let start = self.open_row as f32 / (ROWS - 1) as f32;
        self.inset * smooth((t - start) / (1. - start).max(0.01))
    }
}

struct Section {
    edges: [Boundary; 2],
    bank: f32,
    slope: f32,
    length: f32,
    bend: f32,
    ends: Option<ends::Tips>,
}

/// A finite, opaque edge remains visible in profile, with metric fibre UVs
/// shared from the root down each column. There is no transparency sorting.
fn closed_section(
    points: &[Vec3; SHEET],
    coords: &[Vec2; SHEET],
    open_row: [usize; 2],
    tips: Option<&ends::Tips>,
    g: &mut Geometry,
) {
    let base = g.positions.len() as u32;
    let inner = SHEET as u32;
    for back in [false, true] {
        for (j, &point) in points.iter().enumerate() {
            let t = (j / COLS) as f32 / (ROWS - 1) as f32;
            let q = (2. * (j % COLS) as f32 / (COLS - 1) as f32 - 1.).abs();
            let depth = if !back {
                0.
            } else if tips.is_some() && j >= ends::START {
                let u = (j - ends::START) as f32 / (ends::COUNT - 1) as f32;
                0.00032 + 0.00034 * 4. * u * (1. - u)
            } else {
                0.00055 + 0.0016 * (1. - q * q) * (1. - 0.7 * t)
            };
            g.positions.push((point + Vec3::Z * depth).to_array());
            g.normals
                .push(if back { Vec3::Z } else { Vec3::NEG_Z }.to_array());
            g.uvs.push(coords[j].to_array());
        }
    }
    let edge = |indices: &mut Vec<u32>, a, b| {
        indices.extend([b, a, a + inner, b, a + inner, b + inner]);
    };
    let last = if tips.is_some() { ROWS - 3 } else { ROWS - 1 };
    for row in 0..last {
        for col in 0..COLS - 1 {
            let a = base + (row * COLS + col) as u32;
            let b = a + COLS as u32;
            g.indices.extend([a, a + 1, b, b, a + 1, b + 1]);
            g.indices.extend([
                a + inner,
                b + inner,
                a + 1 + inner,
                b + inner,
                b + 1 + inner,
                a + 1 + inner,
            ]);
            if row == 0 {
                edge(&mut g.indices, a, a + 1);
            }
            if col == COLS - 2 && row >= open_row[1] {
                edge(&mut g.indices, a + 1, b + 1);
            }
            if row == ROWS - 2 {
                edge(&mut g.indices, b + 1, b);
            }
            if col == 0 && row >= open_row[0] {
                edge(&mut g.indices, b, a);
            }
        }
    }
    if let Some(tips) = tips {
        tips.join(base, &mut g.indices, open_row, edge);
    }
}

#[cfg(test)]
mod tests;
