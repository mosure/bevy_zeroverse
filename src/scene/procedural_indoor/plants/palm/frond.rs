//! The two fingers beside a notch use the same edge through its split point.
//! Blade-local UVs keep one material vein on each folded finger.
use super::{crown::FanPalm, *};
use crate::scene::procedural_indoor::geometry::Geometry;

pub(super) struct Frond {
    fingers: usize,
    taper_from_notch: bool,
    pub(super) span: f32,
    roll: f32,
    edge_taper: f32,
    skew: f32,
    pleat: f32,
    sag: f32,
    web: f32,
    pub(super) surface: Surface,
    seed: u64,
}

#[derive(Clone, Copy)]
struct Rib {
    axis: Vec3,
    sag: f32,
    split: f32,
}

impl Rib {
    fn at(self, t: f32) -> Vec3 {
        self.axis * t - Vec3::Y * (self.sag * t * t * t)
    }
}

impl Frond {
    pub(super) fn sample(crown: &FanPalm, youth: f32, rng: &mut impl Rng) -> Self {
        Self {
            taper_from_notch: crown.taper_from_notch,
            fingers: crown.mature_finger_count - (2. * youth).round() as usize
                + rng.random_range(0..=2),
            span: crown.mature_half_span_radians * (1. - youth * rng.random_range(0.16..0.43)),
            roll: rng.random_range(-0.17..0.17),
            edge_taper: rng.random_range(0.18..0.43),
            skew: rng.random_range(-0.08..0.08),
            pleat: rng.random_range(0.021..0.041) + 0.012 * youth,
            sag: rng.random_range(0.13..0.29) * (1. - 0.72 * youth),
            web: rng.random_range(0.49..0.66) + youth * 0.10,
            surface: {
                let leaf_youth = youth + (rng.random::<f64>() as f32 - 0.5) * 0.08;
                if crown
                    .pale_from_youth
                    .is_some_and(|start| leaf_youth >= start)
                {
                    Surface::LeafLight
                } else {
                    Surface::Leaf
                }
            },
            seed: rng.random(),
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, joint: Vec3, dir: Vec3, pitch: f32, radius: f32) {
        self.append(
            a.part(self.surface, "other_prop"),
            joint,
            dir,
            pitch,
            radius,
            None,
        );
    }

    pub(super) fn append(
        &self,
        mesh: &mut Geometry,
        joint: Vec3,
        dir: Vec3,
        pitch: f32,
        radius: f32,
        veins: Option<venation::Fan>,
    ) {
        let mut rng = stream(self.seed, 83923);
        let (sin, cos) = pitch.sin_cos();
        let forward = dir * cos + Vec3::Y * sin;
        let lateral = dir.cross(Vec3::Y);
        let (sin, cos) = self.roll.sin_cos();
        let side = lateral * cos + lateral.cross(forward) * sin;
        let normal = side.cross(forward);
        let ray = |u: f32| {
            let (sin, cos) = (u * self.span).sin_cos();
            (forward * cos + side * sin) * (radius * (1. - self.edge_taper * u * u + self.skew * u))
        };
        let boundary = |u: f32, split: f32| Rib {
            axis: ray(u),
            sag: radius * self.sag * (1. - 0.28 * u * u),
            split,
        };

        let start = mesh.uvs.len();
        let mut left_u = -1.;
        let mut left = boundary(left_u, self.web);
        for index in 1..=self.fingers {
            // Jitter the internal boundaries within their angular station so widths
            // vary without crossings. The first and last margins retain the full span.
            let station = if index == self.fingers {
                index as f32
            } else {
                index as f32 + rng.random_range(-0.22..0.22)
            };
            let right_u = 2. * station / self.fingers as f32 - 1.;
            let right = boundary(right_u, self.web + rng.random_range(-0.09..0.09));
            let u = left_u.lerp(right_u, rng.random_range(0.43..0.57));
            let mid = Rib {
                axis: ray(u) * rng.random_range(0.96..1.035) + normal * (self.pleat * radius),
                sag: radius * self.sag * rng.random_range(0.84..1.15),
                split: (left.split + right.split) * 0.5,
            };
            finger(mesh, joint, left, mid, right, self.taper_from_notch);
            left = right;
            left_u = right_u;
        }
        if let Some(veins) = veins {
            veins.pleats(self.seed, &mut mesh.uvs[start..]);
        }
    }
}

/// Center the pleat between the two actual split edges. Limit its rise by the
/// width perpendicular to the finger, including on the narrow outer fingers.
fn pleated_section(left: Vec3, mid: Vec3, right: Vec3, tip: Vec3) -> ([Vec3; 3], Vec3) {
    let center = (left + right) * 0.5;
    let across = (right - left).cross((tip - center).normalize_or_zero());
    let normal = across.normalize_or_zero();
    let limit = 0.22 * across.length();
    let height = (mid - center).dot(normal).clamp(-limit, limit);
    ([left, center + normal * height, right], normal)
}

fn tapered_rows(left: Rib, mid: Rib, right: Rib) -> [[Vec3; 3]; 4] {
    let tip = mid.at(1.);
    let (base, _) = pleated_section(left.at(0.24), mid.at(0.24), right.at(0.24), tip);
    let mid_split = mid.at(mid.split);
    let (notch, normal) =
        pleated_section(left.at(left.split), mid_split, right.at(right.split), tip);
    // Both halves narrow to the same tip. Bending perpendicular to this
    // triangle preserves the ordering of the margins even on a deeply cut fan.
    let length = tip.distance(notch[1]);
    let distal = |u: f32| {
        let bend = mid.at(mid.split.lerp(1., u)) - mid_split.lerp(tip, u);
        let limit = 0.08 * length * (4. * u * (1. - u));
        let camber = normal * bend.dot(normal).clamp(-limit, limit);
        notch.map(|start| start.lerp(tip, u) + camber)
    };
    [base, notch, distal(0.5), distal(0.82)]
}

fn finger(
    mesh: &mut Geometry,
    joint: Vec3,
    left: Rib,
    mid: Rib,
    right: Rib,
    taper_from_notch: bool,
) {
    let mut positions = [joint; 14];
    let mut uvs = [[0.5, 0.]; 14];
    let tapered = taper_from_notch.then(|| tapered_rows(left, mid, right));
    for (column, (rib, lateral)) in [(left, -0.5), (mid, 0.), (right, 0.5)]
        .into_iter()
        .enumerate()
    {
        let rows = [
            (0.24, 0.),
            (rib.split, 0.),
            (
                rib.split.lerp(1., 0.50),
                if taper_from_notch { 0.5 } else { 0.22 },
            ),
            (
                rib.split.lerp(1., 0.82),
                if taper_from_notch { 0.82 } else { 0.61 },
            ),
        ];
        for (row, (t, closure)) in rows.into_iter().enumerate() {
            let i = 1 + row * 3 + column;
            positions[i] = joint
                + tapered.as_ref().map_or_else(
                    || rib.at(t).lerp(mid.at(t), closure),
                    |sections| sections[row][column],
                );
            uvs[i] = [0.5 + lateral * (1. - closure), t];
        }
    }
    positions[13] += mid.at(1.);
    uvs[13] = [0.5, 1.];
    leaf::append_strip::<_, 48>(mesh, positions, uvs);
}
