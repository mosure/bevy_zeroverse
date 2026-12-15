//! Eye spacing and soft tissue fitted around the wearer's actual eyeballs.
use super::{lobe, smooth, stream};
use bevy::prelude::*;
use burn_human::AnnyBody;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Spacing is the change in the full distance between eye centres. A positive
/// tilt raises the outer corner of each eye. Fullness projects the skin above
/// and below the mobile eyelid margins towards the front of the face.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OrbitForm {
    pub spacing_offset_m: f32,
    pub outer_corner_tilt_rad: f32,
    pub tilt_asymmetry_rad: f32,
    pub upper_fullness_m: f32,
    pub lower_fullness_m: f32,
}

impl OrbitForm {
    pub(super) fn sample(seed: u64) -> Self {
        let mut rng = stream(seed, u64::from_le_bytes(*b"OrbitFit"));
        let mut centred = || rng.random::<f32>() - rng.random::<f32>();
        Self {
            spacing_offset_m: 0.0064 * centred(),
            outer_corner_tilt_rad: 0.135 * centred(),
            tilt_asymmetry_rad: 0.022 * centred(),
            upper_fullness_m: 0.0034 * rng.random::<f32>(),
            lower_fullness_m: 0.0026 * rng.random::<f32>(),
        }
    }

    pub(super) fn valid(self) -> bool {
        self.spacing_offset_m.abs() <= 0.0064
            && self.outer_corner_tilt_rad.abs() <= 0.135
            && self.tilt_asymmetry_rad.abs() <= 0.022
            && (0.0..=0.0034).contains(&self.upper_fullness_m)
            && (0.0..=0.0026).contains(&self.lower_fullness_m)
    }

    pub(in crate::scene::procedural_indoor::humans) fn fit(
        self,
        body: &AnnyBody,
        points: &mut [Vec3],
        eyes: [Vec3; 2],
        dominant: &[usize],
    ) -> [Vec3; 2] {
        let scale = (eyes[0].distance(eyes[1]) / 0.064).clamp(0.65, 1.55);
        let vertices = orbit_vertices(body, dominant);
        std::array::from_fn(|side| {
            let eye = eyes[side];
            let outward = (eye.x - eyes[1 - side].x).signum();
            let spacing = outward * 0.5 * self.spacing_offset_m * scale;
            let angle = outward * self.outer_corner_tilt_rad + self.tilt_asymmetry_rad;
            let (sin, cos) = angle.sin_cos();
            // Translate the globe rigidly. Counter-rotating iris UVs or scaling
            // the eyeball here would change the sampled fixation or iris size.
            for &i in &vertices[side].globe {
                points[i].x += spacing;
            }
            for &i in &vertices[side].skin {
                let p = &mut points[i];
                let d = *p - eye;
                let q = d / scale;
                let front = smooth((0.015 - q.z) / 0.018);
                let weight = front
                    * smooth((0.030 - q.x.abs()) / 0.012)
                    * smooth((0.026 - q.y.abs()) / 0.017);
                // Rotate the mobile margins and their canthi together around
                // the optical centre. Fade into the nose, cheek and brow.
                p.x += weight * (spacing + (cos - 1.) * d.x - sin * d.y);
                p.y += weight * (sin * d.x + (cos - 1.) * d.y);
                let fullness = self.upper_fullness_m * lobe(q.y, 0.012, 0.007)
                    + self.lower_fullness_m * lobe(q.y, -0.013, 0.007);
                p.z -= scale * front * lobe(q.x, 0., 0.022) * fullness;
            }
            eye + Vec3::X * spacing
        })
    }
}

#[derive(Default)]
struct OrbitVertices {
    globe: Vec<usize>,
    skin: Vec<usize>,
}

fn orbit_vertices(body: &AnnyBody, dominant: &[usize]) -> &'static [OrbitVertices; 2] {
    static MAP: OnceLock<[OrbitVertices; 2]> = OnceLock::new();
    MAP.get_or_init(|| {
        let data = &body.metadata().static_data;
        let labels = body.bone_hierarchy().0;
        let bones = ["eye.L", "eye.R"].map(|name| labels.iter().position(|s| s == name).unwrap());
        let to_bevy = |p: &[f64; 3]| Vec3::new(-p[0] as f32, p[2] as f32, p[1] as f32);
        let eyes = bones.map(|i| to_bevy(&data.template_bone_heads.data.as_chunks::<3>().0[i]));
        let mut globe = vec![None; dominant.len()];
        for q in body.faces_quads().data.as_chunks::<4>().0 {
            if let Some(side) = bones.iter().position(|&b| dominant[q[0] as usize] == b) {
                for &i in q {
                    globe[i as usize] = Some(side);
                }
            }
        }
        let mut groups: [OrbitVertices; 2] = Default::default();
        for (i, p) in data
            .template_vertices
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            if let Some(side) = globe[i] {
                groups[side].globe.push(i);
                continue;
            }
            let p = to_bevy(p);
            let side = usize::from(p.distance_squared(eyes[1]) < p.distance_squared(eyes[0]));
            let d = p - eyes[side];
            // A generous shortlist on the neutral mesh. All deformation weights
            // are evaluated on the individual fitted face after expression.
            if d.x.abs() < 0.050 && d.y.abs() < 0.046 && d.z < 0.040 {
                groups[side].skin.push(i);
            }
        }
        groups
    })
}
