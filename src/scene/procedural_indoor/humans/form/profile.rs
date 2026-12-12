//! Local shape on the neutral Anny nose and pinnae, carried by the wearer's own skin.
use super::{lobe, smooth, stream};
mod topology;
use bevy::prelude::*;
use burn_human::AnnyBody;
use rand::Rng;
use serde::{Deserialize, Serialize};
use topology::{weights, Weights};

/// Signed offsets in reference adult metres. The nostril depth is additional
/// inward travel along each fitted opening's own axis. A positive ear flare
/// moves the helix away from the skull, a positive lobe drop lengthens the ear.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeadProfile {
    pub bridge_relief_m: f32,
    pub tip_lift_m: f32,
    pub nostril_depth_m: f32,
    pub ear_flare_m: f32,
    pub earlobe_drop_m: f32,
    pub ear_asymmetry_m: f32,
}

impl HeadProfile {
    pub(super) fn sample(seed: u64) -> Self {
        let mut nose = stream(seed, u64::from_le_bytes(*b"NoseProf"));
        let mut ear = stream(seed, u64::from_le_bytes(*b"PinnaFit"));
        let mut nasal_offset = || nose.random::<f32>() - nose.random::<f32>();
        let mut ear_offset = || ear.random::<f32>() - ear.random::<f32>();
        Self {
            bridge_relief_m: 0.0046 * nasal_offset(),
            tip_lift_m: 0.0042 * nasal_offset(),
            nostril_depth_m: nose.random_range(0.0025..=0.0056),
            ear_flare_m: 0.0065 * ear_offset(),
            earlobe_drop_m: 0.006 * ear_offset(),
            ear_asymmetry_m: 0.0015 * ear_offset(),
        }
    }

    pub(super) fn valid(self) -> bool {
        self.bridge_relief_m.abs() <= 0.0046
            && self.tip_lift_m.abs() <= 0.0042
            && (0.0025..=0.0056).contains(&self.nostril_depth_m)
            && self.ear_flare_m.abs() <= 0.0065
            && self.earlobe_drop_m.abs() <= 0.006
            && self.ear_asymmetry_m.abs() <= 0.0015
    }

    pub(in crate::scene::procedural_indoor::humans) fn fit(
        self,
        body: &AnnyBody,
        points: &mut [Vec3],
        eyes: [Vec3; 2],
    ) -> NasalLining {
        let scale = (eyes[0].distance(eyes[1]) / 0.064).clamp(0.65, 1.55);
        let map = weights(body);
        for &(i, w) in &map.nose {
            points[i].z -= scale * self.bridge_relief_m * w.x;
            points[i].y += scale * self.tip_lift_m * w.y;
        }
        // Rim landmarks on the fitted skin. Both normals point into their
        // respective vestibules after lateral width, bridge and tip fitting.
        let mut depth_over_radius_sq = [0.; 2];
        for (side, ids) in [[303, 322, 333], [7052, 7079, 7068]]
            .into_iter()
            .enumerate()
        {
            let [a, b, c] = ids.map(|i| points[i]);
            let inward = (c - a).cross(b - a).normalize_or_zero();
            let cavity = &map.vestibules[side];
            let (depth, opening_area) =
                cavity.depth_and_area(points, inward, scale * self.nostril_depth_m);
            let travel = inward * depth;
            for &(i, w) in &cavity.vertices {
                points[i] += travel * w;
            }
            let rim = cavity.rim.iter().map(|&i| points[i]).sum::<Vec3>() / cavity.rim.len() as f32;
            let recess = (points[[395, 7139][side]] - rim).dot(inward).max(0.);
            depth_over_radius_sq[side] =
                recess * recess * std::f32::consts::PI / opening_area.max(1e-9);
        }
        for (side, ids) in [[870, 5423, 5716], [7559, 12006, 12297]]
            .into_iter()
            .enumerate()
        {
            let [root, rim, lobe_tip] = ids.map(|i| points[i]);
            let sign = if side == 0 { 1. } else { -1. };
            // Measure the actual pinna. A tight cartilage fold can put vertices
            // much closer together than they were on the neutral template.
            let spans = Vec3::new((rim.x - root.x) * sign, root.y - lobe_tip.y, rim.z - root.z)
                .max(Vec3::splat(0.005 * scale));
            let axes = Vec3::new(sign, -1., 1.) / spans;
            for &i in &map.ears[side] {
                let q = (points[i] - root) * axes;
                let free = smooth((q.x + 0.36) / 0.76)
                    * smooth(q.z / 0.35)
                    * smooth((1.35 - q.z) / 0.40)
                    * smooth((q.y + 0.35) / 0.27)
                    * smooth((1.35 - q.y) / 0.32);
                let flare = free * smooth((q.x + 0.15) / 1.10) * smooth((1. - q.y) / 0.52);
                let lobule = free * lobe(q.y, 0.88, 0.47) * lobe(q.z, 0.63, 0.55);
                points[i].x += scale * (sign * self.ear_flare_m + self.ear_asymmetry_m) * flare;
                points[i].y -= scale * self.earlobe_drop_m * lobule;
            }
        }
        NasalLining {
            map,
            depth_over_radius_sq,
        }
    }
}

pub(in crate::scene::procedural_indoor::humans) struct NasalLining {
    map: &'static Weights,
    depth_over_radius_sq: [f32; 2],
}

impl NasalLining {
    /// Ordered by source face so assembly can consume this sparse list in one pass.
    pub(in crate::scene::procedural_indoor::humans) fn faces(
        self,
    ) -> impl Iterator<Item = (usize, [f32; 4])> {
        self.map
            .vestibules
            .iter()
            .zip(self.depth_over_radius_sq)
            .flat_map(|(v, ratio)| {
                v.faces.iter().map(move |&(face, weights)| {
                    // Diffuse visibility through a circular opening of equal projected
                    // area at axial distance h is r²/(r²+h²). At the rim it is one.
                    (face, weights.map(|w| (1. + w * w * ratio).recip()))
                })
            })
    }
}
