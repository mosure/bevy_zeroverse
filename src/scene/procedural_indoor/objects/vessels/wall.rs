//! A radial inset alone leaves a thin membrane where the wall flares out.
//! Maintain separation measured perpendicular to the inclined faces.
use super::*;

const CLEARANCE: f32 = 0.00115;

pub(super) struct Shell {
    pub profile: Vec<(f32, f32)>,
    inverse_sq: f32,
}

impl Shell {
    /// The inside wall is the final descending run, right up to the floor.
    /// Even at its narrowest station a stem bundle must clear every facet.
    pub fn bore_radius(&self) -> f32 {
        let (rim, _) = self
            .profile
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
            .unwrap();
        self.profile[rim..self.profile.len() - 1]
            .iter()
            .map(|v| v.0)
            .fold(f32::INFINITY, f32::min)
            / self.inverse_sq.sqrt()
    }
}

impl Section {
    pub(super) fn shell(&self, height: f32, p: &VesselProgram, ring: &RevolvedOutline) -> Shell {
        let outer = self.outside(height);
        let mut profile = Vec::with_capacity(2 * outer.len() + 6);
        let foot = outer[0].0;
        profile.push((0., p.foot_recess_m));
        if p.foot_recess_m > 0. {
            profile.extend([(foot * 0.68, p.foot_recess_m), (foot * 0.78, 0.)]);
        }
        profile.extend_from_slice(&outer);

        // A ring radius is a scale, not a distance. Account for the most
        // oblique edge of the actual polygon, including ribs and oval ends.
        let mut corners = ring.meridians().map(|(p, _, _)| p);
        let mut a = corners.next().unwrap();
        let mut inverse_sq = 1_f32;
        for b in corners {
            if a != b {
                let area = a.perp_dot(b);
                inverse_sq = inverse_sq.max(a.distance_squared(b) / (area * area));
            }
            a = b;
        }

        // On a strip with radial slope k, normal separation is the radial
        // offset divided by sqrt(1 / apothem² + k²). Extend each bound to
        // both ends of adjacent strips within reach of the same corner.
        let mut offset = [self.wall_m; section::MAX_RINGS];
        for (i, edge) in outer.windows(2).enumerate() {
            let [(r0, y0), (r1, y1)] = [edge[0], edge[1]];
            let slope = (r1 - r0) / (y1 - y0);
            let needed = CLEARANCE * (inverse_sq + slope * slope).sqrt();
            if needed <= self.wall_m {
                continue;
            }
            let mut first = i;
            let mut last = i + 1;
            while first > 0 && outer[first].1 > y0 - CLEARANCE {
                first -= 1;
            }
            while last + 1 < outer.len() && outer[last].1 < y1 + CLEARANCE {
                last += 1;
            }
            for d in &mut offset[first..=last] {
                *d = d.max(needed);
            }
        }
        // Keep the bore open on undersized or unusually steep custom products.
        for (&(r, _), inset) in outer.iter().zip(&mut offset) {
            *inset = inset.min(0.55 * r);
        }
        let last = outer.len() - 1;
        let (mouth, wall_top) = outer[last];
        rolled_lip(&mut profile, mouth, offset[last], wall_top, self.lip_m);
        for i in (1..last).rev() {
            let (radius, y) = outer[i];
            profile.push((radius - offset[i], y));
        }
        profile.push((0., self.floor_m));
        Shell {
            profile,
            inverse_sq,
        }
    }
}
