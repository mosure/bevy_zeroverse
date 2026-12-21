use super::*;

/// A hand hanging outside the seat can swing through a thigh while
/// *rising* in world space. The ordinary lap lift cannot detect that.
/// The seated take keeps both legs fixed in actor space, including when
/// the chair itself rolls. Fit the clearance once for each low, outboard
/// hand and reuse the sleeve, wrist and finger samples from the shirt test.
#[derive(Clone, Copy)]
pub(super) struct SideSeam {
    outward: Vec3,
    sign: f32,
    planes: Vec4,
}

impl SideSeam {
    pub(super) fn beside_leg(body: &HumanAssembly, side: usize) -> bool {
        let j = &body.local_joints;
        let k = 4 * side;
        let hip = j[13 + k];
        let length = hip.distance(j[14 + k]);
        let sign = [-1., 1.][side];
        let wrist = j[7 + k];
        let palm = j[8 + k];
        // Measure in units of thigh length, including short sitters and
        // wide armrests. A hand on top of the lap uses the lap lift.
        (wrist.y.min(palm.y) - hip.y) <= 0.42 * length
            && (sign * (wrist.x - hip.x)).max(sign * (palm.x - hip.x)) >= 0.25 * length
    }
    pub(super) fn fit(body: &HumanAssembly, hand: &[Probe], side: usize) -> Option<Self> {
        if hand.is_empty() || !Self::beside_leg(body, side) {
            return None;
        }
        let skin = body.activity_skin.as_ref()?;
        let hip = 13 + side * 4;
        let thigh = body.local_joints[hip + 1] - body.local_joints[hip];
        let sign = [-1., 1.][side];
        let outward = sign * Vec3::new(-thigh.z, 0., thigh.x).normalize_or(Vec3::X);
        let mut seam = Self {
            outward,
            sign,
            planes: Vec4::splat(f32::NEG_INFINITY),
        };
        for surface in [
            HumanSurface::Trousers,
            HumanSurface::Skin,
            HumanSurface::Seam,
        ] {
            let Some(part) = body.parts.get(&surface) else {
                continue;
            };
            for (&p, &i) in part.positions.iter().zip(&skin.parts[&surface]) {
                let bone = skin.palette[i as usize].bones[0];
                if matches!(bone, 13 | 14 | 17 | 18) {
                    seam.planes = seam.planes.max(seam.project(Vec3::from(p)));
                }
            }
        }
        if !seam.planes.is_finite() {
            return None;
        }
        // Allow a hand to pass from the side to above the thigh. An
        // existing close fit should not block motion away from the leg.
        let rest = hand
            .iter()
            .fold(Vec4::splat(f32::INFINITY), |a, v| a.min(seam.project(v.p)));
        let margin = (rest - seam.planes).max_element().min(0.004);
        seam.planes += Vec4::splat(margin - 0.0001);
        Some(seam)
    }

    fn project(self, p: Vec3) -> Vec4 {
        let outside = p.dot(self.outward);
        Vec4::new(
            p.x * self.sign,
            outside,
            p.y,
            (p.y + outside) * std::f32::consts::FRAC_1_SQRT_2,
        )
    }

    pub(super) fn clear_axes(self, p: Vec3) -> u32 {
        self.project(p).cmpge(self.planes).bitmask()
    }
}
