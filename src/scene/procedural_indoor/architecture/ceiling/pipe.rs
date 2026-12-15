//! The pipe risers are solid up to the slab. Reserve only those two ends in the
//! plenum so ducts can still cross above the straight section between them.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PipeFinish {
    BareMetal,
    Painted,
    Insulated,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UtilityPipe {
    pub paired: bool,
    /// Outside radius, including the jacket on insulated runs.
    pub radius_m: f32,
    pub finish: PipeFinish,
    pub offset: f32,
}

impl UtilityPipe {
    pub(super) fn sample(r: &mut impl Rng) -> Self {
        Self {
            paired: r.random_bool(0.55),
            radius_m: r.random_range(0.024..0.066),
            finish: [
                PipeFinish::BareMetal,
                PipeFinish::Painted,
                PipeFinish::Insulated,
            ][r.random_range(0..3)],
            offset: r.random_range(-0.8..0.8),
        }
    }
    pub(super) fn valid(self) -> bool {
        (0.02..=0.07).contains(&self.radius_m) && (-0.82..=0.82).contains(&self.offset)
    }
    pub(crate) fn fitted_radius(self, m: &CeilingModule) -> f32 {
        self.radius_m
            .min(m.size.y * 0.29)
            .min(m.size.x.min(m.size.z) * if self.paired { 0.145 } else { 0.27 })
    }
    pub(super) fn end_x(self, m: &CeilingModule) -> f32 {
        0.48 * m.size.x.max(m.size.z) - self.fitted_radius(m) * 1.22
    }
}

impl CeilingModule {
    pub(super) fn pipe_penetrations(&self) -> Option<[(Vec3, Vec3); 2]> {
        let CeilingShape::UtilityPipe(pipe) = self.detail.as_ref()?.shape else {
            return None;
        };
        let along = if self.size.x >= self.size.z {
            Vec3::X
        } else {
            Vec3::Z
        };
        let across = Vec3::ONE - Vec3::Y - along;
        let half =
            along * (pipe.fitted_radius(self) * 1.22) + across * self.size.x.min(self.size.z) * 0.5;
        let (lo, hi) = self.body_bounds();
        Some([-1., 1.].map(|sign| {
            let center = self.center + along * (sign * pipe.end_x(self));
            (
                (center - half).with_y(lo.y),
                (center + half).with_y(hi.y.max(self.support_top_m)),
            )
        }))
    }
}
