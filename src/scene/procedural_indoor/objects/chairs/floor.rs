//! Floor hardware shared by the chair builder and seated leg reach solver.
//! Distances returned to the solver are positive toward the front (-Z).
use super::*;

pub(super) struct Star {
    pub reach: f32,
    pub casters: Option<casters::CasterSet>,
    foot_radius: f32,
    count: u32,
    phase: f32,
}

impl Star {
    /// Retain the wheel stream at the same position for individual truck yaw.
    pub(super) fn fit(
        o: &IndoorObject,
        p: &ChairProgram,
        stock: Option<underframe::Underframe>,
    ) -> (Self, impl Rng + use<>) {
        let mut wheels = stream(o.seed, u64::from_le_bytes(*b"CastorAx"));
        let casters = p.casters.then(|| casters::CasterSet::sample(&mut wheels));
        let span = o.size.x.min(o.size.z);
        let radius = span * p.base_radius_fraction;
        let sweep = match stock.map(|s| s.support) {
            Some(underframe::Support::Leveler { glide, .. }) => Some(glide.radius_m),
            _ => casters.as_ref().map(|set| set.sweep_radius()),
        };
        (
            Self {
                reach: sweep.map_or(radius, |r| radius.min(span * 0.5 - r - 0.001)),
                casters,
                foot_radius: sweep.unwrap_or(0.025),
                count: p.spoke_count,
                phase: stream(o.seed, 6433).random_range(0.0..TAU),
            },
            wheels,
        )
    }

    pub(super) fn directions(&self) -> impl Iterator<Item = Vec3> + '_ {
        (0..self.count).map(|i| {
            let angle = self.phase + i as f32 * TAU / self.count as f32;
            Vec3::new(angle.sin(), 0., angle.cos())
        })
    }
}

/// The forward boundary of a round support expanded by the back of
/// the shoe, intersected at the foot's own lateral station.
fn front(x: f32, centre: Vec2, radius: f32) -> f32 {
    let r2 = radius * radius - (x - centre.x).powi(2);
    if r2 >= 0. {
        centre.y + r2.sqrt()
    } else {
        0.
    }
}

/// Solve each heel independently. A pair of shoes can tuck into the
/// spaces between spokes. Using a single disk would lose that variation.
/// No meshes or scene intersection queries are needed.
pub(crate) fn heel_limits(
    chair: &IndoorObject,
    version: u32,
    half_stance: f32,
    heel: f32,
) -> [f32; 2] {
    if chair.variant == ENSEMBLE_CHAIR {
        let seat = TeachingSeat::sample_at(chair, version);
        return [seat.front_bend().map_or(0., |(foot, radius)| {
            front(half_stance.min(foot.x), foot, heel + radius)
        }); 2];
    }
    let p = parameters_at(chair, version);
    let stock = p.underframe(chair, version);
    // Worktop and elbow fits may narrow a stance to 18 cm. Include
    // that lateral sweep once, before trying different desk contacts.
    let inner = half_stance.min(0.09);
    let mut limits = [0.0_f32; 2];
    match p.base_style {
        0..=2 => {
            let (star, _) = Star::fit(chair, &p, stock);
            for radial in star.directions() {
                let unit = Vec2::new(radial.x, -radial.z);
                if unit.y <= 0. {
                    continue;
                }
                let foot = unit * star.reach;
                // The tapered casting is widest near the hub. Expand
                // the whole blade conservatively by its shoulder stock.
                let blade = if p.base_style == 2 { 0.036 } else { 0.021 };
                let r = heel + blade;
                let normal = Vec2::new(-unit.y, unit.x) * unit.x.signum();
                for (limit, side) in limits.iter_mut().zip([-1., 1.]) {
                    let x = side * (side * foot.x).clamp(inner, half_stance);
                    *limit = limit.max(front(x, foot, heel + star.foot_radius.max(blade)));
                    // Front edge of the horizontal capsule along the spoke.
                    // Its outer end cap was handled by the foot above.
                    if unit.x.abs() > 1e-5 {
                        let x = if unit.x * side > 0. {
                            half_stance
                        } else {
                            inner
                        } * side;
                        let t = (x - r * normal.x) / unit.x;
                        if (0.0..star.reach).contains(&t) {
                            *limit = limit.max(t * unit.y + r * normal.y);
                        }
                    }
                }
            }
        }
        3 => {
            let disc = chair.size.x.min(chair.size.z) * p.base_radius_fraction;
            limits.fill(front(inner, Vec2::ZERO, disc + heel));
        }
        _ => {
            let pan = Vec2::new(p.pan_width(chair), pan_depth(chair, p.seat_depth_fraction));
            let support = if let Some(rail) = p.runner_stock(chair, version) {
                Some((
                    pan * Vec2::new(
                        rail.side_span_fraction,
                        rail.floor_front_fraction.max(rail.mount_front_fraction),
                    ),
                    rail.width_m,
                ))
            } else {
                stock.and_then(|s| s.support.front_foot(&p, pan))
            };
            if let Some((foot, stock)) = support {
                limits.fill(front(foot.x.clamp(inner, half_stance), foot, heel + stock));
            }
        }
    }
    limits
}
