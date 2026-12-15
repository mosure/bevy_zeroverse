use super::*;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "construction", rename_all = "snake_case")]
pub(crate) enum CasterStock {
    OpenTwin {
        shoulder_fraction: f32,
    },
    HoodedTwin {
        half_angle_rad: f32,
    },
    ForkRoller {
        hub_fraction: f32,
        width_fraction: f32,
        fork_finish: Surface,
    },
}

impl ChairProgram {
    pub(crate) fn caster_stock(&self, o: &IndoorObject, version: u32) -> Option<CasterStock> {
        if version < 446
            || !self.casters
            || self.base_style >= 3
            || o.kind != ObjectKind::Chair
            || !matches!(o.variant, 0 | 1 | 5 | 9)
        {
            return None;
        }
        // Purchased sets often match around a table. An individual chair can
        // carry replacement wheels. Steering and fit belong to the individual chair.
        let mut r = stream(o.seed, u64::from_le_bytes(*b"WheelSet"));
        if let Some((finish, table)) = o.finish_seed.zip(o.interaction_target) {
            if r.random_bool(0.76) {
                r = stream(
                    finish,
                    u64::from_le_bytes(*b"WheelLot") ^ (table as u64).rotate_left(17),
                );
            }
        }
        Some(match r.random_range(0..100) {
            0..37 => CasterStock::OpenTwin {
                shoulder_fraction: r.random_range(0.75..0.94),
            },
            37..80 => CasterStock::HoodedTwin {
                half_angle_rad: r.random_range(35.0_f32..54.0).to_radians(),
            },
            _ => CasterStock::ForkRoller {
                hub_fraction: r.random_range(0.50..0.76),
                width_fraction: r.random_range(0.73..0.99),
                fork_finish: if matches!(self.frame_surface, Surface::Chrome | Surface::Metal)
                    && r.random_bool(0.65)
                {
                    self.frame_surface
                } else {
                    Surface::Plastic
                },
            },
        })
    }
}
