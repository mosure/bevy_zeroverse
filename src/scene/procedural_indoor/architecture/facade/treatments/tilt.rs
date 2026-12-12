//! A wand or motor rotates a bank of blades together. Adjacent windows can use
//! linked controls, neighboring adjustments, or substantially different angles.
use super::*;

pub(super) const MAX_SPREAD: f32 = 2.25;

pub(super) fn spread(seed: u64) -> f32 {
    let mut r = stream(seed, u64::from_le_bytes(*b"TiltBank"));
    if r.random_bool(0.31) {
        0.
    } else {
        r.random_range(0.22..MAX_SPREAD)
    }
}

impl Facade {
    /// Signed tilt control in radians at this opening. A modern fitted blind
    /// holds this angle while its lift or traverse changes. Archived banks keep
    /// their recorded control and original deployment mechanism.
    pub fn shade_tilt_at(&self, o: &WindowOpening) -> f32 {
        let Some(p) = &self.treatment else {
            return self.shade_tilt;
        };
        let Some(spread) = p.tilt_spread_rad else {
            return self.shade_tilt;
        };
        let (inner, outer) = match self.shade {
            Shade::Vertical if p.vertical.is_some() => {
                (VerticalStock::MIN_TILT, VerticalStock::MAX_TILT)
            }
            Shade::Venetian if p.slats.is_some() => (0., 1.2),
            _ => return self.shade_tilt,
        };
        let base = self
            .shade_tilt
            .abs()
            .clamp(inner, outer)
            .copysign(self.shade_tilt);
        if spread == 0. || self.openings.len() <= 1 {
            return base;
        }
        let mut r = stream(installation_seed(p, o), u64::from_le_bytes(*b"TiltWand"));
        // Reflect at the stops to avoid piling probability onto the limiting
        // angle. Vertical vanes need a small signed clearance when stacked.
        let limit = outer - inner;
        let x = (base.abs() - inner).copysign(base) + r.random_range(-spread..spread);
        let reflected = if x > limit {
            2. * limit - x
        } else if x < -limit {
            -2. * limit - x
        } else {
            x
        };
        (reflected.abs() + inner).copysign(reflected)
    }
}

impl ShadeProgram {
    pub(super) fn venetian_angle(&self, setting: f32, draw: f32) -> f32 {
        if self.slats.is_some() && self.tilt_spread_rad.is_some() {
            setting
        } else {
            setting * draw.sqrt()
        }
    }
}
