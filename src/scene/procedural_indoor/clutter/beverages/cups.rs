//! Measured cup sections shared by the mesh, fitted accessories and dataset export.
use super::*;
use crate::scene::procedural_indoor::materials::{drinkware::Brew, variants};

mod ceramic;
mod handle;
mod jacket;
mod lid;
mod mesh;
#[cfg(test)]
mod tests;
pub(super) use ceramic::{ceramic_profile, stored_lot};
pub(crate) use ceramic::{fit_height, shelf_heading, store, CERAMIC_FIT, PUT_AWAY};
pub(crate) use lid::SipLid;

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Saucer {
    pub center_m: Vec2,
    pub radius_m: f32,
    pub well_radius_m: f32,
    pub seat_y_m: f32,
    pub rim_y_m: f32,
    foot_fraction: f32,
    pub finish_slot: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Sleeve {
    pub low_fraction: f32,
    pub high_fraction: f32,
    pub thickness_m: f32,
    pub printed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cut: Option<jacket::SleeveCut>,
}

#[derive(Debug, serde::Serialize)]
pub(crate) struct CupForm {
    pub center_m: Vec2,
    pub base_y_m: f32,
    pub height_m: f32,
    pub body_radius_m: f32,
    pub wall_m: f32,
    pub lip_m: f32,
    pub heel_m: f32,
    pub floor_m: f32,
    pub yaw_rad: f32,
    /// Only dry, saucer-free storage stock can rest on its rim.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub rim_down: bool,
    pub handle_gauge_m: Option<f32>,
    pub handle_reach_m: f32,
    pub sides: u32,
    pub saucer: Option<Saucer>,
    pub sleeve: Option<Sleeve>,
    pub lid: Option<SipLid>,
    pub brew: Option<Brew>,
}

impl CupForm {
    pub(crate) fn sample(o: &IndoorObject, p: &BeverageProgram) -> Self {
        Self::sample_at(o, p, bevy_zeroverse_capture::GENERATOR_VERSION)
    }

    pub(crate) fn sample_at(o: &IndoorObject, p: &BeverageProgram, version: u32) -> Self {
        let paper = o.kind == ObjectKind::CoffeeCup;
        let fitted = !paper && version >= CERAMIC_FIT;
        let s = o.size;
        let lot = stored_lot(o, version);
        let mut r = stream(lot.unwrap_or(o.seed), ceramic::FORM_STREAM);
        let yaw_rad = if paper {
            r.random_range(0.0..TAU)
        } else {
            ceramic::handle_heading(&mut r)
        };
        let heading = Vec2::from_angle(yaw_rad);
        let mut center_m = if paper {
            Vec2::ZERO
        } else {
            let inset = if fitted && p.style < 3 {
                r.random_range(0.108..0.154)
            } else {
                r.random_range(0.055..0.11)
            };
            -heading * (s.x * inset)
        };
        let stock = s.xz() * 0.5;
        let saucer = (!paper && p.style >= 3).then(|| {
            let radius_m = (stock - center_m.abs()).min_element()
                * r.random_range(if fitted { 0.935..0.995 } else { 0.87..0.99 });
            let center = center_m;
            let offset = Vec2::from_angle(r.random_range(0.0..TAU))
                * (radius_m * r.random_range(0.0..if fitted { 0.055 } else { 0.085 }));
            center_m += offset;
            let seat_y_m = (s.y * r.random_range(0.036..0.085)).min(0.0075);
            let slot = variants::object_slot(Surface::Ceramic, o.seed, o.finish_seed);
            let finish_slot = if r.random_bool(0.32) {
                (slot + r.random_range(1..variants::COUNT)) % variants::COUNT
            } else {
                slot
            };
            Saucer {
                center_m: center,
                radius_m,
                well_radius_m: radius_m
                    * r.random_range(if fitted { 0.73..0.84 } else { 0.66..0.84 }),
                seat_y_m,
                rim_y_m: seat_y_m + (radius_m * r.random_range(0.08..0.18)).min(s.y * 0.13),
                foot_fraction: r.random_range(0.43..0.64),
                finish_slot,
            }
        });
        let base_y_m = saucer.as_ref().map_or(0., |a| a.seat_y_m);
        let lid = (paper && p.lid).then(|| SipLid::sample(&mut r, s.y));
        let height_m = s.y - base_y_m - lid.as_ref().map_or(0., |l| l.rise_m);
        let sleeve = (paper && p.style % 3 != 2).then(|| {
            let low = r.random_range(0.17..0.37);
            let cut = (version
                >= crate::scene::procedural_indoor::materials::cup_board::INTRODUCED)
                .then(|| jacket::SleeveCut::sample(o));
            Sleeve {
                low_fraction: low,
                high_fraction: low + r.random_range(0.26..0.45),
                thickness_m: r.random_range(0.0006..0.0017),
                printed: cut.as_ref().map_or(p.style % 3 == 1, |c| c.stock.printed),
                cut,
            }
        });
        let wall_m = if paper {
            r.random_range(0.00036..0.00067) * if p.style % 3 == 2 { 2.25 } else { 1. }
        } else {
            p.wall_m
        };
        let lip_m = if paper {
            r.random_range(0.0011..0.0020)
        } else {
            wall_m * 0.57
        };
        let max_scale = if paper {
            p.taper
        } else {
            p.taper.max(p.belly_fraction).max(1.)
        };
        let available = (stock - center_m.abs()).min_element();
        let margin = lip_m
            + lid.as_ref().map_or(0., |l| l.gauge_m * 2.0)
            + sleeve.as_ref().map_or(0., |sl| sl.thickness_m);
        let mut body_radius_m = (s.x.min(s.z)
            * if paper {
                r.random_range(0.32..0.42)
            } else {
                p.cup_radius_fraction
            })
        .min((available - margin) / max_scale);
        // The whole lower body clears the curved rim, including an off-centre cup.
        if let Some(a) = &saucer {
            body_radius_m = body_radius_m.min(
                (a.well_radius_m * (PI / 32.).cos() - center_m.distance(a.center_m) - 0.00025)
                    / max_scale,
            );
        }
        let heel_m = height_m * r.random_range(0.045..0.088);
        let floor_m = (heel_m * r.random_range(1.12..1.43)).min(height_m * 0.16);
        let (handle_gauge_m, handle_reach_m) = if paper {
            (None, 0.)
        } else {
            let gauge = (height_m * r.random_range(0.028..0.054)).min(body_radius_m * 0.14);
            let edge = stock - Vec2::splat(gauge + 0.00015);
            let reach_limit = ((edge - heading.signum() * center_m)
                / heading.abs().max(Vec2::splat(1e-5)))
            .min_element();
            if fitted {
                // On the narrowest stock, let the bowl yield a few mm
                // rather than filling the finger opening with ceramic.
                let limit = (reach_limit - gauge - 0.014) / max_scale;
                body_radius_m = body_radius_m.min(limit.max(body_radius_m * 0.90));
            }
            let usable = (reach_limit - body_radius_m * max_scale).max(0.);
            let reach = if fitted {
                ceramic::handle_reach(usable, gauge, &mut r)
            } else {
                usable * r.random_range(0.60..0.99)
            };
            (Some(gauge.min(reach * 0.45)), reach)
        };
        Self {
            center_m,
            base_y_m,
            height_m,
            body_radius_m,
            wall_m,
            lip_m,
            heel_m,
            floor_m,
            yaw_rad,
            rim_down: version >= PUT_AWAY && lot.is_some_and(ceramic::rim_down),
            handle_gauge_m,
            handle_reach_m,
            sides: if paper { 32 } else { p.cup_sides },
            saucer,
            sleeve,
            lid,
            brew: (!p.empty).then(|| Brew::sample(&mut r)),
        }
    }

    fn transform(&self) -> Transform {
        let mut tf = Transform::from_xyz(self.center_m.x, self.base_y_m, self.center_m.y)
            .with_rotation(Quat::from_rotation_y(-self.yaw_rad));
        if self.rim_down {
            // Half turn about the local handle axis. Body, handle and
            // normals turn together, leaving the fitted footprint intact.
            tf.translation.y += self.height_m;
            tf.rotation *= Quat::from_xyzw(1., 0., 0., 0.);
        }
        tf
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: &BeverageProgram, version: u32) {
    let form = CupForm::sample_at(o, p, version);
    let section = mesh::Section::new(&form, p);
    let label = o.kind.class_name();
    if let Some(saucer) = &form.saucer {
        saucer.draw(a, label);
    }
    section.draw(a, &form, label);
    if let Some(brew) = form.brew {
        section.drink(a, &form, p, brew, label);
    }
    if let Some(gauge) = form.handle_gauge_m {
        section.handle(a, &form, p, gauge, label);
    }
    if let Some(lid) = &form.lid {
        lid.draw(a, &form, section.mouth() + form.lip_m * 0.4, label);
    }
}
