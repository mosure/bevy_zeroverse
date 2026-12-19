//! Fit the same dish to a diner-facing edge. Trying another pose must not
//! replace the product, shrink the dish or change the order of the diners.
use super::*;
use std::f32::consts::FRAC_PI_2;

pub(super) struct Setting {
    pub center: Vec2,
    pub half: Vec2,
    pub across: f32,
}

impl Setting {
    pub fn fit(
        dish: Vec2,
        edge: Vec2,
        tangent: Vec2,
        rng: &mut ChaCha8Rng,
        retries: Option<&mut ChaCha8Rng>,
        mut place: impl FnMut(Vec2, f32, &mut ChaCha8Rng) -> bool,
    ) -> Option<Self> {
        let inward = tangent.perp();
        let yaw = inward.x.atan2(inward.y);
        let site = |angle: f32, lip: f32, shift: f32| {
            let half = rotated_half(dish, angle);
            Self {
                center: edge + inward * (inward.abs().dot(half) + lip) + tangent * shift,
                half,
                across: rotated_half(dish, angle - yaw).x,
            }
        };
        let angle = yaw + rng.random_range(-0.48..0.48);
        let preferred = site(
            angle,
            rng.random_range(0.032..0.090),
            rng.random_range(-0.09..0.09),
        );
        let Some(fit) = retries else {
            return place(preferred.center, angle, rng).then_some(preferred);
        };
        // The placement may reject the clearance before or after drawing
        // an object seed. Advance the product stream once, on admission.
        let mut try_site = |s: Self, angle: f32| {
            let mut item = rng.clone();
            if place(s.center, angle, &mut item) {
                *rng = item;
                Some(s)
            } else {
                None
            }
        };
        if let Some(s) = try_site(preferred, angle) {
            return Some(s);
        }
        // A round plate turned diagonally still reserves its full oriented
        // rectangle. With little free space, try two slight lateral shifts
        // and a tighter orientation before leaving that place unset.
        let side = if fit.random_bool(0.5) { 1. } else { -1. };
        let along = (yaw / FRAC_PI_2).round() * FRAC_PI_2;
        let shift = fit.random_range(0.072..0.142);
        for dx in [fit.random_range(-0.026..0.026), side * shift, -side * shift] {
            let angle = along + fit.random_range(-0.14..0.14);
            let lip = fit.random_range(0.023..0.048);
            if let Some(s) = try_site(site(angle, lip, dx), angle) {
                return Some(s);
            }
        }
        None
    }
}

#[cfg(test)]
#[test]
fn clearance_retries_move_one_product_and_do_not_resample_the_diner_stream() {
    for accept in 0..=4 {
        let mut product = stream(714, 92);
        let mut reference = product.clone();
        let mut fit = stream(714, 93);
        let mut draws = Vec::new();
        let mut attempt = 0;
        let dish = Vec2::new(0.19, 0.243);
        let edge = Vec2::new(0., -0.45);
        let setting = Setting::fit(
            dish,
            edge,
            Vec2::X,
            &mut product,
            Some(&mut fit),
            |center, angle, rng| {
                attempt += 1;
                let half = rotated_half(dish, angle);
                assert!((0.022..0.091).contains(&(center.y - edge.y - half.y)));
                assert!(center.x.abs() < 0.143);
                // Clearance can reject before or after candidate construction.
                if attempt != 2 || attempt == accept {
                    draws.push(rng.random::<u64>());
                }
                attempt == accept
            },
        );
        assert_eq!(attempt, if accept == 0 { 4 } else { accept });
        assert_eq!(setting.is_some(), accept != 0);
        assert!(draws.iter().all(|d| *d == draws[0]));
        // One orientation, one edge distance, one displacement.
        for _ in 0..3 {
            let _ = reference.random::<f32>();
        }
        if accept != 0 {
            assert_eq!(reference.random::<u64>(), draws[0]);
        }
        assert_eq!(reference.random::<u64>(), product.random::<u64>());
    }
}
