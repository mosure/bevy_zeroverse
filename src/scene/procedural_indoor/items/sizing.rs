//! Metric loose-item dimensions, sampled before placement/admission. Correlated
//! dimensions preserve round vessels and recognizable paper/device proportions.
use super::*;

pub(crate) fn loose(kind: ObjectKind, r: &mut impl Rng) -> Option<Vec3> {
    use ObjectKind::*;
    Some(match kind {
        Printer => Vec3::new(
            r.random_range(0.36..0.53),
            r.random_range(0.19..0.29),
            r.random_range(0.30..0.40),
        ),
        DocumentTray => Vec3::new(
            r.random_range(0.23..0.28),
            r.random_range(0.07..0.16),
            r.random_range(0.30..0.36),
        ),
        DeskOrganizer => Vec3::new(
            r.random_range(0.13..0.23),
            r.random_range(0.10..0.19),
            r.random_range(0.09..0.16),
        ),
        TissueBox => {
            // Bare casing dimensions. The installed draw adds its own height
            // before support admission without changing these proportions.
            let t = r.random_range(0.0_f32..1.);
            let aspect = if t < 0.34 {
                0.94 + 0.25 * t / 0.34
            } else {
                1.19 + (t - 0.34) * 1.53
            };
            let depth = r.random_range(0.101..0.147_f32.min(0.28 / aspect));
            let cube = ((1.66 - aspect) / 0.66).clamp(0., 1.);
            let height = depth * (r.random_range(0.49..0.82) + 0.23 * cube);
            Vec3::new(depth * aspect, height, depth)
        }
        Mug => {
            let d = r.random_range(0.065..0.112);
            Vec3::new(
                d * r.random_range(1.22..1.40),
                // Compact espresso cups through taller everyday mugs.
                0.052 + (d - 0.065) * 0.65 + r.random_range(0.0..0.057),
                d,
            )
        }
        Vase => {
            let d = r.random_range(0.065..0.23);
            Vec3::new(d, d * r.random_range(0.65..2.8), d)
        }
        Plant => {
            // Generic supported proposals choose their compatible species
            // afterward. Include compact broad crowns as well as upright pots.
            let d = r.random_range(0.14_f32.ln()..0.48_f32.ln()).exp();
            Vec3::new(
                d,
                d * r.random_range(0.65..1.80),
                d * r.random_range(0.94..1.06),
            )
        }
        CoffeeCup => {
            let d = r.random_range(0.060..0.100);
            Vec3::new(
                d,
                0.073 + (d - 0.060) * 1.40 + r.random_range(0.0..0.041),
                d,
            )
        }
        WaterBottle => {
            let (diameter, height) = match r.random_range(0..100) {
                0..19 => (0.052..0.071, 0.135..0.193),
                19..84 => (0.060..0.085, 0.181..0.258),
                _ => (0.075..0.100, 0.230..0.325),
            };
            let d = r.random_range(diameter);
            Vec3::new(d, r.random_range(height), d)
        }
        SodaCan => {
            // Short, slim, standard and tall drawn-can stock. Diameter and
            // height belong to a common package family before placement.
            let (diameter, height) = match r.random_range(0..100) {
                0..14 => (0.056..0.066, 0.086..0.107),
                14..38 => (0.052..0.059, 0.111..0.147),
                38..84 => (0.063..0.068, 0.112..0.130),
                _ => (0.062..0.069, 0.148..0.175),
            };
            let d = r.random_range(diameter);
            Vec3::new(d, r.random_range(height), d)
        }
        PenHolder => {
            let d = r.random_range(0.065..0.115);
            Vec3::new(d, r.random_range(0.12..0.21), d)
        }
        Pencil => {
            let d = r.random_range(0.0065..0.010);
            Vec3::new(d, d * 1.12, r.random_range(0.095..0.205))
        }
        Notepad | Notebook => {
            let w = r.random_range(0.085..0.225);
            Vec3::new(
                w,
                r.random_range(0.006..0.033),
                w * r.random_range(1.12..1.55),
            )
        }
        Bag => Vec3::new(
            r.random_range(0.25..0.52),
            r.random_range(0.25..0.47),
            r.random_range(0.13..0.26),
        ),
        StorageBox => {
            let width = r.random_range(0.17..0.43);
            Vec3::new(
                width,
                width * r.random_range(0.40..0.88),
                width * r.random_range(0.62..1.20),
            )
        }
        Phone => {
            use super::super::domain::metric_quantiles;
            // The fitted shell and camera island occupy only part of this
            // placement reserve. Calibrate against their constructed spans.
            let width = metric_quantiles(r, [0.062, 0.069, 0.076, 0.084, 0.090]);
            let thickness = metric_quantiles(r, [0.0075, 0.0080, 0.0098, 0.0133, 0.0165]);
            Vec3::new(width, thickness, width * r.random_range(1.95..2.18))
        }
        Keyboard => Vec3::new(
            r.random_range(0.28..0.46),
            r.random_range(0.014..0.033),
            r.random_range(0.105..0.185),
        ),
        Mouse => {
            let length = r.random_range(0.085..0.125);
            Vec3::new(
                length * r.random_range(0.50..0.68),
                length * r.random_range(0.25..0.37),
                length,
            )
        }
        Speaker => {
            if r.random_bool(0.28) {
                let width = r.random_range(0.22..0.52);
                Vec3::new(
                    width,
                    r.random_range(0.055..0.115),
                    r.random_range(0.065..0.14),
                )
            } else {
                let w = r.random_range(0.075..0.19);
                Vec3::new(
                    w,
                    w * r.random_range(1.15..2.15),
                    w * r.random_range(0.75..1.25),
                )
            }
        }
        Headphones => {
            let w = r.random_range(0.16..0.24);
            if r.random_bool(0.54) {
                Vec3::new(
                    w,
                    r.random_range(0.055..0.095),
                    w * r.random_range(0.90..1.15),
                )
            } else {
                Vec3::new(
                    w,
                    w * r.random_range(0.87..1.14),
                    r.random_range(0.085..0.14),
                )
            }
        }
        Microphone => {
            let width = r.random_range(0.075..0.17);
            Vec3::new(
                width,
                if r.random_bool(0.34) {
                    r.random_range(0.016..0.040)
                } else {
                    r.random_range(0.16..0.38)
                },
                width * r.random_range(0.85..1.35),
            )
        }
        Stapler => {
            let length = r.random_range(0.08..0.19);
            Vec3::new(
                length * r.random_range(0.24..0.36),
                length * r.random_range(0.24..0.43),
                length,
            )
        }
        TapeDispenser => {
            let length = r.random_range(0.09..0.20);
            Vec3::new(
                length * r.random_range(0.34..0.48),
                length * r.random_range(0.42..0.68),
                length,
            )
        }
        Books => {
            let w = r.random_range(0.12..0.29);
            Vec3::new(
                w,
                r.random_range(0.028..0.16),
                w * r.random_range(1.05..1.45),
            )
        }
        Bowl => {
            let d = r.random_range(0.10..0.30);
            Vec3::new(d, d * r.random_range(0.22..0.42), d)
        }
        SoapDispenser => {
            let w = r.random_range(0.055..0.105);
            Vec3::new(w, r.random_range(0.13..0.24), w * r.random_range(1.1..1.45))
        }
        Sponge => {
            let w = r.random_range(0.075..0.145);
            Vec3::new(
                w,
                r.random_range(0.014..0.035),
                w * r.random_range(0.52..0.75),
            )
        }
        DryingRack => {
            let w = r.random_range(0.29..0.54);
            Vec3::new(
                w,
                r.random_range(0.16..0.28),
                w * r.random_range(0.60..0.84),
            )
        }
        KnifeBlock => {
            let w = r.random_range(0.11..0.20);
            Vec3::new(
                w,
                r.random_range(0.27..0.39),
                w * r.random_range(1.05..1.35),
            )
        }
        UtensilHolder => {
            let d = r.random_range(0.10..0.19);
            Vec3::new(d, r.random_range(0.26..0.40), d)
        }
        PaperTowel => {
            // Accommodates either holder orientation and standard roll widths.
            let width = r.random_range(0.23..0.33);
            Vec3::new(
                width,
                width * r.random_range(1.0..1.15),
                r.random_range(0.12..0.19),
            )
        }
        Flatware => {
            let length = r.random_range(0.14_f32..0.218);
            Vec3::new(
                length * r.random_range(0.15..0.23),
                r.random_range(0.008..0.017),
                length,
            )
        }
        KitchenTowel => {
            let w = r.random_range(0.16..0.34);
            Vec3::new(
                w,
                r.random_range(0.012..0.035),
                w * r.random_range(1.05..1.48),
            )
        }
        CuttingBoard => {
            let w = r.random_range(0.22..0.48);
            Vec3::new(
                w,
                r.random_range(0.014..0.038),
                w * r.random_range(0.58..0.86),
            )
        }
        FruitBowl => {
            let w = r.random_range(0.21..0.38);
            Vec3::new(
                w,
                w * r.random_range(0.47..0.66),
                w * r.random_range(0.82..1.0),
            )
        }
        Bread => {
            let w = r.random_range(0.16..0.38);
            Vec3::new(
                w,
                w * r.random_range(0.28..0.40),
                w * r.random_range(0.48..0.70),
            )
        }
        _ => return None,
    })
}

/// A plate in active service is more likely a main course than a saucer.
/// Keep both tails and use the same two draws as the general plate stock.
pub(crate) fn dinner_plate(r: &mut impl Rng) -> Vec3 {
    let diameter = 0.105 + 0.205 * r.random::<f32>().sqrt();
    Vec3::new(
        diameter / 0.86,
        r.random_range(0.035..0.10),
        diameter / 0.86,
    )
}

/// Envelopes of the actual dish builder for small cups, tall glasses,
/// shallow bowls and dinner or side plates.
pub(crate) fn dish(style: u8, r: &mut impl Rng) -> Vec3 {
    let (diameter, height, diameter_fraction) = match style {
        0 => (
            r.random_range(0.105..0.31),
            r.random_range(0.035..0.10),
            0.86,
        ),
        1 => {
            let d = r.random_range(0.10..0.26);
            (d, d * r.random_range(0.22..0.44) / 0.72, 0.86)
        }
        2 | 3 => (
            r.random_range(0.052..0.108),
            r.random_range(0.055..0.14) / 0.87,
            0.5332,
        ),
        _ => (
            r.random_range(0.050..0.092),
            r.random_range(0.075..0.20) / 0.87,
            0.5332,
        ),
    };
    let envelope = diameter / diameter_fraction;
    Vec3::new(envelope, height, envelope)
}

#[cfg(test)]
mod tests;
