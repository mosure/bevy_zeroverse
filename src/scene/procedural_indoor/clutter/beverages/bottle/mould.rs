//! Cut the shoulder downwards from the installed seal. Heights and radii are
//! in local metres, including on small bottles placed inside furniture.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Shoulder {
    Sloped,
    Bell,
    Stepped,
    Rounded,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Top {
    Twist,
    Sport,
    Loop,
    Button,
    Cup,
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Mould {
    pub shoulder: Shoulder,
    pub top: Top,
    pub body_m: f32,
    pub neck_m: f32,
    pub cap_m: f32,
    pub shoulder_m: f32,
    pub throat_m: f32,
    pub lid_m: f32,
    pub skirt_m: f32,
    pub band_m: f32,
    pub extension_m: f32,
    pub label_band_m: Option<Vec2>,
    pub grip_y_m: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) wall: Option<barrel::Wall>,
    foot: f32,
    taper: f32,
    shoulder_turn: f32,
    rim: f32,
    pub carry: Option<Handle>,
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Handle {
    pub span_m: f32,
    pub gauge_m: f32,
    pub yaw: f32,
}

impl Mould {
    pub(crate) fn sample(o: &IndoorObject, p: &BeverageProgram, c: &Closure) -> Self {
        Self::sample_at(o, p, c, bevy_zeroverse_capture::GENERATOR_VERSION)
    }

    pub(super) fn sample_at(
        o: &IndoorObject,
        p: &BeverageProgram,
        c: &Closure,
        version: u32,
    ) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"FlaskDie"));
        let h = o.size.y;
        let body_m = o.size.x.min(o.size.z) * r.random_range(0.423..0.488);
        let commercial = c.tamper_band;
        let stock = r.random_range(0..100);
        let top = if commercial {
            if stock < 17 {
                Top::Sport
            } else {
                Top::Twist
            }
        } else {
            match stock {
                0..=21 => Top::Sport,
                22..=45 if h >= 0.13 && body_m >= 0.021 => Top::Loop,
                46..=62 => Top::Cup,
                63..=81 => Top::Button,
                _ => Top::Twist,
            }
        };
        // Cap pitch is tied to the mouth rather than a uniform fraction of
        // the whole bottle. A drinking cup fits over a narrower inner stopper.
        let width = ((p.neck_fraction - 0.24) / 0.56).clamp(0., 1.);
        let neck_m = if commercial {
            (0.0098 + width * r.random_range(0.006..0.012)).min(body_m * 0.75)
        } else {
            body_m
                * match top {
                    Top::Cup => 0.48 + 0.22 * width,
                    Top::Button | Top::Loop => {
                        (0.65 + 0.18 * width).max((0.018 / body_m).min(0.83))
                    }
                    _ => 0.38 + 0.45 * width,
                }
        };
        let cap_m = if top == Top::Cup {
            body_m * r.random_range(0.88..0.99)
        } else {
            neck_m * r.random_range(1.13..1.19)
        };
        let carry = (top == Top::Loop).then(|| Handle {
            span_m: cap_m * r.random_range(0.69..0.72),
            gauge_m: (cap_m * r.random_range(0.083..0.115)).min(0.0038),
            yaw: r.random_range(0.0..PI),
        });
        let extension_m = match &carry {
            Some(handle) => {
                // Leave 20 mm inside the arch. A squat bottle can carry
                // a thick grip even when the nominal rise is small.
                let gauge = handle.gauge_m;
                r.random_range(0.025..0.036_f32)
                    .min(0.195 * h)
                    .max(0.020 + 2. * gauge)
            }
            None if top == Top::Sport => r
                .random_range(0.011..0.023_f32)
                .min(h * if commercial { 0.071 } else { 0.12 }),
            _ => 0.,
        };
        let lid_m = h - extension_m;
        let height = if top == Top::Cup {
            h * r.random_range(0.12..0.21)
        } else {
            h * c.cap_height_fraction
        };
        let skirt_m = lid_m - height;
        let band_m = if commercial {
            (height * 0.18).min(0.0035)
        } else {
            0.
        };
        let throat_m = skirt_m - 1.25 * band_m - h * r.random_range(0.014..0.089);
        let shoulder_m = (h * p.shoulder_fraction).min(throat_m - 0.064 * h);
        let wall = if !commercial && version >= barrel::VERSION {
            barrel::Wall::sample(o.seed, body_m)
        } else {
            None
        };
        let shoulder_m = wall.map_or(shoulder_m, |cut| {
            // The rolled shoulder ends below the spout, even on short products.
            let length = (body_m - neck_m) * cut.slope + body_m * 0.32;
            let latest = throat_m - 0.064 * h;
            (throat_m - length).clamp((0.47 * h).min(latest), latest)
        });
        let label_band_m = c
            .label_band
            .map(|b| Vec2::new(b.x * h, (b.y * h).min(shoulder_m - 0.021 * h)));
        Self {
            shoulder: [
                Shoulder::Sloped,
                Shoulder::Bell,
                Shoulder::Stepped,
                Shoulder::Rounded,
            ][r.random_range(0..4)],
            top,
            body_m,
            neck_m,
            cap_m,
            shoulder_m,
            throat_m,
            lid_m,
            skirt_m,
            band_m,
            extension_m,
            label_band_m,
            grip_y_m: skirt_m + height * 0.09,
            wall,
            foot: wall.map_or(r.random_range(0.69..0.88), |cut| cut.foot()),
            taper: wall.map_or(r.random_range(0.86..1.0), |cut| cut.ratio()),
            shoulder_turn: r.random_range(0.24..0.48),
            rim: r.random_range(0.36..0.62),
            carry,
        }
    }

    /// Share all mould stations, including the ribs, with the inner skin
    /// and the liquid. The two extra slots allow the label to split a band.
    pub(super) fn profile(&self, p: &BeverageProgram, heel: f32) -> Vec<(f32, f32)> {
        let r = self.body_m;
        let mut path = Vec::with_capacity(if p.style == 0 { 3 * p.ribs + 11 } else { 17 });
        path.push((r * self.foot, 0.));
        let start = if let Some(cut) = self.wall {
            cut.append(&mut path, r, heel, self.shoulder_m)
        } else {
            self.legacy_side(p, r, heel, &mut path)
        };
        path.push((start, self.shoulder_m));
        self.add_shoulder(&mut path, start);
        path
    }

    fn legacy_side(
        &self,
        p: &BeverageProgram,
        r: f32,
        heel: f32,
        path: &mut Vec<(f32, f32)>,
    ) -> f32 {
        let width = |t: f32| {
            let waist = 1. - (1. - p.waist) * (-(t - p.waist_height).powi(2) / 0.035).exp();
            r * waist * (1. + (self.taper - 1.) * t)
        };
        let y = |t: f32| heel + t * (self.shoulder_m - heel);
        path.push((width(0.), heel));
        if p.style == 0 {
            // Shallow moulded channels with a broad land between them.
            for i in 0..p.ribs {
                for (phase, depth) in [(0.23, 0.), (0.48, p.rib_depth), (0.73, 0.)] {
                    let t = (i as f32 + phase) / p.ribs as f32;
                    path.push((width(t) * (1. - depth), y(t)));
                }
            }
        } else {
            let mid = p.waist_height;
            for t in [
                mid * 0.45,
                mid * 0.75,
                mid,
                mid + (1. - mid) * 0.25,
                mid + (1. - mid) * 0.60,
            ] {
                path.push((width(t), y(t)));
            }
        }
        width(1.)
    }

    fn add_shoulder(&self, path: &mut Vec<(f32, f32)>, start: f32) {
        let turn = self.shoulder_turn;
        let knots: &[(f32, f32)] = match self.shoulder {
            Shoulder::Sloped => &[(0.11, 0.045), (0.90, 0.95)],
            Shoulder::Bell => &[(turn, 0.16), (0.68, 0.78), (0.90, 0.97)],
            Shoulder::Stepped => &[(0.13, 0.07), (turn, 0.54), (0.66, 0.56), (0.86, 0.95)],
            Shoulder::Rounded => &[(turn, 0.075), (0.67, 0.29), (0.87, 0.66)],
        };
        for &(t, inset) in knots {
            path.push((
                start + (self.neck_m - start) * inset,
                self.shoulder_m + t * (self.throat_m - self.shoulder_m),
            ));
        }
        path.push((self.neck_m, self.throat_m));
        path.push((self.neck_m, self.skirt_m));
    }
}

impl Mould {
    // Both materials meet the mould at exactly the same two stations.
    pub(super) fn seal(&self) -> Option<[f32; 2]> {
        let top = self.skirt_m - self.band_m * 0.25;
        (self.band_m > 0.).then_some([top - self.band_m, top])
    }

    /// The top is formed from one continuous grip and deck. In particular
    /// the push valve and button replace the centre of the deck.
    pub(super) fn close(&self, a: &mut Assembly, o: &IndoorObject, c: &Closure, version: u32) {
        let g = a.part(Surface::Plastic, package_print::cap(o));
        let cap = self.cap_m;
        let lo = self.skirt_m;
        let hi = self.lid_m;
        let height = hi - lo;
        let n = c.flutes * 4;
        let sides = n as usize;
        let band = self.band_m;
        // Horizontal decks split the normal and UV charts. Two end fans
        // together consume one band of indices.
        let turned = version >= WALL_CONTACT && matches!(self.top, Top::Button | Top::Sport);
        let (vertices, triangles) = if turned {
            // The grip owns six rings and seven triangles per sector.
            // Allow one extra ring on either side of the level shoulder.
            let (rings, faces) = if self.top == Top::Sport {
                (14, 16)
            } else {
                (9, 8)
            };
            (
                7 * (sides + 1) + rings * (valve::SIDES + 1),
                8 * sides + faces * valve::SIDES,
            )
        } else {
            let (rings, bands) = match self.top {
                Top::Sport => (15, 9),
                Top::Button => (16, 8),
                _ => (8, 4),
            };
            ((sides + 1) * rings, 2 * sides * bands)
        };
        let seal = self.seal();
        let segments = if seal.is_some() {
            4 + usize::from(version >= WALL_CONTACT)
        } else {
            0
        };
        g.reserve_mesh(
            vertices + 2 * 33 * segments,
            3 * (triangles + 64 * segments),
        );
        if let Some([bottom, at]) = seal {
            // Rays can reach the back through the opposite side of a clear
            // neck, including when annotations look through glass.
            let profile = [
                (self.neck_m, bottom),
                (cap * 0.93, bottom),
                (cap * 0.96, at - band * 0.7),
                (cap * 0.96, at),
                (self.neck_m, at),
                (self.neck_m, bottom),
            ];
            outline(32).sweep(
                g,
                &profile[..=segments],
                ProfileJoints::Creased,
                Transform::IDENTITY,
            );
        }
        let grip = RevolvedOutline::round(n, c.grip_depth, c.flutes);
        let radius = if self.top == Top::Cup {
            cap * 0.83
        } else {
            cap
        };
        let grip_profile = [
            // The seal closes the visible bore of a transparent bottle.
            (0., lo),
            (cap * 0.99, lo),
            (cap, self.grip_y_m),
            (radius, hi - 0.13 * height),
            (radius * 0.94, hi),
        ];
        let center = self.rim * cap;
        let crown: &[(f32, f32)] = match self.top {
            Top::Button => &[
                (center, hi),
                (center * 0.96, hi - height * 0.19),
                (center * 0.83, hi - height * 0.19),
                (center * 0.77, hi - height * 0.06),
                (0., hi - height * 0.06),
            ],
            Top::Sport => {
                let end = o.size.y;
                let spout = center.min(0.009);
                &[
                    (spout, hi),
                    (spout * 0.70, hi + self.extension_m * 0.4),
                    (spout * 0.70, end - self.extension_m * 0.24),
                    (spout * 0.89, end - self.extension_m * 0.19),
                    (spout * 0.87, end),
                    (0., end),
                ]
            }
            _ => &[(0., hi)],
        };
        // A planar deck joins both sections. Its inner edge belongs to
        // the cylindrical chart on the spout, with a separate upward normal.
        if turned {
            valve::build(g, &grip, &grip_profile, crown, self.top == Top::Sport);
            return;
        }
        let mut profile = [(0., 0.); 11];
        let count = grip_profile.len();
        profile[..count].copy_from_slice(&grip_profile);
        profile[count..count + crown.len()].copy_from_slice(crown);
        grip.sweep(
            g,
            &profile[..count + crown.len()],
            ProfileJoints::Smooth,
            Transform::IDENTITY,
        );

        if let Some(loop_) = &self.carry {
            let direction = Quat::from_rotation_y(loop_.yaw) * Vec3::X;
            let rise = self.extension_m - loop_.gauge_m;
            let side = direction * loop_.span_m;
            let path: [Vec3; 15] = std::array::from_fn(|i| {
                if i == 0 || i == 14 {
                    return (if i == 0 { side } else { -side }).with_y(hi - loop_.gauge_m * 0.6);
                }
                let (sin, cos) = (PI * (i - 1) as f32 / 12.).sin_cos();
                (side * cos).with_y(hi + rise * (0.33 + 0.67 * sin))
            });
            a.part(Surface::Rubber, o.kind.class_name()).planar_tube(
                &path,
                loop_.gauge_m,
                8,
                direction.cross(Vec3::Y),
            );
        }
    }
}
