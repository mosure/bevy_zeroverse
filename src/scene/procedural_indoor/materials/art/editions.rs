//! Large, continuous subjects for prints and stretched canvas. Geometry,
//! depth order and a few related inks carry the image at a distance. Finer
//! brush marks stay attached to the forms when viewed up close.
use super::*;
use bevy::math::Vec2;
use std::f32::consts::{PI, TAU};

mod atlas;
mod brush;
mod cut_paper;
mod drawing;
mod flights;
mod florals;
mod frieze;
mod landscape;
mod near;
mod portraits;
use drawing::Drawing;

pub(super) const VERSION: u32 = 498;
const FIRST: u32 = 14;
type Ink = [u8; 3];

/// Keep the shape and the registration of an existing work independent of
/// the choice of stock, mat or frame. No extra textures or palette slots.
pub(super) fn plan(p: &mut ArtProgram, seed: u64) {
    let mut r = stream(seed, u64::from_le_bytes(*b"PrintInk"));
    let mut figures = stream(seed, u64::from_le_bytes(*b"PrintFig"));
    let figurative = figures.random_bool(0.18);
    let mut atlas = stream(seed, u64::from_le_bytes(*b"AtlasInk"));
    let geographic = atlas.random_bool(0.14);
    let mut facade = stream(seed, u64::from_le_bytes(*b"BandInks"));
    let band = facade.random_bool(0.10);
    if band || geographic || figurative || r.random_bool(0.54) {
        p.composed = true;
        p.subject = if band {
            facade.random_range(FIRST + 10..FIRST + 12)
        } else if geographic {
            atlas.random_range(FIRST + 8..FIRST + 10)
        } else if figurative {
            figures.random_range(FIRST + 6..FIRST + 8)
        } else {
            r.random_range(FIRST..FIRST + 6)
        };
        p.composition.palette = pigments(&mut r);
        p.composition.regions =
            super::super::composition::Composition::editorial(seed, 1, [0., 0., 1., 1.], 0.5);
    } else if p.composed {
        // A large proportion of older editions had an empty frame within
        // the real mat, sometimes with all their marks in just one corner.
        let a = &mut p.composition;
        if r.random_bool(0.65) {
            let border = if r.random_bool(0.55) {
                0.
            } else {
                r.random_range(0.009..0.06)
            };
            let n = a.regions.regions.len();
            a.regions = super::super::composition::Composition::editorial(
                seed,
                n,
                [border, border, 1. - border * 2., 1. - border * 2.],
                0.5,
            );
        }
        if matches!(p.subject, 4..=6) {
            a.focal = a.focal.map(|v| 0.22 + 0.56 * v);
            a.negative_space *= 0.68;
            a.shape_count += r.random_range(2..=16);
        }
        if matches!(p.subject, 2 | 3 | 6 | 7 | 9) {
            a.shape_count = a.shape_count.max(r.random_range(11..=21));
        }
        if r.random_bool(0.64) {
            let [black, deep, middle, hot, white] = pigments(&mut r);
            a.palette = if r.random_bool(0.35) {
                [black, white, middle, hot, deep]
            } else {
                [white, black, hot, middle, deep]
            };
        }
    }
}

/// A dark key ink, two neighboring midtones, a contrasting spot ink
/// and a warm or cool ground. Include monochrome and two-colour runs.
fn pigments(r: &mut impl Rng) -> [Ink; 5] {
    let hue: f32 = if r.random_bool(0.58) {
        [11., 34., 87., 176., 203., 228., 317.][r.random_range(0..7)] + r.random_range(-21.0..21.0)
    } else {
        r.random_range(0.0..360.)
    };
    let turn = if r.random_bool(0.5) { 1. } else { -1. };
    let muted = r.random_bool(0.16);
    let tint = if muted {
        r.random_range(0.04..0.29)
    } else {
        r.random_range(0.37..0.74)
    };
    let hot = if r.random_bool(0.54) {
        r.random_range(3.0..48.)
    } else {
        hue + turn * r.random_range(58.0..193.)
    };
    let rgb = |h: f32, s: f32, l: f32| {
        let c = Color::hsl(h.rem_euclid(360.), s, l).to_srgba();
        [c.red, c.green, c.blue].map(|v| (v * 255.).round() as u8)
    };
    [
        rgb(
            hue + turn * r.random_range(-20.0..36.),
            tint * 0.73,
            r.random_range(0.067..0.18),
        ),
        rgb(hue, tint, r.random_range(0.22..0.39)),
        rgb(
            hue + turn * r.random_range(9.0..64.),
            tint * r.random_range(0.61..1.18),
            r.random_range(0.44..0.69),
        ),
        rgb(
            hot,
            if muted && r.random_bool(0.49) {
                tint
            } else {
                r.random_range(0.55..0.86)
            },
            r.random_range(0.45..0.69),
        ),
        rgb(
            if r.random_bool(0.66) {
                r.random_range(28.0..62.)
            } else {
                hue
            },
            r.random_range(0.15..0.64),
            r.random_range(0.82..0.965),
        ),
    ]
}

#[inline]
fn mix(a: Ink, b: Ink, t: f32) -> Ink {
    let t = t.clamp(0., 1.);
    std::array::from_fn(|i| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t).round() as u8)
}

/// Convert a length on a real print to pixels in its square atlas. Keep
/// area constant for modest proportions. On long panoramas constrain the
/// motif by the shorter side; the composition still spans the whole print.
fn units(aspect: f32) -> Vec2 {
    let k = aspect.clamp(1. / 64., 64.).sqrt();
    let unit = Vec2::new(1. / k, k);
    unit * (1.38 / unit.max_element()).min(1.)
}

#[cfg(test)]
#[test]
fn round_features_use_the_same_size_on_both_axes_of_the_physical_aperture() {
    for aspect in [0.12, 0.26, 0.61, 0.89, 1., 1.35, 1.91, 3.7, 7.5, 12.3] {
        let scale = units(aspect);
        assert!(scale.min_element() > 0. && scale.max_element() < 1.381);
        assert!((aspect * scale.x - scale.y).abs() < 1e-5);
    }
}

pub(super) fn paint(p: &ArtProgram, aspect: f32) -> Option<Canvas> {
    if p.subject < FIRST {
        return None;
    }
    let mut page = Canvas::new(p.composition.palette[4]);
    draw(&mut Drawing::Print(&mut page), p, aspect);
    brush::finish(&mut page, p, aspect);
    Some(page)
}

pub(super) fn wall(p: &ArtProgram, aspect: f32) -> Vec<u8> {
    use super::super::raster::Raster;
    let mut page = Raster::<512>::new(p.composition.palette[4]);
    draw(&mut Drawing::Wall(&mut page), p, aspect);
    page.0
}

fn draw(c: &mut Drawing<'_>, p: &ArtProgram, aspect: f32) {
    let art = &p.composition;
    let mut r = stream(
        art.regions.regions[0].seed,
        u64::from_le_bytes(*b"PrintRun"),
    );
    let unit = units(aspect);
    match p.subject - FIRST {
        0 | 1 => {
            landscape::paint(c, p, unit, &mut r);
            if r.random_bool(if p.subject == FIRST { 0.53 } else { 0.24 }) {
                near::bough(c, p, unit, &mut r);
            }
        }
        2 | 3 => florals::paint(c, p, unit, &mut r),
        4 | 5 => cut_paper::paint(c, p, unit, &mut r),
        6 => flights::paint(c, p, unit, &mut r),
        7 => portraits::paint(c, p, unit, &mut r),
        8 => atlas::city(c, p, unit, &mut r),
        9 => atlas::contours(c, p, unit, &mut r),
        10 => frieze::ribbons(c, p, unit, &mut r),
        11 => frieze::tiles(c, p, unit, &mut r),
        _ => unreachable!("unknown print subject"),
    }
}

fn wash(c: &mut Drawing<'_>, top: i32, bottom: i32, sky: Ink, earth: Ink) {
    for y in top..bottom {
        c.rect(
            0,
            y,
            N,
            1,
            mix(sky, earth, (y - top) as f32 / (bottom - top) as f32),
        );
    }
}

fn path<const K: usize>(c: &mut Drawing<'_>, points: [Vec2; K], ink: Ink) {
    c.polygon(points, ink);
}
fn stroke(c: &mut Drawing<'_>, a: Vec2, b: Vec2, w: i32, ink: Ink) {
    c.ink_stroke(a.to_array(), b.to_array(), w, ink);
}
