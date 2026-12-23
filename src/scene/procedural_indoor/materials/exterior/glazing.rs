//! An opaque backing at the rear of sealed, distant window bays. Align
//! transoms and frames across a building, and vary the treatment of each bay.
//! Open views into real furnished rooms still use transmissive glass.
use super::*;

pub(super) const KEY: (Surface, usize) = (Surface::Glass, 232);
pub(crate) const WINDOW: &str = "window#finish232";
pub(crate) const DOOR: &str = "door#finish232";
const TILE: usize = 64;
const SIDE: usize = 4 * TILE;
const PAD: usize = 8;
const WIDTH: usize = TILE - 2 * PAD;
const PEAK: f32 = 24.;

// Four window families down the sheet, five treatments across. Reserve
// additional samples for the two illuminated treatments. All boundaries
// and gutters are still aligned at the last of four mip levels.
const EDGES: [usize; 6] = [0, 48, 104, 152, 200, SIDE];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Treatment {
    Clear,
    Ceiling,
    Half,
    Lowered,
    Lamp,
}

use Treatment::*;

const PANES: [Treatment; 5] = [Clear, Ceiling, Half, Lowered, Lamp];

impl Treatment {
    fn bounds(self) -> (usize, usize) {
        (EDGES[self as usize], EDGES[self as usize + 1])
    }

    fn chart(self, family: usize) -> [Vec2; 2] {
        let (lo, hi) = self.bounds();
        let uv = |x: usize, y: usize| Vec2::new(x as f32, (TILE * family + y) as f32) / SIDE as f32;
        [uv(lo + PAD, PAD), uv(hi - PAD, TILE - PAD)]
    }
}

pub(crate) enum Covering {
    Bare,
    Drapes,
    HalfBlind,
    LowBlind,
}

/// Use the address of the bay for the finishing details. Lamp and curtain
/// choices must never consume draws from the building or occupancy streams.
pub(crate) fn chart(
    family: usize,
    shade: Covering,
    parcel: u64,
    course: usize,
    bay: usize,
) -> [Vec2; 2] {
    use super::super::synthesis::hash;
    let treatment = match shade {
        Covering::Bare => Clear,
        Covering::Drapes if hash(bay as u32, course as u32, parcel) < 0.47 => Lamp,
        Covering::Drapes => Ceiling,
        Covering::HalfBlind => Half,
        Covering::LowBlind => Lowered,
    };
    let [mut lo, mut hi] = treatment.chart(family);
    if hash(course as u32, bay as u32, parcel ^ 0x41d2_e5a2) < 0.5 {
        std::mem::swap(&mut lo.x, &mut hi.x);
    }
    [lo, hi]
}

// A vertical slice of the far wall, seen through the drapes. A ceiling
// wash reaches most of the wall. A small lamp grazes one side lower down.
// Evaluate in linear units and quantize only after sRGB encoding. Rounding
// the incident light first can turn dim folds into abrupt black steps.
struct Wash {
    centre: Vec2,
    falloff: Vec2,
    ambient: f32,
    source: Vec3,
}

impl Wash {
    fn sample(treatment: Treatment, r: &mut impl Rng) -> Option<Self> {
        use crate::scene::procedural_indoor::photometry;
        let (cd, kelvin, height, falloff, ambient) = match treatment {
            Ceiling => (
                r.random_range(2.7..8.1),
                r.random_range(2900.0..5100.),
                r.random_range(0.12..0.37),
                Vec2::new(2.9, 3.8),
                0.13,
            ),
            Lamp => (
                r.random_range(1.8..5.4),
                r.random_range(2350.0..3300.),
                r.random_range(0.49..0.78),
                Vec2::new(19., 12.),
                0.032,
            ),
            _ => return None,
        };
        let source = photometry::display_emission(cd / PEAK, kelvin, r.random_range(-0.025..0.025));
        Some(Self {
            centre: Vec2::new(r.random_range(0.29..0.71), height),
            falloff: falloff * r.random_range(0.72_f32..1.45),
            ambient,
            source: Vec3::new(source.red, source.green, source.blue),
        })
    }

    fn at(&self, x: usize, y: usize, through: f32) -> [u8; 3] {
        if through == 0. {
            return [0; 3];
        }
        let d = Vec2::new(x as f32, y as f32) / (WIDTH - 1) as f32 - self.centre;
        let fraction =
            self.ambient + (1. - self.ambient) / (1. + (d * d).dot(self.falloff)).powi(2);
        let radiance = self.source * (through * fraction);
        rgb(radiance.map(linear_to_srgb))
    }
}

fn rgb(value: Vec3) -> [u8; 3] {
    value.to_array().map(|u| (255. * u).round() as u8)
}

fn opaque([r, g, b]: [u8; 3]) -> [u8; 4] {
    [r, g, b, 255]
}

// Choose installation details once so mullions and sashes stay aligned
// even between neighbours with different window treatments.
struct Stack {
    pane: Vec3,
    cloth: Vec3,
    trim: Vec3,
    rail: Option<usize>,
    hems: [usize; 2],
    opening: [usize; 2],
    folds: [f32; WIDTH],
}

impl Stack {
    fn sample(pane: Vec3, transom: bool, r: &mut impl Rng) -> Self {
        let phase = r.random_range(0.0..std::f32::consts::TAU);
        let pitch = r.random_range(0.93..1.41);
        Self {
            pane: pane * r.random_range(0.69_f32..1.16),
            cloth: Vec3::new(0.52, 0.46, 0.37).lerp(Vec3::new(0.24, 0.33, 0.39), r.random())
                * r.random_range(0.66_f32..1.11),
            trim: Vec3::splat(if r.random_bool(0.67) {
                r.random_range(0.072..0.13)
            } else {
                r.random_range(0.38..0.62)
            }),
            rail: transom.then(|| r.random_range(11..18)),
            hems: [r.random_range(10..23), r.random_range(29..46)],
            opening: [r.random_range(5..16), WIDTH - r.random_range(6..14)],
            folds: std::array::from_fn(|x| 0.84 + 0.15 * (phase + pitch * x as f32).sin()),
        }
    }

    // Curtains can have different openings even where the frames match.
    fn texel(&self, treatment: Treatment, x: usize, y: usize) -> (Vec3, f32) {
        let edge = x.min(WIDTH - 1 - x).min(y.min(WIDTH - 1 - y));
        let hem = match treatment {
            Half => self.hems[0],
            Lowered => self.hems[1],
            _ => 0,
        };
        if edge < 2 || self.rail == Some(y) || y == hem {
            return (self.trim * if y == WIDTH - 2 { 1.22 } else { 0.91 }, 0.);
        }
        let up = 1. - y as f32 / (WIDTH - 1) as f32;
        let reveal = 0.70 + 0.30 * ((edge - 2) as f32 * 0.24).min(1.);
        let cloth = self.cloth * (0.73 + 0.19 * up);
        let glass = self.pane * (0.58 + 0.64 * up);
        let opening = match treatment {
            Ceiling => self.opening,
            Lamp => [self.opening[0] + 5, self.opening[1] - 4],
            _ => [0, WIDTH],
        };
        let (color, through) = if y < hem {
            (cloth, 0.)
        } else if x < opening[0] || x >= opening[1] {
            let fold = self.folds[x];
            (cloth * (0.78 * fold), 0.080 * fold)
        } else {
            let lintel = if y < 7 { 0.47 } else { 1. };
            (glass * if treatment == Clear { 0.83 } else { 1.08 }, lintel)
        };
        (color * reveal, through * reveal)
    }
}

pub(super) fn material(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
) -> StandardMaterial {
    let mut r = stream(scene.material_seed(), u64::from_le_bytes(*b"FarGlass"));
    let mut lights = stream(scene.material_seed(), u64::from_le_bytes(*b"BayLight"));
    let mut rgba = Vec::with_capacity(SIDE * SIDE);
    let mut emission = recess::evening::active(scene).then(|| vec![[0, 0, 0, 255]; SIDE * SIDE]);
    for (family, tint) in [
        Vec3::new(0.111, 0.154, 0.202),
        Vec3::new(0.116, 0.162, 0.158),
        Vec3::new(0.181, 0.147, 0.134),
        Vec3::new(0.143, 0.158, 0.192),
    ]
    .into_iter()
    .enumerate()
    {
        let stack = Stack::sample(tint, family == 3, &mut r);
        // Every bay has the same opaque frame at both edges. Fill the
        // strip with its clamped border once. Nearly half the sheet is
        // padding and needs neither a curtain sample nor a light lookup.
        for j in 0..TILE {
            let y = j.saturating_sub(PAD).min(WIDTH - 1);
            let (frame, _) = stack.texel(Clear, 0, y);
            rgba.resize(rgba.len() + SIDE, opaque(rgb(frame)));
        }
        for treatment in PANES {
            let (begin, end) = treatment.bounds();
            let width = end - begin - 2 * PAD;
            let wash = emission
                .as_ref()
                .and_then(|_| Wash::sample(treatment, &mut lights));
            for y in 0..WIDTH {
                let row = (family * TILE + PAD + y) * SIDE + begin + PAD;
                for u in 0..width {
                    let x = (2 * u + 1) * WIDTH / (2 * width);
                    let (albedo, through) = stack.texel(treatment, x, y);
                    rgba[row + u] = opaque(rgb(albedo));
                    if let (Some(map), Some(wash)) = (&mut emission, &wash) {
                        map[row + u] = opaque(wash.at(x, y, through));
                    }
                }
            }
        }
    }
    let mut glass = StandardMaterial {
        base_color_texture: Some(images.add(swatch_image(
            rgba.into_flattened(),
            SIDE,
            4,
            MapType::Color,
        ))),
        reflectance: 0.44,
        perceptual_roughness: r.random_range(0.15..0.32),
        ..default()
    };
    if let Some(map) = emission {
        glass.emissive = LinearRgba::new(PEAK, PEAK, PEAK, 1.);
        glass.emissive_texture =
            Some(images.add(swatch_image(map.into_flattened(), SIDE, 4, MapType::Color)));
    }
    glass
}

#[cfg(test)]
mod tests;
