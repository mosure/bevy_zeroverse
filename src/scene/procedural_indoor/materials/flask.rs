//! Reusable bottles can be bare steel or painted, independently of neck,
//! cap and shoulder type. A dye lot owns one filtered sRGB / linear pair.
//! Exposed steel at a band replaces paint on the same surface.
use super::*;
use crate::scene::procedural_indoor::{
    clutter::beverages::{self, bottle},
    layout::{stream, IndoorObject, ObjectKind},
    preparation::AssetStore,
};
use glass::tableware::Tint;
use rand::Rng;
use std::{collections::BTreeMap, f32::consts::TAU};

const FIRST: usize = 2500;
const LOTS: usize = 6;
const SIDE: usize = 64;

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) enum Stock {
    Clear(Tint),
    BrightSteel,
    Metal,
    Coated(usize),
}

impl Stock {
    pub(crate) fn sample(o: &IndoorObject, p: &beverages::BeverageProgram) -> Self {
        let mut r = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"FlaskLot"),
        );
        if p.style <= 2 {
            Self::Clear(Tint::sample(&mut r))
        } else if r.random_bool(0.64) {
            Self::Coated(r.random_range(0..LOTS))
        } else if p.style == 3 {
            Self::BrightSteel
        } else {
            Self::Metal
        }
    }

    pub(crate) fn finish(self) -> (Surface, &'static str) {
        const SLEEVES: [&str; LOTS] = [
            "drink_container#finish2500#uv_local",
            "drink_container#finish2501#uv_local",
            "drink_container#finish2502#uv_local",
            "drink_container#finish2503#uv_local",
            "drink_container#finish2504#uv_local",
            "drink_container#finish2505#uv_local",
        ];
        match self {
            Self::Clear(tint) => (Surface::ContainerGlass, tint.label()),
            Self::BrightSteel => (Surface::Chrome, "drink_container"),
            Self::Metal => (Surface::Metal, "drink_container"),
            Self::Coated(index) => (Surface::Metal, SLEEVES[index]),
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Clear(Tint::Flint) => "flint",
            Self::Clear(Tint::Aqua) => "aqua",
            Self::Clear(Tint::Amber) => "amber",
            Self::BrightSteel => "bright_steel",
            Self::Metal => "bare_metal",
            Self::Coated(_) => "coated",
        }
    }
}

pub(super) fn supports(s: Surface, slot: usize) -> bool {
    s == Surface::Metal && (FIRST..FIRST + LOTS).contains(&slot)
}

pub(super) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    if scene.generator_version < bottle::WALL_CONTACT {
        return;
    }
    let mut used = [false; LOTS];
    if let Some(sel) = selection {
        for (i, slot) in used.iter_mut().enumerate() {
            *slot = sel.finishes.contains(&(Surface::Metal, FIRST + i));
        }
    } else {
        for o in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::WaterBottle)
        {
            if let Stock::Coated(i) = Stock::sample(o, &beverages::parameters(o)) {
                used[i] = true;
            }
        }
    }
    for (i, enabled) in used.into_iter().enumerate() {
        if enabled {
            let m = paint(scene.material_seed(), i, images);
            variants.insert((Surface::Metal, FIRST + i), materials.add(m));
        }
    }
}

fn paint(seed: u64, lot: usize, images: &mut impl AssetStore<Image>) -> StandardMaterial {
    let mut r = stream(seed, u64::from_le_bytes(*b"ThermDye") ^ lot as u64);
    let hue = r.random_range(0.0..360.);
    let (s, l) = match lot {
        0 => (r.random_range(0.02..0.24), r.random_range(0.11..0.25)),
        1 => (r.random_range(0.12..0.42), r.random_range(0.73..0.92)),
        _ => (r.random_range(0.36..0.79), r.random_range(0.29..0.65)),
    };
    let rgb = |h: f32, s: f32, l: f32| {
        let c = Color::hsl(h.rem_euclid(360.), s, l).to_srgba();
        Vec3::new(c.red, c.green, c.blue)
    };
    let body = rgb(hue, s, l);
    let finish = r.random_range(0.38..0.72);
    let treatment = r.random_range(0..10);
    if treatment < 3 {
        return StandardMaterial {
            base_color: Color::srgb(body.x, body.y, body.z),
            perceptual_roughness: finish,
            ..default()
        };
    }
    let accent = rgb(
        hue + r.random_range(-85.0..85.),
        s * 0.92,
        if l > 0.47 { l * 0.50 } else { l + 0.32 },
    );
    let stainless = Vec3::new(0.79, 0.80, 0.81) * r.random_range(0.86..1.11);
    let brush = r.random_range(0.28..0.53);
    let toe = if r.random_bool(0.64) {
        r.random_range(0.054..0.14)
    } else {
        -0.1
    };
    let lip = if r.random_bool(0.42) {
        r.random_range(0.025..0.105)
    } else {
        -0.1
    };
    let split = r.random_range(0.19..0.79);
    let half = r.random_range(0.021..0.052);
    let offset = r.random_range(0.0..1.);
    let tilt = if r.random_bool(0.4) {
        0.
    } else {
        r.random_range(0.045..0.16)
    };
    let wave: [f32; SIDE] =
        std::array::from_fn(|u| tilt * (TAU * (offset + (u as f32 + 0.5) / SIDE as f32)).sin());
    let edge = |v: f32| (v * SIDE as f32 + 0.5).clamp(0., 1.);
    let byte = |f: f32| (255. * f + 0.5) as u8;
    let mut base = Vec::with_capacity(SIDE * SIDE * 4);
    let mut rm = Vec::with_capacity(SIDE * SIDE * 4);
    for y in 0..SIDE {
        let v = (y as f32 + 0.5) / SIDE as f32;
        let trim = edge((lip - v).max(v + toe - 1.));
        for pitch in wave {
            let h = v + pitch - split;
            let (dye, metal) = match treatment {
                3 | 4 => (edge(h), trim),
                5 | 6 => ((h * 1.55 + 0.5).clamp(0., 1.), trim),
                7 => (edge(half * 1.7 - h.abs()), trim),
                _ => (0., trim.max(edge(half - h.abs()))),
            };
            let color = body.lerp(accent, dye).lerp(stainless, metal);
            let rough = finish + (brush - finish) * metal;
            base.extend([byte(color.x), byte(color.y), byte(color.z), 255]);
            rm.extend([255, byte(rough), byte(metal), 255]);
        }
    }
    let mut chart = |pixels, kind| {
        let mut image = mip_image(pixels, SIDE as u32, kind);
        if let ImageSampler::Descriptor(s) = &mut image.sampler {
            s.address_mode_v = ImageAddressMode::ClampToEdge;
        }
        images.add(image)
    };
    StandardMaterial {
        base_color_texture: Some(chart(base, MapType::Color)),
        metallic_roughness_texture: Some(chart(rm, MapType::Data)),
        perceptual_roughness: 1.,
        metallic: 1.,
        ..default()
    }
}

#[cfg(test)]
mod tests;
