//! Reflected light on the far wall of occupied rooms, beyond the irradiance
//! grid. Panes, blinds, reveals and furniture still occlude the lit surface.
//! No additional light entities, shadow passes or per-window textures.
use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, LightingMood},
    photometry,
};

const FIRST_LIT: usize = FIRST + OCCLUSION.len();
const STOCK: usize = 4;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Occupancy {
    rate: f64,
    warm: bool,
}

pub(in super::super) fn active(scene: &IndoorManifest) -> bool {
    scene.generator_version >= VERSION
        && (scene.layout == IndoorLayout::Courtyard
            || scene.generator_version
                >= crate::scene::procedural_indoor::architecture::outdoors::ELEVATION_VERSION)
        && scene
            .domain()
            .is_some_and(|d| d.photometry.mood() == LightingMood::Evening)
}

impl Occupancy {
    /// A shared business or residence has similar working hours and lamps.
    /// Each storey still makes its own choice independently of its bay count.
    pub(crate) fn sample(scene: &IndoorManifest, parcel: u64) -> Option<Self> {
        if !active(scene) {
            return None;
        }
        let mut r = stream(parcel, u64::from_le_bytes(*b"ShopTime"));
        if r.random_bool(0.18) {
            return None;
        }
        Some(Self {
            rate: r.random_range(0.22..0.85),
            warm: r.random_bool(0.65),
        })
    }

    pub(crate) fn wall(self, room: u64) -> Option<String> {
        let mut r = stream(room, u64::from_le_bytes(*b"OpenRoom"));
        if !r.random_bool(self.rate) {
            return None;
        }
        let warm = self.warm ^ r.random_bool(0.14);
        let slot = FIRST_LIT + 2 * usize::from(warm) + usize::from(r.random_bool(0.53));
        Some(format!("wall#finish{slot}"))
    }
}

pub(super) fn supports(surface: Surface, slot: usize) -> bool {
    surface == Surface::Paint && (FIRST_LIT..FIRST_LIT + STOCK).contains(&slot)
}

/// A soft pool of light above furniture level. Shared by all four finishes,
/// smooth even from a low, oblique sightline. The stored values are linear.
fn wash() -> Image {
    let mut data = Vec::with_capacity(16 * 8 * 4);
    for row in 0..8 {
        let y = (row as f32 + 0.5) / 8.;
        for col in 0..16 {
            let x = (col as f32 + 0.5) / 16.;
            let r2 = 6.5 * (x - 0.39).powi(2) + 3.5 * (y - 0.76).powi(2);
            let value = (255. * (0.18 + 0.82 / (1. + r2).powi(2))).round() as u8;
            data.extend([value, value, value, 255]);
        }
    }
    Image::new(
        Extent3d {
            width: 16,
            height: 8,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::default(),
    )
}

pub(in super::super) fn install(
    scene: &IndoorManifest,
    base: &[Handle<StandardMaterial>],
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    used: Option<&BTreeSet<(Surface, usize)>>,
    result: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    if !active(scene) {
        return;
    }
    let mut map = None;
    for i in 0..STOCK {
        let key = (Surface::Paint, FIRST_LIT + i);
        if used.is_some_and(|s| !s.contains(&key)) {
            continue;
        }
        let mut r = stream(
            scene.material_seed(),
            u64::from_le_bytes(*b"RoomWash") + i as u64,
        );
        // A far vertical lining receives only a fraction of the light at
        // a horizontal worktop. Leave room for the brighter practical lamps.
        let illuminance = if i % 2 == 0 {
            r.random_range(12.0..52.)
        } else {
            r.random_range(62.0..151.)
        };
        let kelvin = if i < 2 {
            r.random_range(3650.0..5100.)
        } else {
            r.random_range(2450.0..3280.)
        };
        let reflectance = r.random_range(0.38..0.64);
        let cd = reflectance * illuminance / std::f32::consts::PI;
        let mut paint = materials
            .get(&base[Surface::Paint as usize])
            .unwrap()
            .clone();
        // This distant lining uses wall coordinates rather than a tiled chart.
        paint.base_color = Color::linear_rgb(reflectance, reflectance, reflectance);
        paint.base_color_texture = None;
        paint.metallic_roughness_texture = None;
        paint.normal_map_texture = None;
        paint.occlusion_texture = None;
        paint.uv_transform = bevy::math::Affine2::IDENTITY;
        paint.emissive = photometry::display_emission(cd, kelvin, r.random_range(-0.03..0.03));
        paint.emissive_texture = Some(map.get_or_insert_with(|| images.add(wash())).clone());
        result.insert(key, materials.add(paint));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        architecture::outdoors,
        materials::{finish_slot, registered_finish},
    };

    #[test]
    fn courtyard_evening_light_is_selective_and_stays_behind_the_glass() {
        let mut lit = 0;
        let mut dark = 0;
        let mut both = 0;
        let mut stock = BTreeSet::new();
        for seed in 0..176 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                    .unwrap();
            let mut mesh = crate::scene::procedural_indoor::objects::Assembly::default();
            outdoors::build(&mut mesh, &scene);
            let mut l = 0;
            let mut d = 0;
            for ((surface, key), g) in &mesh.parts {
                let Some(slot) = finish_slot(*surface, key) else {
                    continue;
                };
                if supports(*surface, slot) {
                    assert!(active(&scene) && registered_finish(*surface, slot));
                    assert!(key.starts_with("wall#"));
                    assert_eq!(*surface, Surface::Paint);
                    for uv in &g.uvs {
                        assert!(uv.iter().all(|&x| (-1e-4..=1.0001).contains(&x)));
                    }
                    assert_eq!(g.indices.len() % 6, 0);
                    l += g.indices.len() / 6;
                    stock.insert(slot);
                } else if key.starts_with("wall#")
                    && *surface == Surface::Paint
                    && super::super::supports(*surface, slot)
                {
                    d += g.indices.len() / 6;
                }
            }
            if active(&scene) && l + d > 0 {
                lit += l;
                // One back wall and two side walls per room.
                assert_eq!((l + d) % 3, 0);
                let unlit = (l + d) / 3 - l;
                dark += unlit;
                both += usize::from(l > 0 && unlit > 0);
            }
        }
        eprintln!("courtyard night interiors: {lit} lit, {dark} dark, {both} mixed courts");
        assert_eq!(stock.len(), STOCK);
        assert!(lit > 20 && dark > 20 && both >= 5);
    }

    #[test]
    fn courtyard_evening_lining_reuses_a_single_wash_without_extra_unused_assets() {
        let mut scene =
            IndoorManifest::generate_with_humans(190, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        assert!(active(&scene));
        let mut images = Assets::default();
        let mut materials = Assets::default();
        let paint = materials.add(StandardMaterial::default());
        let base = vec![paint; Surface::Paint as usize + 1];
        let mut variants = BTreeMap::new();
        let mut used = BTreeSet::new();
        install(
            &scene,
            &base,
            &mut images,
            &mut materials,
            Some(&used),
            &mut variants,
        );
        assert!(images.is_empty() && variants.is_empty());
        for i in 0..STOCK {
            used.insert((Surface::Paint, FIRST_LIT + i));
            assert!(!supports(Surface::Glass, FIRST_LIT + i));
        }
        install(
            &scene,
            &base,
            &mut images,
            &mut materials,
            Some(&used),
            &mut variants,
        );
        assert_eq!(images.len(), 1);
        assert_eq!(variants.len(), STOCK);
        for h in variants.values() {
            let m = materials.get(h).unwrap();
            let e = m.emissive;
            let y = Vec3::new(e.red, e.green, e.blue).dot(Vec3::new(0.2126, 0.7152, 0.0722));
            assert!((6.0..84.0).contains(&y));
            let image = images.get(m.emissive_texture.as_ref().unwrap()).unwrap();
            assert_eq!(image.data.as_ref().unwrap().len(), 512);
        }
        scene.generator_version = VERSION - 1;
        assert!(Occupancy::sample(&scene, 123).is_none());
    }
}
