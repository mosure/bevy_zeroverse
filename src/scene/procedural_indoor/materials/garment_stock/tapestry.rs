//! A small dye run shares a continuous fabric texture, including across
//! the border between two coloured areas. Keep the undyed warp and dark
//! indigo/charcoal available even in a room full of subdued outerwear.
use super::*;
use crate::scene::procedural_indoor::objects::presentation::artwork::weaving;
use rand::seq::SliceRandom;

const FIRST: usize = 1104;
const COLORS: usize = 4;
const SETS: usize = 3;

pub(crate) fn weaving_lots(seed: u64) -> [usize; COLORS] {
    let mut r = stream(seed, u64::from_le_bytes(*b"LoomDyes"));
    let first = FIRST + COLORS * r.random_range(0..SETS);
    let mut lots = std::array::from_fn(|i| first + i);
    lots.shuffle(&mut r);
    lots
}

pub(super) fn parent(surface: Surface, slot: usize) -> Option<usize> {
    (surface == Surface::Fabric && (FIRST..FIRST + SETS * COLORS).contains(&slot))
        .then(|| (slot - FIRST) / COLORS)
}

fn dyes(seed: u64, lot: usize) -> [Color; COLORS] {
    let mut r = stream(seed, u64::from_le_bytes(*b"WoolDyes") ^ lot as u64);
    let base = if r.random_bool(0.69) {
        [10., 35., 152., 184., 217., 326.][r.random_range(0..6)] + r.random_range(-16.0_f32..17.)
    } else {
        r.random_range(0.0..360.)
    };
    let separation = if r.random_bool(0.58) {
        r.random_range(-47.0..52.)
    } else {
        r.random_range(115.0..195.)
    };
    let saturation = if r.random_bool(0.14) {
        r.random_range(0.04..0.19)
    } else {
        r.random_range(0.39..0.76)
    };
    [
        Color::hsl(
            r.random_range(21.0..52.),
            r.random_range(0.06..0.31),
            r.random_range(0.78..0.93),
        ),
        Color::hsl(
            base.rem_euclid(360.),
            saturation * 0.65,
            r.random_range(0.10..0.24),
        ),
        Color::hsl(
            base.rem_euclid(360.),
            saturation,
            r.random_range(0.32..0.49),
        ),
        Color::hsl(
            (base + separation).rem_euclid(360.),
            saturation * 0.88,
            r.random_range(0.55..0.72),
        ),
    ]
}

pub(super) fn install(
    scene: &IndoorManifest,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    if scene.generator_version < 498
        || (selection.is_none() && !scene.objects.iter().any(weaving::applies))
    {
        return;
    }
    let s = Surface::Fabric;
    for lot in 0..SETS {
        let start = FIRST + COLORS * lot;
        let mut colors = None;
        for index in start..start + COLORS {
            if selection.is_some_and(|sel| !sel.finishes.contains(&(s, index))) {
                continue;
            }
            let mut m = materials
                .get(&variants[&(s, lot)])
                .expect("woven backing")
                .clone();
            m.base_color =
                colors.get_or_insert_with(|| dyes(scene.material_seed(), lot))[index - start];
            m.double_sided = false;
            m.cull_mode = Some(bevy::render::render_resource::Face::Back);
            variants.insert((s, index), materials.add(m));
        }
    }
}

#[cfg(test)]
#[test]
fn a_dye_run_has_one_shared_weave_and_contrasting_shades() {
    let scene =
        IndoorManifest::generate_with_humans(3031, Default::default(), 0.65, 0, 0.).unwrap();
    let mut used = MaterialSelection {
        surfaces: [Surface::Fabric].into_iter().collect(),
        finishes: default(),
        direct_surfaces: default(),
    };
    let lots = weaving_lots(75);
    for slot in lots {
        used.select_finish(Surface::Fabric, slot);
    }
    assert_eq!(used.finishes.len(), 5);
    let stock = parent(Surface::Fabric, lots[0]).unwrap();
    let mut storage = Assets::<StandardMaterial>::default();
    let mut images = Assets::<Image>::default();
    let map = images.add(Image::default());
    let mut variants = BTreeMap::from([(
        (Surface::Fabric, stock),
        storage.add(StandardMaterial {
            normal_map_texture: Some(map.clone()),
            ..default()
        }),
    )]);
    install(&scene, &mut storage, Some(&used), &mut variants);
    assert_eq!(variants.len(), 5);
    for slot in lots {
        let m = storage.get(&variants[&(Surface::Fabric, slot)]).unwrap();
        assert_eq!(m.normal_map_texture, Some(map.clone()));
        assert!(!m.double_sided);
    }
    for seed in 0..96 {
        for lot in 0..SETS {
            let [light, dark, _, _] = dyes(seed, lot).map(|c| {
                let c = c.to_srgba();
                c.red * 0.213 + c.green * 0.715 + c.blue * 0.072
            });
            assert!(light - dark > 0.35);
        }
    }
}
