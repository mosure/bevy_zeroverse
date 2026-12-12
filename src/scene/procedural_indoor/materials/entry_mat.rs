//! Metric, mip-filtered entrance stock. The insert gets one small set of maps;
//! every border uses the room's existing rubber. No whole-rug print is needed.
use super::*;
pub(crate) use crate::scene::procedural_indoor::objects::floor::rug::entry::Stock;
use crate::scene::procedural_indoor::{
    layout::stream, objects::floor::rug::entry::VERSION, preparation::AssetStore,
};
use rand::Rng;
use std::collections::BTreeMap;

pub(super) fn supports(s: Surface, slot: usize) -> bool {
    matches!(
        (s, slot),
        (Surface::FabricAlt, 2210 | 2211) | (Surface::Rubber, 2212)
    )
}

fn material(
    stock: Stock,
    seed: u64,
    detail: f32,
    images: &mut impl AssetStore<Image>,
) -> StandardMaterial {
    let mut r = stream(seed, u64::from_le_bytes(*b"EntryDye") + stock as u64);
    let dye = match stock {
        Stock::NeedlePunch => [
            [0.27, 0.32, 0.35],
            [0.35, 0.29, 0.25],
            [0.25, 0.27, 0.26],
            [0.29, 0.36, 0.33],
            [0.38, 0.23, 0.23],
        ][r.random_range(0..5)],
        Stock::Coir => [
            r.random_range(0.52..0.67),
            r.random_range(0.36..0.46),
            r.random_range(0.21..0.29),
        ],
        Stock::Scraper => [0.19, 0.20, 0.20],
    };
    let dye = Vec3::from_array(dye) * r.random_range(0.82..1.17);
    let period = Vec2::new(r.random_range(0.077..0.128), r.random_range(0.069..0.113));
    let mut budget = 16 * 1024;
    let nap = field::PreparedPeriodic::new([31, 37], r.random(), &mut budget);
    let yarn = field::PreparedPeriodic::new([27, 9], r.random(), &mut budget);
    let ribs = r.random_range(5..=9) as f32;
    sheet::sheet_material::<64>(images, period, 0., 1., |p| {
        let fibre = nap.sample(p.x, p.y) - 0.5;
        let strand = yarn.sample(p.x + p.y, p.y) - 0.5;
        let (pigment, relief, roughness) = match stock {
            Stock::NeedlePunch => (
                0.53 * fibre + 0.27 * strand,
                0.00074 * fibre,
                0.93 - 0.08 * fibre,
            ),
            Stock::Coir => (
                0.67 * strand + 0.43 * fibre,
                0.00125 * strand + 0.00047 * fibre,
                0.90 - 0.11 * strand,
            ),
            Stock::Scraper => {
                let crest = 0.5 + 0.5 * (std::f32::consts::TAU * p.y * ribs).cos();
                (
                    0.14 * (crest - 0.5) + 0.10 * fibre,
                    0.0015 * crest + 0.00013 * fibre,
                    0.84 - 0.17 * crest,
                )
            }
        };
        (
            dye * (1. + detail * pigment),
            relief * detail,
            0.88 + detail * (roughness - 0.88),
        )
    })
}

pub(super) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    if scene.generator_version < VERSION {
        return;
    }
    let used = if let Some(selection) = selection {
        Stock::ALL.map(|s| selection.finishes.contains(&s.finish()))
    } else {
        let mut used = [false; 3];
        for stock in scene.objects.iter().filter_map(Stock::of) {
            used[stock as usize - Stock::NeedlePunch as usize] = true;
        }
        used
    };
    let detail = scene.appearance.as_ref().map_or(1., |a| a.material_detail);
    for (stock, used) in Stock::ALL.into_iter().zip(used) {
        if used {
            variants.insert(
                stock.finish(),
                materials.add(material(stock, scene.material_seed(), detail, images)),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn entrance_maps_are_baked_only_for_the_selected_stock() {
        use crate::scene::procedural_indoor::{
            layout::{IndoorLayout, ObjectKind},
            objects::audit,
        };
        let mut room =
            IndoorManifest::generate_with_humans(1, IndoorLayout::Reception, 0.65, 0, 0.).unwrap();
        room.objects.clear();
        let mut mat = audit::fixture(ObjectKind::Rug, 4);
        let stock = Stock::Coir;
        mat.variant = stock as u32;
        room.objects.push(mat);
        let mut selected = MaterialSelection {
            surfaces: Default::default(),
            finishes: Default::default(),
            direct_surfaces: Default::default(),
        };
        let bake = |selection: Option<&MaterialSelection>, room: &IndoorManifest| {
            let mut images = Assets::<Image>::default();
            let mut materials = Assets::<StandardMaterial>::default();
            let mut variants = BTreeMap::new();
            install(room, &mut images, &mut materials, selection, &mut variants);
            (
                images.len(),
                materials.len(),
                variants.into_keys().collect::<Vec<_>>(),
            )
        };
        assert_eq!(bake(Some(&selected), &room), (0, 0, vec![]));
        selected.select_finish(stock.finish().0, stock.finish().1);
        assert_eq!(bake(Some(&selected), &room), (3, 1, vec![stock.finish()]));
        assert_eq!(bake(None, &room), (3, 1, vec![stock.finish()]));
        room.objects.clear();
        assert_eq!(bake(None, &room), (0, 0, vec![]));
    }

    #[test]
    #[ignore = "measure complete entry stock maps and mip storage for the three products"]
    fn measure_entrance_mat_bake() {
        for stock in Stock::ALL {
            let mut durations = Vec::with_capacity(64);
            let mut bytes = 0;
            for seed in 0..64 {
                let mut images = Assets::<Image>::default();
                let start = std::time::Instant::now();
                let m = material(stock, seed, 1., &mut images);
                durations.push(start.elapsed().as_secs_f64() * 1000.);
                bytes = images
                    .iter()
                    .map(|(_, i)| i.data.as_ref().unwrap().len())
                    .sum::<usize>();
                std::hint::black_box(m);
            }
            durations.sort_by(f64::total_cmp);
            eprintln!(
                "{stock:?} 64 material bakes median_ms={:.4} p95_ms={:.4} mip_bytes={bytes}",
                durations[32], durations[60]
            );
        }
    }

    #[test]
    fn metric_entry_stock_repeats_with_filtered_dielectric_maps_and_flat_detail_ablation() {
        for stock in Stock::ALL {
            let mut images = Assets::<Image>::default();
            for detail in [1., 0.] {
                let bake = |images: &mut Assets<Image>| {
                    let m = material(stock, 133, detail, images);
                    assert_eq!(m.metallic, 0.);
                    assert!((7.8..14.6).contains(&m.uv_transform.matrix2.x_axis.length()));
                    [
                        m.base_color_texture,
                        m.normal_map_texture,
                        m.metallic_roughness_texture,
                    ]
                    .map(|h| {
                        let i = images.get(h.as_ref().unwrap()).unwrap();
                        assert_eq!(i.texture_descriptor.mip_level_count, 7);
                        (
                            i.texture_descriptor.format.is_srgb(),
                            i.data.clone().unwrap(),
                        )
                    })
                };
                let maps = bake(&mut images);
                assert_eq!(maps, bake(&mut images));
                assert!(maps[0].0 && !maps[1].0 && !maps[2].0);
                let distinct = |i: usize| {
                    maps[i].1[..64 * 64 * 4]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                };
                let orm = maps[2].1[..64 * 64 * 4].as_chunks::<4>().0;
                assert!(orm.iter().all(|p| p[2] == 0 && p[1] >= 165));
                if detail == 0. {
                    assert!((0..3).all(|i| distinct(i) == 1));
                } else {
                    assert!(distinct(0) >= 8 && distinct(1) >= 16 && distinct(2) >= 4);
                }
            }
        }
    }
}
