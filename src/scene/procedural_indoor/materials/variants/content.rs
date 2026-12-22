//! Owned content synthesis jobs. Only immutable images cross worker boundaries;
//! asset handles are allocated in the original surface/slot order on binding.
use super::*;
use art::sheets::Format;

enum Prepared {
    Screen(Box<screens::PreparedScreen>),
    Board(Box<boards::PreparedBoard>),
    Art(u64, Box<[Image; 3]>),
    Paper(u64, Box<Image>),
    Jacket(Box<paper::jacket::Prepared>),
}

impl Prepared {
    fn new(input: Input) -> Self {
        let Input {
            key: (surface, slot),
            seed,
            version,
            format,
            correction,
        } = input;
        match surface {
            Surface::Screen | Surface::PhoneScreen | Surface::Television => {
                let kind = match surface {
                    Surface::Screen => screens::DisplayKind::Desktop,
                    Surface::PhoneScreen => screens::DisplayKind::Phone,
                    _ => screens::DisplayKind::Television,
                };
                Self::Screen(Box::new(screens::prepare(seed, kind)))
            }
            Surface::Whiteboard => Self::Board(Box::new(boards::prepare(seed))),
            Surface::Art => Self::Art(
                seed,
                Box::new(match format {
                    Format::Print(aspect) => art::maps_at(seed, version, aspect),
                    Format::Plaster(aspect) => art::mural::maps(seed, version, aspect),
                }),
            ),
            Surface::PrintedPaper if (paper::jacket::FIRST..paper::jacket::END).contains(&slot) => {
                Self::Jacket(Box::new(paper::jacket::prepare(
                    seed, slot, version, correction,
                )))
            }
            Surface::PrintedPaper => Self::Paper(seed, Box::new(paper::prepare_slot(seed, slot))),
            _ => unreachable!("content jobs only synthesize supported surfaces"),
        }
    }

    fn apply(self, mat: &mut StandardMaterial, images: &mut impl AssetStore<Image>) {
        match self {
            Self::Screen(prepared) => prepared.apply(mat, images),
            Self::Board(prepared) => prepared.apply(mat, images),
            Self::Art(seed, maps) => art::apply_prepared(seed, *maps, mat, images),
            Self::Jacket(prepared) => prepared.apply(mat, images),
            Self::Paper(seed, map) => paper::apply_prepared(seed, *map, mat, images),
        }
    }
}

struct Input {
    key: (Surface, usize),
    seed: u64,
    version: u32,
    format: Format,
    correction: Option<paper::jacket::Correction>,
}

pub(super) struct Job {
    #[cfg(not(target_arch = "wasm32"))]
    prepared: Prepared,
    #[cfg(target_arch = "wasm32")]
    input: Input,
}

impl Job {
    pub(super) async fn apply(
        self,
        mat: &mut StandardMaterial,
        images: &mut impl AssetStore<Image>,
    ) {
        #[cfg(not(target_arch = "wasm32"))]
        let prepared = self.prepared;
        #[cfg(target_arch = "wasm32")]
        let prepared = Prepared::new(self.input);
        prepared.apply(mat, images);
    }
}

pub(super) fn queue(
    seed: u64,
    version: u32,
    formats: &[Format; CONTENT_COUNT],
    wants: impl Fn(Surface, usize) -> bool + Copy,
) -> BTreeMap<(Surface, usize), Job> {
    let mut proofs = paper::jacket::Proofs::new(seed, version);
    let inputs: Vec<_> = [
        Surface::Screen,
        Surface::PhoneScreen,
        Surface::Television,
        Surface::Whiteboard,
        Surface::Art,
        Surface::PrintedPaper,
    ]
    .into_iter()
    .flat_map(|surface| {
        (0..count(surface))
            .filter(move |&slot| wants(surface, slot))
            .map(move |slot| (surface, slot))
    })
    .map(|(surface, slot)| Input {
        key: (surface, slot),
        seed: content_seed(seed, surface, slot),
        version,
        correction: if surface == Surface::PrintedPaper {
            proofs.correction(slot)
        } else {
            None
        },
        format: if surface == Surface::Art {
            formats[slot]
        } else {
            Format::Print(1.)
        },
    })
    .collect();
    #[cfg(not(target_arch = "wasm32"))]
    {
        // A scoped join also drives queued work when the synchronous material
        // API runs inside the pool, including a one-worker budget. Blocking on
        // individually spawned Tasks here would deadlock that supported case.
        crate::scene::procedural_indoor::preparation::workers::pool()
            .scope(|scope| {
                for input in inputs {
                    scope.spawn(async move {
                        (
                            input.key,
                            Job {
                                prepared: Prepared::new(input),
                            },
                        )
                    });
                }
            })
            .into_iter()
            .collect()
    }
    #[cfg(target_arch = "wasm32")]
    inputs
        .into_iter()
        .map(|input| (input.key, Job { input }))
        .collect()
}

#[cfg(test)]
pub(in super::super) fn assert_materials_equal(
    a: &StandardMaterial,
    images_a: &Assets<Image>,
    b: &StandardMaterial,
    images_b: &Assets<Image>,
) {
    assert_eq!(images_a.len(), images_b.len());
    let mut a = a.clone();
    let mut b = b.clone();
    let maps = [
        (a.base_color_texture.take(), b.base_color_texture.take()),
        (a.normal_map_texture.take(), b.normal_map_texture.take()),
        (
            a.clearcoat_normal_texture.take(),
            b.clearcoat_normal_texture.take(),
        ),
        (
            a.metallic_roughness_texture.take(),
            b.metallic_roughness_texture.take(),
        ),
        (a.occlusion_texture.take(), b.occlusion_texture.take()),
        (a.emissive_texture.take(), b.emissive_texture.take()),
    ];
    for (ah, bh) in &maps {
        assert_eq!(ah.is_some(), bh.is_some());
        if let (Some(ah), Some(bh)) = (ah, bh) {
            let ai = images_a.get(ah).unwrap();
            let bi = images_b.get(bh).unwrap();
            assert_eq!(ai.texture_descriptor, bi.texture_descriptor);
            assert_eq!(ai.data, bi.data);
            assert_eq!(ai.asset_usage, bi.asset_usage);
            assert_eq!(format!("{:?}", ai.sampler), format!("{:?}", bi.sampler));
        }
        for (other_a, other_b) in &maps {
            assert_eq!(ah == other_a, bh == other_b, "texture sharing changed");
        }
    }
    assert_eq!(format!("{a:?}"), format!("{b:?}"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_book_orders_keep_the_same_corrected_lettering_and_maps() {
        let seed = 7_500_557;
        let later = paper::jacket::FIRST + 7;
        let book = (Surface::PrintedPaper, later);
        let order = |version, all| {
            let mut batch = queue(
                seed,
                version,
                &[Format::Print(1.); CONTENT_COUNT],
                |surface, slot| {
                    surface == book.0
                        && (slot == later || (all && (paper::jacket::FIRST..later).contains(&slot)))
                },
            );
            assert_eq!(
                batch.len(),
                if all { paper::jacket::BOOK_EDITIONS } else { 1 }
            );
            let mut images = Assets::<Image>::default();
            let mut material = StandardMaterial::default();
            bevy::tasks::block_on(
                batch
                    .remove(&book)
                    .unwrap()
                    .apply(&mut material, &mut images),
            );
            (material, images)
        };
        let (old, old_images) = order(575, false);
        let (dense, dense_images) = order(576, true);
        let (sparse, sparse_images) = order(576, false);
        assert_materials_equal(&dense, &dense_images, &sparse, &sparse_images);
        let before = old_images
            .get(old.base_color_texture.as_ref().unwrap())
            .unwrap();
        let after = dense_images
            .get(dense.base_color_texture.as_ref().unwrap())
            .unwrap();
        assert_eq!(before.texture_descriptor, after.texture_descriptor);
        assert!(before.data != after.data);
    }

    #[test]
    fn queued_content_preserves_selection_seed_binding_and_all_pbr_values() {
        for (seed, version) in [
            (202, 475),
            (600, 476),
            (u64::MAX, bevy_zeroverse_capture::GENERATOR_VERSION),
        ] {
            let surfaces = [
                Surface::Screen,
                Surface::PhoneScreen,
                Surface::Television,
                Surface::Whiteboard,
                Surface::Art,
                Surface::PrintedPaper,
            ];
            let used: std::collections::BTreeSet<_> = surfaces
                .into_iter()
                .enumerate()
                .map(|(i, s)| (s, [0, 12, 51, 97, CONTENT_COUNT - 1, COUNT - 1][i]))
                .chain([
                    (Surface::PrintedPaper, paper::spread_slot(seed)),
                    (Surface::PrintedPaper, paper::jacket::FIRST + 2),
                    (Surface::PrintedPaper, paper::score::FIRST + 1),
                ])
                .collect();
            let mut jobs = queue(
                seed,
                version,
                &[Format::Print(1.); CONTENT_COUNT],
                |surface, slot| used.contains(&(surface, slot)),
            );
            assert_eq!(jobs.len(), used.len());
            for (surface, slot) in used {
                let content_seed = content_seed(seed, surface, slot);
                let mut a = StandardMaterial {
                    base_color: Color::srgb(0.2, 0.4, 0.6),
                    metallic: 0.7,
                    diffuse_transmission: 0.16,
                    ..default()
                };
                let mut b = a.clone();
                let mut ia = Assets::<Image>::default();
                let mut ib = Assets::<Image>::default();
                match surface {
                    Surface::Screen => screens::apply(content_seed, false, &mut a, &mut ia),
                    Surface::PhoneScreen => screens::apply(content_seed, true, &mut a, &mut ia),
                    Surface::Television => screens::apply_tv(content_seed, &mut a, &mut ia),
                    Surface::Whiteboard => boards::apply(content_seed, &mut a, &mut ia),
                    Surface::Art => art::apply(content_seed, version, &mut a, &mut ia),
                    Surface::PrintedPaper
                        if (paper::jacket::FIRST..paper::jacket::END).contains(&slot) =>
                    {
                        let correction = paper::jacket::Proofs::new(seed, version).correction(slot);
                        paper::jacket::prepare(content_seed, slot, version, correction)
                            .apply(&mut a, &mut ia)
                    }
                    Surface::PrintedPaper if slot >= COUNT => paper::apply_prepared(
                        content_seed,
                        paper::prepare_slot(content_seed, slot),
                        &mut a,
                        &mut ia,
                    ),
                    Surface::PrintedPaper => paper::apply(content_seed, &mut a, &mut ia),
                    _ => unreachable!(),
                }
                bevy::tasks::block_on(
                    jobs.remove(&(surface, slot))
                        .unwrap()
                        .apply(&mut b, &mut ib),
                );
                assert_materials_equal(&a, &ia, &b, &ib);
            }
            assert!(jobs.is_empty());
            assert!(queue(
                seed,
                version,
                &[Format::Print(1.); CONTENT_COUNT],
                |_, _| false
            )
            .is_empty());
        }
    }
}
