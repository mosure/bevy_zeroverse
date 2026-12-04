//! Anodized or molded cases and their color-matched, dielectric touch surfaces.
use super::*;
use crate::scene::procedural_indoor::{
    layout::{stream, IndoorObject, ObjectKind},
    preparation::AssetStore,
};
use rand::Rng;
use std::collections::{BTreeMap, BTreeSet};

mod finish;
mod lid;
pub(crate) use lid::LidStock;
pub(crate) const FINISH_VERSION: u32 = 256;

const CASE: usize = 126;
const PAD: usize = 130;
pub(crate) const PIANO_NATURALS: usize = CASE + 2;
pub(crate) const PIANO_ACCIDENTALS: usize = CASE;
const LOTS: usize = 4;
const BALL: usize = 801;

/// Polished dielectric stock for an optical trackball.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BallFinish {
    Garnet,
    Cobalt,
    Graphite,
    Pearl,
}

impl BallFinish {
    const ALL: [Self; 4] = [Self::Garnet, Self::Cobalt, Self::Graphite, Self::Pearl];
    pub(crate) fn sample(r: &mut impl Rng) -> Self {
        Self::ALL[r.random_range(0..4)]
    }
    pub(crate) fn label(self) -> &'static str {
        [
            "mouse#finish801",
            "mouse#finish802",
            "mouse#finish803",
            "mouse#finish804",
        ][self as usize]
    }
    fn material(self, seed: u64) -> StandardMaterial {
        let mut r = stream(seed, u64::from_le_bytes(*b"OptiBall") ^ self as u64);
        let tint = match self {
            Self::Garnet => Vec3::new(0.55, 0.084, 0.11),
            Self::Cobalt => Vec3::new(0.085, 0.26, 0.53),
            Self::Graphite => Vec3::new(0.15, 0.17, 0.19),
            Self::Pearl => Vec3::new(0.72, 0.74, 0.76),
        } * r.random_range(0.84..1.14);
        StandardMaterial {
            base_color: Color::srgb(tint.x, tint.y, tint.z),
            perceptual_roughness: r.random_range(0.14..0.29),
            ..default()
        }
    }
}

pub(super) fn supports(s: Surface, slot: usize) -> bool {
    matches!(s, Surface::Metal | Surface::Plastic) && (CASE..CASE + LOTS).contains(&slot)
        || s == Surface::Plastic
            && ((PAD..PAD + LOTS).contains(&slot)
                || (BALL..BALL + LOTS).contains(&slot)
                || LidStock::from_slot(slot).is_some())
}

pub(crate) struct Housing {
    pub surface: Surface,
    case_slot: usize,
}
impl Housing {
    pub(crate) fn for_object(o: &IndoorObject) -> Self {
        let mut r = stream(o.finish_seed.unwrap_or(o.seed), 0x434153454c4f5453);
        let draw = r.random_range(0..12);
        let lot = match draw {
            0..=4 => 0,
            5..=8 => 1,
            9 => 2,
            _ => 3,
        };
        // Wall control housings favor pearl polymer and warm gray. Reuse the
        // same stock lots without changing the distribution of desk equipment.
        let lot = if matches!(
            o.kind,
            ObjectKind::SecurityCamera
                | ObjectKind::WirelessAccessPoint
                | ObjectKind::CeilingMicrophoneArray
        ) {
            match draw {
                0..=7 => 2,
                8 | 9 => 1,
                _ => 0,
            }
        } else if o.kind == ObjectKind::Thermostat {
            [2, 1, 3, 0][lot]
        } else if matches!(o.kind, ObjectKind::Monitor | ObjectKind::Display) {
            match draw {
                0..=7 => 0,
                8 | 9 => 1,
                10 => 2,
                _ => 3,
            }
        } else {
            lot
        };
        let plastic = if o.kind == ObjectKind::WirelessAccessPoint {
            true
        } else if o.kind == ObjectKind::Laptop {
            o.variant % 2 == 1
        } else {
            r.random_bool(
                if matches!(
                    o.kind,
                    ObjectKind::Mouse | ObjectKind::Printer | ObjectKind::Thermostat
                ) {
                    0.94
                } else {
                    0.65
                },
            )
        };
        Self {
            surface: if plastic {
                Surface::Plastic
            } else {
                Surface::Metal
            },
            case_slot: CASE + lot,
        }
    }
    pub(crate) fn tone(&self) -> &'static str {
        ["graphite", "gray", "pearl", "tinted"][self.case_slot - CASE]
    }
    pub(crate) fn case_label(&self, o: &IndoorObject) -> String {
        self.component_case_label(o.kind.class_name())
    }
    pub(crate) fn component_case_label(&self, class: &str) -> String {
        format!("{class}#finish{}", self.case_slot)
    }
    pub(crate) fn case_slot_for(&self, surface: Surface) -> Option<usize> {
        matches!(surface, Surface::Plastic | Surface::Metal).then_some(self.case_slot)
    }

    pub(crate) fn display_case_metrics(
        &self,
        surface: Surface,
        seed: u64,
    ) -> (&'static str, &'static str, Option<f32>) {
        let Some(slot) = self.case_slot_for(surface) else {
            return ("timber", "timber", None);
        };
        let finish = finish::Finish::sample(seed, surface, slot - CASE);
        let tone = if finish.process.exposed_alloy() {
            "silver"
        } else {
            self.tone()
        };
        (finish.process.name(), tone, Some(finish.roughness))
    }
    fn trim_slot(&self) -> usize {
        if self.case_slot == CASE {
            CASE + 3
        } else {
            CASE
        }
    }
    /// RF windows can match the anodized case tone while retaining a dielectric
    /// response. Metal badges also use the neutral alloy lots used for housings.
    pub(crate) fn lid_trim_slot(&self, surface: Surface, seed: u64) -> usize {
        let lot = super::super::domain::seed_unit(seed ^ u64::from_le_bytes(*b"CoverLot"));
        match surface {
            Surface::Plastic if lot < 0.60 => self.case_slot,
            Surface::Metal if lot < 0.40 => CASE + 1,
            Surface::Metal if lot < 0.73 => CASE + 2,
            _ => self.trim_slot(),
        }
    }
    pub(crate) fn trim_label(&self, o: &IndoorObject) -> String {
        format!("{}#finish{}", o.kind.class_name(), self.trim_slot())
    }
    pub(crate) fn pad_label(&self) -> String {
        format!("laptop#finish{}", self.case_slot - CASE + PAD)
    }
}

pub(super) fn install(
    scene: &IndoorManifest,
    images: &mut impl AssetStore<Image>,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    let keys: BTreeSet<_> = if let Some(selection) = selection {
        selection
            .finishes
            .iter()
            .filter(|&&(s, i)| supports(s, i))
            .copied()
            .collect()
    } else {
        let mut keys = BTreeSet::new();
        for o in &scene.objects {
            if o.kind == ObjectKind::MusicStand {
                use crate::scene::procedural_indoor::objects::public::music;
                if scene.generator_version >= music::FITTED_DESK_VERSION {
                    if let Some(desk) = music::Stand::at_version(o, scene.generator_version).punches
                    {
                        keys.insert((Surface::Metal, desk.finish_slot));
                    }
                }
                continue;
            }
            if o.kind == ObjectKind::StagePiano {
                // The naturals and accidentals reuse pearl and graphite molded-polymer stocks.
                keys.extend([
                    (Surface::Plastic, PIANO_NATURALS),
                    (Surface::Plastic, PIANO_ACCIDENTALS),
                ]);
                continue;
            }
            if matches!(
                o.kind,
                ObjectKind::VideoBar
                    | ObjectKind::SecurityCamera
                    | ObjectKind::WirelessAccessPoint
                    | ObjectKind::ConferenceCamera
            ) {
                let case = Housing::for_object(o);
                keys.extend([
                    (case.surface, case.case_slot),
                    (Surface::Plastic, LidStock::Lens.slot()),
                    (Surface::Plastic, LidStock::Bonded.slot()),
                ]);
                continue;
            }
            if matches!(
                o.kind,
                ObjectKind::TableMicrophoneArray | ObjectKind::CeilingMicrophoneArray
            ) {
                let case = Housing::for_object(o);
                keys.insert((case.surface, case.case_slot));
                if o.kind == ObjectKind::TableMicrophoneArray {
                    keys.insert((Surface::Plastic, LidStock::Lens.slot()));
                }
                continue;
            }
            if o.kind == ObjectKind::CheckoutCounter
                && crate::scene::procedural_indoor::objects::public::CheckoutForm::for_object(o)
                    .is_some()
            {
                let h = Housing::for_object(o);
                keys.insert((h.surface, h.case_slot));
                continue;
            }
            if scene.generator_version >= FINISH_VERSION
                && matches!(o.kind, ObjectKind::Monitor | ObjectKind::Display)
            {
                let housing = Housing::for_object(o);
                let display =
                    crate::scene::procedural_indoor::objects::computers::display_parameters(o);
                let mount = if o.kind == ObjectKind::Display {
                    Surface::Metal
                } else {
                    display.mount.finish
                };
                for surface in [display.casing, mount] {
                    if let Some(slot) = housing.case_slot_for(surface) {
                        keys.insert((surface, slot));
                    }
                }
                continue;
            }
            if !(matches!(
                o.kind,
                ObjectKind::Laptop
                    | ObjectKind::Keyboard
                    | ObjectKind::PcTower
                    | ObjectKind::Mouse
                    | ObjectKind::Thermostat
            ) || (o.kind == ObjectKind::Printer
                && scene.generator_version
                    >= crate::scene::procedural_indoor::objects::utilities::printer::OUTPUT_VERSION)) {
                continue;
            }
            let p = Housing::for_object(o);
            keys.insert((p.surface, p.case_slot));
            use crate::scene::procedural_indoor::objects::desktop::{self, pointer};
            if o.kind == ObjectKind::Mouse && scene.generator_version >= pointer::INTRODUCED {
                keys.insert((Surface::Plastic, p.trim_slot()));
                let input = desktop::parameters(o);
                if let Some(finish) = input
                    .trackball
                    .then(|| pointer::PointerProgram::sample(o, &input).control.ball())
                    .flatten()
                {
                    keys.insert((Surface::Plastic, BALL + finish as usize));
                }
            } else if matches!(o.kind, ObjectKind::Printer | ObjectKind::Thermostat)
                || (o.kind == ObjectKind::PcTower
                    && scene.generator_version >= desktop::tower::INTRODUCED
                    && desktop::tower::installed(o))
            {
                keys.insert((Surface::Plastic, p.trim_slot()));
            }
            if o.kind == ObjectKind::Laptop {
                keys.insert((Surface::Plastic, p.case_slot - CASE + PAD));
                use crate::scene::procedural_indoor::objects::computers;
                if scene.generator_version >= computers::exterior::INTRODUCED {
                    let style = computers::exterior::CoverStyle::sample(o, &p);
                    if let Some(key) = style.finish(&p, o.seed) {
                        keys.insert(key);
                    }
                }
                if scene.generator_version >= computers::lid::INTRODUCED {
                    let face = computers::parameters(o)
                        .lid_face(o, scene.generator_version)
                        .unwrap();
                    keys.extend(face.stocks().map(|stock| (Surface::Plastic, stock.slot())));
                }
            }
        }
        keys
    };
    for (s, slot) in keys {
        if let Some(stock) = LidStock::from_slot(slot) {
            variants.insert(
                (s, slot),
                materials.add(stock.material(scene.material_seed())),
            );
            continue;
        }
        if (BALL..BALL + LOTS).contains(&slot) {
            let finish = BallFinish::ALL[slot - BALL];
            variants.insert(
                (s, slot),
                materials.add(finish.material(scene.material_seed())),
            );
            continue;
        }
        let pad = slot >= PAD;
        let lot = slot - if pad { PAD } else { CASE };
        let mut r = stream(scene.material_seed(), 0x4b42434841530000 | lot as u64);
        let v = match lot {
            0 => r.random_range(0.15..0.32),
            1 => r.random_range(0.52..0.75),
            2 => r.random_range(0.75..0.90),
            _ => r.random_range(0.31..0.51),
        };
        let color = if lot == 3 {
            [
                Vec3::new(0.76, 0.86, 1.),
                Vec3::new(0.80, 1., 0.90),
                Vec3::new(1., 0.83, 0.75),
            ][r.random_range(0..3)]
                * v
        } else {
            Vec3::new(
                v,
                v * r.random_range(0.96..1.0),
                v * r.random_range(0.94..1.0),
            )
        };
        let roughness = if pad {
            r.random_range(0.31..0.51)
        } else {
            r.random_range(0.37..0.63)
        };
        let color = color * if pad { r.random_range(0.82..0.96) } else { 1. };
        let mut material = StandardMaterial {
            base_color: Color::srgb(color.x, color.y, color.z),
            perceptual_roughness: roughness,
            metallic: if s == Surface::Metal { 0.88 } else { 0. },
            ..default()
        };
        if !pad && scene.generator_version >= FINISH_VERSION {
            let detail = scene.appearance.as_ref().map_or(1., |s| s.material_detail);
            finish::Finish::sample(scene.material_seed(), s, lot).apply(
                &mut material,
                images,
                detail,
            );
        }
        variants.insert((s, slot), materials.add(material));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        layout::IndoorLayout,
        objects::{audit, build_manifest_object, desktop},
    };

    #[test]
    fn displays_share_installed_case_stock_without_changing_triangles_or_semantics() {
        let mut scene =
            IndoorManifest::generate_with_humans(42002, IndoorLayout::OpenOffice, 0.65, 0, 0.)
                .unwrap();
        scene.objects = (0..96)
            .flat_map(|seed| {
                [ObjectKind::Monitor, ObjectKind::Display].map(|kind| audit::fixture(kind, seed))
            })
            .collect();
        let mut demanded = BTreeSet::new();
        for o in &scene.objects {
            let current = build_manifest_object(&scene, o);
            let old = crate::scene::procedural_indoor::objects::build_object_at_version(
                o,
                None,
                FINISH_VERSION - 1,
            );
            assert_eq!(old.parts.len(), current.parts.len());
            for (((surface, label), part), ((previous_surface, previous_label), previous)) in
                current.parts.iter().zip(&old.parts)
            {
                assert_eq!(surface, previous_surface);
                assert_eq!(label.split('#').next(), previous_label.split('#').next());
                assert_eq!(part.positions, previous.positions);
                assert_eq!(part.normals, previous.normals);
                assert_eq!(part.uvs, previous.uvs);
                assert_eq!(part.indices, previous.indices);
                if matches!(surface, Surface::Plastic | Surface::Metal) {
                    let slot = finish_slot(*surface, label).unwrap();
                    assert!(supports(*surface, slot));
                    assert!(!supports(
                        *surface,
                        finish_slot(*surface, previous_label).unwrap()
                    ));
                    demanded.insert((*surface, slot));
                } else {
                    assert_eq!(label, previous_label);
                }
            }
        }
        let selection = MaterialSelection {
            surfaces: default(),
            direct_surfaces: default(),
            finishes: demanded.clone(),
        };
        let (mut images, mut materials) = (
            Assets::<Image>::default(),
            Assets::<StandardMaterial>::default(),
        );
        let (mut all, mut selected) = (BTreeMap::new(), BTreeMap::new());
        install(&scene, &mut images, &mut materials, None, &mut all);
        assert!(all.keys().eq(demanded.iter()));
        assert_eq!(images.len(), 2 * demanded.len());
        install(
            &scene,
            &mut images,
            &mut materials,
            Some(&selection),
            &mut selected,
        );
        assert!(all.keys().eq(selected.keys()));
        for key in &demanded {
            let m = materials.get(&all[key]).unwrap();
            let n = materials.get(&selected[key]).unwrap();
            assert_eq!(
                (m.base_color, m.metallic, m.uv_transform),
                (n.base_color, n.metallic, n.uv_transform)
            );
            for (a, b) in [
                (&m.normal_map_texture, &n.normal_map_texture),
                (&m.metallic_roughness_texture, &n.metallic_roughness_texture),
            ] {
                assert_eq!(
                    images.get(a.as_ref().unwrap()).unwrap().data,
                    images.get(b.as_ref().unwrap()).unwrap().data
                );
            }
        }
        scene.generator_version = FINISH_VERSION - 1;
        let mut legacy = BTreeMap::new();
        install(&scene, &mut images, &mut materials, None, &mut legacy);
        assert!(legacy.is_empty());
        scene.objects = vec![audit::fixture(ObjectKind::Laptop, 8)];
        install(&scene, &mut images, &mut materials, None, &mut legacy);
        assert!(!legacy.is_empty());
        assert!(legacy
            .values()
            .all(|h| materials.get(h).unwrap().normal_map_texture.is_none()));
    }

    #[test]
    fn polished_trackballs_resolve_identically_in_selected_and_full_materials() {
        let mut scene =
            IndoorManifest::generate_with_humans(93401, IndoorLayout::Mixed, 0.65, 1, 0.).unwrap();
        scene.objects = (0..160)
            .map(|seed| audit::fixture(ObjectKind::Mouse, seed))
            .collect();
        let mut selection = MaterialSelection {
            surfaces: default(),
            finishes: default(),
            direct_surfaces: default(),
        };
        for o in &scene.objects {
            let assembly = build_manifest_object(&scene, o);
            for (surface, label) in assembly.parts.keys() {
                if let Some(slot) = label.split_once("#finish").map(|(_, s)| s.parse().unwrap()) {
                    selection.select_finish(*surface, slot);
                }
            }
        }
        let mut assets = Assets::<StandardMaterial>::default();
        let (mut all, mut selected) = (BTreeMap::new(), BTreeMap::new());
        let mut images = Assets::<Image>::default();
        install(&scene, &mut images, &mut assets, None, &mut all);
        install(
            &scene,
            &mut images,
            &mut assets,
            Some(&selection),
            &mut selected,
        );
        assert!(all.keys().eq(selected.keys()));
        for slot in BALL..BALL + 4 {
            let key = (Surface::Plastic, slot);
            let full = assets.get(&all[&key]).unwrap();
            let partial = assets.get(&selected[&key]).unwrap();
            assert_eq!(full.base_color, partial.base_color);
            assert_eq!(full.perceptual_roughness, partial.perceptual_roughness);
            assert!((0.14..0.29).contains(&full.perceptual_roughness));
            assert_eq!(full.metallic, 0.);
        }
        scene.generator_version = desktop::pointer::INTRODUCED - 1;
        let mut legacy = BTreeMap::new();
        install(&scene, &mut images, &mut assets, None, &mut legacy);
        assert!(legacy.keys().all(|&(_, slot)| slot < BALL));
    }
}
