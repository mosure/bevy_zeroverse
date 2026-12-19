use super::*;
use crate::scene::procedural_indoor::{
    architecture::{fixture_half_extents, fixture_positions},
    materials::Surface,
    objects::services::bench,
    validation::validate_layout,
};
use std::collections::BTreeSet;

#[test]
fn grouping_pots_after_seating_respects_installed_parasols() {
    use crate::scene::procedural_indoor::{objects::tables::bistro, validation::validate_geometry};
    let s = IndoorManifest::generate_with_humans(9_682_321, IndoorLayout::Courtyard, 0., 0, 0.1)
        .unwrap();
    validate_layout(&s).unwrap();
    validate_geometry(&s).unwrap();
    let shades = bistro::installations(&s).count();
    assert_eq!(shades, 2);
    // The tall bamboo used to move under a valance once both tables
    // had passed their initial fit checks. Keep the plant as well.
    let bamboo = s
        .objects
        .iter()
        .find(|o| o.kind == ObjectKind::Plant && o.size.y > 2.7)
        .unwrap();
    assert!(s.placement_clear(bamboo, 0.));
}

#[test]
fn courtyard_has_clear_entrance_weatherproof_furniture_paving_and_supported_lights() {
    let mut species = BTreeSet::new();
    let mut layouts = BTreeSet::new();
    let mut spans = Vec::new();
    let mut bedded_rooms = 0;
    for seed in 0..32 {
        let density = [0., 0.65, 1.][seed as usize % 3];
        let s = IndoorManifest::generate_with_humans(
            seed,
            IndoorLayout::Courtyard,
            density,
            if seed < 6 { 3 } else { 0 },
            0.25,
        )
        .unwrap();
        validate_layout(&s).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        let e = s.envelope.as_ref().unwrap();
        let roof = e.courtyard.unwrap();
        assert!(e
            .walls
            .iter()
            .all(|wall| wall.facade.as_ref().is_none_or(|f| f.shade
                == crate::scene::procedural_indoor::architecture::facade::Shade::None
                && f.treatment.is_none())));
        assert!(e.walls.iter().all(|wall| wall.lining.as_ref().is_none_or(|s|
            s.stock != crate::scene::procedural_indoor::envelope::lining::LiningStock::AcousticFabric)));
        let area = roof.open_area_m2() / s.room_size.xz().element_product();
        spans.push(area);
        // A single entrance gallery can have two bays and three supports.
        assert!(e.pillars.len() >= 3);
        for light in fixture_positions(&s)
            .into_iter()
            .filter(|p| p.z < s.room_size.z * 0.5)
        {
            let half = fixture_half_extents(&s, light).xz();
            assert!(!roof.overlaps(light.xz() - half, light.xz() + half));
        }
        let floor = &s.program.as_ref().unwrap().materials[Surface::Floor as usize];
        floor.validate().unwrap();
        assert!(floor.roughness >= 0.65 && floor.carpet.is_none());
        layouts.insert(format!("{:?}", floor.flooring.as_ref().unwrap().layout));
        let p = &s.functional_programs()[0];
        assert!(p.members.iter().any(|&i| matches!(
            s.objects[i].kind,
            ObjectKind::Plant | ObjectKind::PlantingBed
        )));
        bedded_rooms += usize::from(
            s.objects
                .iter()
                .any(|o| o.kind == ObjectKind::PlantingBed && !o.neighbor),
        );
        for o in s.objects.iter().filter(|o| !o.neighbor) {
            match o.kind {
                ObjectKind::Bench => {
                    if let Some(dining) = crate::scene::procedural_indoor::objects::tables::garden::GardenFurniture::for_object(o) {
                        assert_eq!(bench::parameters(o).seat, dining.deck);
                        continue;
                    }
                    if o.variant == bench::CLUB {
                        assert!(bench::terrace::paired(
                            o,
                            &s.objects[o.interaction_target.unwrap()]
                        ));
                        assert_eq!(bench::parameters(o).seat, Surface::FabricAlt);
                        continue;
                    }
                    assert_eq!(o.variant, bench::OUTDOOR);
                    assert!(matches!(
                        bench::parameters(o).seat,
                        Surface::Wood | Surface::Concrete | Surface::Metal
                    ));
                }
                ObjectKind::Plant => {
                    species.insert(o.variant);
                }
                ObjectKind::PlantingBed => {
                    let (lo, hi) = o.bounds();
                    if crate::scene::procedural_indoor::plants::bed::wall::stock(o).is_some() {
                        assert!(s.wall_attachment_clear(o));
                        assert!(
                            lo.y > 0.47
                                && !(lo.xz().cmplt(roof.max).all()
                                    && hi.xz().cmpgt(roof.min).all())
                        );
                    } else {
                        assert!(lo.xz().cmpge(roof.min).all() && hi.xz().cmple(roof.max).all());
                    }
                }
                _ => {}
            }
        }
        if seed == 0 {
            let replay: IndoorManifest =
                serde_json::from_slice(&serde_json::to_vec(&s).unwrap()).unwrap();
            assert_eq!(s, replay);
            assert_eq!(
                s,
                IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::Courtyard,
                    density,
                    3,
                    0.25
                )
                .unwrap()
            );
            let mut invalid = s.clone();
            invalid.envelope.as_mut().unwrap().courtyard = None;
            assert!(validate_layout(&invalid).is_err());
            let mut unsupported = s.clone();
            unsupported.envelope.as_mut().unwrap().pillars.clear();
            assert!(validate_layout(&unsupported).is_err());
            let mut obstruction = s.clone();
            let col = &mut obstruction.envelope.as_mut().unwrap().pillars[0];
            let r = &p.reservations[0];
            col.center = (r.max + r.min) * 0.5;
            assert!(validate_layout(&obstruction).is_err());
        }
    }
    assert!(species.len() >= 8 && layouts.len() >= 3);
    assert!((10..32).contains(&bedded_rooms), "{bedded_rooms}");
    assert!(spans.iter().copied().fold(0., f32::max) - spans.into_iter().fold(1., f32::min) > 0.12);
}

#[test]
fn courtyard_bedded_vegetation_satisfies_sparse_garden_program() {
    let scene =
        IndoorManifest::generate_with_humans(53250, IndoorLayout::Courtyard, 0., 3, 0.).unwrap();
    validate_layout(&scene).unwrap();
    assert_eq!(
        scene.functional_programs()[0].required,
        [ObjectKind::PlantingBed]
    );
}

#[test]
fn courtyard_low_foliage_stays_above_the_bed_base() {
    let scene =
        IndoorManifest::generate_with_humans(53735, IndoorLayout::Courtyard, 0.35, 4, 0.4).unwrap();
    assert!(scene
        .objects
        .iter()
        .any(|o| o.kind == ObjectKind::PlantingBed));
    crate::scene::procedural_indoor::validation::validate_geometry(&scene).unwrap();
}

#[test]
fn courtyard_decks_use_exterior_wood_with_metric_board_widths() {
    let mut width = [1_f32, 0.];
    let mut directions = BTreeSet::new();
    let mut count = 0;
    for seed in 0..96 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let floor = &s.program.as_ref().unwrap().materials[Surface::Floor as usize];
        floor.validate().unwrap();
        let finish = floor.flooring.as_ref().unwrap();
        assert!(floor.carpet.is_none() && floor.roughness >= 0.65);
        if s.floor_style == 0 {
            count += 1;
            let wood = floor.wood.as_ref().unwrap();
            assert!(wood.clearcoat <= 0.08 && wood.pore_fill <= 0.51);
            let w = floor.period_m / finish.cells[0] as f32;
            assert!(
                (0.084..0.183).contains(&w) && (0.004..=0.009).contains(&floor.joint_width),
                "{floor:?}"
            );
            width = [width[0].min(w), width[1].max(w)];
            directions.insert(finish.laying.as_ref().unwrap().turn_radians.to_bits());
        } else {
            assert_eq!(s.floor_style, 2);
            assert!(floor.mineral.is_some());
        }
    }
    eprintln!("96 courtyard lots with {count} decks, board width {width:?}");
    assert!((15..50).contains(&count) && width[1] - width[0] > 0.075 && directions.len() == 3);
}
