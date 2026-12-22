use super::{super::*, sample};
use crate::scene::procedural_indoor::{
    humans::{body, build_human},
    layout::IndoorLayout,
    materials::human::complexion,
};
use std::collections::{HashMap, HashSet};

// Measure both projected colour charts where the emitted polygons share
// a position. The guide itself is deliberately not used as the oracle.
fn survey(seeds: impl Iterator<Item = u64>) {
    let mut n = 0;
    let mut total = 0;
    let mut large = [0; 2];
    let mut delta = [0_f64; 2];
    let mut changed = 0;
    for seed in seeds {
        let room = IndoorManifest::generate_with_humans(seed, IndoorLayout::Coworking, 0.52, 0, 1.)
            .unwrap();
        let mut images = Assets::<Image>::default();
        let faces = complexion::install(&room, &mut images);
        let mut lines = GroomLines::default();
        for person in &room.humans {
            if person
                .appearance
                .as_ref()
                .is_some_and(|p| p.face.stubble > 0. && p.face.groom.is_some())
            {
                let fitted = body::build_expressive(person);
                lines.record(person.id, &fitted.groom_binding);
            }
        }
        let before = install(&room, &mut images, &faces, &GroomLines::default());
        let after = install(&room, &mut images, &faces, &lines);
        let standalone = install(
            &room,
            &mut images,
            &faces,
            &body::palette_grooms(&room.humans),
        );
        for person in &room.humans {
            let id = person.id;
            let Some(reference) = before.get(&id) else {
                continue;
            };
            let data =
                |handle: &Handle<Image>| images.get(handle).unwrap().data.as_deref().unwrap();
            let old = data(&reference.color);
            let new = data(&after[&id].color);
            assert_eq!(new.len(), old.len());
            assert!(
                new == data(&standalone[&id].color),
                "palette and fitted paths disagree for {seed} {id}"
            );
            assert!(new.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
            let body = build_human(person);
            let Some(groom) = body.parts.get(&HumanSurface::FacialHair) else {
                continue;
            };
            let skin = &body.parts[&HumanSurface::Skin];
            let positions: HashMap<_, _> = skin
                .positions
                .iter()
                .zip(&skin.uvs)
                .map(|(p, uv)| (p.map(f32::to_bits), *uv))
                .collect();
            let mut used = HashSet::new();
            let layer = data(&faces[&id].color).as_chunks::<4>().0;
            let maps = [old, new].map(|x| x.as_chunks::<4>().0);
            for (&p, &uv) in groom.positions.iter().zip(&groom.uvs) {
                let key = p.map(f32::to_bits);
                let Some(&point) = positions.get(&key) else {
                    continue;
                };
                if !used.insert(key) {
                    continue;
                }
                let bare = sample(layer, point.into());
                for (i, map) in maps.iter().enumerate() {
                    let jump = (sample(map, uv.into()) - bare).abs().max_element();
                    delta[i] += jump as f64;
                    large[i] += usize::from(jump > 10.);
                }
                total += 1;
            }
            let modified = maps[0]
                .iter()
                .zip(maps[1])
                .take((SIZE * SIZE) as usize)
                .filter(|(a, b)| a != b)
                .count();
            assert!(modified < (SIZE * SIZE) as usize / 3);
            changed += modified;
            n += 1;
        }
    }
    eprintln!("BEARD_BORDER wearers={n} edges={total} mean_step={:?} over_ten={large:?} modified_texels={changed}",delta.map(|v|v/total as f64));
    assert!(total > 100 && delta[1] * 2. < delta[0]);
    assert!(large[0] > 0 && changed > 0);
    assert_eq!(large[1], 0, "a visible step remains at the fitted edge");
}

#[test]
fn cheek_pigment_meets_the_actual_groom_boundary() {
    // Sample several rooms so a seating change cannot remove the only
    // wearer whose groom crosses a high-contrast cheek texel.
    survey(547..552);
}

#[test]
#[ignore = "compare both sides of the clipped facial hair over a variety of fits"]
fn fitted_beard_edge_survey() {
    survey(543..600);
}
