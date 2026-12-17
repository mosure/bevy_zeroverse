//! Site small containers on the hardscape. Wait for the actual table aprons
//! and seats, which both cut the lawn and reserve access to the furniture.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::{courtyard::ground::GardenField, polygon},
    materials::exterior::ground::Cover,
};
use rand::seq::IteratorRandom;

fn radius(o: &IndoorObject) -> f32 {
    o.size.xz().min_element() * 0.5
}

fn plants(scene: &IndoorManifest) -> impl Iterator<Item = &IndoorObject> {
    scene.functional_programs()[0]
        .members
        .iter()
        .map(|&id| &scene.objects[id])
        .filter(|o| {
            matches!(o.kind, ObjectKind::Plant | ObjectKind::PlantingBed) && o.support.is_none()
        })
}

fn isolated(scene: &IndoorManifest, pot: &IndoorObject) -> bool {
    let at = pot.position.xz();
    let edge = radius(pot) + 0.64;
    (scene.room_size.xz() * 0.5 - at.abs()).min_element() > edge
        && scene
            .envelope
            .as_ref()
            .unwrap()
            .pillars
            .iter()
            .all(|p| p.center.distance_squared(at) > (p.radius + edge).powi(2))
        && !plants(scene).any(|other| {
            pot.id != other.id
                && at.distance_squared(other.position.xz())
                    <= (radius(pot) + radius(other) + 0.50).powi(2)
        })
}

fn lawn(scene: &IndoorManifest, roof: &CourtyardRoof) -> Vec<[Vec2; 4]> {
    let mut grass = vec![];
    if let Some(field) = GardenField::sample(scene, roof)
        .filter(|f| matches!(f.cover, Cover::Lawn | Cover::DryGrass))
    {
        field.tiles(scene, |tile, inside| {
            if inside {
                grass.push(tile);
            }
        });
    }
    grass
}

pub(super) fn group(
    scene: &mut IndoorManifest,
    roof: &CourtyardRoof,
    structure: &PlacementStructure,
) {
    // Never detach an accent from its host. Recheck proximity after each
    // placement so a newly formed pair stays together as well.
    let pots: Vec<_> = plants(scene)
        .filter(|o| o.kind == ObjectKind::Plant)
        .map(|o| o.id)
        .collect();
    if pots.is_empty() {
        return;
    }
    let grass = lawn(scene, roof);
    let half = scene.room_size.xz() * 0.5;
    let posts = &scene.envelope.as_ref().unwrap().pillars;
    let mut rng = stream(scene.seed, u64::from_le_bytes(*b"PotVerge"));
    for id in pots {
        let pot = &scene.objects[id];
        let at = pot.position.xz();
        if !isolated(scene, pot)
            || pot.interaction_target.is_some()
            || scene
                .objects
                .iter()
                .any(|o| o.support == Some(id) || o.interaction_target == Some(id))
            || !(pot.size.y < 0.80 || grass.iter().any(|p| polygon::contains(p, at, 0.)))
            || !rng.random_bool(0.87)
        {
            continue;
        }
        let mut trial = pot.clone();
        for _ in 0..12 {
            // Mix pairs with colonnade and parapet planting. If none fits,
            // retain the original site and the entire furniture program.
            let anchor = match rng.random_range(0..5) {
                0 | 1 => plants(scene)
                    .filter(|o| o.id != id && o.size.y >= 0.47)
                    .choose(&mut rng)
                    .map(|o| (o.position.xz(), radius(o))),
                2 | 3 => posts.iter().choose(&mut rng).map(|p| (p.center, p.radius)),
                _ => None,
            };
            let offset = radius(pot) + rng.random_range(0.10..0.39);
            let site = if let Some((base, r)) = anchor {
                base + Vec2::from_angle(rng.random_range(-PI..PI)) * (offset + r)
            } else {
                let axis = rng.random_range(0..2);
                let mut p = at;
                p[axis] = at[axis].signum() * (half[axis] - offset);
                p[1 - axis] += rng.random_range(-1.2..1.2);
                p
            };
            if grass.iter().any(|poly| {
                polygon::contains(poly, site, 0.)
                    || polygon::edges(poly)
                        .any(|(a, b)| polygon::point_segment(site, a, b) < radius(pot))
            }) {
                continue;
            }
            trial.position.x = site.x;
            trial.position.z = site.y;
            if scene.placement_clear_with_structure(&trial, 0.035, false, structure) {
                scene.objects[id].position = trial.position;
                break;
            }
        }
    }
}

#[test]
fn courtyard_keeps_specimens_but_rarely_leaves_lone_small_pots_or_pots_on_turf() {
    let (mut small, mut separate, mut turf, mut lawn_solos, mut tall) = (0, 0, 0, 0, 0);
    for seed in 0..192 {
        let s = IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
            .unwrap();
        let grass = lawn(&s, &s.envelope.as_ref().unwrap().courtyard.unwrap());
        for o in plants(&s).filter(|o| o.kind == ObjectKind::Plant) {
            let alone = isolated(&s, o);
            if o.size.y < 0.80 {
                small += 1;
                separate += usize::from(alone);
            } else if alone {
                tall += 1;
            }
            if grass
                .iter()
                .any(|p| polygon::contains(p, o.position.xz(), 0.))
            {
                turf += 1;
                lawn_solos += usize::from(alone);
            }
        }
    }
    eprintln!(
        "courtyard isolated pots: short {separate}/{small}, lawn {lawn_solos}/{turf}, tall {tall}"
    );
    assert!(small > 80 && separate * 6 < small);
    assert!(turf > 20 && lawn_solos * 4 < turf && tall > 80);
}
