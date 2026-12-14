use super::*;
use crate::scene::procedural_indoor::humans::grooming::FacialGroom;

/// Count the actual shared vertices of the beard and adjacent bare skin.
/// Where an anatomical clip truncates the chart we still want those vertices
/// to be close to the edge of the pigment field, even on a narrow face.
fn seam(person: &IndoorHuman, cut: FacialGroom, metrics: &mut [usize; 4]) {
    let mesh = build_uncached(person, reference());
    let skin: std::collections::HashSet<_> = mesh.parts[&HumanSurface::Skin]
        .positions
        .iter()
        .map(|p| p.map(f32::to_bits))
        .collect();
    let hair = &mesh.parts[&HumanSurface::FacialHair];
    let mut seen = std::collections::HashSet::new();
    for (p, uv) in hair.positions.iter().zip(&hair.uvs) {
        let bits = p.map(f32::to_bits);
        if !seen.insert(bits) {
            continue;
        }
        let point = FacialGroom::chart_point(Vec2::from_array(*uv));
        let d = -cut.field(point);
        if skin.contains(&bits) {
            metrics[0] += 1;
            metrics[1] += usize::from(d > 0.003);
            metrics[2] += usize::from(d > 0.008);
        } else {
            metrics[3] += usize::from(d > 0.003);
        }
    }
}
fn compare(people: u64) {
    let mut before = [0; 4];
    let mut after = [0; 4];
    for seed in 0..people {
        let mut person = actor(seed);
        let cut = FacialGroom {
            style: [
                FacialHairStyle::Stubble,
                FacialHairStyle::Boxed,
                FacialHairStyle::Chinstrap,
            ][(seed % 3) as usize],
            ..FacialGroom::sample(seed)
        };
        let face = &mut person.appearance.as_mut().unwrap().face;
        face.stubble = 0.72;
        face.groom = Some(cut);
        assert!(face.portrait.is_some());
        seam(&person, cut, &mut after);
        person.appearance.as_mut().unwrap().face.portrait = None;
        seam(&person, cut, &mut before);
    }
    println!("{people} actors shared seam positions, dark beyond 3/8mm and interior samples: {before:?} -> {after:?}");
    assert!(before[1] > 0 && after[1] * 2 < before[1]);
    assert!(after[2] * 20 < before[2]);
    assert!(after[0] * 2 > before[0] && after[3] * 2 > before[3]);
}
#[test]
fn fitted_cheeks_fade_into_the_skin_in_profile() {
    compare(6);
}
#[test]
#[ignore = "population of fitted face and beard boundaries"]
fn fitted_cheek_population() {
    compare(96);
}
