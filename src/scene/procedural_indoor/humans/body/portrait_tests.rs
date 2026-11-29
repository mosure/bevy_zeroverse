use super::super::{grooming::FacialHairStyle, sample_person, HumanPoseKind};
use super::*;

fn actor(seed: u64) -> IndoorHuman {
    sample_person(
        seed,
        0,
        Vec3::ZERO,
        0.,
        HumanPoseKind::StandingRelaxed,
        None,
        false,
    )
}
#[test]
fn repeated_actor_seeds_keep_their_own_pigment_charts() {
    let a = actor(11);
    let mut b = a.clone();
    b.id += 1;
    for surface in [HumanSurface::Eye, HumanSurface::FacialHair] {
        assert_ne!(a.material_key(surface), b.material_key(surface));
    }
    assert_eq!(
        a.material_key(HumanSurface::Top),
        b.material_key(HumanSurface::Top)
    );
}
#[test]
fn fitted_grooms_keep_anatomy_and_pose_on_actual_anny_bodies() {
    let mut total = [0; 5];
    for seed in [17, 77] {
        let mut person = actor(seed);
        let a = person.appearance.as_mut().unwrap();
        a.face.stubble = 0.72;
        a.face.groom = None;
        let control = build_uncached(&person, reference());
        for (i, style) in [
            FacialHairStyle::Stubble,
            FacialHairStyle::Boxed,
            FacialHairStyle::Goatee,
            FacialHairStyle::Moustache,
            FacialHairStyle::Chinstrap,
        ]
        .into_iter()
        .enumerate()
        {
            person.appearance.as_mut().unwrap().face.groom =
                Some(super::super::grooming::FacialGroom {
                    style,
                    ..super::super::grooming::FacialGroom::sample(seed)
                });
            let mesh = build_uncached(&person, reference());
            assert_eq!(control.local_joints, mesh.local_joints);
            assert_eq!(control.local_head_rotation, mesh.local_head_rotation);
            for surface in [
                HumanSurface::Eye,
                HumanSurface::Lip,
                HumanSurface::Top,
                HumanSurface::Shoes,
            ] {
                assert_eq!(
                    control.parts[&surface].positions,
                    mesh.parts[&surface].positions
                );
            }
            let hair = &mesh.parts[&HumanSurface::FacialHair];
            let area: f32 = hair
                .indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| {
                    let [a, b, c] = tri.map(|i| Vec3::from_array(hair.positions[i as usize]));
                    (b - a).cross(c - a).length() * 0.5
                })
                .sum();
            assert!((0.00005..0.044).contains(&area), "{style:?} area {area}");
            total[i] += (area * 1e6) as u32;
            assert!(hair.uvs.iter().flatten().all(|v| v.is_finite()));
        }
    }
    assert!(
        total[3] < total[1] / 2 && total[2] < total[0] && total[4] < total[0],
        "{total:?}"
    );
    println!(
        "summed beard surface mm², 2 people, stubble/boxed/goatee/moustache/chinstrap = {total:?}"
    );
}

#[test]
#[ignore = "matched uncached human mesh timing"]
fn benchmark_fitted_people() {
    let fitted: Vec<_> = (0..500)
        .map(actor)
        .filter(|h| {
            h.appearance
                .as_ref()
                .is_some_and(|a| a.face.groom.is_some() && a.garment.pocket_cut.is_some())
        })
        .take(8)
        .collect();
    assert_eq!(fitted.len(), 8);
    let mut legacy = fitted.clone();
    for p in &mut legacy {
        let a = p.appearance.as_mut().unwrap();
        a.face.groom = None;
        a.garment.pocket_cut = None;
        a.hair_program.tie = None;
    }
    let build_batch = |actors: &[IndoorHuman]| {
        let now = std::time::Instant::now();
        let triangles: usize = actors
            .iter()
            .map(|p| {
                let mesh = build_uncached(p, reference());
                mesh.parts
                    .values()
                    .map(|g| g.indices.len() / 3)
                    .sum::<usize>()
            })
            .sum();
        (now.elapsed().as_secs_f64(), triangles)
    };
    let mut times = [Vec::new(), Vec::new()];
    let mut triangles = [0; 2];
    for rep in 0..9 {
        for k in [rep % 2, 1 - rep % 2] {
            let (sec, count) = build_batch(if k == 0 { &legacy } else { &fitted });
            triangles[k] = count;
            if rep > 0 {
                times[k].push(sec * 1000. / fitted.len() as f64);
            }
        }
    }
    for batch in &mut times {
        batch.sort_by(f64::total_cmp);
    }
    println!("matched uncached actor builds (8 people, 8 timed batches each); legacy ms/actor {:?}; fitted {:?}; total triangles {triangles:?}",times[0],times[1]);
}

#[cfg(not(target_arch = "wasm32"))]
mod optical;
