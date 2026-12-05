//! Spin extraction on a front loader. The loaded wall, lifters and basket turn
//! on one spindle behind the locked glass. The rear plenum and boot are fixed.
use super::*;
use crate::scene::procedural_indoor::motion::{construction::rigid, MotionKind};

pub(in super::super) fn install_extraction(
    a: &mut Assembly,
    o: &IndoorObject,
    m: &Machine,
    pocket: usize,
    steel: &str,
    lifters: Lifters,
) {
    let p = &m.pockets[pocket];
    let tf = m.porthole_frame(p);
    let class = o.kind.class_name();
    // The lip overlaps the basket mouth radially with a small axial running gap.
    // This closes the glimpse behind the boot without creating touching faces.
    a.part(Surface::Rubber, class).lathe(
        &[(p.radius_m * 0.89, -0.044), (p.radius_m * 0.798, -0.043)],
        N,
        tf,
    );
    plenum(a, class, p, tf);

    let seed = o.seed ^ u64::from_le_bytes(*b"WashSpin") ^ (pocket as u64).rotate_left(37);
    let build = |a: &mut Assembly| {
        let g = a.part(Surface::Metal, steel);
        basket(g, m, p, (p.radius_m * 0.815, -0.049));
        lifters.build(g, tf.translation, p);
        packed_load(a, tf.translation, p, lifters, seed);
    };
    if a.motion_selected(MotionKind::WasherSpin, seed) {
        let [lo, hi] = a.motion_policy.as_ref().unwrap().washer_spin_turns;
        let mut r = stream(seed, u64::from_le_bytes(*b"WashRate"));
        let turns = r.random_range(lo..=hi);
        let angle = turns * TAU * if r.random_bool(0.5) { 1. } else { -1. };
        let mut joint = rigid(
            MotionKind::WasherSpin,
            seed,
            tf.translation,
            Vec3::Z,
            angle,
            Vec3::ZERO,
        );
        joint.washer_pocket = Some(pocket);
        let mut moving = Assembly::default();
        build(&mut moving);
        a.articulated(moving, joint);
    } else {
        build(a);
    }
}

fn packed_load(a: &mut Assembly, origin: Vec3, p: &Pocket, lifters: Lifters, seed: u64) {
    let mut rng = stream(seed, u64::from_le_bytes(*b"WashFold"));
    let radius = p.radius_m * 1.08;
    let pitch = TAU / lifters.count as f32;
    const SLICES: usize = 6;
    use crate::scene::procedural_indoor::materials::garment_stock::damp_slot;
    let mut sort = stream(seed, u64::from_le_bytes(*b"WashSort"));
    let primary = format!("clothes#finish{}", damp_slot(p.fabric_slot, false));
    let second = sort
        .random_bool(0.30 + 0.55 * f64::from(p.load_fraction))
        .then(|| {
            (
                sort.random_range(0..lifters.count),
                format!("clothes#finish{}", damp_slot(p.fabric_slot, true)),
            )
        });
    // Each bundle sits in the clear bay between consecutive lifters. Its
    // underside is the drum itself. The four exposed edges end on its facets.
    for i in 0..lifters.count {
        let label = second
            .as_ref()
            .filter(|(bay, _)| *bay == i)
            .map_or(primary.as_str(), |(_, l)| l.as_str());
        let g = a.part(Surface::Fabric, label);
        let margin = lifters.half_angle + 0.057;
        let available = pitch - 2. * margin;
        let span = available * (0.38 + 0.32 * p.load_fraction + rng.random_range(0.10..0.31));
        let slack = available - span;
        let start = p.phase_rad + pitch * i as f32 + margin;
        let offsets = [rng.random_range(0.04..0.96), rng.random_range(0.04..0.96)];
        let crest = rng.random_range(0.32..0.68);
        let full = radius * (0.11 + 0.33 * p.load_fraction) * rng.random_range(0.76..1.18);
        let front = rng.random_range(-0.161..-0.116);
        let back = -p.depth_m + rng.random_range(0.034..0.082);
        let phase = rng.random_range(0.0..TAU);
        let folds = rng.random_range(1.2..2.4);
        let arc = radius * span;
        let strips: [[[Vec3; 2]; 3]; SLICES + 1] = std::array::from_fn(|k| {
            let u = k as f32 / SLICES as f32;
            let crest_distance = if u < crest {
                (crest - u) / crest
            } else {
                (u - crest) / (1. - crest)
            };
            let taper = 0.23 + 0.77 * (FRAC_PI_2 * crest_distance).cos();
            std::array::from_fn(|j| {
                let v = j as f32 * 0.5;
                let theta = start + span * u + slack * (offsets[0] + (offsets[1] - offsets[0]) * v);
                let dir = Vec2::from_angle(theta).extend(0.);
                let wall = wall_radius(radius, theta);
                let wave = (u * TAU * folds + phase + 2.9 * v).sin();
                let thick = full * taper * (0.72 + 0.20 * wave + 0.16 * (PI * v).sin());
                let reach = 1. - 0.22 * crest_distance * crest_distance;
                let z = back + (front - back) * v * reach + 0.012 * wave;
                let base = origin + dir * wall + Vec3::Z * z;
                // The outer turn of a compressed fold rolls over its contact patch.
                [
                    base + Vec3::Z * thick * (0.20 - 0.44 * v),
                    base - dir * thick,
                ]
            })
        });
        // The garment has one continuous metric UV chart and smooth normals
        // around its folds. The open underside rests on the barrel sheet.
        let normals: [[Vec3; 3]; SLICES + 1] = std::array::from_fn(|k| {
            std::array::from_fn(|j| {
                let along = strips[(k + 1).min(SLICES)][j][1] - strips[k.saturating_sub(1)][j][1];
                let deep = strips[k][(j + 1).min(2)][1] - strips[k][j.saturating_sub(1)][1];
                deep.cross(along).normalize()
            })
        });
        for k in 0..SLICES {
            for j in 0..2 {
                let ij = [(k, j), (k, j + 1), (k + 1, j + 1), (k + 1, j)];
                g.vertex_quad(
                    ij.map(|(i, j)| strips[i][j][1]),
                    ij.map(|(i, j)| normals[i][j]),
                    ij.map(|(i, j)| [arc * i as f32 / SLICES as f32, strips[i][j][1].z - origin.z]),
                );
            }
            for (j, side) in [(0, Vec3::NEG_Z), (2, Vec3::Z)] {
                let [f, s] = strips[k][j];
                let [nf, ns] = strips[k + 1][j];
                g.metric_quad([f, s, ns, nf], side);
            }
        }
        for (k, side) in [(0, -1.), (SLICES, 1.)] {
            let normal = (strips[k][1][0] - origin).xy().normalize().perp() * side;
            for j in 0..2 {
                let [f, s] = strips[k][j];
                let [nf, ns] = strips[k][j + 1];
                g.metric_quad([f, s, ns, nf], normal.extend(0.));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::audit;

    #[test]
    fn washer_spin_packed_folds_touch_the_facets_and_stay_between_the_lifters() {
        for seed in 0..96 {
            let mut o = audit::fixture(ObjectKind::WashingMachine, seed);
            o.finish_seed = Some(seed);
            let machine = Machine::for_object(&o);
            let mut pocket = machine.pockets[0].clone();
            if pocket.load_fraction == 0. {
                pocket.load_fraction = 0.83;
            }
            let stock = Lifters::sample(&o);
            let mut a = Assembly::default();
            packed_load(&mut a, Vec3::ZERO, &pocket, stock, seed);
            let pitch = TAU / stock.count as f32;
            let mut touches = 0;
            let indices: usize = a.parts.values().map(|g| g.indices.len()).sum();
            for (g, tri) in a
                .parts
                .values()
                .flat_map(|g| g.indices.as_chunks::<3>().0.iter().map(move |tri| (g, tri)))
            {
                let mut bay = None;
                for &i in tri {
                    let v = Vec3::from_array(g.positions[i as usize]);
                    let radial = v.xy().length();
                    let angle = v.y.atan2(v.x);
                    let delta = (angle - pocket.phase_rad).rem_euclid(TAU);
                    let current = (delta / pitch).floor() as usize;
                    assert!(bay.replace(current).is_none_or(|b| b == current));
                    let gap = delta.rem_euclid(pitch);
                    assert!(gap > stock.half_angle + 0.05 && gap < pitch - stock.half_angle - 0.05);
                    let clearance = wall_radius(pocket.radius_m * 1.08, angle) - radial;
                    assert!(
                        clearance >= -1e-6 && v.z < -0.099 && v.z > -pocket.depth_m + 0.02,
                        "{seed}: {v:?}, {clearance}"
                    );
                    touches += usize::from(clearance.abs() < 1e-6);
                }
            }
            assert!(touches > 60 && touches < indices / 2);
        }
    }
}
