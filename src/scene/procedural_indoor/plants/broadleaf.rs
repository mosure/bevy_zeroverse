//! Large paddle leaves, palmate fans and paired waxy leaflets. Petioles and
//! leaflets attach to the exact emitted stem; no alpha cards or external assets.
use super::*;

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, g: &Growth, space: Canopy, version: u32) {
    let Canopy {
        base,
        spread,
        roots: soil_radius,
        ..
    } = space;
    let mut r = stream(o.seed, 6442);
    let height = o.size.y - base.y;
    match o.variant % SPECIES {
        14 => {
            for j in 0..g.count(9) {
                let dir = radial(g.angle(j));
                let start = base + dir * soil_radius * r.random_range(0.10..0.40);
                let tip =
                    base + dir * spread * 0.18 + Vec3::Y * height * r.random_range(0.30..0.62);
                stem(
                    a,
                    &[start, start.lerp(tip, 0.55) - dir * spread * 0.04, tip],
                    o.size.y * 0.004,
                );
                blade(
                    a,
                    tip,
                    dir * spread * r.random_range(0.48..0.66)
                        + Vec3::Y * height * r.random_range(0.18..0.30),
                    spread * r.random_range(0.12..0.18),
                    0,
                    r.random(),
                    g,
                );
            }
        }
        15 => {
            let crown = base + Vec3::Y * height * r.random_range(0.19..0.36);
            stem(a, &[base, crown], o.size.y * 0.014);
            for j in 0..g.count(8) {
                let dir = radial(g.angle(j));
                let tip = crown
                    + dir * spread * r.random_range(0.25..0.37)
                    + Vec3::Y * height * r.random_range(0.18..0.32);
                stem(a, &[crown, crown.lerp(tip, 0.55), tip], o.size.y * 0.0035);
                let radius =
                    (spread * r.random_range(0.66..0.84)).min((o.size.y - tip.y) * 0.95 / 0.90);
                palm::fan(a, tip, dir, radius, r.random_range(1.20..1.55), r.random());
            }
        }
        _ => {
            // Opposite to subopposite ranks. Reserve a separate terminal
            // node so the last pair never grows from the terminal leaflet.
            let mut rank = stream(o.seed, u64::from_le_bytes(*b"WaxRanks"));
            let current = version >= CANOPY_VERSION;
            let spacing = rank.random_range(0.04..0.57);
            let sweep = rank.random_range(0.22..0.53);
            let fullness = if current {
                rank.random_range(1.03..1.17)
            } else {
                1.
            };
            for j in 0..g.count(9) {
                let dir = radial(g.angle(j));
                let start = base + dir * soil_radius * 0.30;
                let tip = base
                    + dir * spread * (0.25 + g.shoot_splay * 0.48)
                    + Vec3::Y
                        * height
                        * if j == 0 {
                            0.90
                        } else {
                            r.random_range(0.45..0.83)
                        };
                let leader = [start, start.lerp(tip, 0.42) - dir * spread * 0.06, tip];
                stem(a, &leader, o.size.y * 0.005);
                let pairs = r.random_range(5..=8);
                let first = rank.random_range(0.17..0.36);
                let leading = if rank.random_bool(0.5) { 1. } else { -1. };
                for k in 0..pairs {
                    for side in [-1., 1.] {
                        let (t, rake) = if current {
                            let u = g.node(k, pairs);
                            let step = g.node(k + 1, pairs) - u;
                            let offset = if side == leading { spacing } else { 0. };
                            let at = u + step * (offset + rank.random_range(0.0..0.13));
                            (
                                first + (1. - first) * at,
                                sweep + rank.random_range(-0.12..0.12),
                            )
                        } else {
                            (0.22 + g.node(k, pairs - 1) * 0.78, 0.35)
                        };
                        let p = along(&leader, t);
                        let d = (Vec3::Y.cross(dir) * side + dir * rake).normalize();
                        let root = p + d * spread * 0.035;
                        petiole(a, p, root, o.size.y * 0.0013, version);
                        blade(
                            a,
                            root,
                            incline(
                                d,
                                spread * (0.43 - t * 0.14) * fullness,
                                -0.30 + t * 0.65 + r.random_range(-0.18..0.18),
                                root.y,
                                base.y,
                                o.size.y,
                            ),
                            spread * r.random_range(0.10..0.13) * fullness,
                            0,
                            r.random(),
                            g,
                        );
                    }
                }
                // A terminal leaflet closes the rachis, rather than leaving
                // the tip as another bare length of stalk above paired leaves.
                blade(
                    a,
                    tip,
                    incline(dir, spread * 0.30, 0.60, tip.y, base.y, o.size.y),
                    spread * 0.115,
                    0,
                    r.random(),
                    g,
                );
            }
        }
    }
}
