//! A changing compartment can have a shorter shelf above a rail or hooks.
//! Its fittings are cabinet parts. Belongings are ordinary supported objects.
use super::*;

pub(crate) const STORAGE_VERSION: u32 = 501;

struct Shelf {
    underside: f32,
    thickness: f32,
    depth: f32,
}

enum Mount {
    Rail {
        y: f32,
        z: f32,
        radius: f32,
    },
    Hooks {
        y: f32,
        count: usize,
        lengths: [f32; 2],
    },
}

/// Sample exactly the same fittings for placement and geometry. In particular,
/// a short shelf above a rail doesn't extend to the front of the case.
struct Interior {
    shelf: Option<Shelf>,
    mount: Option<Mount>,
}

impl Interior {
    fn sample(o: &IndoorObject, p: &LockerProgram, bay: usize, row: usize) -> Self {
        let (bottom, top) = p.bays[bay].opening(row, p.panel_m);
        let height = top - bottom;
        if height < 0.44 {
            return Self {
                shelf: None,
                mount: None,
            };
        }
        let mut r = stream(
            o.seed,
            u64::from_le_bytes(*b"CoatRail") ^ ((bay as u64) << 8) ^ row as u64,
        );
        let rear = -o.size.z * 0.5 + p.panel_m;
        let depth = p.body_depth_m - p.panel_m;
        let shelf = (height > 0.86 && r.random_bool(0.78)).then(|| Shelf {
            thickness: r.random_range(0.011..0.020),
            depth: depth * r.random_range(0.76..0.92),
            underside: top - r.random_range(0.18..0.30),
        });
        let below = shelf.as_ref().map_or(top, |s| s.underside);
        let mount = if height > 0.78 && depth >= 0.39 && r.random_bool(0.62) {
            Some(Mount::Rail {
                z: rear + depth * r.random_range(0.40..0.55),
                y: below - r.random_range(0.055..0.10),
                radius: r.random_range(0.008..0.014),
            })
        } else if r.random_bool(0.72) {
            let count = if p.bays[bay].width > 0.34 && r.random_bool(0.51) {
                2
            } else {
                1
            };
            Some(Mount::Hooks {
                count,
                y: below - height.min(0.68) * r.random_range(0.19..0.37),
                lengths: std::array::from_fn(|_| r.random_range(0.027..0.042)),
            })
        } else {
            None
        };
        Self { shelf, mount }
    }
}

/// Local bearing rectangle and clear space above it. Keep the jamb, rail
/// shoes, hook plates and the front reveal outside the usable volume.
#[derive(Clone, Copy)]
pub(crate) struct Deck {
    pub lo: Vec3,
    pub hi: Vec3,
    pub bay: usize,
    pub tier: usize,
    pub upper: bool,
}

impl LockerProgram {
    /// Populate openings with sightlines in the starting state. The same
    /// items exist for still captures, paused clips and swinging doors.
    pub(crate) fn free_decks<'a>(&'a self, o: &'a IndoorObject) -> impl Iterator<Item = Deck> + 'a {
        let rear = -o.size.z * 0.5 + self.panel_m;
        let front = -o.size.z * 0.5 + self.body_depth_m;
        let changing = o.variant & CHANGING != 0;
        self.bays.iter().enumerate().flat_map(move |(bay, b)| {
            b.open
                .iter()
                .enumerate()
                .filter(move |&(tier, _)| {
                    self.interior_visible(bay, tier)
                        && (changing || contents::books(o, self, bay, tier).is_none())
                })
                .flat_map(move |(tier, _)| {
                    let (bottom, top) = b.opening(tier, self.panel_m);
                    let Interior { shelf, mount } = if changing {
                        Interior::sample(o, self, bay, tier)
                    } else {
                        Interior {
                            shelf: None,
                            mount: None,
                        }
                    };
                    let headroom = match mount {
                        Some(Mount::Rail { y, radius, .. }) => y - 1.65 * radius,
                        Some(Mount::Hooks { y, .. }) => y - 0.0255,
                        None => shelf.as_ref().map_or(top, |s| s.underside),
                    };
                    let deck = |y, ceiling, edge, upper| Deck {
                        lo: Vec3::new(b.left + 0.006, y, rear + 0.006),
                        hi: Vec3::new(b.left + b.width - 0.006, ceiling - 0.010, edge - 0.015),
                        bay,
                        tier,
                        upper,
                    };
                    let base = deck(bottom, headroom, front, false);
                    let upper =
                        shelf.map(|s| deck(s.underside + s.thickness, top, rear + s.depth, true));
                    std::iter::once(base).chain(upper)
                })
        })
    }
}

pub(super) fn fittings(
    a: &mut Assembly,
    o: &IndoorObject,
    p: &LockerProgram,
    bay: usize,
    row: usize,
    label: &str,
) {
    let Interior { shelf, mount } = Interior::sample(o, p, bay, row);
    let compartment = &p.bays[bay];
    let center = compartment.left + compartment.width * 0.5;
    let rear = -o.size.z * 0.5 + p.panel_m;
    if let Some(s) = shelf {
        a.box_part(
            p.finish,
            label,
            Vec3::new(
                center,
                s.underside + s.thickness * 0.5,
                rear + s.depth * 0.5,
            ),
            Vec3::new(compartment.width, s.thickness, s.depth),
            0.0018,
        );
    }
    match mount {
        Some(Mount::Rail { y, z, radius }) => {
            let ends = [
                compartment.left + 0.005,
                compartment.left + compartment.width - 0.005,
            ];
            for x in ends {
                a.box_part(
                    p.accent,
                    label,
                    Vec3::new(x, y, z),
                    Vec3::new(0.010, radius * 3.3, radius * 3.3),
                    0.002,
                );
            }
            a.part(p.accent, label)
                .rod(Vec3::new(ends[0], y, z), Vec3::new(ends[1], y, z), radius);
        }
        Some(Mount::Hooks { y, count, lengths }) => {
            for (i, length) in lengths.into_iter().take(count).enumerate() {
                let x = center + compartment.width * ((i as f32 + 0.5) / count as f32 - 0.5);
                let base = Vec3::new(x, y, rear + 0.007);
                let elbow = base + Vec3::new(0., -0.008, length);
                a.box_part(p.accent, label, base, Vec3::new(0.024, 0.051, 0.014), 0.002);
                let g = a.part(p.accent, label);
                g.rod(base, elbow, 0.0055);
                g.rod(elbow, elbow + Vec3::new(0., 0.024, 0.008), 0.0055);
            }
        }
        None => {}
    }
}
