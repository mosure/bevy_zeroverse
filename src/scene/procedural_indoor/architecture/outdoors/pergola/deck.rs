//! Use the sheltered bay itself, not the larger roof overhang, as the fit
//! envelope. The paving, frame, decor and approach use one local frame.
use super::*;
use crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION;

pub(in super::super) struct Deck {
    pub(in super::super) plants: Vec<IndoorObject>,
    seats: [Option<seating::Seat>; 2],
    dining: Option<patio::Dining>,
}

impl Program {
    fn free_bay(&self, p: &Parcel) -> Parcel {
        // Base plates extend 20 mm past the posts. Vertical screen blades
        // can project 43 mm from the beam centre towards the diners.
        let half = self.supports - (self.post * 0.5 + 0.055);
        Parcel {
            size: 2. * half,
            ..p.clone()
        }
    }

    pub(in super::super) fn deck(&self, p: &Parcel, scene: &IndoorManifest) -> Option<Deck> {
        if scene.generator_version < OPEN_EDGE_VERSION {
            return None;
        }
        let bay = self.free_bay(p);
        let dining = patio::Dining::sheltered(&bay, scene.generator_version);
        let mut r = stream(p.seed, u64::from_le_bytes(*b"ArborUse"));
        let (plants, seats) = if dining.is_some() {
            (Vec::new(), [None, None])
        } else {
            let resting = r.random_bool(0.70);
            let pots = self.pots(&bay, scene.seed, resting);
            let seats = if resting {
                seating::plan(&bay, None, &pots)
            } else {
                [None, None]
            };
            (pots, seats)
        };
        Some(Deck {
            plants,
            seats,
            dining,
        })
    }

    fn pots(&self, bay: &Parcel, seed: u64, resting: bool) -> Vec<IndoorObject> {
        let mut r = stream(bay.seed, u64::from_le_bytes(*b"ArborPot"));
        let collection = planting::collection(seed);
        let max_height = (self.headroom() - ground::PATIO - 0.13).min(2.38);
        let count = r
            .random_range(1..=if resting { 2 } else { 4 })
            .min((bay.size.x / 0.66).floor().max(1.) as usize);
        // Group pots towards one end, with depth to stagger them. The
        // planted strip stops short of the step-up space of a garden seat.
        let width = (bay.size.x / count as f32).min(r.random_range(1.12..1.82));
        let travel = (bay.size.x - width * count as f32).max(0.);
        let begin = -0.5 * bay.size.x + r.random::<f32>() * travel;
        let depth = if resting {
            (bay.size.y - 1.27)
                .max(0.62)
                .min(r.random_range(0.76..1.19))
        } else {
            bay.size.y * r.random_range(0.65..0.91)
        };
        let zone = Vec2::new(width, depth);
        let frame = ground::Frame::new(bay.center, bay.yaw);
        let dominant = r.random_range(0..count);
        let mut pots = Vec::with_capacity(count);
        for i in 0..count {
            let (pool, gain) = if i == dominant {
                (collection.specimens(), r.random_range(1.28..2.07))
            } else {
                (collection.companions(), r.random_range(0.91..1.33))
            };
            let species = pool[r.random_range(0..pool.len())];
            let growth = plants::sample_size(species, false, &mut r) * gain;
            let yaw = r.random_range(-std::f32::consts::PI..std::f32::consts::PI);
            let (s, c) = yaw.sin_cos();
            let spread = growth.xz() * c.abs() + growth.zx() * s.abs();
            let scale = ((zone - 0.076) / spread)
                .min_element()
                .min(max_height / growth.y)
                .min(1.);
            let slack = (zone - spread * scale).max(Vec2::ZERO);
            let root = Vec2::new(begin + width * (i as f32 + 0.5), (depth - bay.size.y) * 0.5)
                + slack * Vec2::new(r.random_range(-0.42..0.42), r.random_range(-0.40..0.40));
            pots.push(planting::specimen(
                r.random(),
                species,
                growth * scale,
                frame.point(root, ground::PATIO),
                bay.yaw + yaw,
            ));
        }
        pots
    }
}

impl Deck {
    pub(in super::super) fn build(&self, a: &mut Assembly, p: &Parcel, scene: &IndoorManifest) {
        let version = scene.generator_version;
        garden(a, p, &self.plants, version, None);
        for seat in self.seats.iter().flatten() {
            seat.build(a, version);
        }
        if let Some(table) = &self.dining {
            table.build(a, p, version);
            table.service(p, scene).build(a);
        }
    }

    pub(in super::super) fn measure(
        &self,
        p: &Parcel,
        scene: &IndoorManifest,
        out: &mut Vec<(&'static str, f32)>,
    ) {
        if let Some(table) = &self.dining {
            table.service(p, scene).measure(out);
        }
        out.extend([
            ("exterior_pergola_pots", self.plants.len() as f32),
            (
                "exterior_pergola_benches",
                self.seats.iter().flatten().count() as f32,
            ),
            (
                "exterior_pergola_dining",
                u8::from(self.dining.is_some()) as f32,
            ),
        ]);
    }
}

#[cfg(test)]
mod tests;
