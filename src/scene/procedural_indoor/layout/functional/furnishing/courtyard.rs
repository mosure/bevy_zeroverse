//! An entrance walk goes through a real bay of the colonnade. Plant groups
//! and outdoor seats fit around that walk and the individual column bases.
use super::*;
mod art;
mod bistro;
mod borders;
mod containers;
mod conversation;
mod dining;
mod lights;
mod planting_plan;
mod walls;
use crate::scene::procedural_indoor::{
    envelope::courtyard::{CourtyardRoof, OPEN_EDGE_VERSION},
    objects::services::bench,
    plants,
};
pub(in crate::scene::procedural_indoor::layout::functional) use dining::seating_valid;
use planting_plan::PlantingPlan;

pub(in crate::scene::procedural_indoor::layout::functional) fn routes(
    s: &IndoorManifest,
    roof: &CourtyardRoof,
) -> Vec<Reservation> {
    let half = s.room_size.xz() * 0.5;
    let mid = (roof.max + roof.min) * 0.5;
    let mut posts: Vec<_> = s
        .envelope
        .as_ref()
        .unwrap()
        .pillars
        .iter()
        .filter(|p| p.center.y > roof.max.y)
        .map(|p| p.center.x)
        .collect();
    posts.sort_unstable_by(f32::total_cmp);
    let gate = posts
        .windows(2)
        .map(|p| (p[0] + p[1]) * 0.5)
        .min_by(|x, y| (x - s.door_x).abs().total_cmp(&(y - s.door_x).abs()))
        .unwrap_or(mid.x);
    let w = (s.entry_width() * 0.44).clamp(0.50, 0.68);
    let front = half.y - 0.90;
    let path = |a: Vec2, b: Vec2| Reservation {
        role: ReservationRole::Circulation,
        min: a.min(b) - Vec2::splat(w),
        max: a.max(b) + Vec2::splat(w),
    };
    let entry = Vec2::new(s.door_x, half.y - 0.09 - w);
    let turn = Vec2::new(s.door_x, front);
    let bay = Vec2::new(gate, front);
    vec![
        path(entry, turn),
        path(turn, bay),
        path(bay, Vec2::new(gate, mid.y)),
    ]
}

impl IndoorManifest {
    pub(super) fn furnish_courtyard(&mut self) {
        let roof = self.envelope.as_ref().unwrap().courtyard.unwrap();
        let mut rng = stream(self.seed, u64::from_le_bytes(*b"CourtFit"));
        let mut structure = PlacementStructure::new();
        let half = self.room_size.xz() * 0.5;
        let opening = roof.max - roof.min;
        let landscape = PlantingPlan::for_room(self.seed, self.generator_version);
        let center = (roof.min + roof.max) * 0.5;
        let stations = conversation::capacity(self, roof, &mut rng);
        self.assembly_diagnostics.programs.push(ProgramAssembly {
            zone: 0,
            activity: IndoorLayout::Courtyard,
            role: SpaceRole::Waiting,
            capacity_unit: CapacityUnit::SeatingStations,
            parameters: ProgramParameters::sample(self.seed, 0, self.density),
            min: -half,
            max: half,
            members: vec![],
            required: vec![ObjectKind::Plant],
            requested_capacity: stations,
            accepted_capacity: 0,
            rejected_candidates: 0,
            reservations: routes(self, &roof),
            services: vec![],
            focus: Vec3::new(center.x, 1.1, center.y),
        });
        // Site-compatible collections, with independent plant size, crown and
        // container manufacture. Leave negative space between distinct groups.
        let planting = plants::bed::Collection::sample(&mut rng);
        let collection = planting.specimens();
        let groups = (rng.random_range(1.4..2.7) + self.density * 1.8).round() as usize;
        let first = self.objects.len();
        let mut planted = Vec::new();
        if let Some(id) = landscape.fit_bed(self, roof, planting, &structure) {
            planted.push(self.objects[id].position.xz());
        }
        landscape.grove(self, roof, planting, &structure, groups, &mut planted);
        landscape.borders(
            self,
            roof,
            planting,
            &structure,
            groups.saturating_sub(planted.len()),
            &mut planted,
        );
        if !planted.is_empty() {
            self.assembly_diagnostics.programs[0].required[0] = ObjectKind::PlantingBed;
        }
        // Trade a group of nursery containers for the island's planted crowns.
        let tiered = self.generator_version >= OPEN_EDGE_VERSION;
        let mut accents = stream(self.seed, u64::from_le_bytes(*b"PotBanks"));
        for group_index in planted.len()..groups {
            let group = center
                + opening
                    * landscape.site(
                        Vec2::new(rng.random_range(-0.37..0.37), rng.random_range(-0.40..0.40)),
                        group_index,
                    );
            let count = rng.random_range(1..=3);
            let mut anchor: Option<(Vec2, f32)> = None;
            for i in 0..count {
                let species = collection[rng.random_range(0..collection.len())];
                let scale = if i == 0 {
                    rng.random_range(1.15..1.82)
                } else {
                    rng.random_range(0.78..1.23)
                };
                let mut size = plants::sample_size(species, false, &mut rng) * scale;
                if tiered {
                    // Keep rosettes broad and bamboo narrow. The first *admitted*
                    // planter should be a visible specimen even when the intended
                    // anchor did not fit. Small nursery pots remain as accents.
                    let minimum = if anchor.is_none() {
                        accents.random_range(0.47..0.73_f32)
                    } else {
                        accents.random_range(0.28..0.405_f32)
                    };
                    size *= (minimum / size.y).max(1.);
                }
                size.y = size.y.min(self.room_size.y - 0.40);
                let radius = size.xz().min_element() * 0.5;
                let low = tiered && size.y < 0.47;
                for trial in 0..6 {
                    let at = match anchor {
                        Some((origin, base)) => {
                            let dir = Vec2::from_angle(rng.random_range(-PI..PI));
                            let gap = if low {
                                radius + base + rng.random_range(0.065..0.31)
                            } else {
                                rng.random_range(0.72..2.0)
                            };
                            origin + dir * gap
                        }
                        None if trial == 0 => group,
                        None => {
                            center
                                + opening
                                    * landscape.site(
                                        Vec2::new(
                                            rng.random_range(-0.46..0.46),
                                            rng.random_range(-0.46..0.46),
                                        ),
                                        group_index,
                                    )
                        }
                    };
                    let yaw = rng.random_range(-PI..PI);
                    let proposal = FloorProposal {
                        kind: ObjectKind::Plant,
                        position: Vec3::new(at.x, 0., at.y),
                        size,
                        yaw,
                    };
                    if let Some(id) =
                        self.public_fit_with_structure(0, proposal, &mut rng, &structure, |o| {
                            o.variant = species;
                            // Recheck after local fitting offsets. Never turn a
                            // failed accent into a small isolated trip hazard.
                            !low || anchor.is_some_and(|(pos, r)| {
                                o.position.xz().distance_squared(pos)
                                    <= (radius + r + 0.355).powi(2)
                            })
                        })
                    {
                        let pos = self.objects[id].position.xz();
                        planted.push(pos);
                        anchor.get_or_insert((pos, radius));
                        break;
                    }
                }
            }
        }
        if planted.is_empty() {
            // A narrow entrance reservation can reject the only sampled group
            // at minimum density. Fit a compact shrub towards a garden corner.
            for sign in [
                Vec2::ONE,
                -Vec2::ONE,
                Vec2::new(-1., 1.),
                Vec2::new(1., -1.),
            ] {
                let at = center + opening * sign * 0.36;
                let proposal = FloorProposal {
                    kind: ObjectKind::Plant,
                    position: Vec3::new(at.x, 0., at.y),
                    size: plants::sample_size(13, false, &mut rng),
                    yaw: rng.random_range(-PI..PI),
                };
                if let Some(id) =
                    self.public_fit_with_structure(0, proposal, &mut rng, &structure, |o| {
                        o.variant = 13;
                        true
                    })
                {
                    planted.push(self.objects[id].position.xz());
                    break;
                }
            }
        }
        // Include planted passages and forecourts. Public art can stand on
        // its own or share the space with any of the seating collections.
        art::install(self, &roof, &structure);
        if stations > 0 {
            self.courtyard_seats(
                roof,
                stations,
                landscape,
                &planted,
                &mut structure,
                &mut rng,
            );
        }
        let p = &mut self.assembly_diagnostics.programs[0];
        p.members = (first..self.objects.len()).collect();
        p.accepted_capacity = p.realized_capacity(&self.objects);
        if tiered {
            containers::group(self, &roof, &structure);
            lights::install(self, roof, &structure);
            walls::install(self, &structure, planting);
        }
    }

    fn courtyard_seats(
        &mut self,
        roof: CourtyardRoof,
        stations: usize,
        landscape: PlantingPlan,
        planted: &[Vec2],
        structure: &mut PlacementStructure,
        rng: &mut ChaCha8Rng,
    ) {
        let center = (roof.min + roof.max) * 0.5;
        let half = self.room_size.xz() * 0.5;
        let opening = roof.max - roof.min;
        // Independent samples can produce a planted retreat, shared picnic
        // furniture, or a terrace with loose groups of chairs. Even terrace
        // service leaves some space for unrelated visitors.
        let service = bistro::Service::sample(self, landscape);
        let (orders, guests) = match service {
            Some(order) => order.furnish(self, &roof, structure),
            None => (0, 0),
        };
        let dining_seats = if guests > 0 {
            self.assembly_diagnostics.programs[0].requested_capacity =
                orders + stations.saturating_sub(guests);
            guests
        } else {
            self.courtyard_dining(roof, stations, landscape.dining_probability(), structure)
        };
        let lounge = self.conversation_groups(stations.saturating_sub(dining_seats), structure);
        for _ in dining_seats + lounge..stations {
            let size = Vec3::new(
                rng.random_range(1.08..2.58),
                rng.random_range(0.62..1.02),
                rng.random_range(0.48..0.72),
            );
            for _ in 0..8 {
                let side = rng.random_range(0..4);
                let axis = side / 2;
                let other = 1 - axis;
                let mut pos = center;
                let low = side % 2 == 0;
                let edge = if low { roof.min[axis] } else { roof.max[axis] };
                let wall = if low { -half[axis] } else { half[axis] };
                pos[axis] = if (wall - edge).abs() < 1.5 {
                    // A seat facing the garden needs more depth than a short eave.
                    let inward = if low { 1. } else { -1. };
                    edge + inward * rng.random_range(0.32..0.86)
                } else {
                    edge + (wall - edge) * rng.random_range(0.40..0.72)
                };
                pos[other] = roof.min[other] + opening[other] * rng.random_range(0.12..0.88);
                let focus = planted
                    .iter()
                    .min_by(|a, b| a.distance_squared(pos).total_cmp(&b.distance_squared(pos)))
                    .copied()
                    .unwrap_or(center);
                let toward = focus - pos;
                let yaw = toward.x.atan2(toward.y) + rng.random_range(-0.32..0.32);
                let proposal = FloorProposal {
                    kind: ObjectKind::Bench,
                    position: Vec3::new(pos.x, 0., pos.y),
                    size,
                    yaw,
                };
                if self
                    .public_fit_with_structure(0, proposal, rng, structure, |o| {
                        o.variant = bench::OUTDOOR;
                        bench::fit_height(o);
                        true
                    })
                    .is_some()
                {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod qualification;
