use super::*;
use crate::scene::procedural_indoor::{
    architecture::facade::{Facade, WindowFrontage},
    layout::{stream, IndoorLayout},
    program::{PartitionAccess, Zone},
};
use rand::Rng;

impl EnvelopeProgram {
    pub fn room_height(seed: u64, size: Vec3) -> f32 {
        let mut r = stream(seed, 4100);
        if size.xz().min_element() > 7.5 && r.random_bool(0.25) {
            r.random_range(5.9..7.4)
        } else if size.xz().min_element() > 6.5 && r.random_bool(0.16) {
            // Raised commercial ceilings also occur below the height of a full loft.
            r.random_range(4.35..6.05)
        } else {
            size.y
        }
    }

    pub fn sample(scene: &mut IndoorManifest) -> Self {
        let mut r = stream(scene.seed, 4101);
        let size = scene.room_size;
        let courtyard = scene.layout == IndoorLayout::Courtyard;
        let stair_hall = scene.layout == IndoorLayout::StairHall;
        let public_suite = scene.layout == IndoorLayout::PublicSuite;
        let half = size.xz() * 0.5;
        let boardroom = scene.program.as_ref().and_then(|p| p.executive_boardroom);
        let facade_allowance = boardroom.map(|p| p.facade_allowance());
        let front = outline::Front::sample(size, facade_allowance, &mut r);
        // The sum of the two slope components is the drop at the low corner.
        // Leave room there for a tray fascia, including in short corridors.
        let headroom = ceilings::circulation_headroom(scene.layout);
        let available_drop = (size.y - headroom.map_or(2.50, |h| h + 0.16)).clamp(0., 1.3);
        let slope = if r.random_bool(0.70) && available_drop > 0. {
            let start = if headroom.is_some() { 0.25 } else { 0.9 };
            r.random_range(0.1_f32.min(start * available_drop)..available_drop)
        } else {
            0.
        };
        let fraction = r.random_range(0.0..1.0);
        let mut ceiling_drop = Vec2::new(
            slope * fraction * if r.random_bool(0.5) { 1. } else { -1. },
            slope * (1. - fraction) * if r.random_bool(0.5) { 1. } else { -1. },
        );
        if headroom.is_some() {
            ceiling_drop = ceiling_drop.clamp(Vec2::splat(-0.35), Vec2::splat(0.35));
        }
        let wall_thickness = super::super::architecture::facade::reveal::wall_thickness(scene.seed);
        let mut result = Self {
            courtyard: courtyard.then(|| {
                courtyard::CourtyardRoof::sample(scene.seed, size, scene.generator_version)
            }),
            wall_thickness_m: Some(wall_thickness),
            footprint: if courtyard || scene.layout == IndoorLayout::Gymnasium {
                courtyard::corners(-half, half).to_vec()
            } else if scene.layout == IndoorLayout::Hallway {
                super::super::program::hallway::outline(scene, size, &mut r)
            } else if stair_hall {
                mezzanine::stair_hall::outline(size.xz(), &mut r)
            } else {
                outline::articulate(
                    scene.seed,
                    front.footprint(scene.seed, size),
                    size,
                    boardroom,
                    scene
                        .program
                        .as_ref()
                        .filter(|_| {
                            scene.generator_version >= 510
                                && IndoorLayout::OFFICE_PROFILES.contains(&scene.layout)
                        })
                        .map_or(&[], |p| p.partitions.as_slice()),
                )
            },
            soffits: vec![],
            step_installation: None,
            tier_guard: Some(guardrail::GuardProgram::planned(
                scene.seed.wrapping_add(4133),
            )),
            ceiling_drop: if courtyard { Vec2::ZERO } else { ceiling_drop },
            floor_patches: vec![],
            pillars: vec![],
            mezzanine: None,
            walls: vec![],
        };

        // Fit the existing functional partition program to the actual outline.
        // Zones remain proposal domains; their accepted contents are clipped by
        // this envelope. Solid walls span their full retained interval.
        let entry_span = scene.entry_door.as_ref().map(|door| {
            let (a, b) = door.reservation();
            let (c, d) = scene.entry_approach();
            Vec2::new(a.x.min(c.x), b.x.max(d.x))
        });
        if let Some(program) = &mut scene.program {
            program.fit_public_side_room(
                scene.seed,
                scene.layout,
                size,
                &result.footprint,
                entry_span,
            );
            program.arrange_workplace(
                scene.seed,
                scene.layout,
                size,
                &result.footprint,
                Some(scene.door_x),
            );
            let teaching_divider = program.has_teaching_suite_divider(scene.layout);
            let hall = (scene.layout == IndoorLayout::Hallway).then(|| &program.zones[0]);
            program.partitions.retain_mut(|p| {
                let intervals = polygon::line_intervals(&result.footprint, p.axis, p.coordinate);
                let (lo, hi) = intervals
                    .into_iter()
                    .map(|(lo, hi)| (lo.max(p.start), hi.min(p.end)))
                    .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
                    .unwrap_or((0., 0.));
                if hi - lo < 2.2 {
                    return false;
                }
                p.start = lo;
                p.end = hi;
                if !p.has_portal() {
                    p.door_center = (lo + hi) * 0.5;
                    return true;
                }
                // A deep corner cut can leave room for only a conventional doorway.
                if p.access == PartitionAccess::OpenPassage && hi - lo < 2.4 {
                    p.access = PartitionAccess::Doorway;
                    p.door_width = 1.2;
                }
                p.door_width = p.door_width.min((hi - lo - 0.6).max(0.9));
                p.door_center = p.door_center.clamp(
                    lo + p.door_width * 0.5 + 0.26,
                    hi - p.door_width * 0.5 - 0.26,
                );
                if scene.generator_version >= 498 {
                    p.fit_to_outline(&result.footprint, &program.zones);
                }
                let top = if p.access == PartitionAccess::OpenPassage {
                    let normal = if p.axis == 0 { Vec2::X } else { Vec2::Y } * (p.thickness * 0.5);
                    result.minimum_ceiling_height(
                        size,
                        p.position(p.door_center - p.door_width * 0.5, 0.).xz() - normal,
                        p.position(p.door_center + p.door_width * 0.5, 0.).xz() + normal,
                    )
                } else {
                    result.ceiling_height(size, p.position(p.door_center, 0.).xz())
                };
                p.door_height = p.door_height.min(top - 0.15);
                if !teaching_divider
                    && r.random_bool(0.20)
                    && hall.is_none_or(|z| {
                        super::super::program::hallway::front_normal(z, p).is_none()
                    })
                {
                    p.door_height = (2.05_f32 + r.random_range(0.30..0.65)).min(top - 0.15);
                    p.arch_rise = (p.door_height - 2.05).max(0.);
                }
                true
            });
            program.open_workplace_fronts(scene.seed, scene.layout, &result.footprint);
            program.fit_second_door(scene.seed, |lo, hi| {
                result.minimum_ceiling_height(size, lo, hi)
            });
        }
        let (zone_lo, zone_hi) = scene.primary_room_bounds();
        let zone = zone_hi - zone_lo;
        // Floor offsets are shallow enough for a short stair, with every tread
        // serialized separately. Keep the room's portals at the base level.
        // Both suite uses share one level. A temporary stair here would reserve
        // space against columns and ceiling features before being discarded.
        if !(courtyard || stair_hall || public_suite)
            && boardroom.is_none()
            && zone.min_element() > 4.6
            && r.random_bool(0.43)
            // A sunken/raised area and its approach compete with the level
            // appliance run and working aisle in a compact service kitchen.
            && (!scene.layout.is_kitchen() || zone.min_element() >= 6.)
        {
            for _ in 0..24 {
                let width = r.random_range(1.8..(zone.x * 0.55).max(1.81));
                let depth = r.random_range(2.0..(zone.y * 0.55).max(2.01));
                let center = zone_lo
                    + zone * Vec2::new(r.random_range(0.30..0.70), r.random_range(0.30..0.70));
                let lo = center - Vec2::new(width, depth) * 0.5;
                let hi = center + Vec2::new(width, depth) * 0.5;
                if !result.feature_clear(scene, lo, hi, 0.35) {
                    continue;
                }
                let steps = r.random_range(1..=3);
                let rise = r.random_range(0.12..0.17) * if r.random_bool(0.5) { 1. } else { -1. };
                let tread = r.random_range(0.28..0.36);
                if rise < 0. && !steps::sunken::permits_bay(scene, lo, hi) {
                    break;
                }
                if steps::short_flight(scene, &mut result, lo, hi, steps, rise, tread) {
                    break;
                }
            }
        }
        result.mezzanine = if courtyard || public_suite {
            None
        } else if stair_hall {
            Some(
                mezzanine::stair_hall::Section::sample(scene.seed)
                    .flight(scene.seed, scene.generator_version),
            )
        } else {
            Mezzanine::sample(scene, &result)
        };
        let count = if courtyard {
            0
        } else {
            (polygon::area(&result.footprint) / 65. * r.random_range(0.0..2.2))
                .round()
                .min(5.) as usize
        };
        for _ in 0..count {
            for _ in 0..24 {
                let center = Vec2::new(
                    r.random_range(-0.36..0.36) * size.x,
                    r.random_range(-0.36..0.32) * size.z,
                );
                let radius = r.random_range(0.14..0.34);
                let pad = Vec2::splat(radius + 0.35);
                if boardroom.is_some_and(|p| {
                    (center - p.center())
                        .abs()
                        .cmplt(p.reserved_half() + pad)
                        .all()
                }) || !result.ground_feature_clear(scene, center - pad, center + pad, 0.4)
                    || result
                        .floor_patches
                        .iter()
                        .any(|p| p.overlaps(center - pad, center + pad))
                    || result.mezzanine.as_ref().is_some_and(|m| {
                        m.deck.overlaps(center - pad, center + pad)
                            || (FloorPatch {
                                min: m.stair_min,
                                max: m.stair_max,
                                height: 0.,
                            })
                            .overlaps(center - pad, center + pad)
                    })
                    || result
                        .pillars
                        .iter()
                        .any(|p| p.center.distance(center) < 1.5)
                {
                    continue;
                }
                let mut profile =
                    ColumnProfile::for_layout(scene.seed, result.pillars.len(), scene.layout);
                // Retain the placement stream's section draw. Shape/detail use
                // an independent stream, so they never perturb room furnishing.
                profile.roundness = if r.random_bool(0.65) {
                    2. + (profile.roundness - 2.) / 3.
                } else {
                    4. + (profile.roundness - 2.) * (2. / 3.)
                };
                result.pillars.push(Pillar {
                    center,
                    radius,
                    sides: 32,
                    profile: Some(profile),
                });
                break;
            }
        }
        if let Some(roof) = &result.courtyard {
            result.pillars = roof.columns(scene.seed, size, scene.generator_version);
        } else if !matches!(
            scene.layout,
            IndoorLayout::Gymnasium | IndoorLayout::LectureHall
        ) {
            // The court and raked auditorium require a continuous clear overhead volume.
            result.sample_soffits(scene);
        }
        let exposure = r.random_range(0.40..0.88);
        let frontage_bias =
            stream(scene.seed, u64::from_le_bytes(*b"elev-use")).random_range(-0.14..0.14);
        use courtyard::frontage::{OpenFrontage, INTRODUCED};
        let open_edges = if courtyard && scene.generator_version >= INTRODUCED {
            OpenFrontage::edges(scene.seed)
        } else {
            [false; 4]
        };
        let parapets = result
            .courtyard
            .map(|roof| roof.open_edges(size))
            .unwrap_or_default();
        for (edge, (a, b)) in polygon::edges(&result.footprint).enumerate() {
            if result.shared_edge(edge, size) {
                continue;
            }
            let span = a.distance(b);
            let height = result
                .ceiling_height(size, a)
                .min(result.ceiling_height(size, b));
            let abutment = stair_hall
                && result
                    .mezzanine
                    .as_ref()
                    .is_some_and(|m| m.abuts_wall_segment(a, b));
            let open_frontage = if parapets.get(edge) == Some(&true) {
                Some(OpenFrontage::parapet(scene.seed, span, height))
            } else if open_edges.get(edge) == Some(&true) {
                Some(OpenFrontage::sample(scene.seed, edge, span, height))
            } else {
                None
            };
            let facade = if !abutment
                && span > (2. * wall_thickness + 1.2).max(1.5)
                && r.random_bool(exposure)
                && open_frontage.is_none()
            {
                // A long suite elevation can border two uses. Its midpoint selects the
                // adjoining activity, with one building-wide preference across elevations.
                let activity = if public_suite {
                    let mid = (a + b) * 0.5;
                    scene
                        .program
                        .iter()
                        .flat_map(|p| &p.zones)
                        .min_by(|a, b| {
                            let distance = |z: &Zone| mid.distance_squared(mid.clamp(z.min, z.max));
                            distance(a).total_cmp(&distance(b))
                        })
                        .map_or(scene.layout, |z| z.activity)
                } else {
                    scene.layout
                };
                let seed = scene.seed.wrapping_add(edge as u64 * 7919);
                let frontage = WindowFrontage::sample(seed, activity, frontage_bias);
                // Both ends retain the full adjacent wall cap, including re-entrant corners.
                let mut f = Facade::sample_edge(seed, span, height, wall_thickness, frontage);
                if courtyard {
                    courtyard::windows::exterior(&mut f);
                }
                if scene.layout == IndoorLayout::LockerRoom {
                    f.fit_clerestory(scene.window_sill, height);
                }
                f.fit_wall_junctions(a, b, scene);
                (!f.openings.is_empty()).then_some(f)
            } else {
                None
            };
            result.walls.push(EnvelopeWall {
                edge,
                facade,
                open_frontage,
                lining: None,
            });
        }
        if courtyard && scene.generator_version >= courtyard::OPEN_EDGE_VERSION {
            courtyard::windows::clerestory(&mut result, scene, wall_thickness, frontage_bias);
        }
        lining::install(&mut result, scene);
        if courtyard && scene.generator_version >= courtyard::OPEN_EDGE_VERSION {
            // Keep a bonded lining on its original datum. A curved head
            // needs enough unlined masonry above it to take the spring.
            for wall in &mut result.walls {
                if let Some(bays) = &mut wall.open_frontage {
                    if bays.head_m < size.y {
                        let lining = wall.lining.as_ref().map_or(0., |s| s.height_m);
                        bays.sample_arch(scene.seed, wall.edge, lining);
                    }
                }
            }
        }
        result
    }

    /// Fixed columns, decks and their stairs cannot block a short flight's landings.
    /// Public programs replace the preliminary floor before furnishing. Overhead
    /// soffits use their actual vertical headroom check instead.
    pub(super) fn ground_feature_clear(
        &self,
        scene: &IndoorManifest,
        lo: Vec2,
        hi: Vec2,
        margin: f32,
    ) -> bool {
        (scene.layout.is_public()
            || self
                .step_installation
                .as_ref()
                .and_then(|s| s.passage)
                .is_none_or(|p| {
                    !lo.cmplt(p.max + Vec2::splat(margin)).all()
                        || !hi.cmpgt(p.min - Vec2::splat(margin)).all()
                }))
            && self.feature_clear(scene, lo, hi, margin)
    }

    pub(super) fn feature_clear(
        &self,
        scene: &IndoorManifest,
        lo: Vec2,
        hi: Vec2,
        margin: f32,
    ) -> bool {
        polygon::box_inside(&self.footprint, lo, hi, margin)
            && scene.program.as_ref().is_none_or(|p| {
                p.portal_clear(Vec3::new(lo.x, 0., lo.y), Vec3::new(hi.x, 1., hi.y))
                    && p.partitions
                        .iter()
                        .flat_map(|p| p.obstacles(scene.room_size.y))
                        .all(|(a, b)| {
                            !lo.cmplt(b.xz() + Vec2::splat(margin)).all()
                                || !hi.cmpgt(a.xz() - Vec2::splat(margin)).all()
                        })
            })
            && !scene.entry_approach_overlaps(Vec3::new(lo.x, 0., lo.y), Vec3::new(hi.x, 1., hi.y))
    }
}
