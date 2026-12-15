//! Exact clipped viewing regions and the realized connections between them.
//! This is derived from the construction program, never a second layout sampler.
use super::*;
use crate::scene::procedural_indoor::envelope::polygon;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Region {
    pub zone: usize,
    pub primary: bool,
    /// Nonoverlapping X/Z triangles; metres in the manifest's local coordinates.
    pub triangles: Vec<[Vec2; 3]>,
    pub area_m2: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Portal {
    #[serde(default, skip_serializing_if = "PartitionAccess::is_doorway")]
    pub access: PartitionAccess,
    pub partition: usize,
    pub regions: [usize; 2],
    pub center: Vec3,
    pub width_m: f32,
    pub headroom_m: f32,
    /// Static door state. A geometric portal is not necessarily traversable.
    #[serde(default)]
    pub door: Option<super::super::architecture::doors::DoorProgram>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenConnection {
    pub regions: [usize; 2],
    pub start: Vec2,
    pub end: Vec2,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoomTopology {
    pub regions: Vec<Region>,
    pub portals: Vec<Portal>,
    /// Open shared boundaries, with no invented wall or door instance.
    #[serde(default)]
    pub open_connections: Vec<OpenConnection>,
    /// A clipped or exterior portal can lack a region on either side. Preserve
    /// its identity rather than inventing a connection or silently omitting it.
    pub boundary_partitions: Vec<usize>,
    /// Uninterrupted interior separators. Their partition indices have no portal edge.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub solid_partitions: Vec<usize>,
}

impl IndoorManifest {
    pub fn room_topology(&self) -> RoomTopology {
        let Some(program) = &self.program else {
            return RoomTopology::default();
        };
        self.topology_for(program)
    }

    pub(super) fn topology_for(&self, program: &IndoorProgram) -> RoomTopology {
        let half = self.room_size.xz() * 0.5;
        let rectangle = vec![
            -half,
            Vec2::new(half.x, -half.y),
            half,
            Vec2::new(-half.x, half.y),
        ];
        let outline = self
            .envelope
            .as_ref()
            .map_or(rectangle.as_slice(), |e| &e.footprint);
        let footprint = polygon::triangles(outline);
        let primary_bounds = self.primary_room_bounds();
        let regions = program
            .zones
            .iter()
            .enumerate()
            .map(|(zone, z)| {
                let triangles: Vec<_> = footprint
                    .iter()
                    .flat_map(|t| {
                        let clipped = polygon::clip_box(t, z.min, z.max);
                        (1..clipped.len().saturating_sub(1))
                            .map(|i| [clipped[0], clipped[i], clipped[i + 1]])
                            .filter(|t| (t[1] - t[0]).perp_dot(t[2] - t[0]).abs() > 1e-8)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let area_m2 = triangles
                    .iter()
                    .map(|t| (t[1] - t[0]).perp_dot(t[2] - t[0]).abs() * 0.5)
                    .sum();
                Region {
                    zone,
                    primary: (z.min, z.max) == primary_bounds,
                    triangles,
                    area_m2,
                }
            })
            .collect();
        let mut result = RoomTopology {
            regions,
            ..default()
        };
        let region_at = |p: Vec2| {
            program.zones.iter().position(|z| {
                p.cmpge(z.min).all() && p.cmple(z.max).all() && polygon::contains(outline, p, 0.)
            })
        };
        for (i, p) in program.partitions.iter().enumerate() {
            if !p.has_portal() {
                result.solid_partitions.push(i);
                continue;
            }
            let center = p.position(p.door_center, 0.);
            let offset = if p.axis == 0 { Vec2::X } else { Vec2::Y } * (p.thickness * 0.5 + 0.12);
            let pair = [
                region_at(center.xz() - offset),
                region_at(center.xz() + offset),
            ];
            if let [Some(a), Some(b)] = pair {
                if a == b {
                    result.boundary_partitions.push(i);
                    continue;
                }
                result.portals.push(Portal {
                    access: p.access,
                    partition: i,
                    regions: [a, b],
                    center,
                    width_m: p.door_width,
                    headroom_m: p.door_height - p.arch_rise,
                    door: p.door.clone(),
                });
            } else {
                result.boundary_partitions.push(i);
            }
        }
        for (i, a) in program.zones.iter().enumerate() {
            for (j, b) in program.zones.iter().enumerate().skip(i + 1) {
                for axis in 0..2 {
                    let coordinate = if (a.max[axis] - b.min[axis]).abs() < 1e-4 {
                        a.max[axis]
                    } else if (b.max[axis] - a.min[axis]).abs() < 1e-4 {
                        b.max[axis]
                    } else {
                        continue;
                    };
                    let other = 1 - axis;
                    let lo = a.min[other].max(b.min[other]);
                    let hi = a.max[other].min(b.max[other]);
                    if hi - lo <= MIN_OPEN_SPAN_M {
                        continue;
                    }
                    let mut point = Vec2::ZERO;
                    point[axis] = coordinate;
                    shared_open_spans(
                        outline,
                        &program.partitions,
                        axis,
                        coordinate,
                        (lo, hi),
                        |x, y| {
                            point[other] = x;
                            let start = point;
                            point[other] = y;
                            result.open_connections.push(OpenConnection {
                                regions: [i, j],
                                start,
                                end: point,
                            });
                        },
                    );
                }
            }
        }
        result
    }
}

impl RoomTopology {
    pub(super) fn contains_aisle(&self, aisle: Rect) -> bool {
        if !aisle.min.is_finite() || !aisle.max.is_finite() || aisle.size().min_element() < 0.8 {
            return false;
        }
        self.open_connections.iter().any(|edge| {
            let axis = usize::from(edge.start.x != edge.end.x);
            let along = 1 - axis;
            (edge.start[axis] - aisle.center()[axis]).abs() < 0.001
                && edge.start[along].min(edge.end[along]) <= aisle.min[along]
                && edge.start[along].max(edge.end[along]) >= aisle.max[along]
        })
    }

    /// Architectural connectivity of nonempty clipped regions. Door pose and
    /// movable furniture have their own traversal and clearance contracts.
    pub(super) fn connected(&self) -> bool {
        let occupied = self
            .regions
            .iter()
            .filter(|r| r.area_m2 > 0.001)
            .fold(0u32, |mask, r| mask | 1 << r.zone);
        if occupied == 0 {
            return false;
        }
        let mut reached = 1 << occupied.trailing_zeros();
        loop {
            let previous = reached;
            for [a, b] in self
                .portals
                .iter()
                .map(|p| p.regions)
                .chain(self.open_connections.iter().map(|p| p.regions))
            {
                let pair = (1 << a) | (1 << b);
                if reached & pair != 0 {
                    reached |= pair & occupied;
                }
            }
            if reached == previous {
                return reached == occupied;
            }
        }
    }
}

// A zone contact must have more than this much continuous clear floor to count.
const MIN_OPEN_SPAN_M: f32 = 0.8;

fn shared_open_spans(
    outline: &[Vec2],
    partitions: &[Partition],
    axis: usize,
    coordinate: f32,
    (lo, hi): (f32, f32),
    mut emit: impl FnMut(f32, f32),
) {
    let mut blocked = Vec::new();
    for p in partitions {
        let span = if p.axis == axis {
            if (p.coordinate - coordinate).abs() > p.thickness * 0.5 {
                continue;
            }
            // Doorways in this wall are already exported as separate portals.
            (p.start, p.end)
        } else {
            if coordinate < p.start
                || coordinate > p.end
                || (coordinate - p.door_center).abs() < p.door_width * 0.5
            {
                continue;
            }
            (
                p.coordinate - p.thickness * 0.5,
                p.coordinate + p.thickness * 0.5,
            )
        };
        if span.0 <= lo && span.1 >= hi {
            return;
        }
        if span.0 < hi && span.1 > lo {
            blocked.push(span);
        }
    }
    let along = 1 - axis;
    // The scanline includes one side of a coincident exterior edge. A notch
    // on the zone boundary has floor on only one side and cannot connect rooms.
    for (a, b) in polygon::edges(outline) {
        if a[axis] == coordinate && b[axis] == coordinate {
            blocked.push((a[along].min(b[along]), a[along].max(b[along])));
        }
    }
    blocked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    for (start, end) in polygon::line_intervals(outline, axis, coordinate) {
        let mut cursor = start.max(lo);
        let end = end.min(hi);
        for &(left, right) in &blocked {
            if left >= end || cursor >= end {
                break;
            }
            if left - cursor > MIN_OPEN_SPAN_M {
                emit(cursor, left);
            }
            cursor = cursor.max(right);
        }
        if end - cursor > MIN_OPEN_SPAN_M {
            emit(cursor, end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn partial_partitions_and_exterior_notches_only_remove_their_own_spans() {
        // A notch touches the shared boundary x=0 for z=-1..1. A partition
        // closes another part, with its doorway represented separately.
        let outline = [
            (-6., -6.),
            (6., -6.),
            (6., 6.),
            (-6., 6.),
            (-6., 1.),
            (0., 1.),
            (0., -1.),
            (-6., -1.),
        ]
        .map(|(x, y)| Vec2::new(x, y));
        let mut rng = stream(4, 70);
        let mut wall = Partition::sample_frontage(&mut rng, 0, 0., (1.5, 4.5), 0.12, 0.9, 0.);
        wall.door_center = 3.;
        let mut unrelated = wall.clone();
        unrelated.start = 7.;
        unrelated.end = 12.;
        let mut crossing = wall.clone();
        crossing.axis = 1;
        crossing.coordinate = -3.5;
        crossing.start = -4.;
        crossing.end = 0.;
        crossing.door_center = -2.;
        crossing.thickness = 0.25;
        let mut spans = Vec::new();
        shared_open_spans(
            &outline,
            &[unrelated, wall, crossing],
            0,
            0.,
            (-6., 6.),
            |a, b| spans.push((a, b)),
        );
        assert_eq!(spans, [(-6., -3.625), (-3.375, -1.), (4.5, 6.)]);
        // One-sided floor must also be excluded if the notch faces the other way.
        let reflected = outline.map(|p| Vec2::new(-p.x, p.y));
        let mut spans = Vec::new();
        shared_open_spans(&reflected, &[], 0, 0., (-6., 6.), |a, b| spans.push((a, b)));
        assert_eq!(spans, [(-6., -1.), (1., 6.)]);
    }

    #[test]
    fn primary_triangles_match_camera_membership_and_connections() {
        for seed in 0..128 {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.)
                    .unwrap();
            let topology = scene.room_topology();
            assert_eq!(topology.regions.iter().filter(|r| r.primary).count(), 1);
            for region in &topology.regions {
                assert!(region.area_m2 > 0.);
                for t in &region.triangles {
                    let c = (t[0] + t[1] + t[2]) / 3.;
                    assert_eq!(
                        scene.in_primary_room(Vec3::new(c.x, 1., c.y), 0.),
                        region.primary
                    );
                }
            }
            assert_eq!(
                topology.portals.len()
                    + topology.boundary_partitions.len()
                    + topology.solid_partitions.len(),
                scene.program.as_ref().unwrap().partitions.len()
            );
            for portal in topology.portals {
                assert!(portal.width_m > 0. && portal.headroom_m > 1.8);
                assert!(portal
                    .regions
                    .into_iter()
                    .all(|i| i < topology.regions.len()));
            }
        }
    }
}
