//! Independent table service fits around the *actual* roof opening, tree
//! crowns, columns and arrival route. No decorative or unoccupiable seats.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::OPEN_EDGE_VERSION,
    layout::assemblies::SeatPath,
    objects::{
        chairs,
        tables::bistro::{self as stock, Shade},
    },
};
use rand::seq::SliceRandom;

mod seating;

pub(super) struct Service {
    count: usize,
    shared: bool,
    product: u64,
    top: Vec2,
    height: f32,
    family: u32,
    shade: f64,
    axis: f32,
}

impl Service {
    pub(super) fn sample(scene: &IndoorManifest, landscape: PlantingPlan) -> Option<Self> {
        if scene.generator_version < OPEN_EDGE_VERSION {
            return None;
        }
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"YardSets"));
        if !r.random_bool(0.24 + 0.38 * landscape.dining_probability()) {
            return None;
        }
        let size = scene.room_size.xz();
        let area = size.element_product();
        let tables = (r.random_range(0.42..1.65)
            + scene.density * area / r.random_range(35.0..70.0))
        .round();
        let width = r.random_range(0.66..1.01);
        let depth = if r.random_bool(0.62) {
            width
        } else {
            r.random_range(0.68..0.95)
        };
        // Staff terraces and beer gardens can retain one long table for
        // groups among the two- and four-tops. Share the seating budget.
        let shared =
            r.random_bool((0.06 + (area as f64 - 105.).clamp(0., 150.) / 510.).clamp(0., 1.));
        Some(Self {
            shared,
            count: (tables.clamp(1., 4.) as usize)
                .saturating_sub(usize::from(shared))
                .max(1),
            product: r.random(),
            top: Vec2::new(width, depth),
            height: r.random_range(0.714..0.786),
            family: if r.random_bool(0.41) { 3 } else { 4 },
            shade: match r.random_range(0..10) {
                0..=1 => 0.,
                2..=5 => r.random_range(0.32..0.84),
                _ => 1.,
            },
            axis: r.random_range(-PI..PI),
        })
    }

    /// Commit the complete group or release its trial instances. The loose
    /// seats, tabletop items and the table each keep their own stable IDs.
    pub(super) fn furnish(
        &self,
        s: &mut IndoorManifest,
        roof: &CourtyardRoof,
        structure: &mut PlacementStructure,
    ) -> (usize, usize) {
        let mut r = stream(s.seed, u64::from_le_bytes(*b"YardBays"));
        let mut guests = if self.shared {
            s.courtyard_dining(*roof, 2, 1., structure)
        } else {
            0
        };
        let mut orders = guests;
        let half = s.room_size.xz() * 0.5;
        for _ in 0..self.count {
            let seats = r.random_range(2..=if self.top.min_element() < 0.76 { 3 } else { 4 });
            orders += seats;
            let outside = r.random_bool(self.shade);
            let family = if r.random_bool(0.17) {
                7 - self.family
            } else {
                self.family
            };
            let top = self.top * r.random_range(0.96..1.06);
            for trial in 0..8 {
                // Prioritise the sky for canvas, but a compact lot or an
                // obstruction can still accept an unshaded setting instead.
                let bounds = if outside && trial < 5 {
                    let inset = ((roof.max - roof.min) * 0.44).min(Vec2::splat(1.74));
                    Rect::from_corners(roof.min + inset, roof.max - inset)
                } else {
                    let inset = Vec2::splat(r.random_range(0.83..1.68));
                    Rect::from_corners(-half + inset, half - inset)
                };
                let site = bounds.min + bounds.size() * Vec2::new(r.random(), r.random());
                let proposal = FloorProposal {
                    kind: ObjectKind::Table,
                    position: Vec3::new(site.x, 0., site.y),
                    size: Vec3::new(top.x, self.height, top.y),
                    yaw: self.axis + r.random_range(-0.46..0.46),
                };
                let Some(id) =
                    s.public_fit_at_offsets(0, proposal, &mut r, structure, &[Vec2::ZERO], |o| {
                        o.variant = stock::PLAIN;
                        o.finish_seed = Some(self.product);
                        true
                    })
                else {
                    continue;
                };
                let table = s.objects[id].clone();
                let path = SeatPath::new(&table, r.random_range(0.39..0.52));
                let phase = r.random::<f32>();
                let mut places = [0, 1, 2, 3];
                places[..seats].shuffle(&mut r);
                let version = s.generator_version;
                let order = seating::Order::sample(self.product, &table, family);
                let mut reference = None;
                for &station in &places[..seats] {
                    let fraction =
                        phase + (station as f32 + r.random_range(-0.118..0.118)) / seats as f32;
                    let (point, facing) = path.sample(fraction);
                    let turn = if r.random_bool(0.25) { 0.42 } else { 0.19 };
                    let swivel = r.random_range(-turn..turn);
                    let plan = chairs::footprint(family, self.product, r.random()) * 0.937;
                    let proposal = FloorProposal {
                        kind: ObjectKind::Chair,
                        position: table
                            .transform()
                            .transform_point(Vec3::new(point.x, 0., point.y)),
                        size: Vec3::new(plan.x, order.height(r.random_range(0.805..0.984)), plan.y),
                        yaw: table.yaw + facing + swivel,
                    };
                    let placed = s.public_fit_at_offsets(
                        0,
                        proposal,
                        &mut r,
                        structure,
                        &[Vec2::ZERO],
                        |o| {
                            o.interaction_target = Some(id);
                            o.finish_seed = Some(self.product);
                            o.variant = family;
                            order.select(o, roof.contains(o.position.xz()), reference, version);
                            true
                        },
                    );
                    if let Some(id) = placed {
                        reference
                            .get_or_insert_with(|| seating::Frame::at(&s.objects[id], version));
                    }
                }
                let seated = s.objects.len() - id - 1;
                if seated >= 2 {
                    let mut paths = aprons(&table);
                    paths.shuffle(&mut r);
                    if let Some(access) = paths.into_iter().find(|a| {
                        s.clear_front(
                            &s.functional_programs()[0],
                            a,
                            table.position.y,
                            structure.get_or_init(|| s.columns()),
                        )
                    }) {
                        s.assembly_diagnostics.programs[0].reservations.push(access);
                        let mut installed = table;
                        let canopy = outside.then(|| Shade::stock(&installed));
                        if let Some(shade) = canopy.filter(|p| fits(s, roof, &installed, p)) {
                            installed.variant = stock::SHADED;
                            s.objects[id].variant = stock::SHADED;
                            // The public fitter may have cached the structure
                            // before this table took its parasol. Keep the
                            // same clearance as a fresh scene.columns() when
                            // grouping pots and installing the next tables.
                            if s.generator_version >= 510 {
                                if let Some(boxes) = structure.get_mut() {
                                    boxes.extend(shade.obstacles(&installed));
                                }
                            }
                        }
                        s.courtyard_table_items(&installed, seated);
                        guests += seated;
                        break;
                    }
                }
                s.objects.truncate(id);
            }
        }
        (orders, guests)
    }
}

fn aprons(table: &IndoorObject) -> [Reservation; 4] {
    let center = table.position.xz();
    let d = table.size.xz().max_element() * 0.5;
    [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y].map(|axis| {
        let near = center + axis * (d + 0.84);
        let far = near + axis * 0.70;
        let width = axis.perp().abs() * 0.36;
        Reservation {
            role: ReservationRole::SeatingAccess,
            min: near.min(far) - width,
            max: near.max(far) + width,
        }
    })
}

fn fits(s: &IndoorManifest, roof: &CourtyardRoof, table: &IndoorObject, shade: &Shade) -> bool {
    let [_, _, (lo, hi)] = shade.obstacles(table);
    let margin = Vec2::splat(0.08);
    if !(lo.xz() - margin).cmpge(roof.min).all()
        || !(hi.xz() + margin).cmple(roof.max).all()
        || hi.y + 0.06 > s.room_size.y
    {
        return false;
    }
    // A gallery post cannot be in the opening, but a tree or another
    // installation can. Allow headroom beneath the valance.
    let gap = stock::CANOPY_CLEARANCE;
    let clear = |(a, b): (Vec3, Vec3)| !((hi + gap).cmpgt(a).all() && (lo - gap).cmplt(b).all());
    s.objects
        .iter()
        .filter(|o| !o.neighbor && o.id != table.id)
        // Match the service fitter. A diagonal cable may pass a parasol
        // even when its enclosing box spans most of the courtyard.
        .all(|o| o.obstacle_bounds().all(clear))
        && stock::installations(s)
            .filter(|(o, _)| o.id != table.id)
            .all(|(o, other)| clear(other.obstacles(o)[2]))
}

#[cfg(test)]
#[test]
fn courtyard_keep_space_beside_a_diagonal_festoon_but_reject_a_wire_in_the_canvas() {
    let mut s =
        IndoorManifest::generate_with_humans(2, IndoorLayout::Courtyard, 0.65, 0, 0.45).unwrap();
    let roof = s.envelope.as_ref().unwrap().courtyard.unwrap();
    let table = s
        .objects
        .iter()
        .find(|o| stock::applies(o) && o.variant == stock::SHADED)
        .unwrap()
        .clone();
    let (lo, hi) = Shade::stock(&table).obstacles(&table)[2];
    assert!(fits(&s, &roof, &table, &Shade::stock(&table)));
    let wire = s
        .objects
        .iter_mut()
        .find(|o| o.kind == ObjectKind::StringLights)
        .unwrap();
    let (a, b) = wire.bounds();
    assert!(a.cmplt(hi).all() && b.cmpgt(lo).all());
    let start = wire.obstacle_bounds().next().unwrap();
    wire.position += (lo + hi - start.0 - start.1) * 0.5;
    assert!(!fits(&s, &roof, &table, &Shade::stock(&table)));
}

pub(super) fn seating_valid<'a>(
    s: &IndoorManifest,
    p: &ProgramAssembly,
    aprons_left: &mut impl Iterator<Item = &'a Reservation>,
) -> bool {
    let Some(roof) = s.envelope.as_ref().and_then(|e| e.courtyard) else {
        return false;
    };
    for table in p
        .members
        .iter()
        .map(|&id| &s.objects[id])
        .filter(|o| stock::applies(o))
    {
        if s.generator_version < OPEN_EDGE_VERSION
            || table.variant == stock::SHADED && !fits(s, &roof, table, &Shade::stock(table))
            || !aprons_left
                .next()
                .is_some_and(|a| aprons(table).contains(a))
            || p.members
                .iter()
                .map(|&id| &s.objects[id])
                .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(table.id))
                .take(2)
                .count()
                != 2
        {
            return false;
        }
    }
    true
}
