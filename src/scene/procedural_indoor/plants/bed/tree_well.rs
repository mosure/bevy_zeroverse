//! A specimen tree has a compact soil well under a much wider crown. The
//! object's fitted bounds describe the full planting, including overhead limbs.
use super::*;
use crate::scene::procedural_indoor::envelope::courtyard::LANDSCAPED_COURT_VERSION;
use crate::scene::procedural_indoor::plants::landscape::{Canopy, Habit};

/// Upper limit on nursery stock, measured from the finished paving. Only
/// crowns clear of the surrounding arcades can grow past the eaves.
pub(crate) const MAX_COURT_TREE_M: f32 = 7.4;
pub(crate) const EAVE_SETBACK_M: f32 = 0.075;

const HABITS: [Habit; 4] = [
    Habit::Spreading,
    Habit::Vase,
    Habit::FlatTopped,
    Habit::Conifer,
];
const COLLECTIONS: [Collection; 3] = [
    Collection::Woodland,
    Collection::Tropical,
    Collection::DryGarden,
];
// Ordinary beds encode a species and at most three collections below this.
const FIRST_VARIANT: u32 = 4 * SPECIES;

#[derive(serde::Serialize)]
pub(crate) struct TreeWell {
    collection: Collection,
    well_radii_m: Vec2,
    edging: Edging,
    ground: Ground,
    pub(crate) canopy: Canopy,
    #[serde(skip_serializing_if = "Option::is_none")]
    understory: Option<Drift>,
}

impl TreeWell {
    pub(crate) fn variant(collection: Collection, habit: Habit) -> u32 {
        FIRST_VARIANT + collection as u32 * HABITS.len() as u32 + habit as u32
    }

    pub(crate) fn stock(o: &IndoorObject, version: u32) -> Option<(Collection, Habit)> {
        if version < LANDSCAPED_COURT_VERSION || o.kind != ObjectKind::PlantingBed {
            return None;
        }
        let index = o.variant.checked_sub(FIRST_VARIANT)? as usize;
        let collection = *COLLECTIONS.get(index / HABITS.len())?;
        Some((collection, HABITS[index % HABITS.len()]))
    }

    pub(crate) fn for_object(o: &IndoorObject, version: u32) -> Option<Self> {
        let (collection, habit) = Self::stock(o, version)?;
        let mut r = stream(o.seed, u64::from_le_bytes(*b"TreeWell"));
        let radius = 0.5 * o.size.xz().min_element();
        // Urban trees can grow well beyond their masonry or steel surround.
        let spread = (radius * r.random_range(0.45..0.75))
            .clamp(0.43, 1.18)
            .min(radius);
        let well_radii_m = spread * Vec2::new(1., r.random_range(0.76..1.));
        let mut well = o.clone();
        well.size = Vec3::new(
            2. * well_radii_m.x,
            r.random_range(0.24_f32..0.66).min(o.size.y * 0.42),
            2. * well_radii_m.y,
        );
        let edging = Edging::sample(&well);
        let ground = Ground::sample(&well, &edging, collection);
        let root = Vec3::Y * ground.at(Vec2::ZERO).height_m;
        let clear_stem = habit.first_branch_fraction(&mut r);
        let canopy = Canopy {
            habit,
            root,
            height: o.size.y - root.y,
            radius,
            clear_stem,
            narrow: r.random_range(0.73..1.),
            yaw: r.random_range(-PI..PI),
            seed: r.random(),
            planting: (version
                >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION)
                .then_some(collection),
        };
        let understory = Drift::sample(
            o,
            version,
            collection,
            &ground,
            root.y + clear_stem * canopy.height * 0.62,
            |p| p.length() - Self::trunk_radius(canopy),
        );
        Some(Self {
            collection,
            well_radii_m,
            edging,
            ground,
            canopy,
            understory,
        })
    }

    fn trunk_radius(tree: Canopy) -> f32 {
        0.03 * tree.height + 0.04 * tree.radius
    }

    /// The camera proposal heuristic sees through the open space under the
    /// first branches. Physical motion still reserves the full planted volume.
    pub(crate) fn sight_boxes(&self) -> [(Vec3, Vec3); 3] {
        let tree = self.canopy;
        let crown_base = tree.root.y + (tree.clear_stem - 0.045) * tree.height;
        let top = tree.root.y + tree.height;
        let trunk = Self::trunk_radius(tree);
        let basin = self
            .edging
            .height_m
            .max(self.understory.as_ref().map_or(0., Drift::top));
        let layer = |bottom: f32, top: f32, radius: Vec2| {
            (
                Vec3::Y * ((bottom + top) * 0.5),
                Vec3::new(radius.x, (top - bottom) * 0.5, radius.y),
            )
        };
        [
            layer(0., basin, self.well_radii_m),
            layer(basin, crown_base, Vec2::splat(trunk)),
            layer(crown_base, top, Vec2::splat(tree.radius)),
        ]
    }

    pub(super) fn build(&self, a: &mut Assembly) {
        self.edging.mesh(a, self.well_radii_m, &self.ground);
        self.ground.mesh(a);
        if let Some(drift) = &self.understory {
            drift.build(a);
        }
        self.canopy.build(a);
    }
}
