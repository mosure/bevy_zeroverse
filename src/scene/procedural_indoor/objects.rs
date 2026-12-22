pub(crate) const PERSONAL_ITEMS_VERSION: u32 = 470;
mod catalog;
mod routing;
pub use catalog::{ObjectFamily, ObjectKind};
pub mod accessories;
pub mod audit;
pub mod bags;
pub mod chairs;
pub mod clocks;
pub mod computers;
pub mod containers;
pub mod desktop;
mod electrical;
pub mod equipment;
pub mod fans;
pub mod floor;
pub mod hospitality;
mod keyboard;
pub mod kitchen;
pub mod literature;
pub mod luminaires;
mod metalwork;
pub mod presentation;
pub mod public;
pub mod seating;
pub mod services;
pub mod standing_lamp;
pub mod storage;
pub mod tables;
pub mod utilities;
pub mod vessels;
pub mod wall;
use super::{
    geometry::{
        stock::{GrainAxis, TimberCuts},
        Geometry,
    },
    layout::{stream, IndoorObject},
    materials::{IndoorMaterials, Surface},
};
use crate::{
    annotation::obb::{ObbClass, ObbTracked},
    ovoxel::{OvoxelExcluded, OvoxelTracked},
    render::semantic::SemanticLabel,
};
use bevy::{camera::primitives::Aabb, light::NotShadowCaster, prelude::*};
use rand::Rng;
use std::{
    collections::BTreeMap,
    f32::consts::{FRAC_PI_2, PI, TAU},
};

/// Every assembly batches equal material/semantic parts while preserving object identity.
#[derive(Default)]
pub struct Assembly {
    pub(crate) motion_policy: Option<super::motion::IndoorMotionConfig>,
    pub(crate) joints: Vec<super::motion::Joint>,
    pub parts: BTreeMap<(Surface, String), Geometry>,
}

#[derive(Component, Debug)]
pub struct IndoorInstance {
    pub id: usize,
    pub kind: ObjectKind,
}

#[derive(Component, Debug)]
pub struct IndoorSurface(pub Surface);

/// Assembly keys can distinguish material variants while preserving one semantic class.
pub(super) fn part_label(label: &str) -> &str {
    label.split('#').next().unwrap_or(label)
}

/// Merge material batches under a rigid local transform.
pub(super) fn append_at(a: &mut Assembly, child: Assembly, tf: Transform) {
    for ((surface, label), mut g) in child.parts {
        for p in &mut g.positions {
            *p = tf.transform_point(Vec3::from_array(*p)).to_array();
        }
        for n in &mut g.normals {
            *n = (tf.rotation * Vec3::from_array(*n)).to_array();
        }
        a.append_part(surface, label, g);
    }
}

impl Assembly {
    /// Adopt the first mesh for a finish, then rebase indices for subsequent pieces.
    pub(super) fn append_part(&mut self, surface: Surface, label: String, g: Geometry) {
        match self.parts.entry((surface, label)) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(g);
            }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                entry.get_mut().append(g);
            }
        }
    }

    pub fn part(&mut self, surface: Surface, label: &str) -> &mut Geometry {
        // Leaves, stems and repeated fittings commonly extend one batch many
        // times. Check the end keys by reference before owning a new label.
        if self
            .parts
            .last_key_value()
            .is_some_and(|((s, l), _)| *s == surface && l == label)
        {
            return self.parts.last_entry().unwrap().into_mut();
        }
        if self
            .parts
            .first_key_value()
            .is_some_and(|((s, l), _)| *s == surface && l == label)
        {
            return self.parts.first_entry().unwrap().into_mut();
        }
        self.parts.entry((surface, label.to_owned())).or_default()
    }
    pub fn box_part(&mut self, surface: Surface, label: &str, pos: Vec3, size: Vec3, bevel: f32) {
        self.part(surface, label)
            .cuboid(size, bevel, Transform::from_translation(pos));
    }
    fn board(
        &mut self,
        cuts: &mut TimberCuts,
        part: (Surface, &str),
        pos: Vec3,
        size: Vec3,
        bevel: f32,
        grain: GrainAxis,
    ) {
        cuts.cuboid(
            self.part(part.0, part.1),
            part.0,
            size,
            bevel,
            Transform::from_translation(pos),
            grain,
        );
    }
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in self.parts.values().flat_map(|g| &g.positions) {
            lo = lo.min(Vec3::from_array(*p));
            hi = hi.max(Vec3::from_array(*p));
        }
        (lo, hi)
    }
    pub fn spawn(
        self,
        parent: Entity,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        materials: &IndoorMaterials,
    ) {
        for ((surface, label), geometry) in self.parts {
            if geometry.indices.is_empty() {
                continue;
            }
            let semantic = SemanticLabel::from_label(part_label(&label))
                .expect("indoor semantic vocabulary is valid");
            let backlit =
                super::materials::window_textile::receives_transmitted_shadows(surface, &semantic);
            let sky = semantic == SemanticLabel::Sky;
            let exterior = label.split('#').any(|tag| tag == "exterior");
            let material = materials.for_part(surface, &label);
            let tag = materials.shading_tag(sky, exterior, &material);
            let mut entity = commands.spawn((
                Name::new(format!("{label}/{surface:?}")),
                Mesh3d(meshes.add(geometry.into_mesh())),
                MeshMaterial3d(material),
                semantic,
                IndoorSurface(surface),
                OvoxelTracked,
                ChildOf(parent),
            ));
            if backlit {
                entity.insert(bevy::light::TransmittedShadowReceiver);
            }
            if exterior {
                entity.insert(OvoxelExcluded);
            }
            if let Some(tag) = tag {
                entity.insert(tag);
            }
            if matches!(
                surface,
                Surface::Glass
                    | Surface::GlassInterior
                    | Surface::ContainerGlass
                    | Surface::Liquid
                    | Surface::Light
            ) {
                entity.insert(NotShadowCaster);
            }
        }
    }
}

pub fn spawn_object(
    object: &IndoorObject,
    parent: Entity,
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &IndoorMaterials,
) {
    let assembly = build_object(object);
    let (lo, hi) = assembly.bounds();
    let root = commands
        .spawn((
            Name::new(format!("{:?}_{}", object.kind, object.id)),
            crate::render::semantic::PreserveSemanticParts,
            object.transform(),
            Visibility::default(),
            ChildOf(parent),
            IndoorInstance {
                id: object.id,
                kind: object.kind,
            },
            ObbTracked,
            ObbClass(object.kind.class_name().to_owned()),
            SemanticLabel::from_label(object.kind.class_name()).expect("indoor object class"),
            Aabb::from_min_max(lo, hi),
        ))
        .id();
    assembly.spawn(root, commands, meshes, materials);
}

pub fn build_object(o: &IndoorObject) -> Assembly {
    build_object_with_motion(o, None)
}

pub(crate) fn build_object_with_motion(
    o: &IndoorObject,
    policy: Option<&super::motion::IndoorMotionConfig>,
) -> Assembly {
    build_object_at_version(o, policy, super::layout::GENERATOR_VERSION)
}

/// Rebuild an object with the archived motion policy and sheet registration.
pub fn build_manifest_object(scene: &super::layout::IndoorManifest, o: &IndoorObject) -> Assembly {
    let driven_station = matches!(o.kind, ObjectKind::StationaryBike | ObjectKind::Treadmill)
        && scene
            .supported_activities
            .iter()
            .any(|v| v.support_id == o.id);
    // The locker leaf has its own hinge. Its contents sit on the fixed
    // carcass, outside the tabletop slide, turn and pickup sampler.
    let policy = scene.indoor_motion.as_ref().filter(|_| {
        o.support
            .and_then(|id| scene.objects.get(id))
            .is_none_or(|parent| parent.kind != ObjectKind::Locker)
    });
    build_product(
        o,
        policy.map(|m| &m.policy),
        scene.generator_version,
        driven_station,
    )
}

pub(super) fn build_object_at_version(
    o: &IndoorObject,
    policy: Option<&super::motion::IndoorMotionConfig>,
    version: u32,
) -> Assembly {
    build_product(o, policy, version, false)
}
fn build_product(
    o: &IndoorObject,
    policy: Option<&super::motion::IndoorMotionConfig>,
    version: u32,
    driven_station: bool,
) -> Assembly {
    let mut a = Assembly {
        motion_policy: policy.cloned(),
        ..default()
    };
    if driven_station {
        public::cardio::driven_station(&mut a, o, version);
    } else {
        routing::build(&mut a, o, version);
    }
    // New dispenser bodies own the inlet, if powered. The legacy rubber
    // patch sits above the base and can float behind a gravity tank.
    if o.kind == ObjectKind::CoffeeMaker
        || (o.kind == ObjectKind::DrinkDispenser && version < public::dispenser::VERSION)
    {
        a.box_part(
            Surface::Rubber,
            o.kind.class_name(),
            Vec3::new(0., o.size.y * 0.10, -o.size.z * 0.5 + 0.004),
            Vec3::new(0.025, 0.020, 0.008),
            0.002,
        );
    }
    // Flat printed pages and phones use their horizontal face dimensions;
    // normalizing all six cuboid faces would crop portrait content horizontally.
    let registered_table =
        version >= tables::REGISTERED_SHEET_VERSION && o.kind.family() == ObjectFamily::Tables;
    for ((surface, label), geometry) in &mut a.parts {
        if registered_table
            && matches!(surface, Surface::Concrete | Surface::Plastic)
            && super::materials::finish_slot(*surface, label)
                .is_some_and(super::materials::worktop_finish::is_sheet_slot)
        {
            // These parts already have a cut in metres, including their edge and backing.
            continue;
        }
        if super::materials::rugs::key(label).is_some_and(|(_, binding)| !binding) {
            // Whole-rug coordinates are already normalized and outline-aligned.
            continue;
        } else if label.split('#').any(|tag| tag == "uv_local") {
            // Printed pages and manufactured keycaps carry their own normalized content
            // frame. Projecting the parent's X/Z coordinates would shear it.
            continue;
        } else if matches!(surface, Surface::PhoneScreen | Surface::PrintedPaper) {
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = Vec2::splat(f32::NEG_INFINITY);
            for p in &geometry.positions {
                let p = Vec2::new(p[0], p[2]);
                lo = lo.min(p);
                hi = hi.max(p);
            }
            let extent = (hi - lo).max(Vec2::splat(0.0001));
            for (uv, p) in geometry.uvs.iter_mut().zip(&geometry.positions) {
                *uv = ((Vec2::new(p[0], p[2]) - lo) / extent).to_array();
            }
        } else if matches!(
            surface,
            Surface::Screen | Surface::Whiteboard | Surface::Television
        ) {
            // Upright display faces receive the complete generated image.
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = Vec2::splat(f32::NEG_INFINITY);
            for uv in &geometry.uvs {
                let uv = Vec2::from_array(*uv);
                lo = lo.min(uv);
                hi = hi.max(uv);
            }
            let extent = (hi - lo).max(Vec2::splat(0.0001));
            for uv in &mut geometry.uvs {
                *uv = ((Vec2::from_array(*uv) - lo) / extent).to_array();
            }
        } else if matches!(
            surface,
            Surface::Wood
                | Surface::WoodEdge
                | Surface::Fabric
                | Surface::FabricAlt
                | Surface::Plastic
                | Surface::Metal
                | Surface::Concrete
        ) {
            let mut rng = stream(o.seed, 120 + *surface as u64);
            let phase = Vec2::new(rng.random_range(0.0..4.0), rng.random_range(0.0..4.0));
            for uv in &mut geometry.uvs {
                *uv = (Vec2::from_array(*uv) + phase).to_array();
            }
        }
    }
    // Object identities and pixels use the same taxonomy. Preserve explicit
    // contents (books/paper) on storage furniture, but replace builder-era
    // coarse furniture/prop classes before material batching.
    let class = o.kind.class_name();
    let needs_class = |label: &str| {
        let name = part_label(label);
        name != class
            && matches!(
                name,
                "other_prop" | "chair" | "sofa" | "table" | "cabinet" | "television"
            )
    };
    // Most modern builders already emit the right class. Only reconstruct
    // the sorted map when a key can actually change. Keep this stage before
    // finish assignment so converging explicit slots retain triangle order.
    if !o.kind.is_kitchen() && a.parts.keys().any(|(_, label)| needs_class(label)) {
        for ((surface, mut label), geometry) in std::mem::take(&mut a.parts) {
            if needs_class(&label) {
                label.replace_range(..part_label(&label).len(), class);
            }
            a.append_part(surface, label, geometry);
        }
    }
    // Keep a bounded finish palette, shared maps and separate semantic labels.
    // Independent object seeds avoid uniform mug/chassis/cover colors in a room.
    use super::materials::input_housing::{Housing, FINISH_VERSION};
    let display_case = (version >= FINISH_VERSION
        && matches!(o.kind, ObjectKind::Monitor | ObjectKind::Display))
    .then(|| Housing::for_object(o));
    use super::materials::polymer;
    let finish = |s, label: &str| {
        // A lift assembly includes the surrounding masonry. It needs the
        // same plaster as the room, even when the cab uses a lacquer finish.
        (super::materials::variants::supports(s)
            || (version >= polymer::VERSION
                && matches!(s, Surface::Paint | Surface::Accent)
                && part_label(label) != "wall"))
            && !label.contains("#finish")
            && !label.contains("#rug")
    };
    let source = |s| s == Surface::Light && super::photometry::is_emitter_at(o.kind, version);
    if a.parts.keys().any(|(s, l)| finish(*s, l) || source(*s)) {
        use std::fmt::Write;
        for ((mut surface, mut label), geometry) in std::mem::take(&mut a.parts) {
            if finish(surface, &label) {
                let slot = if let Some(slot) = polymer::part_slot(o, surface, &label, version) {
                    // A painted product may share a finish lot with its peers.
                    // It must never inherit the wallpaper or plaster normal.
                    surface = Surface::Plastic;
                    slot
                } else {
                    display_case
                        .as_ref()
                        .and_then(|h| h.case_slot_for(surface))
                        .unwrap_or_else(|| {
                            super::materials::variants::object_slot(surface, o.seed, o.finish_seed)
                        })
                };
                label.reserve(10);
                write!(label, "#finish{slot}").unwrap();
            }
            if source(surface) {
                label.reserve(12);
                write!(label, "#source{}", o.id).unwrap();
            }
            // A child can explicitly name the parent's assigned finish.
            a.append_part(surface, label, geometry);
        }
    }
    super::motion::construction::movable(&mut a, o, version);
    // Finish relabeling must keep articulation references aligned with meshes.
    for (id, joint) in a.joints.iter_mut().enumerate() {
        joint.parts = a
            .parts
            .keys()
            .filter(|(_, label)| super::motion::tag(label) == Some(id))
            .cloned()
            .collect();
    }
    if o.kind == ObjectKind::Books && version >= literature::collection::VERSION {
        literature::collection::order_moving_parts(&mut a);
    }
    a
}

fn wall_panel(a: &mut Assembly, o: &IndoorObject) {
    if o.kind == ObjectKind::Whiteboard {
        presentation::whiteboard(a, o);
    } else {
        presentation::artwork::build(a, o);
    }
}

#[cfg(test)]
mod catalog_tests;
#[cfg(test)]
mod coplanar_tests;
#[cfg(test)]
mod display_tests;
#[cfg(test)]
mod fitting_tests;
#[cfg(test)]
mod review_tests;

#[cfg(test)]
mod routing_tests;
