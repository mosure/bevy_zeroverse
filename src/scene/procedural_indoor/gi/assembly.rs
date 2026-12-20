//! Geometry-only transport preparation, followed by ordered material binding.
//! The BVH partitions use geometry alone. Symbolic indices let that CPU work
//! overlap map synthesis without copying assemblies or changing triangle order.
use super::super::{geometry::Geometry, preparation::SceneGeometry};
use super::*;
use crate::scene::procedural_indoor::humans::{self, HumanSurface};
use crate::scene::procedural_indoor::photometry::source_color;
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MaterialKey {
    Surface(Surface),
    Finish(Surface, usize),
    Human(usize, HumanSurface),
}

/// Borrow the selected parts until emission. Keeping just these references
/// lets us reserve the triangle array once, after excluding moving surfaces.
/// This matters especially in Wasm where growing linear memory is permanent.
struct Part<'a> {
    geometry: &'a Geometry,
    transform: Transform,
    material: usize,
}

impl Part<'_> {
    fn emit(self, scene: &mut BakeScene) {
        scene.add_geometry(self.geometry, self.transform, self.material);
    }
}

/// No radiance query can use this intermediate: material indices are symbolic
/// until `bind` consumes it. It owns only the final trees and a small key table.
pub(crate) struct GeometryTransport {
    scene: BakeScene,
    keys: Vec<MaterialKey>,
    pub(crate) timings: super::super::preparation::TransportTimings,
}

/// Owns emitted triangles only. Releasing the assembly borrow lets tangent/mesh
/// realization proceed while the spatial trees are built, without scene clones.
pub(crate) struct GeometryInput(GeometryTransport);

impl GeometryInput {
    pub(crate) fn finish(self, gpu_transport: bool) -> GeometryTransport {
        let mut result = self.0;
        let started = Instant::now();
        let primitives = result.scene.build_bvh();
        result.timings.probe_tree_seconds = started.elapsed().as_secs_f64();
        result.timings.probe_nodes = result.scene.nodes.len();
        result.scene.preparation_ms += result.timings.probe_tree_seconds * 1000.;
        #[cfg(not(target_arch = "wasm32"))]
        if gpu_transport {
            let started = Instant::now();
            result.scene.gpu_transport_with(|| primitives);
            result.timings.shadow_tree_seconds = started.elapsed().as_secs_f64();
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (gpu_transport, primitives);
        result
    }
}

impl GeometryTransport {
    pub(crate) fn build(
        scene: &IndoorManifest,
        moving_humans: &[usize],
        geometry: &SceneGeometry,
        gpu_transport: bool,
    ) -> Self {
        Self::emit(scene, moving_humans, geometry).finish(gpu_transport)
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) async fn build_interactive(
        manifest: &IndoorManifest,
        moving_humans: &[usize],
        geometry: &SceneGeometry,
    ) -> Result<Self, String> {
        use super::super::preparation::cooperate;
        let started = Instant::now();
        let (mut result, parts) = Self::plan(manifest, moving_humans, geometry);
        for part in parts {
            part.emit(&mut result.scene);
            cooperate().await;
        }
        let mut input = result.finish_emission(started);
        let started = Instant::now();
        if let Some(nodes) = super::bvh::web::build(&mut input.0.scene.triangles).await? {
            let mut result = input.0;
            result.scene.nodes = nodes;
            result.timings.probe_tree_seconds = started.elapsed().as_secs_f64();
            result.timings.probe_nodes = result.scene.nodes.len();
            result.scene.preparation_ms += result.timings.probe_tree_seconds * 1000.;
            Ok(result)
        } else {
            Ok(input.finish(false))
        }
    }

    pub(crate) fn emit(
        scene: &IndoorManifest,
        moving_humans: &[usize],
        geometry: &SceneGeometry,
    ) -> GeometryInput {
        let started = Instant::now();
        let (mut result, parts) = Self::plan(scene, moving_humans, geometry);
        for part in parts {
            part.emit(&mut result.scene);
        }
        result.finish_emission(started)
    }

    fn finish_emission(mut self, started: Instant) -> GeometryInput {
        self.timings.emission_seconds = started.elapsed().as_secs_f64();
        self.timings.triangles = self.scene.triangles.len();
        self.scene.preparation_ms = self.timings.emission_seconds * 1000.;
        GeometryInput(self)
    }

    fn plan<'a>(
        scene: &IndoorManifest,
        moving_humans: &[usize],
        geometry: &'a SceneGeometry,
    ) -> (Self, Vec<Part<'a>>) {
        let (bounds_min, bounds_max) = super::probe_bounds(scene);
        let mut result = Self {
            scene: BakeScene {
                triangles: Vec::new(),
                nodes: Vec::new(),
                #[cfg(not(target_arch = "wasm32"))]
                transport_tree: default(),
                #[cfg(not(target_arch = "wasm32"))]
                cpu_index: Default::default(),
                materials: Vec::new(),
                lights: Vec::new(),
                sun_direction: architecture::sun_direction(scene),
                sun: linear(architecture::sun_color(scene)) * architecture::sun_illuminance(scene),
                sky: scene.sky_radiance(),
                sky_field: default(),
                bounds_min,
                bounds_max,
                preparation_ms: 0.0,
                world_rotation: Quat::from_rotation_y(scene.world_yaw),
                probe_domain: ProbeDomain::from_manifest(scene),
            },
            keys: super::super::materials::program::SURFACES
                .into_iter()
                .map(MaterialKey::Surface)
                .collect(),
            timings: default(),
        };
        let mut symbols: BTreeMap<_, _> = result
            .keys
            .iter()
            .copied()
            .enumerate()
            .map(|(i, key)| (key, i))
            .collect();
        let mut parts = Vec::new();
        result.plan_assembly(
            &mut parts,
            &geometry.architecture,
            Transform::IDENTITY,
            &mut symbols,
            false,
        );
        for (object, assembly) in scene.objects.iter().zip(&geometry.objects) {
            if scene
                .fast_human_motion
                .as_ref()
                .is_some_and(|m| m.lifts(object.id))
            {
                continue;
            }
            let pedaling = scene
                .supported_activities
                .iter()
                .any(|a| a.support_id == object.id);
            result.plan_assembly(
                &mut parts,
                assembly,
                object.transform(),
                &mut symbols,
                pedaling,
            );
        }
        for (person_index, (person, assembly)) in scene
            .humans
            .iter()
            .zip(&geometry.humans)
            .enumerate()
            .filter(|(_, (p, _))| !moving_humans.contains(&p.id))
        {
            for (&surface, geometry) in &assembly.parts {
                // Clear spectacles are not opaque diffuse shadow casters.
                if surface == HumanSurface::Lens {
                    continue;
                }
                let index = result.keys.len();
                result.keys.push(MaterialKey::Human(person_index, surface));
                parts.push(Part {
                    geometry,
                    transform: person.transform(),
                    material: index,
                });
            }
        }
        let fixture_positions = architecture::fixture_positions(scene);
        for (i, p, c, lumens) in architecture::powered_ceiling_fixtures(scene, &fixture_positions) {
            let gain = super::super::motion::LightSource::Ceiling(i).baked_multiplier(scene);
            if gain == 0. {
                continue;
            }
            let light = architecture::fixtures::light_source(scene, i, p);
            let (inner, outer) = light.angles;
            result.scene.lights.push(LocalLight {
                direction: light.direction,
                position: light.position,
                color: linear(source_color(scene, c)),
                candela: architecture::spot_intensity_for_lumens(lumens, inner, outer) / (4.0 * PI)
                    * gain,
                range: 13.0,
                spot: true,
                inner_cos: inner.cos(),
                outer_cos: outer.cos(),
            });
        }
        for lamp in super::super::photometry::point_fixtures(scene) {
            if !super::super::photometry::stationary_source(scene, lamp) {
                continue;
            }
            let power = super::super::photometry::lamp(scene, lamp);
            let gain = super::super::motion::LightSource::Object(lamp.id).baked_multiplier(scene);
            if power.lumens == 0. || gain == 0. {
                continue;
            }
            result.scene.lights.push(LocalLight {
                direction: Vec3::NEG_Y,
                position: crate::scene::procedural_indoor::objects::standing_lamp::emitter(lamp),
                color: linear(source_color(scene, power.color)),
                candela: power.lumens / (4.0 * PI) * gain,
                range: 5.0,
                spot: false,
                inner_cos: 1.0,
                outer_cos: 0.0,
            });
        }
        for (lamp, range) in super::super::photometry::spot_fixtures(scene) {
            if !super::super::photometry::stationary_source(scene, lamp) {
                continue;
            }
            let (beam, power) = architecture::object_fixture_photometry(scene, lamp);
            let gain = super::super::motion::LightSource::Object(lamp.id).baked_multiplier(scene);
            if power.lumens == 0. || gain == 0. {
                continue;
            }
            result.scene.lights.push(LocalLight {
                direction: beam.direction,
                position: beam.position,
                color: linear(source_color(scene, power.color)),
                candela: architecture::spot_intensity_for_lumens(
                    power.lumens,
                    beam.inner,
                    beam.outer,
                ) / (4.0 * PI)
                    * gain,
                range,
                spot: true,
                inner_cos: beam.inner.cos(),
                outer_cos: beam.outer.cos(),
            });
        }
        result.scene.lights.extend(
            objects::equipment::signals::strings::practical_lights(scene)
                .map(|(_, _, l)| LocalLight::from(l)),
        );
        let capacity = parts
            .iter()
            .map(|part| part.geometry.indices.len() / 3)
            .sum();
        result.scene.triangles = Vec::with_capacity(capacity);
        (result, parts)
    }

    fn plan_assembly<'a>(
        &mut self,
        parts: &mut Vec<Part<'a>>,
        assembly: &'a Assembly,
        transform: Transform,
        symbols: &mut BTreeMap<MaterialKey, usize>,
        pedaling: bool,
    ) {
        for ((surface, label), geometry) in &assembly.parts {
            if pedaling && label.contains("#drive_") {
                continue;
            }
            if !assembly.joints.is_empty()
                && super::super::motion::tag(label)
                    .and_then(|id| assembly.joints.get(id))
                    .is_some_and(|j| j.accepted)
            {
                continue;
            }
            let surface = *surface;
            if matches!(
                surface,
                Surface::Glass | Surface::GlassInterior | Surface::ContainerGlass | Surface::Liquid
            ) || (surface == Surface::Light && decorative_emitter_slot(label).is_none())
            {
                continue;
            }
            // An unsupported/missing finish resolves to its original base only
            // during binding, just as the completed material palette does.
            let key = decorative_emitter_slot(label)
                .or_else(|| crate::scene::procedural_indoor::materials::finish_slot(surface, label))
                .map_or(MaterialKey::Surface(surface), |slot| {
                    MaterialKey::Finish(surface, slot)
                });
            let index = *symbols.entry(key).or_insert_with(|| {
                let index = self.keys.len();
                self.keys.push(key);
                index
            });
            parts.push(Part {
                geometry,
                transform,
                material: index,
            });
        }
    }

    pub(crate) fn bind(
        mut self,
        scene: &IndoorManifest,
        set: &IndoorMaterials,
        materials: &impl super::super::preparation::AssetStore<StandardMaterial>,
        images: &impl super::super::preparation::AssetStore<Image>,
        moving_humans: &[usize],
    ) -> BakeScene {
        let started = Instant::now();
        self.scene.sky_field = set.sky_field.clone();
        let mut finish_indices = BTreeMap::new();
        let handles = super::super::materials::program::SURFACES
            .into_iter()
            .map(|surface| (surface, None, set.get(surface)))
            .chain(
                set.variants
                    .iter()
                    .map(|(&(surface, slot), handle)| (surface, Some(slot), handle.clone())),
            );
        for (surface, slot, handle) in handles {
            if let Some(slot) = slot {
                finish_indices.insert((surface, slot), self.scene.materials.len());
            }
            let mat = materials.get(&handle).expect("indoor material exists");
            self.scene
                .materials
                .push(DiffuseMaterial::from_standard(mat, images, &set.gpu_bakes));
        }
        for object in &scene.objects {
            if objects::equipment::signals::strings::practical(object)
                || super::super::photometry::decorative_emission(object).is_none()
            {
                continue;
            }
            for channel in 0..crate::scene::procedural_indoor::photometry::emission_channels(object)
            {
                let label = format!(
                    "{}#source{}#bulb{}",
                    object.kind.class_name(),
                    object.id,
                    channel
                );
                let mat = materials
                    .get(&set.for_part(Surface::Light, &label))
                    .expect("decorative emitter");
                finish_indices.insert(
                    (Surface::Light, decorative_emitter_slot(&label).unwrap()),
                    self.scene.materials.len(),
                );
                self.scene.materials.push(DiffuseMaterial::from_standard(
                    mat,
                    images,
                    &set.gpu_bakes,
                ));
            }
        }
        let knit = scene
            .humans
            .iter()
            .any(|person| person.wears_knit() && !moving_humans.contains(&person.id))
            .then(|| {
                DiffuseMaterial::from_standard(
                    materials
                        .get(&set.knit)
                        .expect("indoor knit material exists"),
                    images,
                    &set.gpu_bakes,
                )
            });
        let remap: Vec<_> = self
            .keys
            .iter()
            .map(|key| match *key {
                MaterialKey::Surface(surface) => surface as usize,
                MaterialKey::Finish(surface, slot) => finish_indices
                    .get(&(surface, slot))
                    .copied()
                    .unwrap_or(surface as usize),
                MaterialKey::Human(person_index, surface) => {
                    let person = &scene.humans[person_index];
                    let index = self.scene.materials.len();
                    if (surface == HumanSurface::Eye && person.eye_optics().is_some())
                        || (surface == HumanSurface::Hair
                            && set.portraits.scalps.contains_key(&person.id))
                        || (surface == HumanSurface::Lip
                            && set.portraits.mouths.contains_key(&person.id))
                        || (surface == HumanSurface::FacialHair
                            && set.portraits.stubble.contains_key(&person.id))
                        || (matches!(surface, HumanSurface::Skin | HumanSurface::Brow)
                            && set.portraits.complexions.contains_key(&person.id))
                    {
                        let pigment = humans::person_material(person, surface, set, materials);
                        self.scene.materials.push(DiffuseMaterial::from_standard(
                            &pigment,
                            images,
                            &set.gpu_bakes,
                        ));
                        return index;
                    }
                    let cloth = surface.is_cloth();
                    let mut material = if person.uses_knit(surface) {
                        knit.as_ref().expect("static knit proxy exists").clone()
                    } else if cloth {
                        let index = humans::cloth_finish(person, surface)
                            .map_or(Surface::Fabric as usize, |key| {
                                finish_indices.get(&key).copied().unwrap_or(key.0 as usize)
                            });
                        let mut material = self.scene.materials[index].clone();
                        material.uv_transform *= Affine2::from_scale(Vec2::splat(2.));
                        material
                    } else {
                        DiffuseMaterial {
                            albedo: Vec3::ONE,
                            emission: Vec3::ZERO,
                            uv_transform: Affine2::IDENTITY,
                            base_map: None,
                            emission_map: EmissionMap::Uniform,
                        }
                    };
                    if let Some(appearance) = person.appearance.as_ref().filter(|_| cloth) {
                        material.uv_transform *= appearance.weave_uv_transform(surface);
                    }
                    if cloth && person.solid_cloth(surface) {
                        material.base_map = None;
                    }
                    material.albedo = linear(person.material_color(surface));
                    self.scene.materials.push(material);
                    index
                }
            })
            .collect();
        // The shadow tree refers back to this final median order. Bind attributes
        // once: its compact geometry needs no material remap or duplicate scan.
        for triangle in &mut self.scene.triangles {
            triangle.material = remap[triangle.material];
        }
        self.scene.preparation_ms += started.elapsed().as_secs_f64() * 1000.0;
        self.scene
    }
}

#[cfg(test)]
mod replay_tests;
