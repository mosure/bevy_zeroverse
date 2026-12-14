//! Immutable assembly construction and consumed-material selection.
use super::*;

/// One construction of each assembly, shared by diffuse transport and rendering.
/// Ownership passes into render meshes after the baker has copied its triangles.
pub(crate) struct SceneGeometry {
    pub architecture: objects::Assembly,
    pub objects: Vec<objects::Assembly>,
    pub humans: Vec<humans::HumanAssembly>,
}
impl SceneGeometry {
    pub(crate) fn clipper_lines(&self, manifest: &IndoorManifest) -> humans::hair::ClipperLines {
        manifest
            .humans
            .iter()
            .zip(&self.humans)
            .filter_map(|(h, body)| Some((h.id, body.groom_binding.clipper_line.clone()?)))
            .collect()
    }

    /// Geometry, rather than probabilistic object kinds, decides which texture
    /// programs are needed. Finish parent handles remain available even when a
    /// nonzero structure replaces every map and no part uses the base slot.
    pub(crate) fn material_selection(&self, manifest: &IndoorManifest) -> MaterialSelection {
        let keys = self
            .architecture
            .parts
            .iter()
            .chain(self.objects.iter().flat_map(|assembly| &assembly.parts))
            .filter(|(_, geometry)| !geometry.indices.is_empty())
            .map(|(key, _)| key);
        let mut selection = MaterialSelection {
            surfaces: std::collections::BTreeSet::new(),
            finishes: std::collections::BTreeSet::new(),
            direct_surfaces: std::collections::BTreeSet::new(),
        };
        for (surface, label) in keys {
            // Rug programs build their own bounded maps; they do not consume
            // the upholstery parent unless a separate binding/seat uses it.
            if manifest.program.is_some()
                && materials::rugs::key(label).is_some_and(|(_, binding)| !binding)
            {
                continue;
            }
            selection.surfaces.insert(*surface);
            if let Some(slot) = materials::finish_slot(*surface, label) {
                if materials::registered_finish(*surface, slot) {
                    selection.select_finish(*surface, slot);
                } else {
                    selection.direct_surfaces.insert(*surface);
                }
            } else {
                selection.direct_surfaces.insert(*surface);
            }
        }
        if !manifest.humans.is_empty() {
            // Human material selection also uses neutral cloth, shoe leather
            // and sole rubber templates, separate from assembly surface keys.
            selection
                .surfaces
                .extend([Surface::Fabric, Surface::Leather, Surface::Rubber]);
            selection
                .direct_surfaces
                .extend([Surface::Fabric, Surface::Leather, Surface::Rubber]);
        }
        // A knitted outer top can still expose a woven shirt. Use the same
        // classification as rendering and GI for every worn cloth panel.
        for (person, body) in manifest.humans.iter().zip(&self.humans) {
            for &surface in body.parts.keys() {
                if surface.is_cloth() && !person.uses_knit(surface) {
                    let finish = humans::cloth_finish(person, surface);
                    selection.surfaces.insert(finish.0);
                    selection.finishes.insert(finish);
                }
            }
        }
        selection
    }

    pub(crate) async fn build(scene: &IndoorManifest) -> (Self, timings::GeometryJobs) {
        cooperate().await;
        #[cfg(not(target_arch = "wasm32"))]
        {
            enum Part {
                Architecture(objects::Assembly),
                Object(objects::Assembly),
                // Only pay for the additional rig and groom data on human
                // jobs. A room can have hundreds of ordinary object results.
                Human(Box<humans::HumanAssembly>),
            }
            // All jobs are spawned directly by the scope: Bevy preserves this
            // order independently of completion order. Each builder owns its RNG.
            let parts = workers::pool().scope(|scope| {
                scope.spawn(async move {
                    let start = bevy::platform::time::Instant::now();
                    let part = Part::Architecture(architecture::architecture(scene));
                    (part, start.elapsed().as_secs_f64())
                });
                for object in &scene.objects {
                    scope.spawn(async move {
                        let start = bevy::platform::time::Instant::now();
                        let part = Part::Object(objects::build_manifest_object(scene, object));
                        (part, start.elapsed().as_secs_f64())
                    });
                }
                for person in &scene.humans {
                    scope.spawn(async move {
                        let start = bevy::platform::time::Instant::now();
                        let part =
                            Part::Human(Box::new(humans::body::build_for_scene(scene, person)));
                        (part, start.elapsed().as_secs_f64())
                    });
                }
            });
            let mut result = Self {
                architecture: default(),
                objects: Vec::with_capacity(scene.objects.len()),
                humans: Vec::with_capacity(scene.humans.len()),
            };
            let mut timings = timings::GeometryJobs::default();
            for (part, seconds) in parts {
                match part {
                    Part::Architecture(a) => {
                        timings.architecture.add(seconds);
                        result.architecture = a;
                    }
                    Part::Object(a) => {
                        timings.objects.add(seconds);
                        result.objects.push(a);
                    }
                    Part::Human(a) => {
                        timings.humans.add(seconds);
                        result.humans.push(*a);
                    }
                }
            }
            (result, timings)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut timings = timings::GeometryJobs::default();
            let start = bevy::platform::time::Instant::now();
            let architecture = if scene.envelope.is_some() {
                crate::scene::procedural_indoor::envelope::construction::build_with_yields(
                    scene, cooperate,
                )
                .await
            } else {
                architecture::architecture(scene)
            };
            timings.architecture.add(start.elapsed().as_secs_f64());
            let mut objects = Vec::with_capacity(scene.objects.len());
            for object in &scene.objects {
                cooperate().await;
                let start = bevy::platform::time::Instant::now();
                objects.push(objects::build_manifest_object(scene, object));
                timings.objects.add(start.elapsed().as_secs_f64());
            }
            let mut humans = Vec::with_capacity(scene.humans.len());
            for person in &scene.humans {
                cooperate().await;
                let start = bevy::platform::time::Instant::now();
                humans.push(humans::body::build_for_scene(scene, person));
                timings.humans.add(start.elapsed().as_secs_f64());
            }
            (
                Self {
                    architecture,
                    objects,
                    humans,
                },
                timings,
            )
        }
    }
}

/// Geometry and fitted motion are shared by camera clearance, transport and rendering.
pub(super) struct FittedRoom {
    pub started: bevy::platform::time::Instant,
    pub geometry: SceneGeometry,
    pub geometry_jobs: timings::GeometryJobs,
    pub geometry_seconds: f64,
    pub motion_seconds: f64,
}
impl FittedRoom {
    pub async fn build(
        manifest: &mut IndoorManifest,
        moving_humans: &[usize],
    ) -> Result<Self, String> {
        let started = bevy::platform::time::Instant::now();
        if let Some(fast) = &manifest.fast_human_motion {
            fast.validate(manifest)?;
        }
        if manifest.fast_human_motion.is_none()
            && manifest.supported_activities.is_empty()
            && manifest.indoor_motion.is_some()
        {
            humans::activity::select(manifest, moving_humans, None);
        }
        let (mut geometry, geometry_jobs) = SceneGeometry::build(manifest).await;
        let geometry_seconds = started.elapsed().as_secs_f64();
        let motion_seconds = if manifest.indoor_motion.is_some()
            || !manifest.supported_activities.is_empty()
            || manifest
                .fast_human_motion
                .as_ref()
                .is_some_and(|f| !f.actors.is_empty())
        {
            let started = bevy::platform::time::Instant::now();
            if manifest.fits_world_before_rig() {
                super::super::motion::prepare_world(manifest, &mut geometry);
            } else {
                super::super::motion::prepare(manifest, &mut geometry);
            }
            started.elapsed().as_secs_f64()
        } else {
            0.
        };
        Ok(Self {
            started,
            geometry,
            geometry_jobs,
            geometry_seconds,
            motion_seconds,
        })
    }
}
