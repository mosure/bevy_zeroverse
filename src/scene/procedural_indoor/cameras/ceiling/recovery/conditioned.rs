//! Extend promising partial rigs on their actual navigable floor level.
//! Independent proposals can fill every slot with ground-floor paths while the
//! only shared ceiling/room reference is above a mezzanine. Repeating global
//! sampling or cloning one rare upper-floor path cannot fill a diverse rig.
use super::*;

pub(super) fn expand(
    scene: &mut IndoorManifest,
    (coverage, space): (&Coverage, &MountSpace),
    prototypes: &[Prototype],
    pools: &mut [Vec<Candidate>],
    solver: &solver::Solver,
    contract: MixedRigContract,
    budget: &mut paths::Budget,
) {
    let policy = scene.camera_settings.multiview.as_ref().unwrap().clone();
    let references = solver.ranked_references(pools[0].len(), pools.len());
    // At the tight end of the mixed baseline prior, the entire permitted
    // radius can be smaller than a typical nearby-path offset. Some useful
    // anchors then have only ceiling witnesses. Search their local volume
    // too, with the same path budget and the same calibrated edge checks.
    let compact = scene.generator_version >= 494 && policy.max_baseline < 1.;
    let anchors = if compact { 4 } else { 2 };
    for (rank, &reference_index) in references.iter().take(anchors).enumerate() {
        let reference = pools[0][reference_index].camera.clone();
        if reference.is_ceiling_mounted() || scene.camera_settings.handheld.is_some() {
            continue;
        }
        let reference_track = Track::new(&reference);
        // Reuse *compatible* paths, not merely individually clear paths. Several
        // slots may initially contain the same rare upper-level path; deform it
        // independently and let all-pair spacing reject coincident trajectories.
        let mut sources = Vec::new();
        let mut rails = Vec::new();
        let compatible = solver.compatible_candidates(reference_index);
        for &(slot, candidate) in &compatible {
            let camera = &pools[slot][candidate].camera;
            if camera.is_ceiling_mounted() {
                if compact {
                    rails.push(camera.clone());
                }
            } else if !sources.iter().any(|c: &IndoorCamera| {
                c.start == camera.start && c.end == camera.end && c.target == camera.target
            }) {
                sources.push(camera.clone());
            }
        }
        if sources.is_empty() && !compact {
            continue;
        }
        for index in 1..pools.len() {
            let initial = pools[index].len();
            let local: Vec<_> = compatible
                .iter()
                .filter(|(slot, _)| *slot == index)
                .map(|&(_, i)| i)
                .collect();
            let mut rng = stream(
                scene.seed,
                0x434f_4e44_0000 + (index * anchors + rank) as u64,
            );
            let mounted = scene.camera_settings.ceiling_mounted(scene.seed, index);
            if mounted && (!compact || local.len() >= 4) {
                continue;
            }
            let patch = RailPatch {
                reference: &reference,
                neighbours: &rails,
                space,
                contract,
            };
            let attempts = if compact { 96 } else { 192 };
            let limit = initial + if mounted { 16 } else { 24 };
            for trial in 0..attempts {
                if pools[index].len() >= limit || !budget.path(scene) {
                    break;
                }
                let camera = if mounted {
                    let Some(camera) =
                        patch.propose(scene, index, &prototypes[index], trial, &mut rng)
                    else {
                        continue;
                    };
                    camera
                } else {
                    let mut camera = if compact && (sources.is_empty() || trial % 2 == 1) {
                        let angle = rng.random_range(0.0..std::f32::consts::TAU);
                        let dy = rng.random_range(-0.55..0.55_f32);
                        let radius =
                            rng.random_range(policy.min_reference_baseline..=policy.max_baseline);
                        let mut path = reference.clone();
                        path.offset_path(
                            Vec3::new(angle.cos(), dy, angle.sin()).normalize() * radius,
                        );
                        path
                    } else if !local.is_empty() && trial % 2 == 0 {
                        let source = &pools[index][local[rng.random_range(0..local.len())]].camera;
                        // Two synchronized trajectories can occupy different
                        // sections of one narrow aisle without leaving free space.
                        let fraction = rng.random_range(0.51..0.90);
                        let start = if trial % 6 == 0 {
                            0.
                        } else if trial % 6 == 2 {
                            1. - fraction
                        } else {
                            rng.random_range(0.0..=1. - fraction)
                        };
                        let Some(camera) = paths::section(source, start, start + fraction) else {
                            continue;
                        };
                        camera
                    } else {
                        paths::nearby_path(&sources[rng.random_range(0..sources.len())], &mut rng)
                    };
                    camera.fisheye = prototypes[index].lens;
                    camera.fov_degrees = prototypes[index].fov_degrees;
                    let pdf = scene.camera_settings.intrinsics_for(scene.seed, index);
                    if trial >= attempts / 2
                        && camera.fisheye.is_none()
                        && pdf.fov_y_min_degrees != pdf.fov_y_max_degrees
                        && pdf.spread > 0.
                    {
                        camera.fov_degrees = pdf.sample(&mut rng);
                        scene.camera_diagnostics.recovery_intrinsic_draws += 1;
                    }
                    scene
                        .camera_settings
                        .prepare_motion(scene.seed, index, &mut camera, &mut rng);
                    camera
                };
                let track = Track::new(&camera);
                if !contract.accepts_geometry(
                    &policy,
                    &[&reference, &camera],
                    &[&reference_track, &track],
                    false,
                ) || (!mounted && !paths::acceptable(scene, index, &camera, coverage))
                {
                    continue;
                }
                let views: Vec<_> = CHECK_TIMES
                    .into_iter()
                    .map(|t| coverage.view(&camera, scene.camera_aspect_ratio, t))
                    .collect();
                if mounted
                    && !super::super::overview::accepts_slot(
                        scene, index, &camera, &views, coverage,
                    )
                {
                    continue;
                }
                pools[index].push(Candidate {
                    camera,
                    track,
                    views,
                });
            }
        }
    }
}

/// Mount within cross-height reach of a floor path or offset a rail on a
/// known usable patch. Only the slot's own camera supplies lens, standoff,
/// body and tilt. A shared starting position is never a collision exemption.
struct RailPatch<'a> {
    reference: &'a IndoorCamera,
    neighbours: &'a [IndoorCamera],
    space: &'a MountSpace,
    contract: MixedRigContract,
}
impl RailPatch<'_> {
    fn propose(
        &self,
        scene: &IndoorManifest,
        index: usize,
        prototype: &Prototype,
        trial: usize,
        rng: &mut impl Rng,
    ) -> Option<IndoorCamera> {
        let policy = scene.camera_settings.multiview.as_ref().unwrap();
        let angle = rng.random_range(0.0..std::f32::consts::TAU);
        let (path, radius) = if !self.neighbours.is_empty() && trial % 2 == 1 {
            let other = &self.neighbours[rng.random_range(0..self.neighbours.len())];
            (other, rng.random_range(0.05..=policy.max_baseline))
        } else {
            (
                self.reference,
                rng.random_range(
                    policy.min_reference_baseline..=self.contract.max_cross_mount_horizontal_m,
                ),
            )
        };
        let p = path.start.xz() + Vec2::new(angle.cos(), angle.sin()) * radius;
        let mut camera = prototype.mounted_at(scene, index, p, rng);
        // Alternate independently drawn travel with a parallel section of
        // the observed path, projected onto the local ceiling plane.
        if scene.camera_settings.camera_moves(scene.seed, index)
            && path.motion.is_some()
            && trial % 4 < 2
        {
            let normal = camera.ceiling_mount.as_ref()?.inward_normal;
            let delta = path.end - path.start;
            super::super::trajectory::set_rail(&mut camera, delta - normal * normal.dot(delta));
        }
        (self.space.fit_rail(scene, index, &mut camera, rng)
            && scene
                .camera_settings
                .accepts_motion(scene.seed, index, &camera))
        .then_some(camera)
    }
}
