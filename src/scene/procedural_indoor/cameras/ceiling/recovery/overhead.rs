//! Tight mixed rigs with an overhead reference and a required person view.
//! Individually clear paths can be on opposite sides of the room. Grow each
//! temporary domain around a sightline qualified against its own ceiling rail.
use super::super::{coherent, overview};
use super::*;
use crate::scene::procedural_indoor::cameras::multiview::MultiViewSettings;
use rand::seq::IteratorRandom;

const MAX_PATCHES: usize = 24;
const TRIALS: usize = 96;
const ALTERNATIVES: usize = 5;

pub(super) fn recover(
    scene: &mut IndoorManifest,
    (coverage, space): (&Coverage, &MountSpace),
    prototypes: &[Prototype],
    references: &[Candidate],
    (contract, subject): (MixedRigContract, usize),
    solver: &mut solver::Solver,
    budget: &mut paths::Budget,
) -> bool {
    let policy = scene.camera_settings.multiview.as_ref().unwrap().clone();
    let people: Vec<_> = scene
        .humans
        .iter()
        .filter(|h| {
            !h.neighbor
                && (!scene.camera_settings.primary_room || scene.in_primary_room(h.position, 0.))
        })
        .map(|h| h.transform().transform_point(h.joints[2]))
        .collect();
    if people.is_empty() {
        return false;
    }
    // Favor clear rails within a useful framing distance of a visitor.
    // These are ordering preferences, never additional admission criteria.
    let mut order = solver.ranked_references(references.len(), prototypes.len());
    order.sort_by_key(|&i| {
        let c = &references[i].camera;
        let nearby = people
            .iter()
            .any(|p| (1.6..=5.).contains(&p.xz().distance(c.start.xz())));
        (!nearby, c.path_length() > policy.max_baseline)
    });
    let mut visited = Vec::<Vec3>::new();
    debug_assert!(scene.cameras.is_empty());
    for i in order {
        let reference = &references[i];
        let eye = reference.camera.start;
        if visited.iter().any(|p| p.distance(eye) < 0.10) {
            continue;
        }
        if visited.len() >= MAX_PATCHES || !solver.begin_patch() {
            break;
        }
        visited.push(eye);
        let mut rng = stream(scene.seed, 0x4f56_4552_0000 + i as u64);
        let mut pools: Vec<Vec<Candidate>> = (0..prototypes.len()).map(|_| vec![]).collect();
        let patch = Patch {
            reference,
            policy: &policy,
            people: &people,
            contract,
            subject,
            prototypes,
            coverage,
            space,
        };
        // Only the trial reference guides proposals. Never expose a partial
        // bank to the caller, even if a budget runs out during this patch.
        scene.cameras.push(reference.camera.clone());
        let slots = std::iter::once(subject).chain((1..prototypes.len()).filter(|&s| s != subject));
        for slot in slots {
            for trial in 0..TRIALS {
                if !budget.path(scene) {
                    break;
                }
                let witness = pools[subject].first().map(|c| &c.camera);
                let Some(candidate) = patch.propose(scene, slot, witness, trial, &mut rng) else {
                    continue;
                };
                let Some(accepted) = solver.patch_edge(slot, pools[slot].len(), || {
                    let floor = contract.pair_overlap_floor(
                        &reference.camera,
                        &candidate.camera,
                        scene.camera_aspect_ratio,
                    );
                    EdgeRule::mixed(
                        contract,
                        &policy,
                        &reference.camera,
                        &candidate.camera,
                        floor,
                    )
                    .accepts_views(
                        coverage,
                        &reference.camera,
                        &reference.views,
                        &candidate.camera,
                        &candidate.views,
                    )
                }) else {
                    break;
                };
                if accepted {
                    pools[slot].push(candidate);
                    if slot == subject || pools[slot].len() >= ALTERNATIVES {
                        break;
                    }
                }
            }
            if pools[slot].is_empty() {
                break;
            }
        }
        scene.cameras.pop();
        if pools[1..].iter().any(Vec::is_empty) {
            continue;
        }
        pools[0].push(Candidate {
            camera: reference.camera.clone(),
            views: reference.views.clone(),
            track: Track::new(&reference.camera),
        });
        if solver.solve(scene, coverage, &pools, contract, 0) {
            return true;
        }
    }
    false
}

struct Patch<'a> {
    reference: &'a Candidate,
    policy: &'a MultiViewSettings,
    people: &'a [Vec3],
    contract: MixedRigContract,
    subject: usize,
    prototypes: &'a [Prototype],
    coverage: &'a Coverage,
    space: &'a MountSpace,
}

impl Patch<'_> {
    fn propose(
        &self,
        scene: &mut IndoorManifest,
        slot: usize,
        witness: Option<&IndoorCamera>,
        trial: usize,
        rng: &mut impl Rng,
    ) -> Option<Candidate> {
        let prototype = self.prototypes[slot];
        let mounted = scene.camera_settings.ceiling_mounted(scene.seed, slot);
        let mut camera = if mounted {
            let point = coherent::point(scene, true, self.contract, rng)?;
            prototype.mounted_at(scene, slot, point, rng)
        } else if let Some(source) = witness.filter(|_| trial % 4 != 3) {
            // Keep nearby peers inside a small fraction of their allowed
            // diameter. Rebind the destination lens, format and motion role.
            let mut camera = source.clone();
            let angle = rng.random_range(0.0..std::f32::consts::TAU);
            let radius =
                rng.random_range(self.policy.min_baseline..=self.policy.max_baseline * 0.76);
            camera.offset_path(
                Vec3::new(angle.cos(), rng.random_range(-0.6..0.6), angle.sin()) * radius,
            );
            camera.fov_degrees = prototype.fov_degrees;
            scene
                .camera_settings
                .prepare_motion(scene.seed, slot, &mut camera, rng);
            camera
        } else {
            let mut camera = coherent::room(
                scene,
                slot,
                prototype.fov_degrees,
                self.reference.views.first(),
                self.contract,
                rng,
            )?;
            if slot == self.subject && trial % 4 != 3 {
                camera.aim_at(*self.people.iter().choose(rng)?);
            }
            camera
        };
        // As in floor recovery, only a variable pinhole prior permits a
        // different calibrated FOV after the initial proposals fail.
        let pdf = scene.camera_settings.intrinsics_for(scene.seed, slot);
        if !mounted
            && trial >= TRIALS / 2
            && camera.fisheye.is_none()
            && pdf.spread > 0.
            && pdf.fov_y_min_degrees != pdf.fov_y_max_degrees
        {
            camera.fov_degrees = pdf.sample(rng);
            scene.camera_diagnostics.recovery_intrinsic_draws += 1;
        }
        coherent::motion(
            scene,
            slot,
            self.prototypes.len(),
            &mut camera,
            self.contract,
            rng,
        );
        if mounted
            && (!self.space.fit_rail(scene, slot, &mut camera, rng)
                || !scene
                    .camera_settings
                    .accepts_motion(scene.seed, slot, &camera))
        {
            return None;
        }
        let track = Track::new(&camera);
        if super::bodies_overlap(&self.reference.camera, &camera)
            || !self.contract.accepts_geometry(
                self.policy,
                &[&self.reference.camera, &camera],
                &[&self.reference.track, &track],
                false,
            )
            || (!mounted && !paths::acceptable(scene, slot, &camera, self.coverage))
        {
            return None;
        }
        let views: Vec<_> = CHECK_TIMES
            .into_iter()
            .map(|t| self.coverage.view(&camera, scene.camera_aspect_ratio, t))
            .collect();
        if mounted && !overview::accepts_slot(scene, slot, &camera, &views, self.coverage) {
            return None;
        }
        Some(Candidate {
            camera,
            track,
            views,
        })
    }
}
