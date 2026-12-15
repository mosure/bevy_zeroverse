//! Operate fitted, reachable lights within the travel of the installed hardware.
use super::*;
use crate::scene::procedural_indoor::motion::{
    construction::rigid, HingedPanel, MotionKind, PanelSource, WindowSashMotion,
};

pub(crate) const OPERATING_VERSION: u32 = 333;

pub(crate) struct SashOperation {
    sash: WindowSashMotion,
    seed: u64,
    turn: f32,
}

impl SashOperation {
    pub(in super::super) fn sample(
        assembly: &Assembly,
        wall: Transform,
        facade: &Facade,
        opening: &WindowOpening,
        pane: PaneInstallation,
        index: usize,
    ) -> Option<Self> {
        pane.handle?;
        let stock = facade.joinery.as_ref()?.sash_stock.as_ref()?;
        let glass = opening.glazing.as_ref()?.identity;
        // The same window product can be fitted on several walls in a replay.
        // Seed each installation independently and exempt only its own rebate.
        let center =
            wall.transform_point(((opening.min + opening.max) * 0.5).extend(-facade.recess));
        let [x, y, z] = center.to_array().map(|v| u64::from(v.to_bits()));
        let location = x.rotate_left(7) ^ y.rotate_left(29) ^ z.rotate_left(47);
        let seed = stream(
            glass ^ location,
            u64::from_le_bytes(*b"SashMove") ^ index as u64,
        )
        .random();
        if !assembly.motion_selected(MotionKind::WindowSash, seed) {
            return None;
        }
        let mut rng = stream(seed, u64::from_le_bytes(*b"SashStop"));
        let start = pane.opening_fraction;
        let close = start >= 0.72 || (start >= 0.22 && rng.random_bool(0.6));
        let target = if close {
            if rng.random_bool(0.68) {
                0.
            } else {
                start * rng.random_range(0.08..0.46)
            }
        } else {
            rng.random_range((start + 0.24).max(0.44)..=1.)
        };
        let mut end = pane;
        end.set_opening(target, stock.swing_limit_m);
        Some(Self {
            sash: WindowSashMotion {
                glazing_id: glass,
                opening_center_m: center,
                pane_index: index,
                hinge: pane.hinge,
                initial_angle_radians: pane.swing_radians,
            },
            seed,
            turn: end.swing_radians - pane.swing_radians,
        })
    }

    pub(super) fn contact(&self) -> String {
        let [x, y, z] = self.sash.opening_center_m.to_array().map(f32::to_bits);
        format!(
            "contact_sash_{:016x}_{}_{x:08x}_{y:08x}_{z:08x}",
            self.sash.glazing_id, self.sash.pane_index
        )
    }

    pub(super) fn install(
        self,
        assembly: &mut Assembly,
        leaf: Assembly,
        pin: Vec3,
        axis: Vec3,
        wall_rotation: Quat,
        rest_rotation: Quat,
    ) {
        let mut joint = rigid(
            MotionKind::WindowSash,
            self.seed,
            pin,
            wall_rotation * axis,
            self.turn,
            Vec3::ZERO,
        );
        joint.frame = Transform::from_translation(pin)
            .with_rotation(wall_rotation * rest_rotation * Quat::from_rotation_arc(Vec3::Y, axis));
        let inverse = joint.frame.compute_affine().inverse();
        let mut panel = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let mut handle = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for ((_, label), mesh) in &leaf.parts {
            let bb = if label == "window#hardware" {
                &mut handle
            } else {
                &mut panel
            };
            for &v in &mesh.positions {
                let p = inverse.transform_point3(Vec3::from_array(v));
                bb.0 = bb.0.min(p);
                bb.1 = bb.1.max(p);
            }
        }
        joint.hinged_panel = Some(Box::new(HingedPanel {
            source: PanelSource::Window(self.sash),
            bounds: panel,
            handle: Some(handle),
        }));
        joint.attachment = Some(self.contact());
        assembly.articulated(leaf, joint);
    }
}

impl Assembly {
    /// Contact tags are needed by the clearance tree. Once admission is final, the
    /// renderer can batch all jamb fittings and any parked leaves by optical material.
    pub(crate) fn batch_stationary_sash_parts(&mut self) {
        if !self
            .motion_policy
            .as_ref()
            .is_some_and(|p| p.window_sash_fraction > 0.)
        {
            return;
        }
        let mut merge = |surface, label: String, original: String| {
            use std::collections::btree_map::Entry;
            if let Some(mesh) = self.parts.remove(&(surface, label)) {
                match self.parts.entry((surface, original)) {
                    Entry::Occupied(mut other) => other.get_mut().append(mesh),
                    Entry::Vacant(slot) => {
                        slot.insert(mesh);
                    }
                }
            }
        };
        for (id, j) in self
            .joints
            .iter_mut()
            .enumerate()
            .filter(|(_, j)| j.kind == MotionKind::WindowSash)
        {
            if let Some(rebate) = &j.attachment {
                for (surface, base) in [
                    (Surface::Rubber, "window"),
                    (Surface::Metal, "window#hinge"),
                ] {
                    merge(surface, format!("{base}#{rebate}"), base.to_owned());
                }
            }
            if !j.accepted {
                let joint_tag = format!("#joint{id}");
                for (surface, label) in j.parts.drain(..) {
                    let original = label.replacen(&joint_tag, "", 1);
                    merge(surface, label, original);
                }
            }
        }
    }
}
