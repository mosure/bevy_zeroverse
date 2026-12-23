//! Static surface support. Layout uses metric IK without loading a body model;
//! the existing Anny skinning pass resolves the actual palm/cloth thickness.
use super::super::{envelope::polygon, layout::IndoorObject, objects::tables};
use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorktopContact {
    pub table: usize,
    /// Horizontal top and convex outline in the person's local coordinates.
    pub height: f32,
    pub outline: Vec<Vec2>,
    /// Left, right; the other arm retains its ordinary sampled pose.
    pub palms: [bool; 2],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContactReport {
    pub arm: usize,
    pub minimum_gap_metres: f32,
    pub palm_gap_metres: f32,
    pub cloth_compression_metres: f32,
    pub skin_compression_metres: f32,
    pub contact_vertices: usize,
}

pub(super) fn palm_region(joints: &[Vec3], arm: usize, p: Vec3, s: f32) -> bool {
    let wrist = joints[7 + arm * 4];
    let axis = (joints[8 + arm * 4] - wrist)
        .with_y(0.)
        .normalize_or(Vec3::NEG_Z);
    let delta = p - wrist;
    let along = delta.dot(axis);
    (0.012 * s..0.060 * s).contains(&along) && delta.dot(Vec3::Y.cross(axis)).abs() < 0.026 * s
}

impl WorktopContact {
    /// A palm laid flat opens the thumb on the inside of the hand.
    /// The fitted pad reaches about 9–10 cm off the finger axis, beyond
    /// the 55 mm hand capsule. Its height follows the top as the body
    /// settles on the seat. Keep the opposite side free for nearby props.
    pub(super) fn thumbs<'a>(
        &'a self,
        joints: &'a [Vec3],
        scale: f32,
    ) -> impl Iterator<Item = (Vec3, Vec3, f32)> + 'a {
        self.palms.iter().enumerate().filter_map(move |(i, &down)| {
            if !down {
                return None;
            }
            let wrist = joints[7 + 4 * i];
            let forward = (joints[8 + 4 * i] - wrist)
                .with_y(0.)
                .normalize_or(Vec3::NEG_Z);
            let inward = forward.cross(Vec3::Y) * if i == 0 { 1. } else { -1. };
            let origin = wrist.with_y(self.height + 0.019 * scale);
            Some((
                origin + (forward * 0.026 + inward * 0.035) * scale,
                origin + (forward * 0.080 + inward * 0.086) * scale,
                0.024 * scale,
            ))
        })
    }

    /// Cuff stitching is emitted after cloth fitting and has its own thickness.
    /// Compress only the millimetre seam relief at an already supported arm.
    pub(super) fn support_stitching(&self, mesh: &mut HumanAssembly, s: f32) {
        let Some(g) = mesh.parts.get_mut(&HumanSurface::Seam) else {
            return;
        };
        let mut changed = vec![false; g.positions.len()];
        for (i, vertex) in g.positions.iter_mut().enumerate() {
            let p = Vec3::from_array(*vertex);
            let delta = self.height + 0.0005 - p.y;
            if !(0.0..=0.006).contains(&delta) || !self.covers_fitted_surface(p) {
                continue;
            }
            for report in &mut mesh.contacts {
                let elbow = mesh.local_joints[6 + report.arm * 4];
                let wrist = mesh.local_joints[7 + report.arm * 4];
                let v = wrist - elbow;
                let q =
                    elbow + v * ((p - elbow).dot(v) / v.length_squared().max(1e-8)).clamp(0., 1.);
                if p.distance(q) < 0.11 * s {
                    vertex[1] += delta;
                    changed[i] = true;
                    report.cloth_compression_metres = report.cloth_compression_metres.max(delta);
                    break;
                }
            }
        }
        if !changed.iter().any(|&v| v) {
            return;
        }
        let mut normals = vec![Vec3::ZERO; g.positions.len()];
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|v| v as usize);
            let p = |i| Vec3::from_array(g.positions[i]);
            let n = (p(b) - p(a)).cross(p(c) - p(a));
            for i in [a, b, c] {
                normals[i] += n;
            }
        }
        for (n, value) in g.normals.iter_mut().zip(normals) {
            *n = value.normalize_or(Vec3::from_array(*n)).to_array();
        }
    }
    pub(super) fn validate(&self, h: &IndoorHuman, scene: &IndoorManifest) -> Result<(), String> {
        let table = scene
            .objects
            .get(self.table)
            .ok_or("missing worktop support")?;
        let tf = h.transform().compute_affine().inverse() * table.transform().compute_affine();
        let outline: Vec<_> = tables::outline(table)
            .iter()
            .map(|p| tf.transform_point3(Vec3::new(p.x, 0., p.y)).xz())
            .collect();
        if !h.pose.seated()
            || !matches!(table.kind, ObjectKind::Desk | ObjectKind::Table)
            || !self.height.is_finite()
            || self.outline.len() != outline.len()
            || self
                .outline
                .iter()
                .zip(&outline)
                .any(|(a, b)| !a.is_finite() || a.distance(*b) > 1e-4)
            || (self.height + h.position.y - table.position.y - table.size.y).abs() > 1e-4
            || !self.palms.iter().any(|&p| p)
            || h.chair
                .and_then(|id| scene.objects.get(id))
                .and_then(|c| c.interaction_target)
                != Some(self.table)
        {
            return Err("invalid tabletop support constraint".into());
        }
        Ok(())
    }
    pub(super) fn new(h: &IndoorHuman, table: &IndoorObject) -> Self {
        Self::on_top(h, table, &tables::outline(table))
    }

    fn on_top(h: &IndoorHuman, table: &IndoorObject, outline: &[Vec2]) -> Self {
        let inverse = h.transform().compute_affine().inverse();
        let tf = inverse * table.transform().compute_affine();
        Self {
            table: table.id,
            height: table.position.y + table.size.y - h.position.y,
            outline: outline
                .iter()
                .map(|p| tf.transform_point3(Vec3::new(p.x, 0., p.y)).xz())
                .collect(),
            palms: [false; 2],
        }
    }

    /// Both ends of the palm must be supported by the same convex top.
    /// Use exactly the arm solve that fitted skin and cloth will replay.
    pub(super) fn try_palm(
        &mut self,
        h: &mut IndoorHuman,
        arm: usize,
        wrist: Vec3,
        reach: f32,
    ) -> bool {
        let s = h.stature / 1.75;
        let base = 5 + arm * 4;
        if h.joints[base].distance(wrist) >= reach {
            return false;
        }
        let lengths = h.arm_lengths();
        let original = [h.joints[base + 1], h.joints[base + 2], h.joints[base + 3]];
        self.arm(&mut h.joints, arm, wrist, s, lengths);
        let hand = h.joints[base + 3];
        let actual = h.joints[base + 2];
        if actual.distance(wrist) < 0.001
            && self.contains(actual, 0.045 * s)
            && self.contains(hand + (hand - actual), 0.045 * s)
        {
            self.palms[arm] = true;
            return true;
        }
        h.joints[base + 1..base + 4].copy_from_slice(&original);
        false
    }

    pub fn contains(&self, p: Vec3, margin: f32) -> bool {
        polygon::contains(&self.outline, p.xz(), margin)
    }

    /// Fitting includes a 0.2 mm edge apron. The mesh clearance oracle checks
    /// a finite-radius surface, so a cuff just outside the zero-width polygon
    /// must not remain below the top. Pose planning still uses strict containment.
    pub(super) fn covers_fitted_surface(&self, p: Vec3) -> bool {
        self.contains(p, 0.)
            || polygon::edges(&self.outline).any(|(a, b)| {
                let d = b - a;
                let q = a + d * ((p.xz() - a).dot(d) / d.length_squared().max(1e-12)).clamp(0., 1.);
                p.xz().distance_squared(q) <= 0.0002_f32.powi(2)
            })
    }

    /// Preserve both bone lengths. Choose the elbow swivel nearest gravity that
    /// stays above the support, instead of bending the elbow through the top.
    pub(super) fn arm(
        &self,
        joints: &mut [Vec3],
        arm: usize,
        wrist: Vec3,
        s: f32,
        [upper, forearm]: [f32; 2],
    ) {
        let base = 5 + arm * 4;
        let root = joints[base];
        let direction = (wrist - root).normalize_or(Vec3::NEG_Z);
        let distance = root.distance(wrist).clamp(
            (upper - forearm).abs() + 0.0001 * s,
            upper + forearm - 0.0001 * s,
        );
        let along = (upper.powi(2) + distance.powi(2) - forearm.powi(2)) / (2. * distance);
        let center = root + direction * along;
        let radius = (upper.powi(2) - along.powi(2)).max(0.).sqrt();
        let up = (Vec3::Y - direction * direction.y).normalize_or(Vec3::X);
        let lateral = direction.cross(up).normalize_or(Vec3::Z);
        let cosine =
            ((self.height + 0.09 * s - center.y) / (radius * up.y).max(1e-6)).clamp(-0.95, 1.);
        let side = if arm == 0 { -1. } else { 1. };
        let elbow =
            center + radius * (up * cosine + lateral * side * (1. - cosine * cosine).sqrt());
        let wrist = root + direction * distance;
        let forward = (wrist - root).with_y(0.).normalize_or(Vec3::NEG_Z);
        joints[base + 1] = elbow;
        joints[base + 2] = wrist;
        joints[base + 3] = wrist + forward * 0.075 * s;
    }
}

pub(super) fn plan(
    h: &mut IndoorHuman,
    table: &IndoorObject,
    proposal: u64,
    top: Option<&tables::Clearance>,
) {
    let mut rng = stream(h.seed, 1807 + proposal);
    let active = rng.random_range(0..2);
    let both = rng.random_bool(0.65);
    // The table stays fixed in table space. Always transform the rim into
    // the *current* chair frame before testing either hand.
    let mut contact = match top {
        Some(solid) => WorktopContact::on_top(h, table, solid.outline()),
        None => WorktopContact::new(h, table),
    };
    let s = h.stature / 1.75;
    for arm in 0..2 {
        if arm != active && !both {
            continue;
        }
        let wrist = Vec3::new(
            (if arm == 0 { -1. } else { 1. }) * rng.random_range(0.17..0.29) * s,
            contact.height + 0.045 * s,
            -rng.random_range(0.27..0.43) * s,
        );
        contact.try_palm(h, arm, wrist, 0.51 * s);
    }
    if contact.palms.iter().any(|&p| p) {
        h.worktop_contact = Some(contact);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_planted_hand_reserves_space_for_its_inward_thumb() {
        for (arm, side) in [(0, 1.), (1, -1.)] {
            let contact = WorktopContact {
                table: 0,
                height: 0.76,
                outline: vec![],
                palms: [arm == 0, arm == 1],
            };
            for scale in [0.86, 1., 1.15] {
                for yaw in [-0.73, 0., 0.89] {
                    let rotation = Quat::from_rotation_y(yaw);
                    let wrist = Vec3::new(-0.24 * side, 0.81, -0.45);
                    let mut joints = [Vec3::ZERO; 13];
                    let k = 7 + arm * 4;
                    joints[k] = wrist;
                    joints[k + 1] = wrist + rotation * Vec3::new(0., -0.012, -0.075) * scale;
                    let mut thumbs = contact.thumbs(&joints, scale);
                    let (root, tip, radius) = thumbs.next().unwrap();
                    assert!(thumbs.next().is_none());
                    let inside = rotation * Vec3::X * side;
                    assert!((root - wrist).dot(inside) > radius);
                    // Fitted pads in the regression rooms extend up to 97 mm
                    // sideways, about 7 cm forward of the wrist, at desk height.
                    let pad = wrist.with_y(contact.height)
                        + (inside * 0.097 + rotation * Vec3::NEG_Z * 0.077) * scale;
                    assert!(tip.distance(pad) < radius);
                }
            }
        }
    }

    #[test]
    fn fitting_apron_covers_thin_edges_without_expanding_pose_support() {
        let contact = WorktopContact {
            table: 0,
            height: 0.75,
            outline: vec![Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y],
            palms: [true, true],
        };
        let edge = Vec3::new(1.0001, 0.749, 0.5);
        assert!(!contact.contains(edge, 0.));
        assert!(contact.covers_fitted_surface(edge));
        assert!(!contact.covers_fitted_surface(edge.with_x(1.001)));
        assert!(contact.covers_fitted_surface(Vec3::new(0.5, 0.749, 0.5)));
    }
}
