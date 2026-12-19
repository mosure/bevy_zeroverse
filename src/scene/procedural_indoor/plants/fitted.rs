//! Fit one whole blade around its petiole. A spherical bound shortens upright
//! growth in a slim pot and low, spreading leaves in a broad planter.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;

pub(super) const VERSION: u32 = 503;

impl Growth {
    // Large blades need a little more angular separation than fine stems.
    // Keep the plant's own divergence and irregularity around the species mean.
    pub(super) fn broad_leaf_angle(&self, index: usize, mean: f32, pull: f32, jitter: f32) -> f32 {
        let i = index as f32;
        self.shoot_phase
            + i * self.phyllotaxis.lerp(mean, pull)
            + self.angular_irregularity * jitter * (i * 2.37).sin()
    }
}

impl Canopy {
    /// Emit at the origin in metres, then contract uniformly only if an actual
    /// tip, margin or fold leaves the reserve. Uniform positive scale preserves
    /// the normals, silhouette, vein layout and any holes in the blade.
    pub(super) fn blade(
        self,
        mesh: &mut Geometry,
        joint: Vec3,
        append: impl FnOnce(&mut Geometry),
    ) {
        let first = mesh.positions.len();
        append(mesh);
        let points = &mut mesh.positions[first..];
        let root = joint.xz();
        let radius2 = self.radius * self.radius;
        let left = radius2 - root.length_squared();
        let rise = self.base.y + self.height - joint.y;
        let drop = joint.y - self.rim;
        debug_assert!(left > 0. && rise > 0. && drop > 0.);
        let mut scale = 1.0f32;
        let mut high = 0.0f32;
        let mut low = 0.0f32;
        for &[x, y, z] in points.iter() {
            high = high.max(y);
            low = low.min(y);
            let ray = Vec2::new(x, z);
            if (root + ray * scale).length_squared() > radius2 {
                // Positive intersection of |root + t ray|² with the cylinder.
                let dot = root.dot(ray);
                let span = ray.length_squared();
                scale = scale.min(((dot * dot + left * span).sqrt() - dot) / span);
            }
        }
        if high > rise {
            scale = scale.min(rise / high);
        }
        if -low > drop {
            scale = scale.min(drop / -low);
        }
        if scale < 1. {
            scale *= 0.9999;
        }
        for point in points {
            *point = (joint + Vec3::from_array(*point) * scale).to_array();
        }
    }

    /// Use only the free height above the rim for blade placement. The roots
    /// still start at the actual fill level, including in open beds.
    pub(super) fn clearance(self) -> f32 {
        self.base.y + self.height - self.rim
    }
}
