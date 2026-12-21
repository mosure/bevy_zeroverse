//! Bound the rays actually rasterized by a cropped lens face. Bevy sizes
//! each cascade for the entire square face to keep its texel scale stable.
use bevy::{light::cascade::Cascade, prelude::*};

pub(super) struct Rays {
    corners: [Vec3; 4],
    world: Mat4,
}

impl Rays {
    pub(super) fn new(clip: Mat4, size: UVec2, world: Mat4) -> Option<Self> {
        if size.min_element() == 0
            || !world.is_finite()
            || !clip.is_finite()
            || clip.determinant() == 0.
            || clip.z_axis.w != -1.
            || clip.w_axis.w != 0.
        {
            return None;
        }
        let inverse = clip.inverse();
        // Include a 1.5 pixel guard outside the viewport for projection jitter.
        let pad = Vec2::ONE + Vec2::splat(3.) / size.as_vec2();
        let corners = [
            Vec2::ONE,
            Vec2::new(-1., 1.),
            Vec2::NEG_ONE,
            Vec2::new(1., -1.),
        ]
        .map(|xy| inverse.project_point3((xy * pad).extend(1.)));
        if corners.iter().any(|p| !p.is_finite() || p.z >= 0.) {
            return None;
        }
        Some(Self {
            corners: corners.map(|p| p / -p.z),
            world,
        })
    }

    pub(super) fn bounds(
        &self,
        light_from_world: Mat4,
        near: f32,
        far: f32,
        original: &Cascade,
    ) -> Bounds {
        let transform = light_from_world * self.world;
        let mut low = Vec3::splat(f32::INFINITY);
        let mut high = -low;
        for ray in self.corners {
            for depth in [near, far] {
                let point = transform.transform_point3(ray * depth);
                low = low.min(point);
                high = high.max(point);
            }
        }
        // Preserve the full depth range of every constituent cascade, even
        // where the original square extended beyond the lens face.
        let top = (light_from_world * original.world_from_cascade.w_axis).z;
        low.z = low.z.min(top - original.clip_from_cascade.z_axis.z.recip());
        high.z = high.z.max(top);
        Bounds { low, high }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Bounds {
    low: Vec3,
    high: Vec3,
}

impl Bounds {
    pub(super) fn union(self, other: Self) -> Self {
        Self {
            low: self.low.min(other.low),
            high: self.high.max(other.high),
        }
    }

    pub(super) fn fit(
        self,
        rotation: Mat4,
        texel: f32,
        side: usize,
        normal_bias: f32,
    ) -> Option<Cascade> {
        let diameter = texel * side as f32;
        // Bevy multiplies the normal offset by the diagonal of a texel.
        // Leave four more texels on every edge for the Gaussian taps and
        // bilinear footprint. Check the *snapped* box, including rounding.
        let margin = texel * (4. + normal_bias.abs() * std::f32::consts::SQRT_2);
        let available = 0.5 * diameter - margin;
        let span = self.high.z - self.low.z;
        if !(available > 0. && diameter.is_finite() && span > 0. && span.is_finite()) {
            return None;
        }
        let xy = ((self.low.xy() + self.high.xy()) * (0.5 / texel)).round() * texel;
        if !((xy - self.low.xy()).max_element() <= available
            && (self.high.xy() - xy).max_element() <= available)
        {
            return None;
        }

        // Match Bevy's right-handed, reverse-Z orthographic projection.
        // Keep the existing light-space grid and never enlarge its texels.
        let center = xy.extend(self.high.z);
        let mut world = rotation;
        world.w_axis = rotation * center.extend(1.);
        let mut view = rotation.transpose();
        view.w_axis = (-center).extend(1.);
        let mut clip = Mat4::from_scale(Vec3::new(2. / diameter, 2. / diameter, span.recip()));
        clip.w_axis.z = 1.;
        let clip_from_world = clip * view;
        clip_from_world.is_finite().then_some(Cascade {
            world_from_cascade: world,
            clip_from_cascade: clip,
            clip_from_world,
            texel_size: texel,
        })
    }
}
