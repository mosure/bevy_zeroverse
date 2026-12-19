//! Midrib, curved shoulders and folded edges in the plane of the leaf.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum Outline {
    Rubber,
    Ficus,
    Shrub,
    /// Tangents of the angular limits on either side of a shared node.
    Leaflet([f32; 2]),
}

pub(super) struct Blade {
    pub hub: Vec3,
    pub axis: Vec3,
    pub normal: Vec3,
    pub length: f32,
    pub width: f32,
    pub outline: Outline,
    pub age: f32,
}

impl Blade {
    pub fn draw(&self, leaves: &mut Assembly, space: Canopy, g: &Growth, r: &mut impl Rng) {
        let side = self.axis.cross(self.normal);
        let tilt = r.random_range(-0.10..0.13) + (0.45 - self.age) * 0.26;
        let fall = g.droop * (0.26 + 0.54 * self.age);
        let curl = g.leaf_curl * r.random_range(0.65..1.15);
        let twist = r.random_range(-0.23..0.23);
        let arch = r.random_range(0.055..0.18);
        let bias = r.random_range(-0.12..0.12);
        let fullness = r.random_range(-0.21..0.20);
        let width = self.width * g.leaf_aspect;
        let mut points = [Vec3::ZERO; 23];
        let mut uv = [[0.; 2]; 23];
        points[0] = self.hub;
        uv[0] = [0.5, 0.];
        let limits = match self.outline {
            Outline::Leaflet(bounds) => bounds,
            _ => [f32::INFINITY; 2],
        };
        // A compound leaf starts as a narrow stalk, broadening towards the
        // far end. A rubber leaf widens close to its own petiole.
        let profile = match self.outline {
            Outline::Leaflet(_) => [0.085, 0.38, 0.76, 0.96, 1., 0.79, 0.40],
            Outline::Rubber => [0.41, 0.74, 0.93, 1., 0.92, 0.68, 0.34],
            Outline::Ficus => [0.46, 0.84, 1., 0.94, 0.66, 0.31, 0.085],
            Outline::Shrub => [0.28, 0.64, 0.96, 0.91, 0.92, 0.61, 0.36],
        };
        let midrib = |t: f32| {
            let rise = tilt * t + arch * (4. * t * (1. - t)) - fall * t * t;
            self.hub + self.length * (self.axis * t + self.normal * rise)
        };
        for (i, t) in [0.105, 0.24, 0.40, 0.56, 0.72, 0.85, 0.944]
            .into_iter()
            .enumerate()
        {
            let at = 1 + i * 3;
            let mid = midrib(t);
            points[at + 1] = mid;
            uv[at + 1] = [0.5, t];
            let reach = profile[i] * (1. + fullness * (0.56 - t));
            for (j, sign) in [-1., 1.].into_iter().enumerate() {
                let w = (width * reach * (1. + sign * bias)).min(limits[j] * t * self.length);
                let index = at + 2 * j;
                points[index] = mid + w * (side * sign + self.normal * (sign * twist * t - curl));
                uv[index] = [0.5 + sign * 0.5 * reach.min(1.), t];
            }
        }
        points[22] = midrib(1.);
        uv[22] = [0.5, 1.];

        // Shorten the entire blade about its attachment if it would graze
        // the planter rim or exceed the space admitted for the canopy.
        fit(&mut points[1..], self.hub, space);
        let fresh = self.age < 0.12 + 0.14 * (1. - g.maturity);
        let surface = if fresh {
            Surface::LeafLight
        } else {
            Surface::Leaf
        };
        g.veins.blade(leaves, surface, points, uv);
    }
}

fn fit(points: &mut [Vec3], hub: Vec3, space: Canopy) {
    let radius_sq = space.radius * space.radius;
    let top = space.base.y + space.height * 0.998;
    let bottom = space.rim + space.height * 0.002;
    let mut scale = 1_f32;
    for &p in points.iter() {
        if p.y > top {
            scale = scale.min((top - hub.y) / (p.y - hub.y));
        } else if p.y < bottom {
            scale = scale.min((hub.y - bottom) / (hub.y - p.y));
        }
        if p.x * p.x + p.z * p.z > radius_sq {
            let ray = p.xz() - hub.xz();
            let b = hub.xz().dot(ray);
            let a = ray.length_squared();
            let c = radius_sq - hub.xz().length_squared();
            scale = scale.min(((b * b + a * c).sqrt() - b) / a);
        }
    }
    // Most blades are already inside the envelope. Only refit outliers.
    if scale < 1. {
        for p in points {
            *p = hub + (*p - hub) * scale;
        }
    }
}
