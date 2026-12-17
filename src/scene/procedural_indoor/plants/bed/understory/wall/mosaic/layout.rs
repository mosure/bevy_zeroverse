//! Divide the useable patch before laying in plants. A cascade of unequal
//! frames can leave a second strip of masonry above, beside or below the
//! main planting. No piece depends on the number of roots in another one.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Patch {
    pub center: Vec2,
    pub radius: Vec2,
}

impl Patch {
    fn split(self, r: &mut impl Rng) -> Option<[Self; 2]> {
        let axis = if self.radius.x > 0.445
            && (self.radius.y <= 0.445
                || r.random_bool(f64::from(self.radius.x / (self.radius.x + self.radius.y))))
        {
            0
        } else if self.radius.y > 0.445 {
            1
        } else {
            return None;
        };
        let mut left = self;
        let mut right = self;
        let half = self.radius[axis];
        let gap = r.random_range(0.044..0.146);
        let margin = 0.348_f32.max(0.51 * half) + gap * 0.5;
        let pivot = r.random_range(margin - half..half - margin);
        left.radius[axis] = (half + pivot - gap * 0.5) * 0.5;
        right.radius[axis] = (half - pivot - gap * 0.5) * 0.5;
        left.center[axis] -= half - left.radius[axis];
        right.center[axis] += half - right.radius[axis];
        Some([left, right])
    }
}

pub(super) fn arrange(o: &IndoorObject, circular: bool) -> Vec<Patch> {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"PadAreas"));
    let area = o.size.xy().element_product();
    let capacity = (area / r.random_range(0.77..1.95)).round().clamp(2., 6.) as usize;
    let single = r.random_bool(if circular { 0.13 } else { 0.08 });
    let start = Patch {
        center: Vec2::Y * o.size.y * 0.5,
        radius: o.size.xy() * 0.5 - 0.048,
    };
    let mut cells = vec![start];
    if !single {
        for _ in 1..capacity {
            let mut largest = 0;
            let mut rank = 0_f32;
            for (i, p) in cells.iter().enumerate() {
                let w = p.radius.element_product() * r.random_range(0.72..1.17);
                if p.radius.max_element() > 0.445 && w > rank {
                    rank = w;
                    largest = i;
                }
            }
            let Some([a, b]) = cells[largest].split(&mut r) else {
                break;
            };
            cells[largest] = a;
            cells.push(b);
        }
    }
    let level = r.random_bool(0.16);
    for p in &mut cells {
        let mut radius = p.radius;
        if circular {
            let diameter = radius.min_element();
            radius = Vec2::splat(diameter);
        }
        if !level {
            let major = r.random_range(0..2);
            radius[major] *= r.random_range(0.51..1.);
            if circular {
                radius[1 - major] = radius[major];
            } else {
                radius[1 - major] *= r.random_range(0.77..1.);
            }
        }
        let free = p.radius - radius;
        let direction = Vec2::new(r.random_range(-1.0..1.), r.random_range(-1.0..1.));
        if !level {
            p.center += free * direction;
        }
        p.radius = radius;
    }
    cells
}
