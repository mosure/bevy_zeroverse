use super::*;

/// Intersect a ray interval with a pair of parallel planes.
fn clip(range: &mut [f32; 2], origin: f32, dir: f32, lo: f32, hi: f32) -> bool {
    if dir.abs() < 1e-8 {
        return (lo..=hi).contains(&origin);
    }
    let a = (lo - origin) / dir;
    let b = (hi - origin) / dir;
    range[0] = range[0].max(a.min(b));
    range[1] = range[1].min(a.max(b));
    range[0] <= range[1]
}

impl FittedLouver {
    /// First opaque hit in leaf coordinates. One BVH entry covers the leaf.
    /// Test only pitch cells crossed while the ray is inside the cutout.
    pub(crate) fn sight_hit(&self, origin: Vec3, dir: Vec3, half: Vec3) -> Option<f32> {
        let mut through = [0., f32::INFINITY];
        for axis in 0..3 {
            if !clip(
                &mut through,
                origin[axis],
                dir[axis],
                -half[axis],
                half[axis],
            ) {
                return None;
            }
        }
        if through[1] <= 0. {
            return None;
        }
        let entry = origin + through[0] * dir;
        if !self.opening.contains(entry.truncate()) {
            return Some(through[0]);
        }

        let mut cut = through;
        for axis in 0..2 {
            if !clip(
                &mut cut,
                origin[axis],
                dir[axis],
                self.opening.min[axis],
                self.opening.max[axis],
            ) {
                return Some(through[0]);
            }
        }
        let exit_y = origin.y + cut[1] * dir.y;
        let last_cell = self.count() - 1;
        let cell =
            |y: f32| (((y - self.opening.min.y) / self.pitch).floor() as usize).min(last_cell);
        let first = cell(entry.y);
        let last = cell(exit_y);
        let ray_y = self.cos * dir.y + self.sin * dir.z;
        let ray_z = self.cos * dir.z - self.sin * dir.y;
        let y_half = self.chord * 0.5;
        let z_half = self.gauge * 0.5;
        let diagonal = y_half + z_half - blade_bevel(self.gauge);
        for step in 0..=first.abs_diff(last) {
            let i = if last >= first {
                first + step
            } else {
                first - step
            };
            let dy = origin.y - self.center(i).y;
            let y = self.cos * dy + self.sin * origin.z;
            let z = self.cos * origin.z - self.sin * dy;
            let mut hit = cut;
            // The last two slabs clip all four bevels of the rendered octagon.
            if clip(&mut hit, y, ray_y, -y_half, y_half)
                && clip(&mut hit, z, ray_z, -z_half, z_half)
                && clip(&mut hit, y + z, ray_y + ray_z, -diagonal, diagonal)
                && clip(&mut hit, y - z, ray_y - ray_z, -diagonal, diagonal)
            {
                return Some(hit[0]);
            }
        }
        (cut[1] < through[1]).then_some(cut[1])
    }
}
