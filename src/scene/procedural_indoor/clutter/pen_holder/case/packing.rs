//! Reserve parallel lanes inside the flat part of a rounded pencil tin.
//! Use the same polygon and clip support as a loose tool on the desk.
use super::*;
use std::f32::consts::FRAC_PI_2;

#[derive(serde::Serialize)]
pub(crate) struct Tool {
    pub pen: writing::WritingProgram,
    position: Vec3,
    rotation: Quat,
    slot: usize,
}

impl Tool {
    pub(super) fn build(&self, a: &mut Assembly, label: &str) {
        let paint = format!("{label}#finish{}", self.slot);
        let pose = Transform::from_translation(self.position).with_rotation(self.rotation);
        self.pen.draw(a, pose, label, &paint);
    }
}

pub(super) fn contents(o: &IndoorObject, floor: f32) -> Vec<Tool> {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"SlotPens"));
    // An inscribed rectangle stays inside the polygonal floor, even at
    // the roundest corner. Centre a smaller bundle at either side.
    let area = (o.size.xz() - Vec2::splat(0.008)) * Vec2::new(0.86, 0.78);
    let capacity = ((area.y / 0.0138) as usize).clamp(2, 5);
    let count = r.random_range(1..=capacity);
    let pitch = area.y / capacity as f32;
    let free = area.y - pitch * count as f32;
    let start = r.random_range(-0.5..0.5) * free - pitch * 0.5 * (count - 1) as f32;
    let mut tools = Vec::with_capacity(count);
    for i in 0..count {
        let seed = r.random();
        let d = r.random_range(0.0075..0.0108);
        let tint = seed ^ o.finish_seed.unwrap_or(0);
        let pen = writing::stock(seed, tint, Vec3::new(d, d, area.x));
        let slot = variants::object_slot(pen.finish, seed, Some(tint));
        let (rest, _) = pen.table_rest(seed);
        let turn = if r.random_bool(0.58) {
            FRAC_PI_2
        } else {
            -FRAC_PI_2
        };
        let skew = r.random_range(-0.074..0.074);
        for angle in [turn + skew, turn] {
            let rotation = Quat::from_rotation_y(angle) * rest.rotation;
            let (low, high) = pen.projected_extent(rotation.inverse() * Vec3::X);
            let (near, far) = pen.projected_extent(rotation.inverse() * Vec3::Z);
            let slack = Vec2::new(area.x - (high - low), pitch - (far - near));
            if slack.min_element() < 0.0003 {
                continue;
            }
            let offset =
                slack * Vec2::new(r.random_range(-0.46..0.46), r.random_range(-0.40..0.40));
            let position = Vec3::new(
                offset.x - 0.5 * (low + high),
                floor + rest.translation.y,
                start + pitch * i as f32 + offset.y - 0.5 * (near + far),
            );
            tools.push(Tool {
                pen,
                position,
                rotation,
                slot,
            });
            break;
        }
    }
    tools
}
