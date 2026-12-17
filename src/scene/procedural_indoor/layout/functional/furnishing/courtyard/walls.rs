//! A commissioned relief, wall planters, both, or neither. A high strip
//! window can leave enough masonry below its sill for either installation.
use super::*;
use crate::scene::procedural_indoor::{
    layout::wall_runs,
    objects::{presentation::artwork::relief, wall},
    plants::bed::{wall as garden, Collection},
};

pub(super) fn install(
    s: &mut IndoorManifest,
    structure: &PlacementStructure,
    planting: Collection,
) {
    art_panel(s, structure);
    wall_garden(s, structure, planting);
}

fn art_panel(s: &mut IndoorManifest, structure: &PlacementStructure) {
    let mut r = stream(s.seed, u64::from_le_bytes(*b"YardFrze"));
    let walls = wall_runs::installation_walls(s);
    let e = s.envelope.as_ref().unwrap();
    let height = r.random_range(0.78..(s.room_size.y - 1.08).min(2.34));
    let bottom = r.random_range(0.48..(s.room_size.y - height - 0.45).min(1.34));
    let margin = r.random_range(0.42..0.86);
    let mut runs = wall_runs::courses(s, &walls, bottom + height * 0.5, height * 0.5, margin);
    runs.retain(|run| run.length > 3.4 && e.walls[run.wall].open_frontage.is_none());
    let total = runs.iter().map(|v| v.length).sum::<f32>();
    if total == 0. || !r.random_bool((total / (total + 19.)) as f64) {
        return;
    }
    let (index, along) = wall_runs::locate(&runs, r.random_range(0.0..total));
    let run = &runs[index];
    let (tf, _) = walls[run.wall];
    // Condition on the available masonry before choosing a width. Clamping
    // after the draw made nearly half the commissions exactly 7.45 m wide.
    let widest = (run.length * 0.92).min(height * 5.8).min(7.45);
    let narrowest = (run.length * 0.27).clamp(2.25, 3.75).min(0.74 * widest);
    let width = r.random_range(narrowest..widest);
    let offset = run.start + width * 0.5 + (along - run.start) / run.length * (run.length - width);
    let size = Vec3::new(width, height, r.random_range(0.055..0.119));
    let yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
    let mut panel = s.candidate(ObjectKind::WallArt, Vec3::ZERO, size, yaw, &mut r);
    panel.variant = relief::variant(panel.seed);
    panel.solid = false;
    panel.position = tf.transform_point(Vec3::new(
        offset,
        bottom,
        wall::mount_offset(&panel).unwrap(),
    ));
    mount(s, structure, panel);
}

fn mount(s: &mut IndoorManifest, structure: &PlacementStructure, panel: IndoorObject) -> bool {
    if !wall_runs::clear(s, structure.get_or_init(|| s.columns()), &panel) {
        return false;
    }
    s.assembly_diagnostics.programs[0].members.push(panel.id);
    s.objects.push(panel);
    true
}

// Sample available runs without replacement. A large bed may exhaust one
// run but still fit elsewhere, clear of the main walk and seat reservations.
fn wall_garden(s: &mut IndoorManifest, structure: &PlacementStructure, planting: Collection) {
    let mut r = stream(s.seed, u64::from_le_bytes(*b"WallGrow"));
    let walls = wall_runs::installation_walls(s);
    let envelope = s.envelope.as_ref().unwrap();
    let bottom = r.random_range(0.48..1.22);
    let headroom = (s.room_size.y - bottom - 0.34).min(2.46);
    if headroom <= 0.94 {
        return;
    }
    let height = r.random_range(0.94..headroom);
    let mut runs = wall_runs::courses(
        s,
        &walls,
        bottom + height * 0.5,
        height * 0.5,
        r.random_range(0.37..0.65),
    );
    runs.retain(|v| v.length > 1.69 && envelope.walls[v.wall].open_frontage.is_none());
    let mut total = runs.iter().map(|v| v.length).sum::<f32>();
    if total == 0. || !r.random_bool((total / (total + 32.)) as f64) {
        return;
    }
    let depth = r.random_range(0.275..0.427);
    for _ in 0..3 {
        if runs.is_empty() {
            break;
        }
        let (index, at) = wall_runs::locate(&runs, r.random_range(0.0..total));
        let run = runs.swap_remove(index);
        total = runs.iter().map(|v| v.length).sum();
        let width = r.random_range(1.42..run.length.min(4.45));
        let x = run.start + width * 0.5 + (at - run.start) / run.length * (run.length - width);
        let tf = walls[run.wall].0;
        let yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
        let size = Vec3::new(width, height, depth);
        let mut bed = s.candidate(ObjectKind::PlantingBed, Vec3::ZERO, size, yaw, &mut r);
        bed.variant = garden::variant(planting);
        bed.solid = false;
        bed.position = tf.transform_point(Vec3::new(x, bottom, wall::mount_offset(&bed).unwrap()));
        let (lo, hi) = bed.bounds();
        if s.assembly_diagnostics.programs[0]
            .reservations
            .iter()
            .any(|a| a.overlaps(lo, hi))
        {
            continue;
        }
        if mount(s, structure, bed) {
            break;
        }
    }
}

#[cfg(test)]
mod tests;
