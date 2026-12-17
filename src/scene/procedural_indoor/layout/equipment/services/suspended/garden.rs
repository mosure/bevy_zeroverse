//! Outdoor festoons can bridge the opening between two galleries. Each
//! supported end, cable segment and pendant is checked in its final pose.
use super::*;
use crate::scene::procedural_indoor::envelope::courtyard::{CourtyardRoof, OPEN_EDGE_VERSION};
use rand::seq::IteratorRandom;

fn anchor(roof: CourtyardRoof, side: usize, depth: f32, r: &mut impl Rng) -> Vec2 {
    let axis = side % 2;
    let near = matches!(side, 0 | 3);
    let mut p = if near { roof.min } else { roof.max };
    let along = r.random_range(0.06..0.94);
    p[axis] = roof.min[axis] + (roof.max[axis] - roof.min[axis]) * along;
    p[1 - axis] += (if near { -1. } else { 1. }) * r.random_range(0.22..(depth * 0.62).min(1.15));
    p
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_festoons(
        &mut self,
        structure: &PlacementStructure,
    ) {
        if self.generator_version < OPEN_EDGE_VERSION || self.layout != IndoorLayout::Courtyard {
            return;
        }
        let Some(roof) = self.envelope.as_ref().and_then(|e| e.courtyard) else {
            return;
        };
        let mut plan = stream(self.seed, u64::from_le_bytes(*b"FestPlan"));
        if !plan.random_bool(0.41) {
            return;
        }
        let depth = roof.walk_depths(self.room_size);
        let edges = (0..4).filter(|&i| depth[i] > 0.6);
        let mut remaining = 24;
        let runs = if plan.random_bool(0.33) { 2 } else { 1 };
        for run in 0..runs {
            let mut r = stream(self.seed, u64::from_le_bytes(*b"FestWire") + run);
            for attempt in 0..14 {
                let Some(i) = edges.clone().choose(&mut r) else {
                    return;
                };
                let j = edges
                    .clone()
                    .filter(|&j| i != j || attempt >= 10)
                    .choose(&mut r)
                    .unwrap_or(i);
                let a = anchor(roof, i, depth[i], &mut r);
                let b = anchor(roof, j, depth[j], &mut r);
                let span = b - a;
                let length = span.length();
                if !(2.9..=13.5).contains(&length) {
                    continue;
                }
                let mid = (a + b) * 0.5;
                let y = self.ceiling_height(a);
                let fall = (0.26 + length * r.random_range(0.055..0.125))
                    .min(1.55)
                    .min(y - SUSPENDED_HEADROOM - 0.08);
                if fall < 0.39 {
                    continue;
                }
                // The endpoint sockets sit 2% in from the local envelope.
                let size = Vec3::new(length / 0.96, fall, r.random_range(0.24..0.48));
                let origin = Vec3::new(mid.x, y - fall - 0.001, mid.y);
                let mut o = self.candidate(
                    ObjectKind::StringLights,
                    origin,
                    size,
                    (-span.y).atan2(span.x),
                    &mut r,
                );
                o.solid = false;
                o.variant = signals::strings::FESTOON;
                let bulbs = signals::string_program(&o).bulbs;
                if bulbs <= remaining
                    && mounted_clear_against(
                        self,
                        &o,
                        structure.get_or_init(|| self.camera_obstacles()),
                    )
                {
                    remaining -= bulbs;
                    self.objects.push(o);
                    break;
                }
            }
        }
    }
}

#[test]
fn courtyard_festoons_bridge_open_air_on_real_fasteners() {
    let (mut lots, mut spans, mut crossing, mut mixed, mut pairs) = (0, 0, 0, 0, 0);
    for seed in 0..160 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.75, 0, 0.25)
                .unwrap();
        let roof = scene.envelope.as_ref().unwrap().courtyard.unwrap();
        let mut bulbs = 0;
        let mut runs = 0;
        for o in scene
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::StringLights)
        {
            let program = signals::string_program(o);
            spans += 1;
            runs += 1;
            bulbs += program.bulbs;
            assert!(
                program.suspended && !program.practical && !program.clipped && program.bays == 1
            );
            let tf = o.transform();
            for q in program.anchors(o.size) {
                let p = tf.transform_point(q.with_y(o.size.y));
                assert!(!roof.overlaps(p.xz() - 0.06, p.xz() + 0.06));
                assert!((p.y + 0.001 - scene.room_size.y).abs() < 1e-5);
            }
            assert!(mounted_clear(&scene, o));
            assert!(o
                .obstacle_bounds()
                .all(|(lo, hi)| lo.y > SUSPENDED_HEADROOM && hi.y < scene.room_size.y));
            let midpoint = tf.transform_point(program.point(o.size, 0.5));
            crossing += usize::from(roof.contains(midpoint.xz()));
            mixed += usize::from(program.color_count() > 1);
            let mut floating = o.clone();
            let start = tf.transform_point(program.anchors(o.size).next().unwrap());
            let shift = (roof.min + roof.max) * 0.5 - start.xz();
            floating.position += Vec3::new(shift.x, 0., shift.y);
            assert!(!string_mounted(&scene, &floating));
        }
        assert!(runs <= 2 && bulbs <= 24);
        crate::scene::procedural_indoor::validation::validate_layout(&scene)
            .unwrap_or_else(|e| panic!("{seed}: {e}"));
        lots += usize::from(runs > 0);
        pairs += usize::from(runs == 2);
    }
    eprintln!("{lots}/160 festoon courts, {pairs} paired, {spans} spans, {crossing} across gardens, {mixed} multicolored");
    assert!((32..100).contains(&lots) && pairs > 3 && crossing > 18);
    assert!(mixed > 5 && 2 * mixed < spans);
}
