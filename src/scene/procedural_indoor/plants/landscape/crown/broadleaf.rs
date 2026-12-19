//! Branches arise from a central leader or several competing leaders,
//! each bearing its own side shoots. The tree well and exterior plan
//! reserve the full spread above the first fork, only the bole below it.
use super::*;

#[derive(Clone, Copy)]
struct Stem {
    from: Vec3,
    elbow: Vec3,
    end: Vec3,
}

impl Stem {
    fn at(self, t: f32) -> Vec3 {
        if t < 0.5 {
            self.from.lerp(self.elbow, 2. * t)
        } else {
            self.elbow.lerp(self.end, 2. * t - 1.)
        }
    }
}

impl Crown<'_> {
    pub(super) fn broadleaf(&mut self, r: &mut impl Rng) -> Leader {
        let tree = self.tree;
        let mut shape = stream(tree.seed, u64::from_le_bytes(*b"TreeForm"));
        let phase = shape.random_range(0.0..TAU);
        let drift = Vec2::from_angle(phase);
        let flat = tree.habit == Habit::FlatTopped;
        let single = if flat { 0.13 } else { 0.34 };
        let leaders = match shape.random::<f32>() {
            p if p < single => 1,
            p if p < 0.59 => 2,
            p if p < 0.88 => 3,
            _ => 4,
        };

        // Both low-clearance contracts have to contain the whole shaft,
        // including the wood radius. Keep the foot perpendicular to the
        // substrate, with a short vertical section before the trunk bends.
        let trunk = tree.height * shape.random_range(0.014..0.026);
        let reserved = (0.16 * tree.radius).min(0.03 * tree.height + 0.04 * tree.radius);
        let room = ((reserved - trunk) / tree.radius).clamp(0., 0.127);
        let lean = drift * room * shape.random_range(0.08..0.98);
        let bow = drift.perp() * room * shape.random_range(-0.68..0.68);
        let foot = tree.root + Vec3::Y * (tree.height * 0.043);
        let bend = self.point(lean * 0.46 + bow, tree.clear_stem * 0.51);
        let low = self.point(lean, tree.clear_stem);
        let offset = shape.random_range(0.05..0.26);
        let spread = shape.random_range(0.78..1.08);
        let highest = if flat { 0.86 } else { 0.928 };
        let leader = Stem {
            from: low,
            elbow: self.point(
                lean + drift.perp() * shape.random_range(-0.16..0.16) + drift * offset * 0.4,
                (tree.clear_stem + highest) * 0.5,
            ),
            end: self.point(drift * offset, highest),
        };
        self.wood.tapered_tube(
            &[
                tree.root - 0.037 * Vec3::Y,
                foot,
                bend,
                low,
                leader.elbow,
                leader.end,
            ],
            trunk,
            trunk * 0.1,
            9,
        );

        // Partition a fixed budget of branches into fans. Side leaders
        // diverge early and end at their last live branch. Vary the lower
        // edge of the foliage as well as the outline seen against the sky.
        let count = shape.random_range(9..=13);
        let sweep = TAU / leaders as f32;
        let lift = shape.random_range(-0.058..0.057);
        let tilt = shape.random_range(-0.09..0.09);
        for j in 0..leaders {
            let facing = phase + sweep * j as f32;
            let axis = if j == 0 {
                leader
            } else {
                let origin = leader.at(shape.random_range(0.0..0.22));
                let tip_y = highest - shape.random_range(0.07..0.17);
                let height = (origin.y - tree.root.y) / tree.height;
                let elbow = self.target(
                    facing + shape.random_range(-0.48..0.48),
                    shape.random_range(0.10..0.23),
                    height + 0.47 * (tip_y - height),
                );
                let end = self.target(facing, shape.random_range(0.25..0.40), tip_y);
                let thickness = trunk * shape.random_range(0.31..0.56);
                self.wood
                    .tapered_tube(&[origin, elbow, end], thickness, thickness * 0.18, 7);
                Stem {
                    from: origin,
                    elbow,
                    end,
                }
            };
            let n = count / leaders + usize::from(j < count % leaders);
            let side = if shape.random_bool(0.5) { 1. } else { -1. };
            for i in 0..n {
                let level = (i as f32 + shape.random_range(0.02..0.57)) / (n as f32 - 0.4);
                let u = level.clamp(0., 1.);
                let t = if j > 0 && i == n - 1 { 1. } else { 0.84 * u };
                let joint = axis.at(t);
                let angle = if leaders == 1 {
                    phase + 2.40 * i as f32
                } else {
                    let fan = if i % 2 == 0 { -1. } else { 1. };
                    facing + side * fan * sweep * shape.random_range(0.12..0.46)
                } + shape.random_range(-0.24..0.24);
                let (reach, top) = match tree.habit {
                    Habit::Spreading => (0.70 + 0.11 * (u * 4.).sin() - 0.28 * u, 0.54 + 0.36 * u),
                    Habit::Vase => (0.66 + 0.095 * (u * 3.).sin() - 0.23 * u, 0.65 + 0.26 * u),
                    Habit::FlatTopped => (0.80 - 0.23 * u, 0.81 + 0.10 * u),
                    Habit::Conifer => unreachable!(),
                };
                let lean = tilt * (angle - phase).cos();
                let reach =
                    (reach * spread * shape.random_range(0.83..1.12) + lean).clamp(0.28, 0.81);
                let y = top + (lift + lean * 0.43) * (1. - u) + shape.random_range(-0.047..0.047);
                let base = (joint.y - tree.root.y) / tree.height;
                self.bough(joint, angle, reach, y.clamp(base + 0.035, 0.92), r);
            }
        }
        Leader {
            trunk,
            terminal: leader.end,
            bud: self.point(drift * (offset + if flat { 0.19 } else { 0.025 }), 0.982),
            phase,
        }
    }
}
