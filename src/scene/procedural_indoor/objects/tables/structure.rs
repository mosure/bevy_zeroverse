//! A single support program can emit rendering geometry or cheap collision solids.
use super::*;

pub(super) trait PartSink {
    // Both profiles fit this exact box. An inclined round post fits the
    // capsule along its centreline even at its horizontal end cuts.
    fn section(&mut self, center: Vec3, size: Vec3, _oval: bool, _taper: f32) {
        self.cuboid(size, 0., Transform::from_translation(center));
    }
    fn post(&mut self, foot: Vec3, top: Vec3, base: f32, head: f32, aspect: f32) {
        self.rod(foot, top, base.max(head) * aspect.max(1.));
    }
    fn end_loops(&mut self, path: &[Vec3], radius: f32, half: f32) {
        for x in [-half, half] {
            for pair in path.windows(2) {
                self.rod(pair[0].with_x(x), pair[1].with_x(x), radius);
            }
        }
    }
    fn cuboid(&mut self, size: Vec3, bevel: f32, tf: Transform);
    fn cylinder(&mut self, radius: f32, height: f32, tf: Transform);
    fn lathe(&mut self, profile: &[(f32, f32)], segments: u32, tf: Transform);
    fn rod(&mut self, a: Vec3, b: Vec3, radius: f32);
    fn tube(&mut self, path: &[Vec3], radius: f32, sides: u32);
}
pub(super) trait StructureSink {
    type Part: PartSink;
    fn part(&mut self, surface: Surface, label: &str) -> &mut Self::Part;
    fn box_part(&mut self, surface: Surface, label: &str, pos: Vec3, size: Vec3, bevel: f32) {
        self.part(surface, label)
            .cuboid(size, bevel, Transform::from_translation(pos));
    }
    fn cut_board(
        &mut self,
        _cuts: &mut TimberCuts,
        part: (Surface, &str),
        pos: Vec3,
        size: Vec3,
        bevel: f32,
        _grain: GrainAxis,
    ) {
        self.box_part(part.0, part.1, pos, size, bevel);
    }
}
impl StructureSink for Assembly {
    type Part = Geometry;
    fn part(&mut self, surface: Surface, label: &str) -> &mut Geometry {
        Assembly::part(self, surface, label)
    }
    fn cut_board(
        &mut self,
        cuts: &mut TimberCuts,
        part: (Surface, &str),
        pos: Vec3,
        size: Vec3,
        bevel: f32,
        grain: GrainAxis,
    ) {
        self.board(cuts, part, pos, size, bevel, grain);
    }
}
impl PartSink for Geometry {
    fn section(&mut self, center: Vec3, size: Vec3, oval: bool, taper: f32) {
        let half = size * 0.5;
        let tf = Transform::from_translation(center);
        if oval {
            self.lathe(
                &[
                    (0., -half.y),
                    (half.x, -half.y),
                    (half.x * taper, half.y),
                    (0., half.y),
                ],
                16,
                tf.with_scale(Vec3::new(1., 1., half.z / half.x)),
            );
        } else {
            super::super::metalwork::stock(
                self,
                &[(-half.y, half.xz()), (half.y, half.xz() * taper)],
                tf,
            );
        }
    }
    fn post(&mut self, foot: Vec3, top: Vec3, base: f32, head: f32, aspect: f32) {
        super::super::metalwork::shaped_post(
            self,
            foot,
            top,
            Vec2::splat(base),
            Vec2::splat(head),
            false,
            aspect,
        );
    }
    fn end_loops(&mut self, path: &[Vec3], radius: f32, half: f32) {
        let mut runner = Geometry::default();
        runner.planar_tube(path, radius, 12, Vec3::X);
        for x in [-half, half] {
            self.append_translated(&runner, Vec3::X * x, Vec2::ZERO);
        }
    }
    fn cuboid(&mut self, size: Vec3, bevel: f32, tf: Transform) {
        Geometry::cuboid(self, size, bevel, tf);
    }
    fn cylinder(&mut self, r: f32, h: f32, tf: Transform) {
        Geometry::cylinder(self, r, h, tf);
    }
    fn lathe(&mut self, p: &[(f32, f32)], n: u32, tf: Transform) {
        Geometry::lathe(self, p, n, tf);
    }
    fn rod(&mut self, a: Vec3, b: Vec3, r: f32) {
        Geometry::rod(self, a, b, r);
    }
    fn tube(&mut self, p: &[Vec3], r: f32, n: u32) {
        Geometry::tube(self, p, r, n);
    }
}
