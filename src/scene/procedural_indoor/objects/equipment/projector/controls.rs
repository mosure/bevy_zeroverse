//! Compact physical controls stay on the planar top of the tapered case.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Layout {
    Across,
    ForeAft,
    Keypad,
}

#[derive(serde::Serialize)]
pub(crate) struct Controls {
    pub layout: Layout,
    pub center: Vec2,
    pitch: Vec2,
    key: Vec2,
    rise: f32,
    columns: usize,
    count: usize,
}

impl Controls {
    pub(crate) fn sample(p: &ProjectorProgram, seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"ProjKeys"));
        let layout = match r.random_range(0..if p.controls >= 4 { 3 } else { 2 }) {
            0 => Layout::Across,
            1 => Layout::ForeAft,
            _ => Layout::Keypad,
        };
        let columns = match layout {
            Layout::Across => p.controls,
            Layout::ForeAft => 1,
            Layout::Keypad => 2,
        };
        let rows = p.controls.div_ceil(columns);
        let grid = Vec2::new(columns as f32, rows as f32);
        // An inscribed rectangle on the actual top leaves room for a hand to
        // operate the buttons and keeps the outer keys clear of the bevel.
        let room = p.body.xz() * p.taper * 0.65;
        let pitch = (room / grid).min(Vec2::new(
            r.random_range(0.011..0.022),
            r.random_range(0.010..0.019),
        ));
        let center = (room - pitch * grid)
            * Vec2::new(r.random_range(-0.49..0.49), r.random_range(-0.49..0.49));
        Self {
            layout,
            center,
            pitch,
            key: pitch * Vec2::new(r.random_range(0.56..0.88), r.random_range(0.45..0.77)),
            rise: (p.body.y * 0.022).min(r.random_range(0.0008..0.0018)),
            columns,
            count: p.controls,
        }
    }
    pub(super) fn centers(&self) -> impl Iterator<Item = Vec2> + '_ {
        let rows = self.count.div_ceil(self.columns);
        (0..self.count).map(move |i| {
            self.center
                + (Vec2::new((i % self.columns) as f32, (i / self.columns) as f32)
                    - Vec2::new((self.columns - 1) as f32, (rows - 1) as f32) * 0.5)
                    * self.pitch
        })
    }
    pub(super) fn build(&self, a: &mut Assembly, p: &ProjectorProgram, l: &str) {
        let cap = a.part(Surface::Rubber, l);
        let half = self.key * 0.5;
        let y = p.foot + p.body.y;
        let section = [
            Vec2::new(1., 0.68),
            Vec2::new(0.76, 1.),
            Vec2::new(-0.76, 1.),
            Vec2::new(-1., 0.68),
            Vec2::new(-1., -0.68),
            Vec2::new(-0.76, -1.),
            Vec2::new(0.76, -1.),
            Vec2::new(1., -0.68),
        ];
        for xy in self.centers() {
            cap.housing_sections(
                &[
                    (-self.rise * 0.22, half),
                    (self.rise * 0.60, half),
                    (self.rise, half * 0.90),
                ],
                &section,
                Transform::from_xyz(xy.x, y, xy.y),
                true,
                None,
                |_, _| true,
            );
        }
    }
}
