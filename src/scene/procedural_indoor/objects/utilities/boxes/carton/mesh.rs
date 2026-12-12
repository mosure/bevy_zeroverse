use super::*;

/// A board face with metre coordinates, also used for flush tape and index labels.
#[derive(Clone, Copy)]
struct Face {
    origin: Vec3,
    u: Vec3,
    v: Vec3,
    normal: Vec3,
}
impl Face {
    fn point(self, p: Vec2) -> Vec3 {
        self.origin + self.u * p.x + self.v * p.y
    }
    fn rect(self, g: &mut Geometry, r: Rect) {
        if r.width() > 0. && r.height() > 0. {
            let lo = r.min;
            let hi = r.max;
            g.metric_quad(
                [lo, Vec2::new(hi.x, lo.y), hi, Vec2::new(lo.x, hi.y)].map(|p| self.point(p)),
                self.normal,
            );
        }
    }
    fn surround(self, g: &mut Geometry, face: Rect, cut: Rect) {
        self.rect(g, Rect::new(face.min.x, face.min.y, face.max.x, cut.min.y));
        self.rect(g, Rect::new(face.min.x, cut.max.y, face.max.x, face.max.y));
        self.rect(g, Rect::new(face.min.x, cut.min.y, cut.min.x, cut.max.y));
        self.rect(g, Rect::new(cut.max.x, cut.min.y, face.max.x, cut.max.y));
    }
    fn offset(self, v: Vec3) -> Self {
        Self {
            origin: self.origin + v,
            ..self
        }
    }
}

pub(super) fn build(
    p: Carton,
    a: &mut Assembly,
    board: &str,
    contrast: &str,
    class: &str,
    tape: (Surface, &str),
    version: u32,
) {
    let h = p.wall_height_m;
    let gauge = p.board_gauge_m;
    let half = p.half_m;
    let inner = half - Vec2::splat(gauge);
    let u = p.long_axis;
    let v = u.cross(Vec3::Y);
    let top = Face {
        origin: Vec3::Y * h,
        u,
        v,
        normal: Vec3::Y,
    };
    let bottom = Face {
        origin: Vec3::ZERO,
        normal: Vec3::NEG_Y,
        ..top
    };
    bottom.rect(
        a.part(Surface::Paper, board),
        Rect::from_corners(-half, half),
    );
    Face {
        origin: Vec3::Y * gauge,
        ..top
    }
    .rect(
        a.part(Surface::Paper, board),
        Rect::from_corners(-inner, inner),
    );

    let mut inner_h = h;
    match p.closure {
        Closure::SlottedClosed {
            seam_gap_m,
            tape_width_m,
            ..
        } => {
            inner_h -= gauge;
            let seam = 0.5 * seam_gap_m;
            let split = tape_width_m.map_or(seam, |w| 0.5 * w);
            let underside = Face {
                origin: Vec3::Y * inner_h,
                normal: Vec3::NEG_Y,
                ..top
            };
            let sides = a.part(Surface::Paper, board);
            for s in [-1., 1.] {
                top.rect(
                    sides,
                    Rect::from_corners(
                        Vec2::new(-half.x, s * split),
                        Vec2::new(half.x, s * half.y),
                    ),
                );
                underside.rect(
                    sides,
                    Rect::from_corners(
                        Vec2::new(-inner.x, s * seam),
                        Vec2::new(inner.x, s * inner.y),
                    ),
                );
                let lip = [u * -inner.x, u * inner.x].map(|x| x + v * (s * seam));
                sides.metric_quad(
                    [
                        lip[0] + Vec3::Y * h,
                        lip[1] + Vec3::Y * h,
                        lip[1] + Vec3::Y * inner_h,
                        lip[0] + Vec3::Y * inner_h,
                    ],
                    -s * v,
                );
            }
            if let Some(w) = tape_width_m {
                top.rect(
                    a.part(tape.0, tape.1),
                    Rect::new(-half.x, -0.5 * w, half.x, 0.5 * w),
                );
            } else {
                // The two folded minor flaps are visible through the join, especially at the ends.
                let fold_span = (inner.y - gauge).min(inner.x - gauge);
                let folded = Face {
                    origin: Vec3::Y * (inner_h - gauge),
                    ..top
                };
                for s in [-1., 1.] {
                    folded.rect(
                        sides,
                        Rect::from_corners(
                            Vec2::new(s * inner.x, -inner.y),
                            Vec2::new(s * (inner.x - fold_span), inner.y),
                        ),
                    );
                }
            }
        }
        Closure::FileBox {
            lid_skirt_m,
            lid_overhang_m,
            ..
        } => {
            let lh = half + Vec2::splat(lid_overhang_m);
            let lid = a.part(
                Surface::Paper,
                if p.two_tone_lid { contrast } else { board },
            );
            top.offset(Vec3::Y * lid_skirt_m)
                .rect(lid, Rect::from_corners(-lh, lh));
            inner_h = h + lid_skirt_m - gauge;
            Face {
                origin: Vec3::Y * inner_h,
                normal: Vec3::NEG_Y,
                ..top
            }
            .rect(lid, Rect::from_corners(-inner, inner));
        }
        Closure::SlottedOpen { .. } => {}
    }

    for (i, (n, depth, w)) in [
        (u, half.x, half.y),
        (-u, half.x, half.y),
        (v, half.y, half.x),
        (-v, half.y, half.x),
    ]
    .into_iter()
    .enumerate()
    {
        let along = n.cross(Vec3::Y);
        let outer = Face {
            origin: n * depth,
            u: along,
            v: Vec3::Y,
            normal: n,
        };
        let inside = Face {
            origin: n * (depth - gauge),
            normal: -n,
            ..outer
        };
        let wall = Rect::new(-w, 0., w, h);
        let lining = Rect::new(-w + gauge, gauge, w - gauge, inner_h);
        if let Closure::FileBox {
            lid_skirt_m,
            lid_overhang_m,
            grip_width_m,
            grip_height_m,
            grip_center_y_m,
        } = p.closure
        {
            let lid = a.part(
                Surface::Paper,
                if p.two_tone_lid { contrast } else { board },
            );
            outer.offset(n * lid_overhang_m).rect(
                lid,
                Rect::new(-w - lid_overhang_m, h, w + lid_overhang_m, h + lid_skirt_m),
            );
            let ledge = |side: f32| outer.point(Vec2::new(side * w, h));
            let outer_corner = |s| ledge(s) + (n + s * along) * lid_overhang_m;
            lid.metric_quad(
                [ledge(-1.), ledge(1.), outer_corner(1.), outer_corner(-1.)],
                Vec3::NEG_Y,
            );
            if i < 2 {
                handhold(
                    a.part(Surface::Paper, board),
                    [(outer, wall), (inside, lining)],
                    Vec2::new(grip_width_m, grip_height_m),
                    grip_center_y_m,
                    version,
                );
                continue;
            }
        }
        inside.rect(a.part(Surface::Paper, board), lining);
        if let (
            true,
            Closure::SlottedClosed {
                tape_width_m: Some(width),
                tape_return_m,
                ..
            },
        ) = (i < 2, p.closure)
        {
            let end = Rect::new(-0.5 * width, h - tape_return_m, 0.5 * width, h);
            outer.surround(a.part(Surface::Paper, board), wall, end);
            outer.rect(a.part(tape.0, tape.1), end);
        } else if let Some(label) = p.index_label.filter(|label| label.wall == i) {
            let center = label.center_fraction * Vec2::new(w, h);
            let rect = Rect::from_center_size(center, label.width_height_m);
            outer.surround(a.part(Surface::Paper, board), wall, rect);
            let rule = Rect::from_center_size(
                center - Vec2::Y * (rect.height() * 0.18),
                Vec2::new(rect.width() * 0.76, rect.height() * 0.031),
            );
            outer.surround(a.part(Surface::Paper, class), rect, rule);
            outer.rect(a.part(Surface::Ink, class), rule);
        } else {
            outer.rect(a.part(Surface::Paper, board), wall);
        }
        if let Closure::SlottedOpen {
            flap_length_m,
            outward_lean_rad,
        } = p.closure
        {
            let (sn, cs) = outward_lean_rad[i].sin_cos();
            let reach = flap_length_m * (n * sn + Vec3::Y * cs);
            flap(a.part(Surface::Paper, board), outer, w, h, gauge, reach);
        }
    }
}

// Eight strips connect each wall perimeter to the die-cut opening. The reveal
// joins only the cut edges. This leaves a hole through both liners.
fn handhold(g: &mut Geometry, liners: [(Face, Rect); 2], size: Vec2, y: f32, version: u32) {
    let (x, r) = (0.5 * size.x, 0.5 * size.y);
    let bevel = 0.58 * r;
    let center = Vec2::new(0., y);
    let hole = [
        (-x + bevel, -r),
        (x - bevel, -r),
        (x, -r + bevel),
        (x, r - bevel),
        (x - bevel, r),
        (-x + bevel, r),
        (-x, r - bevel),
        (-x, -r + bevel),
    ]
    .map(|(u, v)| center + Vec2::new(u, v));
    for (face, rect) in liners {
        let (a, b) = (rect.min, rect.max);
        let rim = if version >= 440 {
            // Pair each chamfer with its own quadrant. The long lower and upper
            // webs stay convex even on shallow cartons with a high handhold.
            [
                a,
                Vec2::new(b.x, a.y),
                Vec2::new(b.x, hole[2].y),
                Vec2::new(b.x, hole[3].y),
                b,
                Vec2::new(a.x, b.y),
                Vec2::new(a.x, hole[6].y),
                Vec2::new(a.x, hole[7].y),
            ]
        } else {
            [
                a,
                Vec2::new(0., a.y),
                Vec2::new(b.x, a.y),
                Vec2::new(b.x, y),
                b,
                Vec2::new(0., b.y),
                Vec2::new(a.x, b.y),
                Vec2::new(a.x, y),
            ]
        };
        for i in 0..8 {
            let j = (i + 1) % 8;
            g.metric_quad(
                [rim[i], rim[j], hole[j], hole[i]].map(|v| face.point(v)),
                face.normal,
            );
        }
    }
    let [(outside, _), (inside, _)] = liners;
    for i in 0..8 {
        let j = (i + 1) % 8;
        g.metric_quad(
            [
                outside.point(hole[i]),
                outside.point(hole[j]),
                inside.point(hole[j]),
                inside.point(hole[i]),
            ],
            outside.point(center) - outside.point(0.5 * (hole[i] + hole[j])),
        );
    }
}

fn flap(g: &mut Geometry, wall: Face, w: f32, h: f32, gauge: f32, reach: Vec3) {
    let n = wall.normal;
    let blank_half = w - 1.45 * gauge;
    let start = [-blank_half, blank_half].map(|x| wall.point(Vec2::new(x, h)));
    let end = start.map(|p| p + reach);
    let inward = -n * gauge;
    g.metric_quad([start[0], start[1], end[1], end[0]], n);
    g.metric_quad([start[0], start[1], end[1], end[0]].map(|p| p + inward), -n);
    g.metric_quad([end[0], end[1], end[1] + inward, end[0] + inward], Vec3::Y);
    for (k, s) in [-1., 1.].into_iter().enumerate() {
        g.metric_quad(
            [start[k], end[k], end[k] + inward, start[k] + inward],
            s * wall.u,
        );
        let corner = wall.point(Vec2::new(s * w, h));
        g.metric_quad(
            [
                start[k],
                corner,
                corner + inward - s * gauge * wall.u,
                start[k] + inward,
            ],
            Vec3::Y,
        );
    }
}
