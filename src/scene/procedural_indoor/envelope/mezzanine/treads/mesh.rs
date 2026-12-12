use super::*;
use crate::scene::procedural_indoor::objects::Assembly;
use std::ops::Range;

/// Origin at the downhill, low-cross-coordinate corner of the walking surface.
struct Step {
    origin: Vec3,
    uphill: Vec3,
    across: Vec3,
    depth: f32,
    width: f32,
}

fn face(a: &mut Assembly, surface: Surface, start: Vec3, u: Vec3, v: Vec3, normal: Vec3) {
    a.part(surface, "floor")
        .metric_quad([start, start + u, start + u + v, start + v], normal);
}

impl Step {
    fn top(&self, a: &mut Assembly, s: Surface, run: Range<f32>, span: Range<f32>) {
        if run.end > run.start {
            face(
                a,
                s,
                self.origin + self.uphill * run.start + self.across * span.start,
                self.across * (span.end - span.start),
                self.uphill * (run.end - run.start),
                Vec3::Y,
            );
        }
    }

    fn vertical(
        &self,
        a: &mut Assembly,
        s: Surface,
        run: f32,
        span: Range<f32>,
        down: Range<f32>,
        outward: Vec3,
    ) {
        face(
            a,
            s,
            self.origin + self.uphill * run + self.across * span.start - Vec3::Y * down.start,
            self.across * (span.end - span.start),
            Vec3::NEG_Y * (down.end - down.start),
            outward,
        );
    }

    fn sides(&self, a: &mut Assembly, s: Surface, run: f32, down: Range<f32>) {
        for (offset, normal) in [(0., -self.across), (self.width, self.across)] {
            face(
                a,
                s,
                self.origin + self.across * offset - Vec3::Y * down.start,
                self.uphill * run,
                Vec3::NEG_Y * (down.end - down.start),
                normal,
            );
        }
    }

    fn underside(&self, a: &mut Assembly, s: Surface, run: Range<f32>, down: f32) {
        face(
            a,
            s,
            self.origin + self.uphill * run.start - Vec3::Y * down,
            self.across * self.width,
            self.uphill * (run.end - run.start),
            Vec3::NEG_Y,
        );
    }

    fn walking_edge(&self, a: &mut Assembly, c: &Construction, edge: TreadEdge) {
        let body = c.tread_surface;
        let span = 0.0..self.width;
        let front = -self.uphill;
        let Some(stock) = edge.kind.surface() else {
            self.top(a, body, 0.0..self.depth, span.clone());
            self.vertical(a, body, 0., span, 0.0..c.tread_thickness, front);
            return;
        };
        let left = edge.end_clearance_m;
        let right = self.width - left;
        let start = edge.setback_m;
        let end = start + c.nosing_depth;
        self.top(a, body, 0.0..start, span.clone());
        self.top(a, body, end..self.depth, span.clone());
        self.top(a, body, start..end, 0.0..left);
        self.top(a, body, start..end, right..self.width);
        if edge.kind == StepNosing::MetalWithInsert {
            let lead = start + edge.insert_margin_m;
            let trail = end - edge.insert_margin_m;
            self.top(a, stock, start..lead, left..right);
            self.top(a, Surface::Rubber, lead..trail, left..right);
            self.top(a, stock, trail..end, left..right);
        } else {
            self.top(a, stock, start..end, left..right);
        }
        let lip = edge.face_return_m;
        if lip > 0. {
            self.vertical(a, stock, 0., left..right, 0.0..lip, front);
            self.vertical(a, body, 0., 0.0..left, 0.0..lip, front);
            self.vertical(a, body, 0., right..self.width, 0.0..lip, front);
        }
        if lip < c.tread_thickness {
            self.vertical(a, body, 0., span, lip..c.tread_thickness, front);
        }
    }
}

pub(in super::super) fn build(
    a: &mut Assembly,
    m: &Mezzanine,
    c: &Construction,
    i: u32,
    (lo, hi): (Vec3, Vec3),
    edge: TreadEdge,
) {
    let axis = m.stair_axis * 2;
    let cross = 2 - axis;
    let mut origin = lo.with_y(hi.y);
    let forward = if c.ascending_positive {
        1.
    } else {
        origin[axis] = hi[axis];
        -1.
    };
    let step = Step {
        origin,
        uphill: Vec3::AXES[axis] * forward,
        across: Vec3::AXES[cross],
        width: hi[cross] - lo[cross],
        depth: hi[axis] - lo[axis],
    };
    step.walking_edge(a, c, edge);
    let t = c.tread_thickness;
    let span = 0.0..step.width;
    let rise = hi.y - m.deck.height * i as f32 / m.steps as f32;
    let last = i + 1 == m.steps;
    step.sides(a, c.tread_surface, step.depth, 0.0..t);
    if c.stair_structure == StairStructure::Solid {
        // Only the visible riser is exposed. The body extends down to the floor
        // at the sides, and at the head of the flight below the gallery slab.
        step.vertical(a, c.frame_surface, 0., span.clone(), t..rise, -step.uphill);
        step.sides(a, c.frame_surface, step.depth, t..hi.y);
        if last {
            step.vertical(
                a,
                c.frame_surface,
                step.depth,
                span,
                m.thickness..hi.y,
                step.uphill,
            );
        }
        return;
    }
    // A framed tread is also visible at its back and underside. The final
    // back edge butts against the gallery. Closed risers bear under the nose.
    if !last {
        step.vertical(
            a,
            c.tread_surface,
            step.depth,
            span.clone(),
            0.0..t,
            step.uphill,
        );
    }
    if c.stair_structure == StairStructure::ClosedStringer {
        let riser = 0.025;
        step.vertical(a, c.tread_surface, 0., span.clone(), t..rise, -step.uphill);
        step.vertical(a, c.tread_surface, riser, span, t..rise, step.uphill);
        step.sides(a, c.tread_surface, riser, t..rise);
        if i > 0 {
            step.underside(a, c.tread_surface, 0.0..riser, rise);
        }
        step.underside(a, c.tread_surface, riser..step.depth, t);
    } else {
        step.underside(a, c.tread_surface, 0.0..step.depth, t);
    }
}
