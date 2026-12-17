//! Cut the outside of the ribbing a physical distance away from the opening.
//! The old vertical offset flared across nearly horizontal shoulders and
//! short sleeves. Use the same fitted surface and diagonal as the skin cut.
//! Work only on people wearing contrast trim, once per fitted body.
use super::*;

struct Segment {
    start: Vec3,
    vector: Vec3,
    scaled: Vec3,
}

struct Edge {
    segments: Vec<Segment>,
    low: Vec3,
    high: Vec3,
    width: f32,
}

impl Edge {
    fn new(width: f32) -> Self {
        Self {
            segments: Vec::new(),
            low: Vec3::splat(f32::INFINITY),
            high: Vec3::splat(f32::NEG_INFINITY),
            width,
        }
    }

    fn push(&mut self, rest: Vec3, start: Vec3, end: Vec3) {
        let vector = end - start;
        let square = vector.length_squared();
        if square <= 1e-14 {
            return;
        }
        self.low = self.low.min(rest);
        self.high = self.high.max(rest);
        self.segments.push(Segment {
            start,
            vector,
            scaled: vector / square,
        });
    }

    // Restrict candidates in rest space. An arm held against the neck cannot
    // project its cuff onto the collar, even if the posed edges are touching.
    fn nearby(&self, rest: Vec3) -> bool {
        rest.cmpge(self.low).all() && rest.cmple(self.high).all()
    }

    fn field(&self, p: Vec3) -> f32 {
        let mut distance2 = f32::INFINITY;
        for s in &self.segments {
            let delta = p - s.start;
            let t = delta.dot(s.scaled).clamp(0., 1.);
            distance2 = distance2.min((delta - s.vector * t).length_squared());
        }
        self.width - distance2.sqrt()
    }
}

// Rest-space boxes keep the cheap case independent of segment count.
pub(in super::super) struct Binding([Edge; 3]);

impl GarmentCut {
    pub fn fit_binding(
        &mut self,
        rest: &[Vec3],
        dressed: &[Vec3],
        scale: f32,
        quads: &[i64],
        cuts: &[(f32, HumanSurface)],
    ) {
        // A polo's facing and a shirt's collar stand have the same problem
        // as a ribbed tee on the shoulder. A vertical cut can send a patch
        // of contrast fabric far down one side of the back. Use the actual
        // rim of the neck even when the sleeves have no contrasting binding.
        let facing = match self.program.collar {
            Some(ShirtCollar::Band { height_m }) => Some(height_m),
            Some(ShirtCollar::TurnDown { .. }) => self.program.binding_width_m,
            None => None,
        };
        let Some(width) = self
            .program
            .neck_binding_width_m
            .or(facing.filter(|_| self.program.sleeves.is_some()))
        else {
            return;
        };
        let cuff = self.program.binding_width_m.unwrap_or(0.);
        let mut edges = [width, cuff, cuff].map(|w| Edge::new(w * scale));
        for q in quads.as_chunks::<4>().0 {
            let [a, b, c, d] = q.map(|i| i as usize);
            let sign = cuts[a].0 > 0.;
            if [b, c, d].iter().all(|&i| (cuts[i].0 > 0.) == sign) {
                continue;
            }
            for [i, j, k] in [[a, b, c], [a, c, d]] {
                let mut prev = None;
                for (l, r) in [(i, j), (j, k), (k, i)] {
                    let (u, v) = (cuts[l].0, cuts[r].0);
                    if (u > 0.) == (v > 0.) {
                        continue;
                    }
                    let t = (u as f64 / (u as f64 - v as f64)) as f32;
                    let point = dressed[l].lerp(dressed[r], t);
                    if let Some(start) = prev {
                        let p = rest[l].lerp(rest[r], t);
                        let side = if p.x.abs() < 0.19 && p.y > self.neck - 0.19 {
                            0
                        } else {
                            1 + usize::from(p.x > 0.)
                        };
                        if edges[side].width > 0. {
                            edges[side].push(p, start, point);
                        }
                        break;
                    }
                    prev = Some(point);
                }
            }
        }
        // Include the adjoining cell even when only one endpoint lies
        // inside the band. The value at every shared corner is identical.
        for e in &mut edges {
            let pad = Vec3::splat(e.width / scale + 0.052);
            e.low -= pad;
            e.high += pad;
        }
        self.neck_binding = Some(Binding(edges));
    }
}

impl Binding {
    pub(super) fn field(&self, rest: Vec3, position: Vec3) -> f32 {
        self.0
            .iter()
            .filter(|e| e.nearby(rest))
            .map(|e| e.field(position))
            .fold(-0.15, f32::max)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::HumanOutfit;
    use super::*;

    #[test]
    fn trim_follows_sloping_shoulders_instead_of_vertical_height() {
        let mut cut = super::super::tests::test_cut();
        cut.program.neck_binding_width_m = Some(0.012);
        for pitch in [0.08_f32, 0.3, 0.75, 1.2] {
            let along = Vec3::new(pitch.cos(), -pitch.sin(), 0.);
            let p = Vec3::new(0.09, cut.neck, 0.);
            let v = [
                p - 0.025 * along,
                p + 0.025 * along,
                p + 0.025 * along + Vec3::Z * 0.06,
                p - 0.025 * along + Vec3::Z * 0.06,
            ];
            let cuts = v.map(|p| {
                (
                    p.y - cut.neck,
                    if p.y > cut.neck {
                        HumanSurface::Skin
                    } else {
                        HumanSurface::Top
                    },
                )
            });
            cut.fit_binding(&v, &v, 1., &[0, 1, 2, 3], &cuts);
            let b = cut.neck_binding.as_ref().unwrap();
            for z in [0.01, 0.03, 0.05] {
                let on_edge = p + Vec3::Z * z;
                assert!((b.field(on_edge, on_edge) - 0.012).abs() < 1e-6);
                assert!(b.field(on_edge, on_edge + 0.012 * along).abs() < 1e-6);
                assert!(b.field(on_edge, on_edge + 0.015 * along) < 0.);
            }
        }
    }

    #[test]
    fn contrast_necklines_have_independent_widths_and_can_omit_cuffs() {
        for outfit in [HumanOutfit::Knitwear, HumanOutfit::Tee] {
            let mut kinds = [0; 3];
            for seed in 0..256 {
                let g = GarmentProgram::sample_for(seed, outfit);
                assert_eq!(g, GarmentProgram::sample_for(seed, outfit));
                match (g.neck_binding_width_m, g.binding_width_m) {
                    (Some(n), Some(w)) => {
                        assert_ne!(n, w);
                        kinds[0] += 1;
                    }
                    (Some(_), None) => kinds[1] += 1,
                    (None, None) => kinds[2] += 1,
                    _ => unreachable!(),
                }
            }
            assert!(kinds.iter().all(|n| *n > 15), "{outfit:?}: {kinds:?}");
        }
    }
}
