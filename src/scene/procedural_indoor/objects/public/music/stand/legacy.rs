//! Rebuild the flat score pages stored by generators 307 through 339.
use super::*;

pub(super) fn flat_score(paper: &mut Geometry, s: Stand, w: f32, h: f32, tf: Transform) {
    let rotation = tf.rotation;
    let at = |x, y, z| tf.translation + rotation * Vec3::new(x, y, z);
    let page_h = (h - 0.020).min(if s.spread { w * 0.66 } else { h });
    let page_w = (page_h * 0.71).min(w * 0.47);
    let normal = rotation * Vec3::Z;
    let sheet =
        |g: &mut crate::scene::procedural_indoor::geometry::Geometry, l: f32, r: f32, u: f32| {
            // Two-page atlas, each leaf receives its own part. A 2 mm gutter separates them.
            g.vertex_quad(
                [
                    at(l, 0.009, 0.010),
                    at(r, 0.009, 0.010),
                    at(r, page_h + 0.009, 0.010),
                    at(l, page_h + 0.009, 0.010),
                ],
                [normal; 4],
                [[u, 1.], [u + 0.5, 1.], [u + 0.5, 0.], [u, 0.]],
            );
            if s.open_frame {
                // The back of the leaf remains visible through the wire rack. Use the
                // margin of the same stock so ink reads on the printed side only.
                g.vertex_quad(
                    [
                        at(r, 0.009, 0.0095),
                        at(l, 0.009, 0.0095),
                        at(l, page_h + 0.009, 0.0095),
                        at(r, page_h + 0.009, 0.0095),
                    ],
                    [-normal; 4],
                    [
                        [0.002, 0.996],
                        [0.021, 0.996],
                        [0.021, 0.004],
                        [0.002, 0.004],
                    ],
                );
            }
        };
    if s.spread {
        sheet(paper, -page_w - 0.001, -0.001, 0.);
        sheet(paper, 0.001, page_w + 0.001, 0.5);
    } else {
        sheet(paper, -page_w * 0.5, page_w * 0.5, 0.);
    }
}
