//! Split only the existing plaster polygons, before the wall transform.
//! A cut produces one shared vertex at each crossing for both pigments.
//! There is no second skin in the renderer or the annotation geometry.
use super::{polygon, Field, Vec2};
use crate::scene::procedural_indoor::envelope::courtyard::frontage::Arch;
use std::borrow::Cow;

type Piece<'a> = Cow<'a, [Vec2]>;
mod seams;
pub(super) use seams::Front;

#[cfg(test)]
mod tests;

/// Negative then positive half. Most window/door fragments are wholly on
/// one side, so keep them intact without allocating or changing their fan.
fn split(poly: &[Vec2], point: Vec2, normal: Vec2) -> (Piece<'_>, Piece<'_>) {
    let n = normal.as_dvec2();
    let origin = point.as_dvec2();
    let distance = |v: Vec2| (v.as_dvec2() - origin).dot(n);
    if poly.iter().all(|&p| distance(p) <= 0.) {
        return (Cow::Borrowed(poly), Cow::Borrowed(&[]));
    }
    if poly.iter().all(|&p| distance(p) >= 0.) {
        return (Cow::Borrowed(&[]), Cow::Borrowed(poly));
    }
    let mut lo = Vec::with_capacity(poly.len() + 1);
    let mut hi = Vec::with_capacity(poly.len() + 1);
    for (a, b) in polygon::edges(poly) {
        let (da, db) = (distance(a), distance(b));
        if da <= 0. {
            lo.push(a)
        }
        if da >= 0. {
            hi.push(a)
        }
        if da * db < 0. {
            let p = (a.as_dvec2() + (b.as_dvec2() - a.as_dvec2()) * (da / (da - db))).as_vec2();
            lo.push(p);
            hi.push(p);
        }
    }
    (
        Cow::Owned(polygon::convex_hull(lo)),
        Cow::Owned(polygon::convex_hull(hi)),
    )
}

pub(super) fn partition(poly: &[Vec2], field: Field, mut emit: impl FnMut(&[Vec2], bool)) {
    let mut piece = |polygon: &[Vec2], ink| {
        if polygon.len() >= 3 {
            emit(polygon, ink);
        }
    };
    let (axis, span) = match field {
        Field::Whole => return emit(poly, true),
        Field::Dado(y) | Field::Upper(y) => {
            let (bottom, top) = split(poly, Vec2::Y * y, Vec2::Y);
            let low = matches!(field, Field::Dado(_));
            piece(&bottom, low);
            piece(&top, !low);
            return;
        }
        Field::Stripe(range) => (Vec2::Y, range),
        Field::Bay(range) => (Vec2::X, range),
        Field::Arch(arch) => (Vec2::X, arch.span),
    };
    let (before, rest) = split(poly, axis * span.x, axis);
    let (inside, after) = split(&rest, axis * span.y, axis);
    piece(&before, false);
    piece(&after, false);
    if inside.len() < 3 {
        return;
    }
    if let Field::Arch(arch) = field {
        // The entire arch fits between jambs and below the lower ceiling.
        // Reserve it across *all* strips of this wall, including those
        // split into narrow rows by distant windows.
        let (_, above) = split(&inside, Vec2::Y * arch.head, Vec2::Y);
        piece(&above, false);
    } else {
        piece(&inside, true);
    }
}

/// Fill the reserved rectangle once. A fan from the foot covers the arch.
/// The two upper corners cover its spandrels using the identical chords.
pub(super) fn fill_arch(arch: Arch, bottom: f32, mut emit: impl FnMut([Vec2; 3], bool)) {
    let left = Vec2::new(arch.span.x, bottom);
    let right = Vec2::new(arch.span.y, bottom);
    let middle = arch.span.element_sum() * 0.5;
    emit(
        [left, right, Vec2::new(right.x, arch.head - arch.rise)],
        true,
    );
    for (a, b) in arch.chords() {
        emit([left, b, a], true);
        let x = if a.x < middle { left.x } else { right.x };
        emit([a, b, Vec2::new(x, arch.head)], false);
    }
}
