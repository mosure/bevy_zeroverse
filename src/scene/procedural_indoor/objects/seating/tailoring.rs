//! Construction choices that relate the seat, back and outer case of one product.
use super::*;

pub(crate) const INTRODUCED: u32 = 414;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BackLayout {
    Even,
    SeatMatched,
    Tapered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReturnEnd {
    Open,
    ShortArm,
    FullArm,
    CornerBack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReclinerBack {
    Waterfall,
    LumbarSplit,
    Headrest,
}

#[derive(Debug, serde::Serialize)]
pub struct ReclinerTrim {
    pub back: ReclinerBack,
    pub seat_depth_m: f32,
    pub split_footrest: bool,
    pub powered_control: bool,
    pub control_left: bool,
}

#[derive(Debug, serde::Serialize)]
pub struct Tailoring {
    pub back_layout: BackLayout,
    pub taper: f32,
    pub crest_center: f32,
    pub welt: bool,
    pub case_cover: Surface,
    pub crosswise_cut: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub return_end: Option<ReturnEnd>,
    pub end_fraction: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recliner_trim: Option<ReclinerTrim>,
}

pub(super) fn fit(o: &IndoorObject, p: &mut SofaProgram) -> Tailoring {
    let mut cut = stream(o.seed, 0x534f_4641_4355_5431);
    let mut stock = stream(o.finish_seed.unwrap_or(o.seed), 0x534f_4641_434c_4f54);
    p.upholstery = if stock.random_bool(if p.recliner { 0.50 } else { 0.24 }) {
        Surface::Leather
    } else if stock.random_bool(0.5) {
        Surface::Fabric
    } else {
        Surface::FabricAlt
    };
    let case_cover = if stock.random_bool(0.38) {
        match p.upholstery {
            Surface::Leather => Surface::FabricAlt,
            Surface::Fabric if stock.random_bool(0.6) => Surface::FabricAlt,
            Surface::FabricAlt if stock.random_bool(0.6) => Surface::Fabric,
            _ => Surface::Leather,
        }
    } else {
        p.upholstery
    };
    let return_end = p.chaise.then(|| match cut.random_range(0..100) {
        0..27 => ReturnEnd::Open,
        27..52 => ReturnEnd::CornerBack,
        _ if p.arm_style == 5 => ReturnEnd::Open,
        52..80 => ReturnEnd::ShortArm,
        _ => ReturnEnd::FullArm,
    });
    if return_end == Some(ReturnEnd::CornerBack) {
        p.arm_width = cut.random_range(0.14..0.205);
    }
    let inner = o.size.x - p.arm_width * 2.;
    let max_bays = (inner / 0.41).floor().max(1.) as usize;
    p.back_modules = p.back_modules.min(max_bays);
    let back_layout = match cut.random_range(0..100) {
        0..38 if p.modules > 1 && p.seat_style != 1 => {
            p.back_modules = p.modules;
            BackLayout::SeatMatched
        }
        38..78 if p.back_modules > 1 => BackLayout::Tapered,
        _ => BackLayout::Even,
    };
    Tailoring {
        back_layout,
        taper: cut.random_range(0.15..0.39) * if cut.random_bool(0.5) { -1. } else { 1. },
        crest_center: if p.back_modules > 1 && cut.random_bool(0.45) {
            cut.random_range(-0.42..0.42)
        } else {
            0.
        },
        welt: p.seat_style != 2 && !p.recliner && cut.random_bool(0.63),
        case_cover,
        crosswise_cut: stock.random_bool(0.38),
        return_end,
        end_fraction: cut.random_range(0.42..0.77),
        recliner_trim: p.recliner.then(|| ReclinerTrim {
            back: [
                ReclinerBack::Waterfall,
                ReclinerBack::LumbarSplit,
                ReclinerBack::Headrest,
            ][cut.random_range(0..3)],
            seat_depth_m: cut.random_range(0.44..0.56),
            split_footrest: cut.random_bool(0.38),
            powered_control: cut.random_bool(0.46),
            control_left: cut.random_bool(0.34),
        }),
    }
}

/// Visit the same fitted back bays for geometry, pillow support and audit.
pub(super) fn back_bays(
    o: &IndoorObject,
    p: &SofaProgram,
    seats: &[f32],
    mut visit: impl FnMut(f32, f32),
) {
    let [left, right] = p.end_allowances();
    let inner = o.size.x - (left + right);
    let n = p.back_modules;
    let width = inner / n as f32;
    let mut edge = -0.5 * o.size.x + left;
    let mut next = |w: f32| {
        visit(edge + w * 0.5, w);
        edge += w;
    };
    match p.tailoring.as_ref() {
        Some(Tailoring {
            back_layout: BackLayout::SeatMatched,
            ..
        }) => {
            for &w in seats {
                next(w);
            }
        }
        Some(Tailoring {
            back_layout: BackLayout::Tapered,
            taper,
            ..
        }) if n > 1 => {
            for i in 0..n {
                next(width * (1. + taper * (2. * i as f32 / (n - 1) as f32 - 1.)));
            }
        }
        _ => {
            for i in 0..n {
                visit(
                    (left - right) * 0.5 + (i as f32 - (n - 1) as f32 * 0.5) * width,
                    width,
                );
            }
        }
    }
}

impl SofaProgram {
    pub(super) fn pad(
        &self,
        g: &mut Geometry,
        o: &IndoorObject,
        size: Vec3,
        profile: crate::scene::procedural_indoor::geometry::CushionProfile,
        tf: Transform,
    ) {
        if let Some(cut) = &self.tailoring {
            let [x, y, z] = tf.translation.to_array().map(|v| u64::from(v.to_bits()));
            let mut roll = stream(
                o.seed ^ x ^ y.rotate_left(21) ^ z.rotate_left(43),
                0x5041_4443_5554,
            );
            let origin = Vec2::new(roll.random_range(0.0..3.6), roll.random_range(0.0..6.8));
            g.cut_cushion(size, profile, tf, origin, cut.crosswise_cut);
        } else {
            g.cushion(size, profile, tf);
        }
    }
}

#[cfg(test)]
mod tests;
