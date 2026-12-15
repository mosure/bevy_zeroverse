//! A legible, customer-facing menu linked to the counter that serves it.
use super::*;
use crate::scene::procedural_indoor::layout::IndoorLayout;
use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

mod copy;
mod mesh;
#[cfg(test)]
mod tests;
pub use copy::{MenuDocument, MenuItem};

pub(crate) const VERSION: u32 = 366;
const TAG: u32 = 1 << 21;
pub(crate) const FIRST_SLOT: usize = 1520;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MenuService {
    Coffee,
    Canteen,
    Restaurant,
}
impl MenuService {
    pub(crate) fn for_activity(activity: IndoorLayout) -> Option<Self> {
        match activity {
            IndoorLayout::Cafe => Some(Self::Coffee),
            IndoorLayout::Cafeteria => Some(Self::Canteen),
            IndoorLayout::Restaurant => Some(Self::Restaurant),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MenuForm {
    FoldingChalkboard,
    PortraitPrint,
    LandscapePrint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MenuStand {
    pub service: MenuService,
    pub form: MenuForm,
}

impl MenuStand {
    pub(crate) fn sample(service: MenuService, r: &mut impl Rng) -> Self {
        let folding = match service {
            MenuService::Coffee => 0.68,
            MenuService::Canteen => 0.29,
            MenuService::Restaurant => 0.54,
        };
        Self {
            service,
            form: if r.random_bool(folding) {
                MenuForm::FoldingChalkboard
            } else if r.random_bool(0.64) {
                MenuForm::PortraitPrint
            } else {
                MenuForm::LandscapePrint
            },
        }
    }

    fn code(self) -> usize {
        self.service as usize * 3 + self.form as usize
    }

    fn decode(code: usize) -> Option<Self> {
        let service = *[
            MenuService::Coffee,
            MenuService::Canteen,
            MenuService::Restaurant,
        ]
        .get(code / 3)?;
        let form = [
            MenuForm::FoldingChalkboard,
            MenuForm::PortraitPrint,
            MenuForm::LandscapePrint,
        ][code % 3];
        Some(Self { service, form })
    }

    pub(crate) fn identify(self, o: &mut IndoorObject) {
        o.variant = TAG | self.code() as u32;
    }

    pub fn for_object(o: &IndoorObject, version: u32) -> Option<Self> {
        if o.kind != ObjectKind::InformationStand || version < VERSION {
            return None;
        }
        Self::decode(o.variant.checked_sub(TAG)? as usize)
    }

    pub(crate) fn tagged(o: &IndoorObject) -> bool {
        o.kind == ObjectKind::InformationStand && o.variant & TAG != 0
    }

    pub(crate) fn slot(self) -> usize {
        FIRST_SLOT + self.code()
    }

    pub(crate) fn from_slot(slot: usize) -> Option<Self> {
        Self::decode(slot.checked_sub(FIRST_SLOT)?)
    }

    pub(crate) fn aspect(self) -> f32 {
        match self.form {
            MenuForm::FoldingChalkboard => 0.71,
            MenuForm::PortraitPrint => FRAC_1_SQRT_2,
            MenuForm::LandscapePrint => SQRT_2,
        }
    }

    pub(crate) fn dimensions(self, r: &mut impl Rng) -> Vec3 {
        if self.form == MenuForm::FoldingChalkboard {
            let h = r.random_range(0.80..1.32);
            return Vec3::new(
                h * r.random_range(0.53..0.66),
                h,
                h * r.random_range(0.46..0.64),
            );
        }
        let w = if self.form == MenuForm::PortraitPrint {
            r.random_range(0.29..0.39)
        } else {
            r.random_range(0.36..0.49)
        };
        Vec3::new(w, r.random_range(1.13..1.41), r.random_range(0.26..0.36))
    }
}
