//! Solid frame-and-panel leaves. Layout is fitted in the leaf frame once
//! the latch stile and the head and foot rails have been reserved.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PanelProfile {
    Chamfer,
    Square,
    Stepped,
    Raised,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PanelDivision {
    Single,
    Paired,
    UpperPair,
    LowerPair,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PanelStock {
    pub profile: PanelProfile,
    pub rows: u8,
    /// A narrow leaf omits the centre muntin if it would crowd the panels.
    pub division: PanelDivision,
    pub rail_width_m: f32,
    pub head_height_m: f32,
    pub foot_height_m: f32,
    /// Signed relative change in spacing from bottom to top.
    pub balance: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Member {
    Field,
    Rail,
    Muntin,
}

impl PanelStock {
    pub(super) fn sample(seed: u64, p: &DoorProgram, version: u32) -> Option<Self> {
        if version < 523 || p.panel != DoorPanel::Recessed {
            return None;
        }
        let mut r = stream(seed, u64::from_le_bytes(*b"DoorBays"));
        let rows = match r.random_range(0..100) {
            0..=24 => 1,
            25..=61 => 2,
            62..=84 => 3,
            _ => 4,
        };
        let division = match r.random_range(0..100) {
            0..=25 if rows < 4 => PanelDivision::Paired,
            26..=40 if rows > 1 => PanelDivision::UpperPair,
            41..=50 if rows > 1 => PanelDivision::LowerPair,
            _ => PanelDivision::Single,
        };
        let timber = p.finish.is_cut_timber();
        let profile = match r.random_range(0..100) {
            0..=23 => PanelProfile::Chamfer,
            24..=48 => PanelProfile::Square,
            49..=68 => PanelProfile::Stepped,
            69..=80 => PanelProfile::Raised,
            _ if timber => PanelProfile::Raised,
            _ => PanelProfile::Chamfer,
        };
        let head_height_m = r.random_range(0.069..0.135);
        Some(Self {
            profile,
            rows,
            division,
            rail_width_m: r.random_range(0.049..0.122),
            head_height_m,
            foot_height_m: head_height_m + r.random_range(0.01..0.151),
            balance: r.random_range(-0.77..0.57),
        })
    }

    pub(super) fn valid(self) -> bool {
        (1..=4).contains(&self.rows)
            && match self.division {
                PanelDivision::Single => true,
                PanelDivision::Paired => self.rows <= 3,
                PanelDivision::UpperPair | PanelDivision::LowerPair => self.rows > 1,
            }
            && (0.04..=0.13).contains(&self.rail_width_m)
            && (0.06..=0.14).contains(&self.head_height_m)
            && (self.head_height_m..=0.30).contains(&self.foot_height_m)
            && (-0.8..=0.8).contains(&self.balance)
    }

    /// Partition the opening without overlays. Both skins, the moving
    /// mesh and the metrics use the same realized rectangular cuts.
    pub(super) fn members(self, opening: Rect, mut emit: impl FnMut(Member, Rect)) {
        let rows = self.rows.clamp(1, 4);
        let width = self.rail_width_m;
        let half_bar = width * 0.39;
        let can_pair = opening.width() * 0.5 - half_bar >= 0.19;
        let clear = opening.height() - width * f32::from(rows - 1);
        let mut bottom = opening.min.y;
        for row in 0..rows {
            let last = row + 1 == rows;
            // Vary the clear fields, then add the rail widths separately.
            // Even the most asymmetric four-row leaf retains a real panel.
            let t = f32::from(row + 1) / f32::from(rows);
            let top = if last {
                opening.max.y
            } else {
                opening.min.y + clear * t * (1. + self.balance * (1. - t)) + f32::from(row) * width
            };
            let split = match self.division {
                PanelDivision::Single => false,
                PanelDivision::Paired => true,
                PanelDivision::UpperPair => last,
                PanelDivision::LowerPair => row == 0,
            };
            let (x0, x1) = (opening.min.x, opening.max.x);
            let field = |left, right| Rect::new(left, bottom, right, top);
            if split && can_pair {
                let mid = opening.center().x;
                emit(Member::Field, field(x0, mid - half_bar));
                emit(Member::Muntin, field(mid - half_bar, mid + half_bar));
                emit(Member::Field, field(mid + half_bar, x1));
            } else {
                emit(Member::Field, field(x0, x1));
            }
            if !last {
                bottom = top + width;
                emit(Member::Rail, Rect::new(x0, top, x1, bottom));
            }
        }
    }
}
