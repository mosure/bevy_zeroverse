use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HingeStyle {
    TwinBarrels,
    ContinuousSleeve,
    SplitSleeve,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HingeFinish {
    SatinAlloy,
    PolishedAlloy,
    CaseMatched,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct HingeAssembly {
    pub style: HingeStyle,
    pub finish: HingeFinish,
    pub radius_m: f32,
    /// X extents along the physical pivot, measured from the case centre.
    pub first_span_m: [f32; 2],
    pub second_span_m: Option<[f32; 2]>,
}

impl HingeAssembly {
    pub(super) fn fit(o: &IndoorObject, p: &LaptopProgram) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"HingeSet"));
        let w = o.size.x;
        let (style, first, second) = match r.random_range(0..100) {
            0..=46 => {
                let center = w * r.random_range(0.24..0.40);
                let half = w * r.random_range(0.026..0.087);
                (
                    HingeStyle::TwinBarrels,
                    [-center - half, -center + half],
                    Some([center - half, center + half]),
                )
            }
            47..=76 => {
                let half = w * r.random_range(0.19..0.40);
                let shift = w * r.random_range(-0.035..0.035);
                (
                    HingeStyle::ContinuousSleeve,
                    [shift - half, shift + half],
                    None,
                )
            }
            _ => {
                let left = w * r.random_range(0.29..0.45);
                let right = w * r.random_range(0.29..0.45);
                let cable = w * r.random_range(-0.09..0.09);
                let gap = w * r.random_range(0.024..0.080);
                (
                    HingeStyle::SplitSleeve,
                    [-left, cable - gap],
                    Some([cable + gap, right]),
                )
            }
        };
        let finish = match r.random_range(0..10) {
            0..=3 => HingeFinish::SatinAlloy,
            4 | 5 => HingeFinish::PolishedAlloy,
            _ => HingeFinish::CaseMatched,
        };
        Self {
            style,
            finish,
            radius_m: (0.5 * p.lid_m + r.random_range(0.0008..0.0038)).min(0.0078),
            first_span_m: first,
            second_span_m: second,
        }
    }

    pub(in super::super) fn build(
        self,
        a: &mut Assembly,
        o: &IndoorObject,
        housing: &Housing,
        pivot: Vec3,
        moving: bool,
    ) {
        let (surface, mut label) = match self.finish {
            HingeFinish::SatinAlloy => (Surface::Metal, o.kind.class_name().to_owned()),
            HingeFinish::PolishedAlloy => (Surface::Chrome, o.kind.class_name().to_owned()),
            HingeFinish::CaseMatched => (housing.surface, housing.case_label(o)),
        };
        if moving {
            label.push_str("#contact_laptop_hinge");
        }
        let ends = if moving {
            "laptop#contact_laptop_hinge"
        } else {
            o.kind.class_name()
        };
        for [start, end] in std::iter::once(self.first_span_m).chain(self.second_span_m) {
            let half = (end - start) * 0.5;
            let tf = Transform::from_translation(pivot + Vec3::X * ((start + end) * 0.5))
                .with_rotation(Quat::from_rotation_z(FRAC_PI_2));
            let r = self.radius_m;
            // Exposed axle ends and socket rims use the same plated metal.
            // The disks close the sleeve itself, including on molded housings.
            a.part(surface, &label)
                .lathe(&[(r, -half), (r, half)], 20, tf);
            let caps = a.part(Surface::Chrome, ends);
            caps.lathe(&[(0., -half), (r, -half)], 20, tf);
            caps.lathe(&[(r, half), (0., half)], 20, tf);
        }
    }
}
