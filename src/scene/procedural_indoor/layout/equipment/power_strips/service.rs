//! Many carts carry crockery or supplies, and can be rolled away. Let the
//! installed kit justify a lead before reserving a socket and routing a cable.
use super::*;
use crate::scene::procedural_indoor::objects::hospitality::kettle;

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_service_power(
        &mut self,
        tops: &[usize],
    ) {
        for &id in tops {
            // A case may have been turned to face the aisle since collection.
            let support = &self.objects[id];
            let chance = self.service_power_demand(support);
            let mut draw = stream(support.seed, u64::from_le_bytes(*b"StripUse"));
            if draw.random::<f32>() < chance {
                self.consider_strip(&support.clone());
            }
        }
    }

    /// Conditional chance of keeping the regular power proposal. The most
    /// demanding appliance sets it. More coffee cups don't multiply it.
    fn service_power_demand(&self, support: &IndoorObject) -> f32 {
        use ObjectKind::*;
        let mut load = 0_f32;
        let mut serving = false;
        let student = self.student_power(support);
        for item in self
            .objects
            .iter()
            .filter(|o| o.support == Some(support.id))
        {
            match item.kind {
                PowerStrip => return 0.,
                Laptop if student => load = load.max(0.51),
                Phone if student => load = load.max(0.16),
                TableMicrophoneArray => load = load.max(0.72),
                Printer | Projector | Monitor | PcTower | Laptop | EspressoMachine | Microwave => {
                    load = 1.;
                }
                _ if equipment::wired_appliance(item) => load = 1.,
                Kettle if kettle::parameters(item).base > 0. => load = 1.,
                DeskLamp | DeskFan | Speaker => load = load.max(0.79),
                Phone | Microphone => load = load.max(0.49),
                Mug | DrinkingGlass | CoffeeCup | Dishware | Bowl | FruitBowl | Kettle
                | DrinkDispenser => serving = true,
                _ => {}
            }
        }
        if load > 0. {
            load
        } else if self.generator_version >= 505 && matches!(support.kind, Desk | Table) {
            // Some rooms have spare outlets for visitors. Avoid treating
            // every unoccupied desk as an installed workstation.
            if serving {
                0.05
            } else if student {
                0.09
            } else {
                0.19
            }
        } else if self.reserved_landing(support) {
            0.
        } else if serving {
            0.055
        } else if student {
            0.06
        } else if support.kind == MobileCart {
            0.17
        } else {
            0.28
        }
    }

    // Keep a hand's width around a cup, even when a fixed installation
    // (e.g. a projector cart) placed the strip before the drink.
    #[inline]
    pub(in crate::scene::procedural_indoor::layout) fn service_prop_gap(
        &self,
        host: ObjectKind,
        a: ObjectKind,
        b: ObjectKind,
        margin: f32,
    ) -> f32 {
        use ObjectKind::*;
        if self.generator_version < 500
            || !(matches!(host, Cabinet | MobileCart)
                || (self.generator_version >= 505 && matches!(host, Desk | Table)))
        {
            return margin;
        }
        let other = match (a, b) {
            (PowerStrip, kind) | (kind, PowerStrip) => kind,
            _ => return margin,
        };
        match other {
            Mug | DrinkingGlass | CoffeeCup => margin.max(0.08),
            SodaCan if self.generator_version >= 505 => margin.max(0.08),
            Kettle | CoffeeMaker | DrinkDispenser | EspressoMachine => margin.max(0.038),
            _ => margin,
        }
    }
}

#[cfg(test)]
mod tests;
