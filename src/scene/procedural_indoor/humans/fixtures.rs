//! Locate the original wearer even when an installation changes the object
//! count. Manifest IDs follow the last object and are local to one room.
use super::IndoorHuman;
use crate::scene::procedural_indoor::layout::IndoorManifest;

impl IndoorManifest {
    pub(super) fn wearer_index(&self, seed: u64) -> usize {
        self.humans
            .iter()
            .position(|h| h.seed == seed)
            .unwrap_or_else(|| panic!("room {} is missing wearer {seed}", self.seed))
    }

    pub(super) fn wearer(&self, seed: u64) -> &IndoorHuman {
        &self.humans[self.wearer_index(seed)]
    }
}

/// Name, room seed, wearer seed and hair style. Exercise the same exact
/// chair fits in the contact tests and the optional camera captures.
pub(super) const BACKRESTS: [(&str, u64, u64, u8); 5] = [
    ("default", 93026, 6_407_001_125_913_429_829, 10),
    ("arm", 93001, 7_030_048_364_488_217_094, 12),
    ("elbow", 93006, 17_767_368_078_101_566_181, 14),
    ("low", 93009, 9_543_644_152_988_348_292, 10),
    ("high", 93010, 12_275_675_294_411_049_701, 9),
];
