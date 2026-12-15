use super::*;
use rand::seq::SliceRandom;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MenuItem {
    pub name: &'static str,
    pub price_cents: u16,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MenuDocument {
    pub title: &'static str,
    pub sections: [(&'static str, Vec<MenuItem>); 2],
}

type Stock = &'static [(&'static str, u16)];
const DRINKS: Stock = &[
    ("ESPRESSO", 250),
    ("FLAT WHITE", 400),
    ("FILTER COFFEE", 300),
    ("ICED LATTE", 425),
    ("CHAI", 375),
    ("MINT TEA", 275),
];
const BAKERY: Stock = &[
    ("LEMON CAKE", 375),
    ("CROISSANT", 325),
    ("BERRY SCONE", 300),
    ("BANANA BREAD", 350),
    ("APPLE TART", 425),
    ("CINNAMON BUN", 375),
];
const LUNCH: Stock = &[
    ("BEAN CHILLI", 700),
    ("CHICKEN RICE", 850),
    ("BAKED POTATO", 625),
    ("TOMATO PASTA", 725),
    ("LENTIL CURRY", 775),
    ("GRAIN BOWL", 800),
];
const SIDES: Stock = &[
    ("GREEN SALAD", 300),
    ("DAILY SOUP", 350),
    ("FRESH FRUIT", 225),
    ("CORN BREAD", 250),
    ("ROAST CARROTS", 325),
];
const PLATES: Stock = &[
    ("ROAST TROUT", 2125),
    ("MUSHROOM TART", 1650),
    ("BRAISED BEEF", 2325),
    ("SQUASH RISOTTO", 1750),
    ("BAKED GNOCCHI", 1700),
    ("HERB CHICKEN", 1975),
];
const SWEETS: Stock = &[
    ("PEAR CRUMBLE", 650),
    ("CHOCOLATE POT", 700),
    ("LEMON TART", 725),
    ("BERRY SORBET", 550),
    ("RICE PUDDING", 600),
];

impl MenuStand {
    /// Both faces of a board and matching stock at a venue carry the same edition.
    /// Supply `IndoorManifest::material_seed()` to recover the printed contents.
    pub fn document(self, material_seed: u64) -> MenuDocument {
        let mut r = stream(
            material_seed,
            u64::from_le_bytes(*b"MenuFood") ^ self.service as u64,
        );
        let (titles, sections) = match self.service {
            MenuService::Coffee => (
                ["CAFE MENU", "COFFEE BAR", "AT THE CAFE"],
                [("FROM THE BAR", DRINKS), ("BAKED TODAY", BAKERY)],
            ),
            MenuService::Canteen => (
                ["LUNCH MENU", "TODAY AT LUNCH", "THE CANTEEN"],
                [("HOT LUNCH", LUNCH), ("ON THE SIDE", SIDES)],
            ),
            MenuService::Restaurant => (
                ["THE SPECIALS", "DAILY MENU", "AT OUR TABLE"],
                [("FROM THE KITCHEN", PLATES), ("TO FINISH", SWEETS)],
            ),
        };
        let title = titles[r.random_range(0..titles.len())];
        let price_level: u16 = r.random_range(80..=135);
        let sections = sections.map(|(section, stock)| {
            let mut stock = stock.to_vec();
            stock.shuffle(&mut r);
            let count = r.random_range(2..=3);
            let rows = stock[..count]
                .iter()
                .map(|&(name, base)| {
                    let price = (u32::from(base) * u32::from(price_level) / 100) as u16;
                    MenuItem {
                        name,
                        price_cents: ((price + 12) / 25) * 25,
                    }
                })
                .collect();
            (section, rows)
        });
        MenuDocument { title, sections }
    }
}
