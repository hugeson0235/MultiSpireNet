//! Policy-only Spire Mentor rows -> sparse bags of features, one per visible token.
//! Keep this layout in sync with model.Observation.decode and bump SCHEMA on any change.

use crate::prompts::{Prompt, SPHERE_BIG, SPHERE_SMALL};
use half::f16;
use sts2_content::events::crystal_sphere::{pending_screen, GRID_SIZE};
use sts2_core::run_manager::RunManager;
use sts2_e2e::{
    contracts::ak,
    schema::{self, sc, xc, xf, N_CAT, N_CONT, TF_HIDDEN, TF_OPTION},
    tokens::TokRow,
    vocab::{self, Reg},
};

pub const SCHEMA: &str = "public-bags-v2/player-actions-v2";
const VOCAB: usize = 4096;
const SECTIONS: usize = schema::SECTIONS.len();
const NUMERIC: usize = SECTIONS;
const IDS: usize = NUMERIC + N_CONT;
const SMALL: usize = IDS + 3 * VOCAB;

// S_ctx uses the last index for padding. The extended columns use zero.
// Content is already encoded by X_ID_MAIN/MOD/REL. No teacher or forecast inputs.
const COLUMNS: [(usize, i16, i16); 16] = [
    (schema::slot("upgraded"), 4, 3),
    (schema::slot("affliction"), 11, 10),
    (schema::slot("intent"), 16, 15),
    (schema::slot("enemy_slot"), 7, 6),
    (schema::slot("hand_slot"), 14, 13),
    (schema::slot("choice_kind"), 33, 32),
    (schema::slot("card_type"), 8, 7),
    (schema::slot("choice_pile"), 8, 7),
    (xc("X_DTYPE"), 64, 0),
    (xc("X_KIND"), 128, 0),
    (xc("X_ROOM"), 16, 0),
    (xc("X_POS"), 64, 0),
    (xc("X_RES0"), 16, 0),
    (xc("X_RES1"), 16, 0),
    (xc("X_RES2"), 16, 0),
    (xc("X_RES3"), 16, 0),
];

const SPHERE_X: usize = {
    let mut n = SMALL;
    let mut i = 0;
    while i < COLUMNS.len() {
        n += COLUMNS[i].1 as usize;
        i += 1;
    }
    n
};
// Shared coordinates let a click refer to a visible board cell. No value,
// coverage, location priors or guesses about the fogged cells are provided.
const SPHERE_Y: usize = SPHERE_X + GRID_SIZE as usize;
const TILE: usize = SPHERE_Y + GRID_SIZE as usize;
const TILES: [&str; 11] = [
    "relic",
    "rare_potion",
    "uncommon_potion",
    "common_potion",
    "rare_card_reward",
    "uncommon_card_reward",
    "common_card_reward",
    "curse",
    "big_gold",
    "gold",
    "empty",
];
const FOG: usize = TILE + TILES.len();
const REMAINING: usize = FOG + 1;
const INITIAL: usize = REMAINING + 1;
const PART_X: usize = INITIAL + 1;
const PART_Y: usize = PART_X + 1;
const BELT_SLOT: usize = PART_Y + 1;
pub const N_FEATURES: usize = BELT_SLOT + 1;
const _: () = assert!(N_FEATURES <= u16::MAX as usize);

fn public_numeric(col: usize) -> bool {
    // Skip the legacy RL2 summaries, forecasts, tactical estimates and PRIV columns.
    const CHARACTER_STATS: [usize; 5] = [
        xf("C_ORB_PASSIVE"),
        xf("C_ORB_EVOKE"),
        xf("C_STAR_COST"),
        xf("S_DISCARDS_TURN"),
        xf("S_ATTACKS_TURN"),
    ];
    col < sc("RL2_S00")
        || (xf("R_ACT")..=xf("E_N_INTENTS")).contains(&col)
        || CHARACTER_STATS.contains(&col)
}

#[derive(Default)]
struct Bags {
    offsets: Vec<u32>,
    ids: Vec<u16>,
    weights: Vec<u16>,
}

impl Bags {
    fn push(&mut self, id: usize, weight: f16) {
        self.ids.push(id as u16);
        self.weights.push(weight.to_bits());
    }

    fn token(&mut self, section: u8, cat: &[i16], cont: &[u16]) -> Result<(), String> {
        self.offsets.push(self.ids.len() as u32);
        self.push(section as usize, f16::ONE);
        for (i, col) in [xc("X_ID_MAIN"), xc("X_ID_MOD"), xc("X_ID_REL")]
            .into_iter()
            .enumerate()
        {
            let id = cat[col] as usize;
            if id >= VOCAB {
                return Err(format!("invalid content id {id}"));
            }
            if id > 0 {
                self.push(IDS + VOCAB * i + id, f16::ONE);
            }
        }
        let mut base = SMALL;
        for (col, size, absent) in COLUMNS {
            let value = cat[col];
            if !(0..size).contains(&value) {
                return Err(format!("invalid categorical value {value} in column {col}"));
            }
            if value != absent {
                self.push(base + value as usize, f16::ONE);
            }
            base += size as usize;
        }
        for (col, &bits) in cont.iter().enumerate() {
            if bits & 0x7fff == 0 || !public_numeric(col) {
                continue;
            }
            let v = f16::from_bits(bits).to_f32();
            if !v.is_finite() {
                return Err(format!("non-finite column {col}"));
            }
            self.push(NUMERIC + col, f16::from_f32(v.signum() * v.abs().ln_1p()));
        }
        Ok(())
    }

    fn coordinates(&mut self, x: usize, y: usize) -> Result<(), String> {
        if x >= GRID_SIZE as usize || y >= GRID_SIZE as usize {
            return Err("invalid Crystal Sphere coordinate".into());
        }
        self.push(SPHERE_X + x, f16::ONE);
        self.push(SPHERE_Y + y, f16::ONE);
        Ok(())
    }

    fn board(&mut self, rm: &RunManager) -> Result<(), String> {
        let screen = pending_screen(&rm.run_state).ok_or("missing Crystal Sphere view")?;
        for (x, y, fog, piece) in screen.cells {
            self.offsets.push(self.ids.len() as u32);
            self.push(schema::sec("RES_OPT_SPHERE") as usize, f16::ONE);
            self.coordinates(x as usize, y as usize)?;
            self.push(REMAINING, f16::from_f32(screen.divinations_left as f32));
            self.push(INITIAL, f16::from_f32(screen.divinations_total as f32));
            if fog {
                self.push(FOG, f16::ONE);
            } else {
                let name = piece
                    .as_ref()
                    .map_or("empty", |p| p.kind.trim_start_matches("crystal_sphere_"));
                let tile = TILES
                    .iter()
                    .position(|&s| s == name)
                    .ok_or("unknown sphere item")?;
                self.push(TILE + tile, f16::ONE);
                if let Some(p) = piece {
                    self.push(PART_X, f16::from_f32(p.part.0 as f32));
                    self.push(PART_Y, f16::from_f32(p.part.1 as f32));
                }
            }
        }
        Ok(())
    }
}

pub fn pack(row: TokRow, prompt: &Prompt, rm: &RunManager) -> Result<Vec<u8>, String> {
    if !row.psec.is_empty()
        || !row.pcat.is_empty()
        || !row.pcont.is_empty()
        || !row.ppool_tok.is_empty()
        || !row.ppool_vid.is_empty()
        || !row.ppool_w.is_empty()
    {
        return Err("unexpected privileged observation".into());
    }
    let mut bags = Bags::default();
    // Both tokenizers put all action tokens last. Use their actual offsets
    // rather than the legacy u16 class table, which saturates on large rows.
    let n = prompt.decision.actions.len();
    if n == 0 || row.cls_kind.len() != n || row.n_tok() < n {
        return Err("unaligned policy action list".into());
    }
    let first = row.n_tok() - n;
    let mut indices = Vec::with_capacity(n + prompt.discards.len());
    let mut pools = row.pool_tok.iter().enumerate().peekable();
    for t in 0..row.n_tok() {
        if t >= first {
            if row.tok_flags[t] & (TF_OPTION | TF_HIDDEN) != TF_OPTION {
                return Err("missing visible action token".into());
            }
            indices.push(u32::try_from(bags.offsets.len()).map_err(|e| e.to_string())?);
        }
        if row.tok_flags[t] & TF_HIDDEN != 0 {
            continue;
        }
        bags.token(
            row.sec[t],
            &row.cat[t * N_CAT..(t + 1) * N_CAT],
            &row.cont[t * N_CONT..(t + 1) * N_CONT],
        )?;
        if t >= first {
            let i = t - first;
            let a = &prompt.decision.obs_actions[i];
            match row.cls_kind[i] {
                SPHERE_BIG | SPHERE_SMALL => bags.coordinates(
                    a["x"].as_u64().ok_or("missing sphere x")? as usize,
                    a["y"].as_u64().ok_or("missing sphere y")? as usize,
                )?,
                ak::USE_POTION_OOC | ak::DISCARD_POTION => {
                    let slot = a["potion_slot"].as_u64().ok_or("missing potion slot")?;
                    bags.push(BELT_SLOT, f16::from_f32(slot as f32 + 1.0));
                }
                _ => {}
            }
        }
        while let Some((i, _)) = pools.next_if(|(_, tok)| **tok as usize == t) {
            let id = row.pool_vid[i] as usize;
            let weight = f16::from_bits(row.pool_w[i]);
            if id >= VOCAB || !weight.is_finite() {
                return Err("invalid pooled feature".into());
            }
            bags.push(IDS + id, weight);
        }
    }
    if pools.next().is_some() {
        return Err("pool tokens out of order".into());
    }
    let mut kinds = row.cls_kind;
    for action in &prompt.discards {
        let slot = action["potion_slot"]
            .as_u64()
            .ok_or("missing discard slot")? as usize;
        let potion = rm
            .combat
            .as_ref()
            .and_then(|cs| cs.player.potions.get(slot))
            .ok_or("missing combat potion")?;
        indices.push(u32::try_from(bags.offsets.len()).map_err(|e| e.to_string())?);
        kinds.push(ak::DISCARD_POTION);
        bags.offsets.push(bags.ids.len() as u32);
        bags.push(schema::sec("RES_OPT_POTION_USE") as usize, f16::ONE);
        bags.push(BELT_SLOT, f16::from_f32(slot as f32 + 1.0));
        let id = vocab::load().id(Reg::Potion, Some(&format!("{potion:?}")));
        bags.push(IDS + usize::from(id), f16::ONE);
    }
    if rm.run_state.pending_crystal_sphere.is_some() {
        bags.board(rm)?;
    }
    // Little-endian header, offsets, indices, half weights, action indices and kinds.
    let mut data =
        Vec::with_capacity(8 + 4 * (bags.offsets.len() + bags.ids.len()) + 5 * indices.len());
    data.extend(
        u32::try_from(bags.offsets.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    data.extend(
        u32::try_from(bags.ids.len())
            .map_err(|e| e.to_string())?
            .to_le_bytes(),
    );
    data.extend(bags.offsets.into_iter().flat_map(u32::to_le_bytes));
    data.extend(bags.ids.into_iter().flat_map(u16::to_le_bytes));
    data.extend(bags.weights.into_iter().flat_map(u16::to_le_bytes));
    data.extend(indices.into_iter().flat_map(u32::to_le_bytes));
    data.extend(kinds);
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitelist_excludes_forecasts_private_fields_and_legacy_summaries() {
        assert!(public_numeric(sc("HP")));
        assert!(public_numeric(xf("O_PRICE")));
        assert!(!public_numeric(sc("RL2_S00")));
        assert!(!public_numeric(sc("RL2_X23")));
        assert!(!public_numeric(xf("E_F1_CERT")));
        assert!(!public_numeric(xf("S_HP_LOSS_END")));
        assert!(!public_numeric(xf("P_ROOMS_EVENT")));
        assert!(public_numeric(xf("C_STAR_COST")));
        assert!(public_numeric(xf("S_ATTACKS_TURN")));
        for column in [xf("E_DOOMED"), xf("E_DIES_FIRST"), xf("S_PLAYER_DOOMED")] {
            assert!(!public_numeric(column));
        }
        for cat in [xc("X_FC1"), xc("X_FC2"), xc("X_FC3")] {
            assert!(!COLUMNS.iter().any(|&(column, _, _)| column == cat));
        }
    }
}
