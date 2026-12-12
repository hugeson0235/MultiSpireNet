//! Policy-only Spire Mentor rows -> sparse bags of features, one per visible token.
//! Keep this layout in sync with model.Observation.decode and bump SCHEMA on any change.

use half::f16;
use sts2_e2e::{
    schema::{self, sc, xc, xf, N_CAT, N_CONT, TF_HIDDEN},
    tokens::TokRow,
};

pub const SCHEMA: &str = "public-bags-v1/merged-classes-v1";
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

pub const N_FEATURES: usize = {
    let mut n = SMALL;
    let mut i = 0;
    while i < COLUMNS.len() {
        n += COLUMNS[i].1 as usize;
        i += 1;
    }
    n
};
const _: () = assert!(N_FEATURES <= u16::MAX as usize);

fn public_numeric(col: usize) -> bool {
    // Skip the legacy RL2 summaries, forecasts, tactical estimates and PRIV columns.
    col < sc("RL2_S00") || (xf("R_ACT")..=xf("E_N_INTENTS")).contains(&col) || col >= xf("X_C_RES0")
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
}

pub fn pack(row: TokRow) -> Result<Vec<u8>, String> {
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
    let mut visible = vec![None; row.n_tok()];
    let mut pools = row.pool_tok.iter().enumerate().peekable();
    for (t, slot) in visible.iter_mut().enumerate() {
        if row.tok_flags[t] & TF_HIDDEN != 0 {
            continue;
        }
        *slot = Some(bags.offsets.len() as u16);
        bags.token(
            row.sec[t],
            &row.cat[t * N_CAT..(t + 1) * N_CAT],
            &row.cont[t * N_CONT..(t + 1) * N_CONT],
        )?;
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
    // Little-endian header, offsets, indices, half weights, action indices and kinds.
    let mut data =
        Vec::with_capacity(8 + 4 * (bags.offsets.len() + bags.ids.len()) + 3 * row.cls_tok.len());
    data.extend((bags.offsets.len() as u32).to_le_bytes());
    data.extend((bags.ids.len() as u32).to_le_bytes());
    data.extend(bags.offsets.into_iter().flat_map(u32::to_le_bytes));
    data.extend(bags.ids.into_iter().flat_map(u16::to_le_bytes));
    data.extend(bags.weights.into_iter().flat_map(u16::to_le_bytes));
    for t in row.cls_tok {
        let index = visible[t as usize].ok_or("hidden action representative")?;
        data.extend(index.to_le_bytes());
    }
    data.extend(row.cls_kind);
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
        for cat in [xc("X_FC1"), xc("X_FC2"), xc("X_FC3")] {
            assert!(!COLUMNS.iter().any(|&(column, _, _)| column == cat));
        }
    }
}
