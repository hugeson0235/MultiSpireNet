//! Per-combat progress. Record losses at the HP write so healing, new enemies
//! and later hits in the same action cannot mask them.
use crate::{CombatState, CreatureUid};

pub const LIMIT: u8 = 10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    quiet_rounds: u8,
    lost_hp: bool,
}

impl Progress {
    pub fn note_loss(&mut self) {
        self.lost_hp = true;
    }

    pub fn finish_round(&mut self) {
        self.quiet_rounds = if std::mem::take(&mut self.lost_hp) {
            0
        } else {
            self.quiet_rounds.saturating_add(1)
        };
    }

    #[must_use]
    pub fn stalled(self) -> bool {
        self.quiet_rounds >= LIMIT
    }
}

impl CombatState {
    pub fn note_creature_loss(&mut self, target: CreatureUid) {
        if self.player.creature_uid == Some(target) || self.enemy_uids.contains(&target) {
            self.combat_log.hp_progress.note_loss();
        }
    }
}
