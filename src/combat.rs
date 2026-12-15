//! Build a public combat observation without the upstream policy driver's
//! equivalence classes, automatic choices, or turn and episode cutoffs.

use serde_json::Value;
use sts2_core::run_manager::RunManager;
use sts2_e2e::{
    contracts,
    env::{self, CombatView, Decision, DecisionKind},
    intent_log::IntentLog,
    snapshot,
};
use sts2_wire::emit;

pub(crate) fn check_indices(state: &sts2_core::CombatState) -> Result<(), String> {
    // The engine narrows selection indices to u8 in release builds. Reject
    // an unrepresentable index before it aliases a different card.
    if let Some(choice) = &state.pending_choice {
        if choice.max_select > 0 && choice.options.len() > usize::from(u8::MAX) + 1 {
            return Err("combat card index exceeds Spire Mentor's u8 selection format".into());
        }
    }
    Ok(())
}

pub(crate) fn decision(
    rm: &RunManager,
    log: &mut IntentLog,
    step: usize,
) -> Result<Decision, String> {
    let state = rm.combat.as_ref().ok_or("missing combat state")?;
    let Value::Array(actions) = emit::legal_actions(state) else {
        return Err("invalid combat action list".into());
    };
    let choice = emit::pending_choice(state);
    let (dtype, kinds) =
        contracts::classify_combat(&actions, choice.is_some()).map_err(|e| e.to_string())?;

    // Keep the true selection indices for execution. Only tokenize the public
    // view, whose hidden piles can be in a different order.
    let bv = snapshot::belief_view(state);
    let d_bv = snapshot::state_dict(&bv)?;
    let visible_choice = emit::pending_choice(&bv);
    let obs_actions = snapshot::obs_actions(&actions, choice.as_ref(), visible_choice.as_ref())?;
    let sel = contracts::combat_selection(visible_choice.as_ref(), &kinds);
    let room = env::fight_room(rm);
    let corpses = snapshot::with_corpse_intents(&bv, &d_bv);
    let snap = log.observe(snapshot::snapshot_from_parts(
        corpses.as_ref().unwrap_or(&d_bv),
        &emit::card_damage_preview(&bv),
        &emit::card_block_preview(&bv),
        visible_choice.as_ref(),
        room,
    ));

    // The tokenizer needs one representative per class. Identity membership
    // keeps every playable copy and every legal target as a separate token.
    Ok(Decision {
        row: step,
        kind: DecisionKind::Combat,
        dtype,
        kinds,
        classes: (0..actions.len()).collect(),
        members: (0..actions.len()).map(|i| vec![i]).collect(),
        keys: Vec::new(),
        actions,
        obs_actions,
        sel,
        event_name: None,
        act: rm.run_state.act_index,
        floor: rm.run_state.total_floor,
        combat: Some(CombatView {
            bv,
            d_bv,
            snap,
            room,
            encounter_id: emit::run_manager::combat_encounter_id(rm),
            turn: i64::from(state.round),
            // The tokenizer ignores the upstream driver's bookkeeping.
            fight: 0,
            fight_row: 0,
        }),
        ooc: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Game;
    use sts2_core::run_manager::{ActionResult, RunAction};
    use sts2_e2e::{build, contracts::ak, tokens};

    fn first_fight() -> Game {
        let mut game = Game::new(42, 0, 0);
        for action in [
            RunAction::EventChoice { idx: 0 },
            RunAction::Move { col: 2 },
        ] {
            assert_eq!(game.run.take_action(action), ActionResult::Advanced);
        }
        game
    }

    #[test]
    fn duplicate_defends_and_a_lone_end_turn_are_policy_actions() {
        let _scope = build::Scope::enter(crate::BUILD);
        let mut rm = first_fight().run;
        let mut cache = tokens::TokCache::new();
        cache.set_chars(true);
        let mut log = IntentLog::new();
        let d = decision(&rm, &mut log, 2).unwrap();
        let hand = &d.combat.as_ref().unwrap().snap["hand"];
        assert_eq!(hand[2], hand[4]);
        assert_eq!(d.actions[2]["card_index"], 2);
        assert_eq!(d.actions[4]["card_index"], 4);
        let row = tokens::encode(&d, &rm, &mut cache).unwrap();
        assert_eq!(row.cls_tok.len(), 6);
        assert_ne!(row.cls_tok[2], row.cls_tok[4]);

        for _ in 0..3 {
            let action = rm.get_available_actions()[0];
            assert_eq!(rm.take_action(action), ActionResult::Advanced);
        }
        let end = decision(&rm, &mut log, 5).unwrap();
        let row = tokens::encode(&end, &rm, &mut cache).unwrap();
        assert_eq!(row.cls_kind, [ak::END_TURN]);
    }

    #[test]
    fn repeated_actions_do_not_end_the_turn_or_the_fight() {
        let _scope = build::Scope::enter(crate::BUILD);
        let mut game = first_fight();
        // Restore the same hand and energy between plays to model a loop.
        // Keep the game, turn and decision history live past both old caps.
        let opening = game.run.combat.clone();
        for step in 0..1_002 {
            game.run.combat.clone_from(&opening);
            let frame = game.frame().unwrap();
            assert_eq!(frame.steps, step);
            assert_eq!(frame.choices, 6);
            assert_eq!(game.actions[2]["hand_idx"], 2);
            game.apply(2).unwrap();
            assert_eq!(game.run.combat.as_ref().unwrap().round, 1);
        }
    }

    #[test]
    fn all_256_card_indices_and_skip_fit_in_one_decision() {
        let _scope = build::Scope::enter(crate::BUILD);
        let mut game = first_fight();
        game.steps = 200_001;
        let option = sts2_core::ChoiceOption {
            card_id: sts2_core::cards::CardId::Bash,
            upgraded: false,
            card_uid: None,
            source_pile: None,
        };
        let state = game.run.combat.as_mut().unwrap();
        state.round = 101;
        state.pending_choice = Some(sts2_core::PendingChoice {
            options: vec![option; 256],
            max_select: 1,
            can_skip: true,
            ..Default::default()
        });
        let frame = game.frame().unwrap();
        assert_eq!(frame.steps, 200_001);
        assert_eq!(frame.choices, 257);
        assert_eq!(game.actions[255]["option"], 255);
        assert_eq!(frame.data.last(), Some(&ak::CHOOSE_DONE));

        // One more card would silently alias selection zero in the engine.
        let state = game.run.combat.as_mut().unwrap();
        let options = &mut state.pending_choice.as_mut().unwrap().options;
        options.push(options[0]);
        assert!(game.frame().is_err_and(|e| e.contains("u8 selection")));
    }
}
