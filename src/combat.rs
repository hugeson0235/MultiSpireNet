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

// The engine emits one row per unpicked card in offer order. Its legacy
// byte field cannot identify cards past slot 255. Restore their real indices
// before both the public belief projection and creation of execution actions.
fn restore_wide_indices(
    state: &sts2_core::CombatState,
    actions: &mut [Value],
) -> Result<(), String> {
    let Some(choice) = state
        .pending_choice
        .as_ref()
        .filter(|c| c.options.len() > 256)
    else {
        return Ok(());
    };
    if choice.max_select == 0 || choice.picked.len() >= usize::from(choice.max_select) {
        return Ok(());
    }
    let mut indices = (0..choice.options.len())
        .filter(|&i| !u8::try_from(i).is_ok_and(|slot| choice.picked.contains(&slot)));
    for action in actions {
        if action["selection"]
            .as_array()
            .is_some_and(|s| !s.is_empty())
        {
            let index = indices.next().ok_or("unexpected combat selection row")?;
            action["index"] = Value::from(index);
            action["selection"][0] = Value::from(index);
        }
    }
    if indices.next().is_some() {
        return Err("missing combat selection row".into());
    }
    Ok(())
}

pub(crate) fn decision(
    rm: &RunManager,
    log: &mut IntentLog,
    step: usize,
) -> Result<Decision, String> {
    let state = rm.combat.as_ref().ok_or("missing combat state")?;
    let Value::Array(mut actions) = emit::legal_actions(state) else {
        return Err("invalid combat action list".into());
    };
    restore_wide_indices(state, &mut actions)?;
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
    use sts2_core::{
        cards::{CardId, PileKind},
        run_manager::{ActionResult, RunAction},
        CardUid, ChoiceKind, ChoiceOption, CombatState,
    };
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
    fn ten_quiet_rounds_ignore_pet_and_block_damage() {
        use sts2_core::{
            combat_loop,
            hooks::{CreatureRef, ValueProps},
        };
        let _scope = build::Scope::enter(crate::BUILD);
        let mut state = first_fight().run.combat.unwrap();
        for _ in 0..9 {
            state.combat_log.hp_progress.finish_round();
            assert!(!state.combat_log.hp_progress.stalled());
        }
        let mut blocked = state.clone();
        blocked.player.block = 99;
        let hp = blocked.player.current_hp;
        combat_loop::apply_damage_to_player(
            &mut blocked,
            CreatureRef::Nobody,
            1,
            ValueProps::UNPOWERED,
            None,
        );
        assert_eq!(blocked.player.current_hp, hp);
        blocked.combat_log.hp_progress.finish_round();
        assert!(blocked.combat_log.hp_progress.stalled());

        let pet = state.restore_osty(10, 10, 0);
        state.note_creature_loss(pet);
        state.combat_log.hp_progress.finish_round();
        assert!(state.combat_log.hp_progress.stalled());
    }

    #[test]
    fn doom_followed_by_a_revive_breaks_the_streak() {
        use sts2_core::{hooks, potions::PotionKind};
        let _scope = build::Scope::enter(crate::BUILD);
        let mut state = first_fight().run.combat.unwrap();
        for _ in 0..9 {
            state.combat_log.hp_progress.finish_round();
        }
        state.player.current_hp = 1;
        state.sync_creature_current_hp_from_player();
        state.player.potions.push(PotionKind::FairyInABottle);
        hooks::doom_kill(&mut state, hooks::CreatureRef::Player);
        assert!(state.player.current_hp > 1);
        state.combat_log.hp_progress.finish_round();
        assert!(!state.combat_log.hp_progress.stalled());
    }

    #[test]
    fn a_real_hp_drop_resets_the_streak_even_if_healed() {
        use sts2_core::{
            combat_loop, damage,
            hooks::{CreatureRef, ValueProps},
        };
        let _scope = build::Scope::enter(crate::BUILD);
        for player in [false, true] {
            let mut state = first_fight().run.combat.unwrap();
            for _ in 0..9 {
                state.combat_log.hp_progress.finish_round();
            }
            let props = ValueProps::UNBLOCKABLE.union(ValueProps::UNPOWERED);
            let target = if player {
                let hp = state.player.current_hp;
                combat_loop::apply_damage_to_player(
                    &mut state,
                    CreatureRef::Nobody,
                    1,
                    props,
                    None,
                );
                assert_eq!(state.player.current_hp, hp - 1);
                state.player.creature_uid.unwrap()
            } else {
                let enemy = state.enemy_uids[0];
                assert_eq!(
                    damage::apply_damage(&mut state, CreatureRef::Nobody, enemy, 1, props, None),
                    1
                );
                enemy
            };
            assert_eq!(state.creature_heal(target, 1), 1);
            // Finish the damaged round, then nine untouched rounds.
            for _ in 0..10 {
                state.combat_log.hp_progress.finish_round();
                assert!(!state.combat_log.hp_progress.stalled());
            }
            state.combat_log.hp_progress.finish_round();
            assert!(state.combat_log.hp_progress.stalled());
        }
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

    fn add(state: &mut CombatState, id: CardId) -> CardUid {
        let mut card = sts2_content::cards::v0111::card_pod_for(id, false, crate::BUILD).unwrap();
        let uid = CardUid::new(state.cards.len() as u32 + 1).unwrap();
        card.uid = uid;
        state.cards.push(card);
        uid
    }

    #[test]
    fn wide_card_offer_preserves_skip_and_the_last_card() {
        let _scope = build::Scope::enter(crate::BUILD);
        let mut game = first_fight();
        game.steps = 200_001;
        let mut options = vec![
            ChoiceOption {
                card_id: CardId::Bash,
                upgraded: false,
                card_uid: None,
                source_pile: None,
            };
            301
        ];
        options[300].card_id = CardId::Purity;
        let state = game.run.combat.as_mut().unwrap();
        state.round = 101;
        state.request_card_choice(ChoiceKind::AddGeneratedToHand, options, 0, 1, true);
        let frame = game.frame().unwrap();
        assert_eq!(frame.steps, 200_001);
        assert_eq!(frame.choices, 302);
        assert_eq!(game.actions[255]["option"], 255);
        assert_eq!(game.actions[300]["option"], 300);
        assert_eq!(frame.data.last(), Some(&ak::CHOOSE_DONE));
        game.advance(300).unwrap();
        let state = game.run.combat.as_ref().unwrap();
        let uid = state.player.hand.last().unwrap();
        assert_eq!(
            state.cards[uid.0.get() as usize - 1].card_id,
            CardId::Purity
        );
    }

    #[test]
    fn wide_multi_pick_keeps_card_identity_and_prior_picks() {
        let _scope = build::Scope::enter(crate::BUILD);
        let mut game = first_fight();
        let state = game.run.combat.as_mut().unwrap();
        let options: Vec<_> = (0..300)
            .map(|_| {
                let uid = add(state, CardId::Bash);
                state.player.discard.push(uid);
                ChoiceOption {
                    card_id: CardId::Bash,
                    upgraded: false,
                    card_uid: Some(uid),
                    source_pile: Some(PileKind::Discard),
                }
            })
            .collect();
        let last = options[299].card_uid.unwrap();
        let first = options[0].card_uid.unwrap();
        state.request_card_choice(ChoiceKind::AddFromDiscardToHand, options, 2, 2, false);
        assert_eq!(game.frame().unwrap().choices, 300);
        assert_eq!(game.advance(299).unwrap().choices, 299);
        // The first card moved into the slot vacated by the last card.
        assert_eq!(game.actions[298]["option"], 299);
        game.advance(298).unwrap();
        let state = game.run.combat.as_ref().unwrap();
        assert!(state.player.hand.ends_with(&[last, first]));
        assert!(state.pending_choice.is_none());
    }

    fn play_havoc(inline: bool, vakuu: bool) -> Game {
        let mut game = first_fight();
        let state = game.run.combat.as_mut().unwrap();
        state.autoplay_inline_resolve = inline;
        state.vakuu_selector = vakuu;
        let havoc = add(state, CardId::Havoc);
        let purity = add(state, CardId::Purity);
        state.player.hand.insert(0, havoc);
        state.player.draw.insert(0, purity);
        game.frame().unwrap();
        assert_eq!(game.actions[0]["hand_idx"], 0);
        game.advance(0).unwrap();
        game
    }

    #[test]
    fn inline_autoplay_offers_skip_and_each_pick_then_resumes_once() {
        let _scope = build::Scope::enter(crate::BUILD);
        for picks in [vec![0], vec![5, 2, 0], vec![4, 2, 1]] {
            let mut game = play_havoc(true, false);
            assert!(matches!(game.pending, Some(crate::Pending::Inline(_))));
            let mut reference = play_havoc(false, false);
            assert!(reference.pending.is_none());
            assert_eq!(game.actions.len(), 6);
            assert!(game.actions[0]["option"].is_null());
            for i in picks {
                assert_eq!(game.actions, reference.actions);
                let frame = game.advance(i).unwrap();
                let expected = reference.advance(i).unwrap();
                assert_eq!(frame.steps, expected.steps);
                assert_eq!(frame.data, expected.data);
            }
            assert!(game.pending.is_none());
            let state = game.run.combat.as_ref().unwrap();
            let other = reference.run.combat.as_ref().unwrap();
            assert!(state.player.play.is_empty());
            assert_eq!(state.player.hand, other.player.hand);
            assert_eq!(state.player.exhaust, other.player.exhaust);
            assert_eq!(state.player.energy, other.player.energy);
            assert_eq!(
                state.player.cards_played_this_turn,
                other.player.cards_played_this_turn
            );
        }
    }

    #[test]
    fn prompt_during_combat_setup_uses_the_new_floor_and_replays_the_move() {
        fn start() -> Game {
            let mut game = Game::new(42, 0, 0);
            let mut callbacks = *game.run.content_callbacks();
            callbacks.build_combat_for_room = Some(|_, _, _| {
                let mut state = first_fight().run.combat.unwrap();
                let options = [CardId::Bash, CardId::Purity]
                    .into_iter()
                    .map(|card_id| ChoiceOption {
                        card_id,
                        upgraded: false,
                        card_uid: None,
                        source_pile: None,
                    })
                    .collect();
                state.request_card_choice(ChoiceKind::AddGeneratedToHand, options, 1, 1, false);
                sts2_core::combat_loop::resolve_inline_auto_play_choices(&mut state);
                Some(state)
            });
            game.run = game.run.with_content_callbacks(callbacks);
            game
        }
        let _scope = build::Scope::enter(crate::BUILD);
        let mut game = start();
        game.frame().unwrap();
        let map = game.advance(0).unwrap();
        let enter = game
            .actions
            .iter()
            .position(|a| {
                sts2_wire::emit::run_action_from_value(a).ok() == Some(RunAction::Move { col: 2 })
            })
            .unwrap();
        let choice = game.advance(enter).unwrap();
        assert_eq!(game.run.phase(), sts2_core::run_manager::Phase::Combat);
        assert_eq!(choice.floor, map.floor + 1);
        assert_eq!(choice.completed, map.floor);
        assert_eq!(choice.choices, 2);
        let mut restored = start();
        let replay = restored.restore(vec![0, enter]).unwrap();
        assert_eq!(choice.data, replay.data);
        let result = game.advance(1).unwrap();
        assert_eq!(result.data, restored.advance(1).unwrap().data);
        assert_eq!(result.floor, choice.floor);
        assert_eq!(result.completed, choice.completed);
        assert_eq!(result.steps, 3);
        let state = game.run.combat.as_ref().unwrap();
        let uid = state.player.hand.last().unwrap();
        assert_eq!(
            state.cards[uid.0.get() as usize - 1].card_id,
            CardId::Purity
        );
    }

    #[test]
    fn nested_headbutt_returns_one_discard_automatically_and_asks_for_more() {
        let _scope = build::Scope::enter(crate::BUILD);
        for count in [1, 2, 300] {
            let mut game = first_fight();
            let state = game.run.combat.as_mut().unwrap();
            state.autoplay_inline_resolve = true;
            let havoc = add(state, CardId::Havoc);
            let headbutt = add(state, CardId::Headbutt);
            state.player.hand.insert(0, havoc);
            state.player.draw.insert(0, headbutt);
            for _ in 0..count {
                let uid = add(state, CardId::Bash);
                state.player.discard.push(uid);
            }
            let last = state.player.discard[count - 1];
            game.frame().unwrap();
            let frame = game.advance(0).unwrap();
            if count > 1 {
                assert_eq!(frame.choices, count);
                assert!(matches!(game.pending, Some(crate::Pending::Inline(_))));
                game.advance(count - 1).unwrap();
            }
            assert_eq!(game.steps, 1 + usize::from(count > 1));
            assert!(game.pending.is_none());
            let state = game.run.combat.as_ref().unwrap();
            assert_eq!(state.player.draw[0], last);
            assert!(state.player.play.is_empty());
        }
    }

    #[test]
    fn game_owned_vakuu_and_forced_hand_selections_stay_automatic() {
        let _scope = build::Scope::enter(crate::BUILD);
        let mut game = play_havoc(true, true);
        assert!(game.pending.is_none());
        let state = game.run.combat.as_mut().unwrap();
        assert!(state.pending_choice.is_none());
        assert_eq!(state.player.hand.len(), 2);
        state.vakuu_selector = false;
        let options = state
            .player
            .hand
            .iter()
            .map(|uid| ChoiceOption {
                card_id: state.cards[uid.0.get() as usize - 1].card_id,
                upgraded: false,
                card_uid: Some(*uid),
                source_pile: Some(PileKind::Hand),
            })
            .collect();
        state.request_card_choice(ChoiceKind::ExhaustFromHand, options, 2, 2, false);
        assert!(state.pending_choice.is_none());
        assert!(state.player.hand.is_empty());
        assert_eq!(game.steps, 1);
    }
}
