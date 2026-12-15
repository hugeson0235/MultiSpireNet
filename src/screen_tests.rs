//! Exercise player choices through the same action indices as the policy.
use super::{Frame, Game, BUILD};
use sts2_content::{events::dispatch::begin_event_in_entered_room, run_callbacks};
use sts2_core::{
    cards::CardId,
    events::EventId,
    potions::PotionKind,
    run_manager::RunAction,
    runstate::{EventCardRoll, ScreenReward},
    shop::{ShopInventory, ShopPotionEntry, ShopPotionRarity},
    RelicId,
};
use sts2_e2e::build;
use sts2_wire::emit::run_action_from_value;

fn index(game: &Game, action: RunAction) -> Option<usize> {
    game.actions
        .iter()
        .position(|value| run_action_from_value(value).unwrap() == action)
}

fn choose(game: &mut Game, action: RunAction) -> Frame {
    let i = index(game, action)
        .unwrap_or_else(|| panic!("missing {action:?} among {:?}", game.actions));
    let before = game.steps;
    let frame = game.advance(i).unwrap();
    assert_eq!(game.steps, before + 1);
    assert_eq!(frame.choices, game.actions.len());
    frame
}

#[test]
fn reward_order_changes_the_gold_received_with_bowler_hat() {
    let _scope = build::Scope::enter(BUILD);
    for (order, gain) in [([0, 1], 40), ([1, 0], 50)] {
        let mut game = Game::new(42, 0, 0);
        assert!(game.run.run_state.reward_screen);
        let initial = game.run.run_state.gold;
        game.run.debug_open_reward_screen(vec![
            ScreenReward::Gold(40),
            ScreenReward::Relic {
                relic: RelicId::BowlerHat,
                is_wax: false,
            },
        ]);
        game.frame().unwrap();
        assert!(index(&game, RunAction::SkipReward { idx: 0 }).is_some());
        assert!(index(&game, RunAction::ProceedRewards).is_some());
        for idx in order {
            choose(&mut game, RunAction::TakeReward { idx });
        }
        assert_eq!(game.run.run_state.gold - initial, gain);
    }
}

#[test]
fn claws_can_confirm_zero_or_one_specific_card() {
    let _scope = build::Scope::enter(BUILD);
    for take_one in [false, true] {
        let mut game = Game::new(42, 0, 0);
        game.run.debug_open_boss_relic(vec![RelicId::Claws]);
        game.frame().unwrap();
        choose(&mut game, RunAction::PickBossRelic { idx: 0 });
        let original = game.run.run_state.master_deck.clone();
        let mut expected: Vec<_> = original.iter().map(|c| c.card_id).collect();
        if take_one {
            // Select the last starter card, outside the former automatic first six.
            let idx = expected.len() - 1;
            choose(&mut game, RunAction::TransformDeckCard { idx });
            assert_eq!(game.run.run_state.master_deck, original);
            expected[idx] = CardId::Maul;
        }
        choose(&mut game, RunAction::ConfirmDeckSelection);
        assert!(game.run.run_state.pending_claws_selection.is_none());
        let deck = &game.run.run_state.master_deck;
        assert_eq!(deck.iter().map(|c| c.card_id).collect::<Vec<_>>(), expected);
    }
}

#[test]
fn driftwood_rerolls_the_open_offer_only_once() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run.run_state.obtain_relic(RelicId::Driftwood);
    let reward = run_callbacks::roll_event_card_reward(
        &mut game.run.run_state,
        EventCardRoll::CharacterNoUpgrade,
    );
    game.run
        .debug_open_reward_screen(vec![ScreenReward::Card(reward)]);
    game.frame().unwrap();
    choose(&mut game, RunAction::TakeReward { idx: 0 });
    let before = game.run.run_state.rng.rewards.counter();
    choose(&mut game, RunAction::RerollCardReward);
    assert!(game.run.run_state.rng.rewards.counter() > before);
    assert_eq!(game.run.card_reward_options().len(), 3);
    assert!(index(&game, RunAction::RerollCardReward).is_none());
    assert!(index(&game, RunAction::PickCardReward { idx: None }).is_some());
}

#[test]
fn potion_use_and_discard_respect_slots_and_free_space_for_a_purchase() {
    use PotionKind::{BlockPotion, FirePotion, FoulPotion, WeakPotion};
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run.run_state.max_potion_slots = 3;
    for kind in [BlockPotion, FoulPotion, FirePotion] {
        assert!(game.run.run_state.add_potion_to_belt(kind));
    }
    let mut shop = ShopInventory::empty();
    shop.potions.push(ShopPotionEntry {
        potion_rarity: ShopPotionRarity::Common,
        potion_kind: Some(WeakPotion),
        price: 10,
    });
    game.run.debug_open_shop(shop);
    let initial = game.run.run_state.gold;
    game.frame().unwrap();
    let buy = RunAction::ShopBuyPotion { idx: 0 };
    assert!(index(&game, buy).is_none());
    assert!(index(&game, RunAction::UsePotionOutOfCombat { potion_slot: 0 }).is_none());
    choose(
        &mut game,
        RunAction::UsePotionOutOfCombat { potion_slot: 1 },
    );
    assert_eq!(game.run.run_state.gold, initial + 100);
    assert_eq!(game.run.run_state.potions, [BlockPotion, FirePotion]);
    choose(&mut game, buy);
    assert_eq!(
        game.run.run_state.potions,
        [BlockPotion, WeakPotion, FirePotion]
    );
    choose(&mut game, RunAction::DiscardPotion { potion_slot: 2 });
    assert_eq!(game.run.run_state.potions, [BlockPotion, WeakPotion]);
}

#[test]
fn lethal_event_option_remains_selectable_alongside_a_safe_option() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run.debug_set_player(Some(14), None, None);
    game.run
        .debug_enter_event(EventId::RoomFullOfCheese, begin_event_in_entered_room);
    game.frame().unwrap();
    assert!(index(&game, RunAction::EventChoice { idx: 0 }).is_some());
    // Search costs 14 HP, exactly the remaining HP.
    let frame = choose(&mut game, RunAction::EventChoice { idx: 1 });
    assert_eq!(frame.outcome.as_deref(), Some("lost"));
}

#[test]
fn crystal_sphere_exposes_both_tools_and_only_visible_cells() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run
        .debug_enter_event(EventId::CrystalSphere, begin_event_in_entered_room);
    game.frame().unwrap();
    let initial = choose(&mut game, RunAction::EventChoice { idx: 0 });
    // 11x11 minus 24 initially visible cells, each fogged cell has two tools.
    assert_eq!(initial.choices, 194);
    let state = game.run.run_state.pending_crystal_sphere.as_mut().unwrap();
    assert!(state.clicks.is_empty());
    let original = state.rng.clone();
    state.rng = sts2_core::dotnet_rng::Rng::from_seed(8132);
    // Identical screens, different hidden contents must give identical policy inputs.
    assert_eq!(initial.data, game.frame().unwrap().data);
    game.run
        .run_state
        .pending_crystal_sphere
        .as_mut()
        .unwrap()
        .rng = original;
    let small = RunAction::CrystalSphereClick {
        x: 5,
        y: 5,
        big: false,
    };
    assert!(index(
        &game,
        RunAction::CrystalSphereClick {
            x: 0,
            y: 0,
            big: true
        }
    )
    .is_none());
    let second = choose(&mut game, small);
    assert_eq!(second.choices, 192);
    assert!(index(&game, small).is_none());
    let third = choose(
        &mut game,
        RunAction::CrystalSphereClick {
            x: 2,
            y: 5,
            big: true,
        },
    );
    assert_eq!(third.choices, 174);
    choose(
        &mut game,
        RunAction::CrystalSphereClick {
            x: 7,
            y: 7,
            big: false,
        },
    );
    assert!(game.run.run_state.pending_crystal_sphere.is_none());
}

#[test]
fn combat_discard_is_a_distinct_choice() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.frame().unwrap();
    choose(&mut game, RunAction::EventChoice { idx: 0 });
    assert!(game
        .run
        .run_state
        .add_potion_to_belt(PotionKind::BlockPotion));
    let frame = choose(&mut game, RunAction::Move { col: 2 });
    assert!(index(
        &game,
        RunAction::DrinkPotion {
            potion_slot: 0,
            target: None
        }
    )
    .is_some());
    assert_eq!(frame.choices, game.run.get_available_actions().len());
    let after = choose(&mut game, RunAction::DiscardPotion { potion_slot: 0 });
    assert_eq!(frame.choices, after.choices + 2);
    assert_eq!(game.run.combat.as_ref().unwrap().round, 1);
}

#[test]
fn reward_removal_can_be_cancelled_then_taken() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    let original = game.run.run_state.master_deck.clone();
    game.run
        .debug_open_reward_screen(vec![ScreenReward::CardRemoval(1)]);
    game.frame().unwrap();
    choose(&mut game, RunAction::TakeReward { idx: 0 });
    choose(&mut game, RunAction::ConfirmDeckSelection);
    assert_eq!(game.run.run_state.master_deck, original);
    choose(&mut game, RunAction::TakeReward { idx: 0 });
    choose(&mut game, RunAction::RemoveDeckCard { idx: 0 });
    assert_eq!(game.run.run_state.master_deck.len() + 1, original.len());
}

#[test]
fn claws_waits_for_confirmation_even_after_six_picks() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run.debug_open_boss_relic(vec![RelicId::Claws]);
    game.frame().unwrap();
    choose(&mut game, RunAction::PickBossRelic { idx: 0 });
    for _ in 0..6 {
        choose(&mut game, RunAction::TransformDeckCard { idx: 0 });
    }
    assert_eq!(game.actions.len(), 1);
    choose(&mut game, RunAction::ConfirmDeckSelection);
    assert_eq!(
        game.run
            .run_state
            .master_deck
            .iter()
            .filter(|c| c.card_id == CardId::Maul)
            .count(),
        6
    );
}

#[test]
fn final_dialogue_keeps_boss_credit_and_counts_each_proceed() {
    use sts2_core::{
        map::{MapCoord, MapPointType},
        runstate::RoomType,
    };
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    assert!(game.run.run_state.add_visited_coord(
        MapCoord::new(3, 14),
        Some(MapPointType::Boss),
        Some(RoomType::Boss)
    ));
    game.bosses = 1;
    game.run.debug_win_run();
    let mut frame = game.frame().unwrap();
    assert!(frame.outcome.is_none());
    while frame.outcome.is_none() {
        assert_eq!(frame.bosses, 1);
        assert_eq!(frame.choices, 1);
        frame = choose(&mut game, RunAction::EventChoice { idx: 0 });
    }
    assert_eq!(frame.bosses, 1);
    assert_eq!(frame.completed, 1);
    assert_eq!(frame.outcome.as_deref(), Some("won"));
}
