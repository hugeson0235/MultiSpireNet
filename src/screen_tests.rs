//! Exercise player choices through the same action indices as the policy.
use super::{Frame, Game, BUILD};
use sts2_content::{events::dispatch::begin_event_in_entered_room, run_callbacks};
use sts2_core::{
    cards::{CardId, EnchantmentId},
    events::EventId,
    potions::PotionKind,
    run_manager::{Phase, RunAction},
    runstate::{EventCardRoll, RestSiteOption, ScreenReward},
    shop::{ShopInventory, ShopPotionEntry, ShopPotionRarity, ShopRelicEntry, ShopRelicRarity},
    RelicId,
};
use sts2_e2e::build;
use sts2_wire::emit::run_action_from_value;

fn index(game: &Game, action: RunAction) -> Option<usize> {
    game.actions
        .iter()
        .position(|value| run_action_from_value(value).ok() == Some(action))
}

fn choose(game: &mut Game, action: RunAction) -> Frame {
    let i = index(game, action)
        .unwrap_or_else(|| panic!("missing {action:?} among {:?}", game.actions));
    advance(game, i)
}

fn choose_named(game: &mut Game, name: &str) -> Frame {
    let i = game
        .actions
        .iter()
        .position(|value| value["action"] == name)
        .unwrap_or_else(|| panic!("missing {name} among {:?}", game.actions));
    advance(game, i)
}

fn advance(game: &mut Game, i: usize) -> Frame {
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
fn chest_gold_is_paid_on_entry_even_if_the_relic_is_skipped() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    // Enter a real treasure room via the first map row.
    let map = game.run.run_state.current_act_map.as_mut().unwrap();
    let room = map.point(map.start.unwrap()).children[0];
    map.point_mut(room).point_type = sts2_core::map::MapPointType::Treasure;
    let col = map.point(room).coord.col;
    game.frame().unwrap();
    choose(&mut game, RunAction::EventChoice { idx: 0 });
    let gold = game.run.run_state.gold;
    let relics = game.run.run_state.relics.clone();
    choose(&mut game, RunAction::Move { col });
    let paid = game.run.run_state.gold;
    assert!(paid > gold);
    let screen = game.run.reward_screen().unwrap();
    assert_eq!(screen.len(), 1);
    assert!(matches!(screen[0].reward, ScreenReward::ChestRelic(_)));
    assert!(index(&game, RunAction::TakeReward { idx: 0 }).is_some());
    choose(&mut game, RunAction::SkipReward { idx: 0 });
    assert_eq!(game.run.run_state.gold, paid);
    assert_eq!(game.run.run_state.relics, relics);
    assert_eq!(game.run.phase(), Phase::MapChoice);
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
fn reopening_a_card_reward_preserves_the_offer_and_spent_driftwood_reroll() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run.run_state.obtain_relic(RelicId::Driftwood);
    let reward = run_callbacks::roll_event_card_reward(
        &mut game.run.run_state,
        EventCardRoll::CharacterNoUpgrade,
    );
    let deck = game.run.run_state.master_deck.len();
    let gold = game.run.run_state.gold;
    game.run
        .debug_open_reward_screen(vec![ScreenReward::Gold(10), ScreenReward::Card(reward)]);
    game.frame().unwrap();
    let open = RunAction::TakeReward { idx: 1 };
    let back = RunAction::PickCardReward { idx: None };
    choose(&mut game, open);
    let initial = game.run.card_reward_options().to_vec();
    choose(&mut game, back);
    assert_eq!(game.run.phase(), Phase::Rewards);
    assert_eq!(game.run.run_state.gold, gold);
    choose(&mut game, RunAction::TakeReward { idx: 0 });
    assert_eq!(game.run.run_state.gold, gold + 10);
    choose(&mut game, open);
    assert_eq!(game.run.card_reward_options(), initial);
    let before = game.run.run_state.rng.rewards.counter();
    choose(&mut game, RunAction::RerollCardReward);
    let after = game.run.run_state.rng.rewards.counter();
    assert!(after > before);
    let rerolled = game.run.card_reward_options().to_vec();
    assert_eq!(rerolled.len(), 3);
    assert!(index(&game, RunAction::RerollCardReward).is_none());
    choose(&mut game, back);
    assert_eq!(game.run.run_state.master_deck.len(), deck);
    choose(&mut game, open);
    assert_eq!(game.run.card_reward_options(), rerolled);
    assert_eq!(game.run.run_state.rng.rewards.counter(), after);
    assert!(index(&game, RunAction::RerollCardReward).is_none());
    choose(&mut game, RunAction::PickCardReward { idx: Some(1) });
    assert_eq!(game.run.run_state.master_deck.len(), deck + 1);
    assert_eq!(game.run.run_state.master_deck[deck].card_id, rerolled[1]);
    assert!(index(&game, open).is_none());
}

#[test]
fn smith_can_cancel_and_then_upgrade_the_only_candidate() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run.run_state.master_deck.truncate(1);
    let options = game.run.debug_enter_rest_site(vec![]);
    let smith = RunAction::RestOption {
        idx: options
            .iter()
            .position(|o| matches!(o, RestSiteOption::Smith { enabled: true }))
            .unwrap(),
    };
    game.frame().unwrap();
    let campfire = game.actions.clone();
    assert_eq!(choose(&mut game, smith).choices, 2);
    choose(&mut game, RunAction::ConfirmDeckSelection);
    assert_eq!(game.actions, campfire);
    assert!(!game.run.run_state.master_deck[0].upgraded);
    choose(&mut game, smith);
    choose(&mut game, RunAction::SmithCard { idx: 0 });
    assert!(game.run.run_state.master_deck[0].upgraded);
    assert_eq!(game.run.phase(), Phase::MapChoice);
}

#[test]
fn smith_can_upgrade_a_specific_copy_beyond_the_byte_boundary() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    let card = game.run.run_state.master_deck[0];
    game.run.run_state.master_deck = vec![card; 300];
    let options = game.run.debug_enter_rest_site(vec![]);
    let idx = options
        .iter()
        .position(|o| matches!(o, RestSiteOption::Smith { enabled: true }))
        .unwrap();
    game.frame().unwrap();
    assert_eq!(
        choose(&mut game, RunAction::RestOption { idx }).choices,
        301
    );
    choose(&mut game, RunAction::SmithCard { idx: 299 });
    let deck = &game.run.run_state.master_deck;
    assert!(deck[299].upgraded);
    assert!(deck[..299].iter().all(|c| !c.upgraded));
}

#[test]
fn cook_can_cancel_before_or_after_one_pick_and_only_commits_on_two() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run.run_state.obtain_relic(RelicId::MeatCleaver);
    let options = game.run.debug_enter_rest_site(vec![]);
    let cook = RunAction::RestOption {
        idx: options
            .iter()
            .position(|o| matches!(o, RestSiteOption::Cook { enabled: true }))
            .unwrap(),
    };
    game.frame().unwrap();
    let campfire = game.actions.clone();
    let deck = game.run.run_state.master_deck.clone();
    let hp = game.run.run_state.max_hp;
    for pick_first in [false, true] {
        choose(&mut game, cook);
        if pick_first {
            choose(&mut game, RunAction::RemoveDeckCard { idx: 0 });
            assert_eq!(game.run.deck_select_picked(), &[0]);
            assert_eq!(game.run.run_state.master_deck, deck);
        }
        choose(&mut game, RunAction::ConfirmDeckSelection);
        assert_eq!(game.actions, campfire);
        assert_eq!(game.run.run_state.master_deck, deck);
        assert_eq!(game.run.run_state.max_hp, hp);
        assert!(game.run.deck_select_picked().is_empty());
        assert_eq!(game.run.run_state.pending_post_removal_max_hp_gain, 0);
    }
    choose(&mut game, cook);
    choose(
        &mut game,
        RunAction::RemoveDeckCard {
            idx: deck.len() - 1,
        },
    );
    choose(&mut game, RunAction::RemoveDeckCard { idx: 0 });
    assert_eq!(game.run.run_state.master_deck, deck[1..deck.len() - 1]);
    assert_eq!(game.run.run_state.max_hp, hp + 5);
    assert_eq!(game.run.phase(), Phase::MapChoice);
}

#[test]
fn optional_shop_enchantments_allow_zero_partial_or_all_three_picks() {
    let _scope = build::Scope::enter(BUILD);
    for (relic, enchantment) in [
        (RelicId::GnarledHammer, EnchantmentId::Sharp),
        (RelicId::Kifuda, EnchantmentId::Adroit),
    ] {
        for count in 0..=3 {
            let mut game = Game::new(42, 0, 0);
            let mut shop = ShopInventory::empty();
            shop.relics.push(ShopRelicEntry {
                relic_rarity: ShopRelicRarity::Shop,
                relic_id: Some(relic),
                price: 10,
            });
            game.run.debug_open_shop(shop);
            game.frame().unwrap();
            choose(&mut game, RunAction::ShopBuyRelic { idx: 0 });
            for _ in 0..count {
                let idx = game.run.enchant_eligible_deck_indices().len() - 1;
                choose(&mut game, RunAction::EnchantDeckCard { idx });
            }
            if count < 3 {
                choose_named(&mut game, "finish_enchant");
            }
            assert!(game.run.run_state.pending_deck_enchants.is_empty());
            assert!(index(&game, RunAction::LeaveShop).is_some());
            assert!(!game.actions.iter().any(|a| a["action"] == "finish_enchant"));
            assert_eq!(
                game.run
                    .run_state
                    .master_deck
                    .iter()
                    .filter(|c| c.enchantment(enchantment) > 0)
                    .count(),
                count
            );
        }
    }
}

#[test]
fn trial_double_down_requires_confirmation_and_cancel_keeps_both_options() {
    let _scope = build::Scope::enter(BUILD);
    let mut game = Game::new(42, 0, 0);
    game.run
        .debug_enter_event(EventId::Trial, begin_event_in_entered_room);
    game.frame().unwrap();
    let hp = game.run.run_state.current_hp;
    let second = RunAction::EventChoice { idx: 1 };
    choose(&mut game, second); // Reject
    let rejected = game.actions.clone();
    assert!(index(&game, RunAction::EventChoice { idx: 0 }).is_some());
    let popup = choose(&mut game, second); // Double Down
    assert_eq!(popup.choices, 2);
    assert!(popup.outcome.is_none());
    assert_eq!(game.actions[0]["action"], "cancel_abandon");
    assert_eq!(game.actions[1]["action"], "confirm_abandon");
    assert_eq!(game.run.run_state.current_hp, hp);
    choose_named(&mut game, "cancel_abandon");
    assert_eq!(game.run.run_state.current_hp, hp);
    assert_eq!(game.actions, rejected);
    choose(&mut game, second);
    let loss = choose_named(&mut game, "confirm_abandon");
    assert_eq!(game.run.run_state.current_hp, 0);
    assert_eq!(loss.outcome.as_deref(), Some("lost"));
    assert_eq!(loss.choices, 0);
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
