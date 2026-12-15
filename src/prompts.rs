//! Expose the run manager's choices without running the upstream student driver.
//! The tokenizer accepts singleton classes, so every action retains its own index.
use serde_json::{json, Value};
use sts2_core::run_manager::{Phase, RunManager};
use sts2_e2e::{
    contracts::{self, ak, dt, Selection},
    env::{self, Decision, DecisionKind, OocView},
    intent_log::IntentLog,
};
use sts2_wire::emit::{names::phase_str, run_manager as wire};

use crate::{combat, Pending};

// Spare IDs in the pinned tokenizer. Kinds are categories, not action indices.
const REROLL: u8 = 64;
const CONFIRM: u8 = 65;
pub const SPHERE_SMALL: u8 = 66;
pub const SPHERE_BIG: u8 = 67;
const FINISH_ENCHANT: u8 = 68;
const CANCEL_ABANDON: u8 = 69;
const CONFIRM_ABANDON: u8 = 70;
const SPHERE: u8 = 42;
const ABANDON: u8 = 43;

pub fn configure(run: &mut RunManager) {
    let state = &mut run.run_state;
    state.reward_screen = true;
    state.card_reward_skip_returns = true;
    state.deck_select_screens = true;
    state.ooc_potion_actions = true;
    state.card_reward_reroll = true;
    state.crystal_sphere_digger = false;
    state.crystal_sphere_screen = true;
    state.withhold_abandon_run_options = false;
    state.offer_lethal_event_options = true;
    state.offer_abandon_run_options = true;
    state.smith_single_card_screen = true;
    state.architect_epilogue = true;
}

// The engine treats choosing Double Down as accepting its confirmation.
// Leave the event page intact until the player answers the modal.
pub fn opens_abandon_popup(rm: &RunManager, action: &Value) -> bool {
    if rm.run_state.current_event != Some(sts2_core::events::EventId::Trial)
        || action["action"] != "event_choice"
    {
        return false;
    }
    let Some(idx) = action["idx"].as_u64() else {
        return false;
    };
    wire::event_options(rm).is_some_and(|options| {
        options
            .get(idx as usize)
            .is_some_and(|(id, _)| id == "double_down")
    })
}

// Execution uses the engine's original order. The tokenizer only sees the public
// version of the options. Combat discards exist on the run menu, outside the
// combat tokenizer's one-to-one mapping to combat actions.
pub struct Prompt {
    pub decision: Decision,
    pub discards: Vec<Value>,
}

impl Prompt {
    pub fn actions(self) -> Result<Vec<Value>, String> {
        if !self.decision.is_combat() {
            return Ok(self.decision.actions);
        }
        let mut actions = self
            .decision
            .actions
            .iter()
            .map(env::combat_to_rm)
            .collect::<Result<Vec<_>, _>>()?;
        actions.extend(self.discards);
        Ok(actions)
    }
}

pub fn current(
    rm: &mut RunManager,
    log: &mut IntentLog,
    step: usize,
    grant_picks: i64,
    pending: Option<&Pending>,
) -> Result<Prompt, String> {
    match pending {
        Some(Pending::Abandon(_)) => {
            let buttons = vec![
                json!({"action":"cancel_abandon"}),
                json!({"action":"confirm_abandon"}),
            ];
            return Ok(Prompt {
                decision: outside_combat(rm, buttons, step, grant_picks)?,
                discards: Vec::new(),
            });
        }
        Some(Pending::Inline(_)) => {
            return Ok(Prompt {
                decision: combat::decision(rm, log, step)?,
                discards: Vec::new(),
            });
        }
        None => {}
    }
    if rm.phase() == Phase::Event {
        sts2_content::events::dispatch::bind_pending_event_callback(&mut rm.run_state);
        rm.open_fake_merchant_if_bound();
    }
    let Value::Array(actions) = wire::available_actions(rm) else {
        return Err("invalid engine action list".into());
    };
    if actions.is_empty() {
        return Err(format!("no actions in a live {:?} state", rm.phase()));
    }
    if rm.phase() == Phase::Combat && env::is_combat(&actions) {
        let decision = combat::decision(rm, log, step)?;
        let discards = actions
            .into_iter()
            .filter(|a| a["action"] == "discard_potion")
            .collect();
        return Ok(Prompt { decision, discards });
    }
    if rm.phase() != Phase::Combat {
        *log = IntentLog::new();
    }
    let mut actions = actions;
    if actions[0]["action"] == "enchant_deck_card"
        && rm
            .run_state
            .pending_deck_enchants
            .first()
            .is_some_and(|entry| entry.optional)
    {
        actions.push(json!({"action":"finish_enchant"}));
    }
    let decision = outside_combat(rm, actions, step, grant_picks)?;
    Ok(Prompt {
        decision,
        discards: Vec::new(),
    })
}

fn outside_combat(
    rm: &mut RunManager,
    actions: Vec<Value>,
    step: usize,
    grant_picks: i64,
) -> Result<Decision, String> {
    let phase = phase_str(rm.phase());
    let claws = rm.run_state.pending_claws_selection.is_some();
    let sphere = rm.run_state.pending_crystal_sphere.is_some();
    let confirm = actions
        .last()
        .is_some_and(|a| a["action"] == "confirm_deck_selection");
    let finish = actions
        .last()
        .is_some_and(|a| a["action"] == "finish_enchant");
    let abandon = actions[0]["action"] == "cancel_abandon";
    let surface = if confirm || finish {
        Some("card-pick")
    } else if sphere {
        None
    } else {
        env::classify_surface(phase, &actions)
    };
    // The seed field is discarded by the tokenizer. Never pass a game seed.
    let obs = env::observe(rm, phase, surface, 0, env::obs_ascension(rm));
    let event_name = env::current_event_name(rm);
    let bundles = obs["card_reward_bundles"]
        .as_array()
        .is_some_and(|v| !v.is_empty());
    let grant = rm.run_state.pending_card_grants.first();
    let grant_size = grant.map(|g| g.options.len());

    // The upstream classifier requires a leading action for each screen, e.g.
    // Proceed on a loot screen. Mandatory reward screens have no such button.
    let mut kinds = Vec::with_capacity(actions.len());
    for a in &actions {
        let kind = match a["action"].as_str() {
            Some("reroll_card_reward") => REROLL,
            Some("finish_enchant") => FINISH_ENCHANT,
            Some("cancel_abandon") => CANCEL_ABANDON,
            Some("confirm_abandon") => CONFIRM_ABANDON,
            Some("confirm_deck_selection") => CONFIRM,
            Some("crystal_sphere_click") if a["big"] == true => SPHERE_BIG,
            Some("crystal_sphere_click") => SPHERE_SMALL,
            _ => contracts::ooc_action_kind(a, bundles, grant_size).map_err(|e| e.to_string())?,
        };
        kinds.push(kind);
    }
    let dtype = if abandon {
        ABANDON
    } else if finish {
        dt::CARD_ENCHANT
    } else if sphere {
        SPHERE
    } else if claws {
        dt::CARD_TRANSFORM
    } else if confirm && rm.run_state.pending_deck_removals > 0 {
        dt::CARD_REMOVE
    } else if kinds.contains(&REROLL) {
        dt::CARD_REWARD
    } else if kinds.contains(&ak::SKIP_TREASURE) {
        dt::TREASURE_CHOICE
    } else if kinds
        .iter()
        .any(|k| contracts::REWARD_SCREEN_KINDS.contains(k))
    {
        dt::REWARD_SCREEN
    } else {
        // Cancel shares the deck selection's type. The upstream classifier
        // only knows the picks, so exclude its trailing cancel for this call.
        let picks = &actions[..actions.len() - usize::from(confirm)];
        contracts::classify_ooc(picks, event_name.as_deref(), bundles, grant_size)
            .map_err(|e| e.to_string())?
            .0
    };
    let sel = if let Some(sel) = &rm.run_state.pending_claws_selection {
        Selection {
            min: 0,
            max: sel.max_count as i64,
            picked: sel.selected.len() as i64,
            can_skip: true,
        }
    } else if finish {
        Selection {
            min: 0,
            max: rm
                .run_state
                .pending_deck_enchants
                .iter()
                .take_while(|e| e.optional)
                .count() as i64,
            picked: 0,
            can_skip: true,
        }
    } else if confirm {
        Selection {
            can_skip: true,
            ..Default::default()
        }
    } else if let Some(grant) = grant {
        Selection {
            min: grant.min_pick as i64,
            max: grant.options.len() as i64,
            picked: grant_picks,
            can_skip: kinds.contains(&ak::GRANT_CONFIRM),
        }
    } else {
        Selection::default()
    };
    Ok(Decision {
        row: step,
        kind: DecisionKind::Ooc,
        dtype,
        kinds,
        classes: (0..actions.len()).collect(),
        members: (0..actions.len()).map(|i| vec![i]).collect(),
        keys: Vec::new(),
        obs_actions: actions.clone(),
        actions,
        sel,
        event_name,
        act: rm.run_state.act_index,
        floor: rm.run_state.total_floor,
        combat: None,
        ooc: Some(OocView {
            phase,
            surface,
            run_obs: obs,
        }),
    })
}
