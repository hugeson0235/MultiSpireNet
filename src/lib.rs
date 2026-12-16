//! Synchronous PyO3 batch. Each step consumes exactly one player input.
mod combat;
mod features;
mod prompts;
#[cfg(test)]
mod screen_tests;

use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    panic::{catch_unwind, AssertUnwindSafe},
};
use sts2_core::{
    run_manager::{Phase, RunManager},
    runstate::RoomType,
    GameVersion,
};
use sts2_e2e::{
    build, env,
    intent_log::IntentLog,
    tokens::{self, TokCache},
};

const BUILD: GameVersion = GameVersion::V0_115_0;
type Start = (usize, i64, usize, u8, Vec<usize>);

#[pyclass(frozen, get_all, module = "multispirenet._native")]
struct Frame {
    data: Vec<u8>,
    choices: usize,
    floor: i32,
    completed: i32,
    elites: usize,
    bosses: usize,
    cleared_elites: usize,
    cleared_bosses: usize,
    steps: u64,
    outcome: Option<String>,
    detail: Option<String>,
}

struct Game {
    run: RunManager,
    log: IntentLog,
    steps: usize,
    actions: Vec<Value>,
    grant_picks: i64,
    cache: TokCache,
    completed: i32,
    elites: usize,
    bosses: usize,
    pending: Option<Pending>,
}

enum Pending {
    Abandon(Value),
    Inline(Box<InlineAction>),
}

struct InlineAction {
    before: RunManager,
    action: Value,
    answers: Vec<Option<usize>>,
}

// The engine increments total_floor on entry. A transition may start another room.
fn cleared(entered: i32, at_map: bool, won: bool) -> i32 {
    (entered - i32::from(!(at_map || won))).max(0)
}

// History records room entry and persists across acts and room transitions. A won
// fight counts immediately, even while its floor is still on the reward screen.
fn defeated_encounters(run: &RunManager, completed: i32) -> (usize, usize) {
    let state = &run.run_state;
    let through = if run.combat.as_ref().is_some_and(|fight| fight.player_won) {
        state.total_floor
    } else {
        completed
    };
    encounters_through(run, through)
}

// Reward only cleared floors. An open reward screen or the final dialogue
// may separate the end of combat from the decision that clears the floor.
fn encounters_through(run: &RunManager, through: i32) -> (usize, usize) {
    let (mut elites, mut bosses) = (0, 0);
    for room in run
        .run_state
        .map_point_history
        .iter()
        .take(through as usize)
    {
        match room.room_type {
            RoomType::Elite => elites += 1,
            RoomType::Boss => bosses += 1,
            _ => {}
        }
    }
    (elites, bosses)
}

impl Game {
    fn new(seed: i64, character: usize, level: u8) -> Self {
        let mut run = env::new_run_for(seed, env::characters_for(BUILD)[character], level);
        prompts::configure(&mut run);
        let mut cache = TokCache::new();
        cache.set_chars(true);
        Self {
            run,
            cache,
            steps: 0,
            actions: Vec::new(),
            log: IntentLog::new(),
            grant_picks: 0,
            completed: 0,
            elites: 0,
            bosses: 0,
            pending: None,
        }
    }

    fn status(&self) -> Frame {
        let (cleared_elites, cleared_bosses) = encounters_through(&self.run, self.completed);
        Frame {
            data: vec![],
            choices: self.actions.len(),
            floor: self.run.run_state.total_floor,
            completed: self.completed,
            elites: self.elites,
            bosses: self.bosses,
            cleared_elites,
            cleared_bosses,
            steps: self.steps as u64,
            outcome: None,
            detail: None,
        }
    }

    fn frame(&mut self) -> Result<Frame, String> {
        self.observe(false)
    }

    fn observe(&mut self, replay: bool) -> Result<Frame, String> {
        let won = self.run.run_state.player_won;
        self.completed = self.completed.max(cleared(
            self.run.run_state.total_floor,
            self.run.phase() == Phase::MapChoice,
            won,
        ));
        // The final fight disappears while the Architect's dialogue is open.
        let (elites, bosses) = defeated_encounters(&self.run, self.completed);
        self.elites = self.elites.max(elites);
        self.bosses = self.bosses.max(bosses);
        if self.run.is_over() {
            self.actions.clear();
            let mut frame = self.status();
            frame.outcome = Some(if won { "won" } else { "lost" }.into());
            return Ok(frame);
        }

        // CombatState is cloned when an inline choice is retried. Its round
        // counter therefore follows the committed action, including on replay.
        if let Some(fight) = &self.run.combat {
            if !fight.is_over && fight.combat_log.hp_progress.stalled() {
                self.actions.clear();
                return Ok(Frame {
                    outcome: Some("stalemate".into()),
                    detail: Some(format!(
                        "{} consecutive rounds without player or enemy HP loss through round {}",
                        sts2_core::stalemate::LIMIT,
                        fight.round.saturating_sub(1)
                    )),
                    ..self.status()
                });
            }
        }

        let prompt = prompts::current(
            &mut self.run,
            &mut self.log,
            self.steps,
            self.grant_picks,
            self.pending.as_ref(),
        )?;
        let data = if replay {
            // Rebuild the first visible map on each floor and the intent history.
            tokens::prime(&prompt.decision, &self.run, &mut self.cache);
            Vec::new()
        } else {
            let row = tokens::encode(&prompt.decision, &self.run, &mut self.cache)?;
            features::pack(row, &prompt, &self.run)?
        };
        self.actions = prompt.actions()?;
        Ok(Frame {
            data,
            ..self.status()
        })
    }

    fn apply(&mut self, index: usize) -> Result<(), String> {
        let action = self.actions.get(index).ok_or("invalid action index")?;
        self.grant_picks = if action["action"] == "grant_deck_card"
            && self
                .run
                .run_state
                .pending_card_grants
                .first()
                .is_some_and(|grant| {
                    action["idx"]
                        .as_u64()
                        .is_some_and(|i| i < grant.options.len() as u64)
                }) {
            self.grant_picks + 1
        } else {
            0
        };
        match self.pending.take() {
            Some(Pending::Abandon(original)) => match action["action"].as_str() {
                Some("cancel_abandon") => {}
                Some("confirm_abandon") => self.execute(original, Vec::new())?,
                _ => return Err("invalid abandon confirmation".into()),
            },
            Some(Pending::Inline(mut paused)) => {
                if action["action"] != "combat_resolve_choice" {
                    return Err("expected an inline card choice".into());
                }
                paused.answers.push(
                    serde_json::from_value(action["option"].clone()).map_err(|e| e.to_string())?,
                );
                self.run = paused.before;
                self.execute(paused.action, paused.answers)?;
            }
            None if action["action"] == "finish_enchant" => {
                if self.run.decline_optional_deck_enchants() == 0 {
                    return Err("no optional enchant to finish".into());
                }
            }
            None if prompts::opens_abandon_popup(&self.run, action) => {
                self.pending = Some(Pending::Abandon(action.clone()));
            }
            None => self.execute(action.clone(), Vec::new())?,
        }
        self.steps += 1;
        Ok(())
    }

    // Only commit an action after its entire synchronous effect has finished.
    // A suspended attempt contributes no transitions, rewards or RNG draws.
    fn execute(&mut self, action: Value, answers: Vec<Option<usize>>) -> Result<(), String> {
        let mut next = self.run.clone();
        match sts2_core::player_input::attempt(&answers, || {
            env::take_run_action(&mut next, &action)
        }) {
            Ok(result) => {
                let result = result?;
                if !matches!(result, "advanced" | "run_over") {
                    return Err(format!("engine rejected {action}: {result}"));
                }
                self.run = next;
            }
            Err(state) => {
                // A turn-one choice can interrupt a move before the engine
                // installs the fight. Use the new room and floor for the
                // observation, keeping the prior map only for replay.
                let room = next
                    .run_state
                    .current_room
                    .as_ref()
                    .map_or(RoomType::Unknown, |room| room.room_type);
                next.debug_enter_combat(*state, room);
                let before = std::mem::replace(&mut self.run, next);
                self.pending = Some(Pending::Inline(Box::new(InlineAction {
                    before,
                    action,
                    answers,
                })));
            }
        }
        Ok(())
    }

    fn restore(&mut self, history: Vec<usize>) -> Result<Frame, String> {
        for choice in history {
            let frame = self.observe(true)?;
            // A pre-rule history can extend past the first stalemate. Stop
            // there so migration can retire the lane without replaying a loop.
            if frame.outcome.as_deref() == Some("stalemate") {
                return Ok(frame);
            }
            self.apply(choice)?;
        }
        self.frame()
    }

    fn advance(&mut self, choice: usize) -> Result<Frame, String> {
        self.apply(choice)?;
        self.frame()
    }
}

fn guarded(game: &mut Game, f: impl FnOnce(&mut Game) -> Result<Frame, String>) -> Frame {
    let _scope = build::Scope::enter(BUILD);
    let result = catch_unwind(AssertUnwindSafe(|| f(game)))
        .unwrap_or_else(|_| Err("simulator panic".to_string()));
    result.unwrap_or_else(|error| {
        game.actions.clear();
        Frame {
            outcome: Some("error".to_string()),
            detail: Some(error),
            ..game.status()
        }
    })
}

#[pyclass(module = "multispirenet._native")]
struct Batch {
    pool: rayon::ThreadPool,
    games: HashMap<usize, Box<Game>>,
}

#[pymethods]
impl Batch {
    #[new]
    fn new(workers: usize) -> PyResult<Self> {
        if workers == 0 {
            return Err(PyValueError::new_err("workers must be positive"));
        }
        env::ensure_engine_installed();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .stack_size(16 * 1024 * 1024)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            pool,
            games: HashMap::new(),
        })
    }

    /// Start or deterministically replay (slot, seed, character, level, choices).
    fn reset(&mut self, py: Python<'_>, starts: Vec<Start>) -> PyResult<Vec<Frame>> {
        let mut slots = HashSet::new();
        for &(id, seed, ch, level, _) in &starts {
            if !slots.insert(id)
                || !(0..1_i64 << 31).contains(&seed)
                || ch >= env::characters_for(BUILD).len()
                || level > 10
            {
                return Err(PyValueError::new_err(
                    "duplicate slot or invalid game settings",
                ));
            }
        }
        let games: Vec<_> = py.detach(|| {
            self.pool.install(|| {
                starts
                    .into_par_iter()
                    .map(|(id, seed, ch, level, history)| {
                        let _scope = build::Scope::enter(BUILD);
                        let mut game = Box::new(Game::new(seed, ch, level));
                        let frame = guarded(&mut game, |g| g.restore(history));
                        (id, game, frame)
                    })
                    .collect()
            })
        });
        Ok(games
            .into_iter()
            .map(|(id, game, frame)| {
                self.games.insert(id, game);
                frame
            })
            .collect())
    }

    /// Advance only the requested slots. Validate all actions before taking any.
    fn step(&mut self, py: Python<'_>, actions: Vec<(usize, usize)>) -> PyResult<Vec<Frame>> {
        let mut slots = HashSet::new();
        for &(id, action) in &actions {
            if !slots.insert(id)
                || !self
                    .games
                    .get(&id)
                    .is_some_and(|g| action < g.actions.len())
            {
                return Err(PyValueError::new_err(format!(
                    "inactive or duplicate slot, or illegal choice: {id}/{action}"
                )));
            }
        }
        let mut moving: Vec<_> = actions
            .into_iter()
            .map(|(id, action)| (id, self.games.remove(&id).unwrap(), action))
            .collect();
        let frames = py.detach(|| {
            self.pool.install(|| {
                moving
                    .par_iter_mut()
                    .map(|(_, game, action)| guarded(game, |g| g.advance(*action)))
                    .collect()
            })
        });
        self.games
            .extend(moving.into_iter().map(|(id, game, _)| (id, game)));
        Ok(frames)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let git_pin = include_str!("../Cargo.lock")
        .lines()
        .find(|line| line.contains("git+https://github.com/tfriedel/spire-mentor.git"))
        .and_then(|source| source.split_once('#'))
        .map(|(_, rev)| rev.trim_end_matches('"'))
        .ok_or_else(|| PyValueError::new_err("Spire Mentor revision missing from Cargo.lock"))?;
    m.add("GAME_VERSION", BUILD.to_string())?;
    m.add("ENGINE_REV", git_pin)?;
    m.add("CORE_HASH", sts2_core::SRC_HASH)?;
    m.add("E2E_HASH", sts2_e2e::SRC_HASH)?;
    m.add("SCHEMA", features::SCHEMA)?;
    m.add("STALEMATE_ROUNDS", sts2_core::stalemate::LIMIT)?;
    m.add("N_FEATURES", features::N_FEATURES)?;
    m.add(
        "CHARACTERS",
        env::characters_for(BUILD)
            .iter()
            .map(|c| format!("{c:?}").to_lowercase())
            .collect::<Vec<_>>(),
    )?;
    m.add_class::<Frame>()?;
    m.add_class::<Batch>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{build, cleared, defeated_encounters, encounters_through, env, RoomType, BUILD};
    use sts2_core::{
        map::{MapCoord, MapPointType},
        CombatState,
    };

    #[test]
    fn all_six_characters_use_the_pinned_simulator_build() {
        let _scope = build::Scope::enter(BUILD);
        assert_eq!(build::resolve(Some("v0.115.0")), Ok(BUILD));
        assert_eq!(env::characters_for(BUILD).len(), 6);
        for character in 0..6 {
            let game = super::Game::new(42, character, 10);
            let run = &game.run;
            assert_eq!(run.game_version, BUILD);
            assert_eq!(run.run_state.game_version, BUILD);
        }
    }

    #[test]
    fn credit_on_exit_or_win() {
        assert_eq!(cleared(0, false, false), 0);
        assert_eq!(cleared(1, false, false), 0);
        assert_eq!(cleared(1, true, false), 1);
        assert_eq!(cleared(2, false, false), 1);
        assert_eq!(cleared(2, false, true), 2);
    }

    #[test]
    fn resolved_elite_and_consecutive_boss_rooms_each_count_once() {
        let _scope = build::Scope::enter(BUILD);
        let mut run = env::new_run_for(42, env::characters_for(BUILD)[0], 10);
        // Count the resolved room, even if it was marked unknown on the map.
        assert!(run.run_state.add_visited_coord(
            MapCoord::new(3, 7),
            Some(MapPointType::Unknown),
            Some(RoomType::Elite),
        ));
        run.combat = Some(CombatState {
            is_over: true,
            ..CombatState::default()
        });
        assert_eq!(defeated_encounters(&run, 0), (0, 0));
        run.combat.as_mut().unwrap().player_won = true;
        assert_eq!(defeated_encounters(&run, 0), (1, 0));
        assert_eq!(encounters_through(&run, 0), (0, 0));
        for (row, previous) in [(14, 0), (15, 1)] {
            assert!(run.run_state.add_visited_coord(
                MapCoord::new(3, row),
                Some(MapPointType::Boss),
                Some(RoomType::Boss),
            ));
            run.combat = Some(CombatState::default());
            let entered = run.run_state.total_floor;
            assert_eq!(defeated_encounters(&run, entered - 1), (1, previous));
            let combat = run.combat.as_mut().unwrap();
            combat.is_over = true;
            combat.player_won = true;
            assert_eq!(defeated_encounters(&run, entered - 1), (1, previous + 1));
            assert_eq!(encounters_through(&run, entered - 1), (1, previous));
            assert_eq!(encounters_through(&run, entered), (1, previous + 1));
            run.combat = None;
            assert_eq!(defeated_encounters(&run, entered), (1, previous + 1));
        }
    }
}
