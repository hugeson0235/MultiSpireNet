//! Synchronous PyO3 adapter. Spire Mentor owns the rules, forced actions and tokenization.
mod features;

use pyo3::{exceptions::PyValueError, prelude::*};
use rayon::prelude::*;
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
    build,
    env::{self, E2eEnv, Step},
    tokens::{self, TokCache},
};

const BUILD: GameVersion = GameVersion::V0_115_0;
type Start = (usize, i64, usize, u8, Vec<usize>);

#[pyclass(frozen, get_all, module = "sts2net._native")]
struct Frame {
    data: Vec<u8>,
    choices: usize,
    floor: i32,
    completed: i32,
    bosses: usize,
    steps: u64,
    outcome: Option<String>,
    detail: Option<String>,
}

struct Game {
    env: E2eEnv,
    cache: TokCache,
    choices: usize,
    completed: i32,
}

// The engine increments total_floor on entry. A forced move may already have
// entered another room by the time the next choice is exposed.
fn cleared(entered: i32, at_map: bool, won: bool) -> i32 {
    (entered - i32::from(!(at_map || won))).max(0)
}

// History records room entry and persists across acts and forced moves. A won
// fight counts immediately, even while its floor is still on the reward screen.
fn defeated_bosses(run: &RunManager, completed: i32) -> usize {
    let state = &run.run_state;
    let through = if run.combat.as_ref().is_some_and(|fight| fight.player_won) {
        state.total_floor
    } else {
        completed
    };
    state
        .map_point_history
        .iter()
        .take(through as usize)
        .filter(|room| room.room_type == RoomType::Boss)
        .count()
}

impl Game {
    fn new(seed: i64, character: usize, level: u8) -> Self {
        let run = env::new_run_for(seed, env::characters_for(BUILD)[character], level);
        let mut cache = TokCache::new();
        cache.set_chars(true);
        Self {
            env: E2eEnv::over_run(run, seed),
            cache,
            choices: 0,
            completed: 0,
        }
    }

    fn frame(&mut self, step: Step) -> Result<Frame, String> {
        let mut frame = self.status();
        match step {
            Step::Decision(d) => {
                let row = tokens::encode(&d, self.env.rm(), &mut self.cache)?;
                let n = d.n_classes();
                if n < 2 || row.cls_tok.len() != n || row.cls_kind.len() != n {
                    return Err("expected one token per non-forced legal class".into());
                }
                frame.data = features::pack(row)?;
                frame.choices = n;
            }
            Step::Terminal(t) => {
                frame.outcome = Some(t.outcome.to_owned());
                frame.detail = t.error.or_else(|| t.cap.map(str::to_owned));
            }
        }
        self.choices = frame.choices;
        self.completed = self.completed.max(cleared(
            frame.floor,
            self.env.rm().phase() == Phase::MapChoice,
            frame.outcome.as_deref() == Some("won"),
        ));
        frame.completed = self.completed;
        frame.bosses = defeated_bosses(self.env.rm(), frame.completed);
        Ok(frame)
    }

    fn status(&self) -> Frame {
        Frame {
            data: vec![],
            choices: 0,
            floor: self.env.rm().run_state.total_floor,
            completed: self.completed,
            bosses: 0,
            steps: self.env.driver().steps(),
            outcome: None,
            detail: None,
        }
    }

    fn restore(&mut self, history: Vec<usize>) -> Result<Frame, String> {
        let mut step = self.env.reset();
        for choice in history {
            let Step::Decision(d) = step else {
                return Err("replay passed terminal".into());
            };
            if choice >= d.n_classes() {
                return Err("replay has invalid class".into());
            }
            // Capture the first view on each floor, exactly as the live encoder does.
            tokens::prime(&d, self.env.rm(), &mut self.cache);
            step = self.env.step(choice);
        }
        self.frame(step)
    }

    fn advance(&mut self, choice: usize) -> Result<Frame, String> {
        let step = self.env.step(choice);
        self.frame(step)
    }
}

fn guarded(game: &mut Game, f: impl FnOnce(&mut Game) -> Result<Frame, String>) -> Frame {
    let _scope = build::Scope::enter(BUILD);
    let result = catch_unwind(AssertUnwindSafe(|| f(game)))
        .unwrap_or_else(|_| Err("simulator panic".to_string()));
    result.unwrap_or_else(|error| {
        game.choices = 0;
        Frame {
            outcome: Some("error".to_string()),
            detail: Some(error),
            ..game.status()
        }
    })
}

#[pyclass(module = "sts2net._native")]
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
            if !slots.insert(id) || !self.games.get(&id).is_some_and(|g| action < g.choices) {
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
    use super::{build, cleared, defeated_bosses, env, RoomType, BUILD};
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
            let run = game.env.rm();
            assert_eq!(run.game_version, BUILD);
            assert_eq!(run.run_state.game_version, BUILD);
        }
    }

    #[test]
    fn credit_on_exit_or_win_even_after_forced_moves() {
        assert_eq!(cleared(0, false, false), 0);
        assert_eq!(cleared(1, false, false), 0);
        assert_eq!(cleared(1, true, false), 1);
        assert_eq!(cleared(2, false, false), 1);
        assert_eq!(cleared(2, false, true), 2);
    }

    #[test]
    fn consecutive_boss_rooms_each_count_once() {
        let _scope = build::Scope::enter(BUILD);
        let mut run = env::new_run_for(42, env::characters_for(BUILD)[0], 10);
        for (row, previous) in [(14, 0), (15, 1)] {
            assert!(run.run_state.add_visited_coord(
                MapCoord::new(3, row),
                Some(MapPointType::Boss),
                Some(RoomType::Boss),
            ));
            run.combat = Some(CombatState::default());
            let entered = run.run_state.total_floor;
            assert_eq!(defeated_bosses(&run, entered - 1), previous);
            let combat = run.combat.as_mut().unwrap();
            combat.is_over = true;
            combat.player_won = true;
            assert_eq!(defeated_bosses(&run, entered - 1), previous + 1);
            run.combat = None;
            assert_eq!(defeated_bosses(&run, entered), previous + 1);
        }
    }
}
