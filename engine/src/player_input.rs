//! Park an inline, synchronous card effect at a real player choice. The caller
//! retries just the enclosing action with its prior answers. No state from an
//! interrupted attempt is committed. Vakuu and forced selections stay with the engine.
use crate::CombatState;
use std::{
    cell::RefCell,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
};

thread_local! {
    static ANSWERS: RefCell<Option<std::vec::IntoIter<Option<usize>>>> = const { RefCell::new(None) };
}

struct Waiting(Box<CombatState>);

/// Interrupt at an unanswered choice or a terminal round boundary. Always remove
/// the thread's answers before propagating a real panic to its normal handler.
pub fn attempt<T>(
    answers: &[Option<usize>],
    run: impl FnOnce() -> T,
) -> Result<T, Box<CombatState>> {
    let previous = ANSWERS.replace(Some(answers.to_vec().into_iter()));
    let result = catch_unwind(AssertUnwindSafe(run));
    let mut left = ANSWERS.replace(previous).unwrap();
    match result {
        Ok(value) => {
            assert!(left.next().is_none(), "inline choice replay diverged");
            Ok(value)
        }
        Err(payload) => match payload.downcast::<Waiting>() {
            Ok(waiting) => Err(waiting.0),
            Err(payload) => resume_unwind(payload),
        },
    }
}

pub(crate) fn answer(state: &mut CombatState) -> Option<smallvec::SmallVec<[u8; 4]>> {
    ANSWERS.with_borrow_mut(|channel| {
        let answers = channel.as_mut()?;
        let Some(answer) = answers.next() else {
            // This is a private nonlocal return. Do not invoke the panic hook.
            resume_unwind(Box::new(Waiting(Box::new(state.clone()))));
        };
        Some(
            answer
                .into_iter()
                .map(|i| slot(state, i).expect("invalid inline choice"))
                .collect(),
        )
    })
}

/// The resolver accepts byte slots. Move a selected card into a free slot
/// only after the policy has picked it. Pin earlier picks until finalization.
/// Even the largest possible multi-pick (255 cards) leaves a free slot.
pub(crate) fn slot(state: &mut CombatState, index: usize) -> Option<u8> {
    if let Ok(slot) = u8::try_from(index) {
        return Some(slot);
    }
    let choice = state.pending_choice.as_mut()?;
    if index >= choice.options.len() {
        return None;
    }
    let free = (0..=u8::MAX).find(|i| !choice.picked.contains(i))?;
    choice.options.swap(index, usize::from(free));
    Some(free)
}

/// Use the same action boundary as inline choices. Stop before the next
/// start-of-turn effects can deal damage, award a victory, or ask for input.
pub(crate) fn round_ended(state: &mut CombatState) {
    state.combat_log.hp_progress.finish_round();
    if state.combat_log.hp_progress.stalled() && ANSWERS.with_borrow(Option::is_some) {
        resume_unwind(Box::new(Waiting(Box::new(state.clone()))));
    }
}
