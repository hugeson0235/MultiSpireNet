//! Build the pinned engine with the player-input changes in player-input.patch.
#[cfg(panic = "abort")]
compile_error!("The synchronous player-input bridge requires panic=unwind.");

include!(concat!(env!("OUT_DIR"), "/src/lib.rs"));

pub mod player_input;
pub mod stalemate;
