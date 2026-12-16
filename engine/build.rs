//! Use the same checkout as the rest of Spire Mentor. Only the build directory
//! is writable here. A revision change must also update the input fingerprint.
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

const PIN: &str = "e81431105e792444";

fn source() -> PathBuf {
    let dir = if let Some(dir) = env::var_os("STS2_CORE_SOURCE") {
        PathBuf::from(dir)
    } else {
        let home = env::var_os("CARGO_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env::var_os("HOME").unwrap()).join(".cargo"));
        fs::read_dir(home.join("git/checkouts"))
            .expect("Cargo git checkouts")
            .flatten()
            .map(|entry| entry.path().join("afe80c5/sts2-rs/crates/sts2-core"))
            .find(|path| path.join("src/lib.rs").is_file())
            .expect("set STS2_CORE_SOURCE to the pinned sts2-core crate directory")
    };
    assert_eq!(
        sts2_srchash::hash_crate(&dir, &[]),
        PIN,
        "unexpected sts2-core source"
    );
    dir
}

fn copy_tree(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let target = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let src = source();
    let patches = ["player-input.patch", "stalemate.patch"]
        .map(|file| Path::new(file).canonicalize().unwrap());
    println!("cargo:rerun-if-env-changed=STS2_CORE_SOURCE");
    println!("cargo:rerun-if-changed={}", src.join("src").display());
    for input in [
        "Cargo.toml",
        "build.rs",
        "src",
        "player-input.patch",
        "stalemate.patch",
    ] {
        println!("cargo:rerun-if-changed={input}");
    }
    copy_tree(&src.join("src"), &out.join("src"));
    // Keep git apply independent of the repository containing target/.
    assert!(
        Command::new("git")
            .env("GIT_CEILING_DIRECTORIES", out.parent().unwrap())
            .current_dir(&out)
            .arg("apply")
            .args(patches)
            .status()
            .expect("git apply")
            .success(),
        "sts2-core patch failed"
    );
    // include! cannot contain inner module doc comments.
    let root = out.join("src/lib.rs");
    fs::write(
        &root,
        fs::read_to_string(&root).unwrap().replace("//!", "//"),
    )
    .unwrap();
    let hash = sts2_srchash::hash_crate_with_dirs(
        &out,
        &[("Cargo.toml", "Cargo.toml".into())],
        &[("adapter", "src".into())],
    );
    println!("cargo:rustc-env=STS2_CORE_SRC_HASH={hash}");
    println!("cargo:rustc-check-cfg=cfg(sts2_unoptimized)");
    if env::var("OPT_LEVEL").is_ok_and(|opt| opt == "0") {
        println!("cargo:rustc-cfg=sts2_unoptimized");
    }
}
