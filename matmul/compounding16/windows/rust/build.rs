use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=bridge.cpp");
    println!("cargo:rerun-if-changed=../search.cpp");
    println!("cargo:rerun-if-env-changed=CXX");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let object = out.join("bridge.o");
    let archive = out.join("libwindows.a");
    let cxx = env::var_os("CXX").unwrap_or_else(|| "g++".into());
    let compile = Command::new(cxx)
        .args([
            "-std=c++20",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-fPIC",
            "-c",
            "bridge.cpp",
            "-o",
        ])
        .arg(&object)
        .status()
        .expect("C++20 compiler");
    assert!(compile.success());
    assert!(
        Command::new("ar")
            .arg("rcs")
            .arg(&archive)
            .arg(&object)
            .status()
            .expect("ar")
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=windows");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
