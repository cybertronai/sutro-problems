//! Optional LRAT derivation for impossible price matches. The Rust
//! crate already links this CaDiCaL C API but does not expose tracing.
//! The proof reader and verifier below do not invoke the solver.
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;

unsafe extern "C" {
    fn ccadical_init() -> *mut c_void;
    fn ccadical_release(s: *mut c_void);
    fn ccadical_add(s: *mut c_void, x: c_int);
    fn ccadical_set_option(s: *mut c_void, name: *const c_char, v: c_int);
    fn ccadical_trace_proof(s: *mut c_void, file: *mut c_void, name: *const c_char) -> c_int;
    fn ccadical_solve(s: *mut c_void) -> c_int;
    fn ccadical_conclude(s: *mut c_void);
    fn ccadical_close_proof(s: *mut c_void);
    fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
    fn fclose(file: *mut c_void) -> c_int;
}
pub fn trace(cnf: &[i32], out: &Path) -> Result<(), String> {
    let name = CString::new(out.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: signatures match cadical 0.1.16/ccadical.h and stdio.
    // The solver and FILE* are local and uniquely owned here. CaDiCaL
    // treats a caller-provided FILE as borrowed until the trace closes.
    // All operations are synchronous. All C strings outlive these calls.
    unsafe {
        let file = fopen(name.as_ptr(), c"wbx".as_ptr());
        if file.is_null() {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let solver = ccadical_init();
        if solver.is_null() {
            fclose(file);
            return Err("solver initialization failed".into());
        }
        ccadical_set_option(solver, c"binary".as_ptr(), 0);
        ccadical_set_option(solver, c"lrat".as_ptr(), 1);
        let ok = ccadical_trace_proof(solver, file, name.as_ptr());
        let mut status = 0;
        if ok != 0 {
            for &x in cnf {
                ccadical_add(solver, x);
            }
            status = ccadical_solve(solver);
            ccadical_conclude(solver);
            ccadical_close_proof(solver);
        }
        ccadical_release(solver);
        if fclose(file) != 0 || status != 20 {
            return Err(format!("no complete LRAT proof (solver result {status})"));
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    #[test]
    fn small_contradiction() {
        let cnf = [1, 0, 2, 3, 0, -2, 3, 0, 2, -3, 0, -2, -3, 0];
        let path = std::env::temp_dir().join(format!("tiny-sutro-{}.lrat", std::process::id()));
        super::trace(&cnf, &path).unwrap();
        let data = std::fs::read_to_string(&path).unwrap();
        eprintln!("{data}");
        assert!(!data.is_empty());
        std::fs::remove_file(path).unwrap();
    }
}
