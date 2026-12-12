//! In-process handoff to the bounded C++ resynthesis queue.
use serde_json::{Value, json};
use std::ffi::{CStr, CString, c_char};
use std::thread;
use sutro16::{Code, Program};

unsafe extern "C" {
    fn sutro_windows(
        ir: *const i32,
        words: usize,
        config: *const i32,
        policy: *const c_char,
        intervals: *const i32,
        count: usize,
        output: *mut i32,
        cap: usize,
        error: *mut c_char,
        error_cap: usize,
    ) -> usize;
}
#[derive(Clone, Debug)]
pub struct Settings {
    pub budget: usize,
    pub extra: i32,
    pub jitter: usize,
    pub seed: usize,
    pub policy: String,
}
impl Settings {
    pub fn json(&self) -> Value {
        json!({"budget":self.budget,"extra":self.extra,"jitter":self.jitter,
        "seed":self.seed,"policy":self.policy,"scratch":3})
    }
}
#[derive(Debug)]
pub struct Patch {
    pub lo: usize,
    pub hi: usize,
    pub before: i32,
    pub after: i32,
    pub ops: Vec<[i32; 5]>,
    pub incoming: Vec<(usize, usize)>,
}
impl Patch {
    pub fn saved(&self) -> i32 {
        self.before - self.after
    }
}
#[derive(Default, Debug)]
pub struct Counts {
    pub tested: usize,
    pub supported: usize,
    pub truncated: usize,
    pub nodes: usize,
    pub expanded: usize,
    pub feasible: usize,
    pub winners: usize,
}
impl Counts {
    pub fn json(&self) -> Value {
        json!({"tested":self.tested,"supported":self.supported,"truncated":self.truncated,
          "nodes":self.nodes,"expanded":self.expanded,"feasible":self.feasible,"winners":self.winners})
    }
    pub fn add(&mut self, other: Counts) {
        self.tested += other.tested;
        self.supported += other.supported;
        self.truncated += other.truncated;
        self.nodes += other.nodes;
        self.expanded += other.expanded;
        self.feasible += other.feasible;
        self.winners += other.winners;
    }
}
pub type Interval = (usize, usize);
pub type Matches = Result<(Vec<Patch>, Counts), String>;

fn pack(p: &Program) -> Vec<i32> {
    let mut packet = Vec::with_capacity(257 + 4 * p.tiers.len());
    packet.push(p.tiers.len() as i32);
    for &k in &p.tiers[..512] {
        packet.extend([-1, -1, -1, k as i32]);
    }
    for (i, op) in p.ops.iter().enumerate() {
        let kind = match op.code {
            Code::Copy => 0,
            Code::Mul => 1,
            Code::Add => 2,
        };
        packet.extend([
            kind,
            op.a as i32,
            if kind == 0 { -1 } else { op.b as i32 },
            p.tiers[i + 512] as i32,
        ]);
    }
    packet.extend(p.outputs.iter().map(|&v| v as i32));
    packet
}

fn worker(
    packet: &[i32],
    windows: &[Interval],
    cfg: &Settings,
    worker: usize,
    jobs: usize,
) -> Matches {
    let mut iv = Vec::new();
    let mut cap = 0;
    for &(l, r) in windows.iter().skip(worker).step_by(jobs) {
        if l >= r || r > packet[0] as usize || l < 512 {
            return Err(format!("invalid interval [{l},{r})"));
        }
        iv.extend([l as i32, r as i32]);
        // A path has at most 511 moves, 65 exterior annotations and an
        // optional fixed interior sequence no longer than the interval.
        cap += 6 + 5 * (580 + r - l);
    }
    let params = [
        cfg.budget as i32,
        cfg.extra,
        3,
        cfg.jitter as i32,
        cfg.seed as i32,
    ];
    let policy = CString::new(cfg.policy.as_str()).map_err(|e| e.to_string())?;
    let mut out = Vec::<i32>::with_capacity(cap);
    let mut error = [0 as c_char; 512];
    // SAFETY: packet length and interval count refer to initialized slices.
    // The FFI writes only to the supplied capacity and retains no references.
    let used = unsafe {
        sutro_windows(
            packet.as_ptr(),
            packet.len(),
            params.as_ptr(),
            policy.as_ptr(),
            iv.as_ptr(),
            iv.len() / 2,
            out.as_mut_ptr(),
            cap,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if used == 0 {
        // SAFETY: the error buffer is zero-filled and written by snprintf.
        return Err(unsafe { CStr::from_ptr(error.as_ptr()) }
            .to_string_lossy()
            .into_owned());
    }
    assert!(used <= cap);
    // SAFETY: C++ initialized exactly the reported prefix.
    unsafe { out.set_len(used) };
    let mut pos = 0;
    let mut patches = Vec::new();
    let mut stats = Counts::default();
    for pair in iv.chunks_exact(2) {
        let [before, nodes, expanded, ok, mut after, nops]: [i32; 6] =
            out[pos..pos + 6].try_into().unwrap();
        pos += 6;
        stats.tested += 1;
        stats.supported += ok as usize;
        stats.truncated += usize::from(nodes as usize >= cfg.budget);
        stats.nodes += nodes as usize;
        stats.expanded += expanded as usize;
        if after < 0 {
            assert_eq!(nops, 0);
            continue;
        }
        let mut ops = Vec::with_capacity(nops as usize);
        let mut incoming = Vec::new();
        for _ in 0..nops {
            let item: [i32; 5] = out[pos..pos + 5].try_into().unwrap();
            pos += 5;
            match item[1] {
                4 => after -= item[4],
                3 => incoming.push((item[0] as usize, item[4] as usize)),
                0..=2 => ops.push(item),
                x => return Err(format!("unexpected packet type {x}")),
            }
        }
        stats.feasible += 1;
        stats.winners += usize::from(before > after);
        patches.push(Patch {
            lo: pair[0] as usize,
            hi: pair[1] as usize,
            before,
            after,
            ops,
            incoming,
        });
    }
    assert_eq!(pos, used);
    Ok((patches, stats))
}
pub fn search(p: &Program, windows: &[Interval], cfg: &Settings, jobs: usize) -> Matches {
    if windows.is_empty() {
        return Ok((Vec::new(), Counts::default()));
    }
    if cfg.budget == 0
        || cfg.budget > 2_000_000
        || cfg.extra < -100_000
        || cfg.extra > 10_000
        || cfg.jitter > 10_000
        || cfg.seed > i32::MAX as usize
        || jobs == 0
    {
        return Err("unsupported queue size, price limit or seed".into());
    }
    let packet = pack(p);
    let jobs = jobs.min(windows.len());
    if jobs == 1 {
        return worker(&packet, windows, cfg, 0, 1);
    }
    thread::scope(|scope| {
        let packet = &packet;
        let handles = (0..jobs)
            .map(|id| scope.spawn(move || worker(packet, windows, cfg, id, jobs)))
            .collect::<Vec<_>>();
        let mut all = Vec::new();
        let mut totals = Counts::default();
        for handle in handles {
            let (mut patches, counts) = handle.join().map_err(|_| "native worker failed")??;
            all.append(&mut patches);
            totals.add(counts);
        }
        Ok((all, totals))
    })
}
