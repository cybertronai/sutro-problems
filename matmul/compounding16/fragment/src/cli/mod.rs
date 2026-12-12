//! Shared parsing and parent verification for the two local search drivers.
use sutro16::{home, sha256, Archive, Program};
use sutro_fragment::Config;
pub const LANE: &str = "rust_fragment";

pub struct Args(pub Vec<String>);
impl Args {
    pub fn read(ring: bool) -> Result<Option<Self>, String> {
        let args: Vec<_> = std::env::args().skip(1).collect();
        if args.iter().any(|a| a == "--help" || a == "-h") {
            if ring {
                println!("  Diagnostics     [--precursor FILE] [--study 1..4] [--price-study 1..3] [--snapshots DIR] with a single walk");
                println!("                  [--probe-study 1..4 --probe-window LO-HI --probe-seed N --probe-beam 271 --probe-slots 6]");
                println!("ring [--seam] [--parent seed|best|HASH] [--width 6] [--rounds 1]\n  Cycle search    --first 1 --last 9 --delta 1 [--through] [--rotate N]\n  Inventory DP    --seam --mask 31 --states 24 --cap 3\n  Neutral walk    --walk N --mask 15 --flow K --targets 124 [--check] [--audit N]");
            } else {
                println!("sutro-fragment [--kind turn|run|pair|disjoint|transfer|ports|release|routes|carriers|unlock|displace|reroute|parity|saddle|triple|dots|reprice|exchange|partition|cross|column] [--parent seed|best|HASH]\n  Paired search   --kind pair --width 5 --steps 2 --mask 63\n  Frozen gap      --kind disjoint --width 4 --gap 8 --right 4 --mask 3\n  Exterior prices --kind ports --width 5 --steps 3 [--discounted] [--reassign N]\n  Release timing  --kind release --width 4 --right 4 --far 128 [--at VALUE]\n  Retier routes   --kind routes --first 1 --last 16 --budget 80 --min-flips 1\n  Two excesses    --kind unlock --first 1 --last 16 --mask 2 --gap 8 --far 32\n  Multi-tier      --kind displace --mask 15 --right 2 --delta 2 --cap 6\n  Reroute reads   --kind reroute --mask 15 --first 1 --last 4 --cap 6\n  Parity swaps    --kind parity --mask 31 --far 32 --steps 2 --cap 8\n  Group exchanges --kind exchange --width 5 --right 5 --gap 1 --steps 2 --mask 31\n  Repartition     --kind partition --width 6 --mask 15 --cap 6 --steps 3\n  Single window   --at PRODUCT --width 9\n  Archive sweep   --leaders N --width 9 [--repeat-a]");
            }
            println!("  Common options  --beam N --span N --jobs 1..4 --seed N [--late] [--fork] [--delay 2]\n                  [--file FILE] [--out FILE] [--submit] [--detail]\n  Lower bounds    [--reserve] [--joint-bound] [--occupied]\n  Timing          [--exports N] [--partials N] [--relay N] [--boundary-copies]\n  Transfers       [--pull] [--push] [--swap-sums] [--prefetch] [--postpone]\n                  [--bypass] [--stage]");
            println!("  Arithmetic      [--sum-relays N] [--pool-outputs] [--reprice-gap N]");
            println!("  Raw versions    [--alias-slots 0..15] allow several incoming aliases and assignments");
            println!("  Equal-cost paths [--varied] selects tie preferences using the seed");
            if ring {
                println!("  Walk options    [--sample N] [--band LO-HI] [--chain-repairs] [--trim-repairs]\n  Walk mask       +64 disjoint mutations, +128 mixed or +256 disjoint probes\n                  +512 exterior pricing, +1024 release sites, +2048 priced repairs\n                  +4096 wider tiers, +8192 settle pairs, +16384 price both ends\n                  +32768 exterior routes, +65536 route probes\n                  +131072 cycle repairs, +262144 settle after repairs\n                  +524288 exchange groups, +1048576 exchange probes\n                  +2097152 repartition sums, +4194304 partition probes\n                  +8388608 multi-tier displacement, +16777216 reroute raw reads\n                  +33554432 parity-constrained line switches");
            }
            if ring {
                println!("                  +67108864 individual branch exchanges for parity");
                println!("                  +134217728 exact maximum tier changes, +268435456 vacancy preferences");
                println!("                  +536870912 direct parity probes");
                println!("                  +1073741824 three-line permutations in parity");
                println!("                  +2147483648 paired partial exchanges in parity");
                println!("                  +4294967296 reprice persistent inputs in routes");
                println!("                  +8589934592 selected raw users in parity");
                println!(
                    "                  +17179869184 shift a second solve over a local increase"
                );
                println!("                  +34359738368 include adjacent increases in the overlap search");
                println!("                  +68719476736 try paired cycles across three tiers");
                println!(
                    "                  +137438953472 repay a local increase by assigning tiers"
                );
                println!(
                    "                  +274877906944 share a single assignment across a batch"
                );
                println!("                  +549755813888 find newly shared values, +1099511627776 project equations");
                println!("                  +2199023255552 assign reductions and prices jointly");
                println!("                  +4398046511104 also reassign raw uses and retirements");
                println!("                  +35184372088832 chronological raw assignment, +70368744177664 require a new mask");
                println!("                  +140737488355328 require a cross-tier retirement");
                println!("                  +281474976710656 match row and column mask domains");
                println!("                  +9007199254740992 pack focused windows after capacity repairs");
                println!("                  +18014398509481984 assign overlapping schedules and two tiers jointly");
                println!("                  +36028797018963968 add alternative merged proposals to the frontier");
                println!("                  +72057594037927936 price flexible readers within the frontier");
                println!("                  +144115188075855872 price two-tier transfers within the frontier");
                println!(
                    "                  +288230376151711744 rebuild forks on the selected schedule"
                );
                println!(
                    "                  +576460752303423488 select schedules and forks jointly"
                );
                println!(
                    "                  +8796093022208 guide provisional schedules with cut prices"
                );
                println!(
                    "                  +17592186044416 compare several locally repriced paths"
                );
            } else {
                println!("  Parity mask      +4096 fuse pairs, +8192 individual branches,\n                   +16384 require a branch, +32768 three-cycle");
                println!("                   +65536 direct gains with no rescheduling");
                println!("                   +131072 paired partials, +262144 require a pair");
                println!(
                    "                   +2097152 require new links, +4194304 project equations"
                );
                println!("                   +8388608 assign reduction inputs during price repair");
                println!("                   +16777216 also reassign raw uses and retirements");
                println!("                   +33554432 chronological raw assignment, +67108864 require a new mask");
                println!("                   +134217728 require a cross-tier retirement");
                println!("                   +268435456 match row and column mask domains");
                println!(
                    "                   +536870912 pack focused windows after capacity repairs"
                );
                println!("  Reduction flow  --kind dots --first 1 --last 3 --mask 0 [--at PRODUCT --width 6]");
                println!("  Overlap         --kind saddle --width 5 --right 7 --steps 4 --slack 1 --gap 5");
                println!(
                    "                  --mask 1 pack singles, 2 join adjacent increases, 3 both"
                );
                println!("  Three tiers     --kind triple --first 1 --last 16 --delta 2 --mask 7");
                println!("  Repricing       --kind reprice --slack 1 --delta 2 [--mask 7 --far 2 --cycle-seed N]");
                println!("  Cut prices      --kind marginal --first 1 --last 2 --slack 1 --weight 100 --extra 2 --mask 8");
                println!(
                    "                  --smooth to limit cut prices in marginal or frontier mode"
                );
                println!("                  +1152921504606846976 limit cut prices in the walk");
                println!("                  --smooth-min to test several initial heights");
                println!("                  --circulation to minimize total variation");
                println!("                  +4611686018427387904 minimize variation in the walk");
                println!("                  +2305843009213693952 test several heights in the walk");
                println!("                  [--cap 8 --far 12] reprice 8 paths with 12 instructions of padding");
                println!(
                    "                  [--batch --gap N] shares a price pass across schedules"
                );
                println!("  Frontier        --kind frontier --first 1 --last 3 --width 6 --cap 8");
                println!("                  jointly price alternative windows for up to ten total places");
                println!(
                    "                  [--bases 1..7] combine original, cheap and dear proposals"
                );
                println!("                  add 8 to include flexible readers during selection");
                println!("                  add 16 to allow inter-tier moves at each cut");
                println!("                  add 32 to rebuild forks after selection");
                println!("                  bases 65..71 select schedules and forks jointly");
                println!(
                    "                  bases 129..135 select schedules and forks on three tiers"
                );
                println!("  Paired copies   --kind forks --first 1 --last 3 --mask 1 [--ties]");
                println!("  Three tiers     --kind forks3 --last 3|4 --mask 1 [--ties]");
                println!("  Four tiers      --kind slots --first 3 --last 4 --lanes 1..3");
                println!("                  --left-slot 0 --right-slot 0   within-tier indices");
                println!("                  --kind slot-frontier combines those slots and tier 1/2 proposals");
                println!("                  --terms lets arithmetic on selected tiers share an inventory");
                println!("                  --term-swaps N also exchange requests up to N old ticks apart");
                println!("                  --raw-swaps N --alias-reads also rebind raw users");
                println!("                  --bridges can introduce and close a temporary exterior alias");
                println!("                  --bypass may postpone or eliminate a raw load");
                println!("                  --hold-gap N --max-tier K move one arithmetic result at a time");
                println!("                  --raw-hold-gap N move one short raw alias or omit its export");
                println!(
                    "                  --fold-reloads merge its downstream mobile components too"
                );
                println!(
                    "                  --pivot-gap N retarget a raw load and its matched products"
                );
                println!("  Order search    --kind order|order3|slot-order --lead 2 --lag 2");
                println!("                  --kind loan-order --first 3 --last 0 --lanes 1 --age 4 --mask 1");
                println!("                  --kind shared-order --tiers 3,4,5 --first 0 --age 4 --mask 1");
                println!("                  [--bands 0-30,120-145] or for loan-order [--sites 3 --width 31 --pad 1 --limit 4]");
                println!("                  --group-gap N [--group-limit K] let adds share exterior and mobile terms");
                println!("                  --sum-min 1 --sum-gap N --sum-size 2 --sum-width 2 sparse groups");
                println!("                  --redirect-gap N [--redirect-size K] retarget any nearby raw load");
                println!("                  --handoff-gap N transfer a raw read across alias retirements");
                println!("                  --share-gap N pool two raw aliases until their live sets agree");
                println!("                  --local-terms restrict interchangeable terms to band endpoints");
                println!("                  --copy-radius N [--copy-sites M --copy-trail K] construct exterior bands");
                println!("                  --cover-gap N --cover-width K --cover-mask M for grouped raw reads");
                println!("                  --tie-mask K second objective on minimum-cost orders");
                println!("                  --order-slack D optimize that objective up to optimum plus D");
                println!("                  --exterior 3,4 --exterior-width 2 --exterior-mask 1 --exterior-sample 1");
                println!("                  --links NEW-OLD,... add legal positions in the collapsed order");
                println!(
                    "                  --jump-mask N --jump-min 16 --jump-max 160 --jump-limit 80"
                );
                println!("                  --jump-width 2 --jump-pad 0 for automatically selected links");
                println!(
                    "                  [--from I --until J] measured after erasing internal copies"
                );
                println!(
                    "                   +524288 selected raw users, +1048576 require a selection"
                );
                println!(
                    "  Persistent inputs --kind carriers --first 1 --last 6 --delta 2 --width 8"
                );
            }
            println!(
                "See fragment/README.md and fragment/EXTENSIONS.md for the complete settings."
            );
            return Ok(None);
        }
        let mut i = 0;
        while i < args.len() {
            let key = &args[i];
            let flag = match key.as_str() {
                "--local-terms" | "--bridges" | "--alias-reads" | "--terms" | "--submit"
                | "--detail" | "--late" | "--fork" | "--ties" | "--reserve" | "--pool-outputs"
                | "--joint-bound" | "--occupied" | "--boundary-copies" | "--pull" | "--push"
                | "--swap-sums" | "--prefetch" | "--postpone" | "--bypass" | "--stage"
                | "--varied" | "--smooth" | "--smooth-min" | "--circulation" | "--fold-reloads" => {
                    true
                }
                "--parent" | "--file" | "--out" | "--beam" | "--span" | "--choices"
                | "--jitter" | "--seed" | "--guide" | "--pressure" | "--mode" | "--jobs"
                | "--width" | "--delta" | "--mask" | "--cap" | "--slack" | "--delay"
                | "--exports" | "--partials" | "--relay" | "--reprice-gap" | "--sum-relays"
                | "--alias-slots" | "--left-slot" | "--right-slot" | "--lanes" | "--from"
                | "--copy-radius" | "--copy-sites" | "--copy-trail" | "--cover-gap"
                | "--cover-width" | "--cover-mask" | "--share-gap" | "--handoff-gap"
                | "--until" | "--raw-swaps" | "--term-swaps" | "--lead" | "--lag"
                | "--hold-gap" | "--max-tier" | "--pivot-gap" | "--age" | "--bands" | "--sites"
                | "--pad" | "--sum-min" | "--sum-gap" | "--sum-size" | "--sum-width"
                | "--group-gap" | "--group-limit" | "--redirect-gap" | "--redirect-size"
                | "--exterior" | "--exterior-width" | "--exterior-mask" | "--exterior-sample"
                | "--order-slack" | "--tie-mask" | "--raw-hold-gap" | "--links" | "--tiers"
                | "--jump-mask" | "--jump-min" | "--jump-max" | "--jump-limit" | "--jump-width"
                | "--jump-pad" => false,
                "--seam" | "--through" | "--check" | "--chain-repairs" | "--trim-repairs"
                    if ring =>
                {
                    true
                }
                "--offset" | "--rounds" | "--first" | "--last" | "--feasible" | "--retries"
                | "--rotate" | "--flow" | "--polish" | "--states" | "--walk" | "--targets"
                | "--audit" | "--focus" | "--sample" | "--band" | "--precursor" | "--study"
                | "--snapshots" | "--price-study" | "--probe-study" | "--probe-window"
                | "--probe-seed" | "--probe-beam" | "--probe-slots"
                    if ring =>
                {
                    false
                }
                "--repeat-a" | "--discounted" | "--batch" if !ring => true,
                "--brief" | "--status" | "--kind" | "--extra" | "--stride" | "--skip"
                | "--reassign" | "--limit" | "--at" | "--right" | "--gap" | "--far" | "--steps"
                | "--leaders" | "--every" | "--first" | "--last" | "--budget" | "--min-flips"
                | "--bases" | "--cycle-seed" | "--weight"
                    if !ring =>
                {
                    false
                }
                _ => return Err(format!("unknown option {key}")),
            };
            if !flag && args.get(i + 1).is_none_or(|v| v.starts_with("--")) {
                return Err(format!("missing argument to {key}"));
            }
            i += if flag { 1 } else { 2 };
        }
        Ok(Some(Self(args)))
    }
    pub fn has(&self, key: &str) -> bool {
        self.0.iter().any(|a| a == key)
    }
    pub fn get(&self, key: &str, default: &str) -> String {
        self.0
            .windows(2)
            .find(|w| w[0] == key)
            .map(|w| w[1].clone())
            .unwrap_or_else(|| default.into())
    }
    pub fn uint(&self, key: &str, d: usize) -> Result<usize, String> {
        self.get(key, &d.to_string())
            .parse()
            .map_err(|e| format!("{key}: {e}"))
    }
    pub fn signed(&self, key: &str, d: i32) -> Result<i32, String> {
        self.get(key, &d.to_string())
            .parse()
            .map_err(|e| format!("{key}: {e}"))
    }
    pub fn config(&self, ring: bool) -> Result<Config, String> {
        let mut scope = sutro_fragment::walk::sample(self.uint("--sample", 1)?);
        if self.has("--chain-repairs") {
            scope |= sutro_fragment::walk::CHAIN;
        }
        if self.has("--trim-repairs") {
            scope |= sutro_fragment::walk::TRIM;
        }
        if self.has("--band") {
            let range = self.get("--band", "");
            let (l, r) = range.split_once('-').ok_or("expected --band START-STOP")?;
            let lo = l.parse().map_err(|_| "invalid band start")?;
            let hi = r.parse().map_err(|_| "invalid band stop")?;
            let band = sutro_fragment::walk::band(lo, hi);
            if band == 0 {
                return Err("expected 0 <= start < stop <= 4096".into());
            }
            scope |= band;
        }
        let cfg = Config {
            width: self.uint("--beam", if ring { 256 } else { 512 })?.max(1),
            span: self.uint("--span", if ring { 6 } else { 12 })?,
            choices: self.uint("--choices", 3)?.max(1),
            jitter: self.signed("--jitter", 15)?,
            seed: self.uint("--seed", 1)? as u64,
            extra: self.signed("--extra", -1)?,
            guide: self.signed("--guide", 90)?,
            pressure: self.signed("--pressure", if ring { 30 } else { 15 })?,
            mode: self.uint("--mode", 0)?
                | scope
                | (usize::from(self.has("--varied")) * sutro_fragment::VARIED)
                | (usize::from(self.has("--pull")) * sutro_fragment::transfer::PULL)
                | (usize::from(self.has("--push")) * sutro_fragment::transfer::PUSH)
                | (usize::from(self.has("--swap-sums")) * sutro_fragment::transfer::SWAP)
                | (usize::from(self.has("--prefetch")) * sutro_fragment::transfer::PREFETCH)
                | (usize::from(self.has("--postpone")) * sutro_fragment::transfer::POSTPONE)
                | (usize::from(self.has("--bypass")) * sutro_fragment::transfer::BYPASS)
                | (usize::from(self.has("--stage")) * sutro_fragment::transfer::STAGE)
                | (usize::from(self.has("--occupied")) * sutro_fragment::reserve::OCCUPIED)
                | sutro_fragment::timing::partials(self.uint("--partials", 0)?)
                | sutro_fragment::timing::relays(self.uint("--relay", 0)?)
                | sutro_fragment::timing::sum_relays(self.uint("--sum-relays", 0)?)
                | (usize::from(self.has("--pool-outputs")) * sutro_fragment::timing::POOL_OUTPUTS)
                | sutro_fragment::disjoint::reprice(self.uint("--reprice-gap", 0)?)
                | sutro_fragment::timing::exports(self.uint("--exports", 0)?)
                | if self.has("--boundary-copies") {
                    sutro_fragment::timing::BOUNDARY_COPIES
                } else {
                    0
                }
                | if self.has("--joint-bound") {
                    sutro_fragment::reserve::JOINT_BOUND
                } else {
                    0
                }
                | if self.has("--reserve") {
                    sutro_fragment::reserve::RESERVE
                } else {
                    0
                },
        };
        if cfg.jitter < 0 || cfg.span > 32 {
            return Err("expected nonnegative jitter and span 0..32".into());
        }
        Ok(cfg)
    }
    pub fn load(&self) -> Result<Parent, String> {
        let parent = self.get("--parent", "seed");
        let online = self.has("--check")
            || self.has("--submit")
            || self.has("--leaders")
            || self.has("--brief")
            || parent != "seed" && !self.has("--file");
        let mut store = if online { Some(Archive::open()?) } else { None };
        let text = if self.has("--file") {
            std::fs::read_to_string(self.get("--file", "")).map_err(|e| e.to_string())?
        } else if parent == "seed" {
            std::fs::read_to_string(home().join("seeds/best_62036.ir"))
                .map_err(|e| e.to_string())?
        } else {
            let a = store.as_mut().unwrap();
            let id = if parent == "best" {
                a.best()?
            } else {
                a.identify(&parent)?
            };
            a.fetch(&id)?
        };
        let digest = sha256(&text);
        let p = Program::parse(&text)?;
        let score = p.verify()?;
        Ok(Parent {
            digest,
            p,
            score,
            store,
        })
    }
}
pub struct Parent {
    pub digest: String,
    pub p: Program,
    pub score: usize,
    pub store: Option<Archive>,
}
