//! Single-worker experiment driver for independently priced product swaps.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::time::Instant;
use sutro16::{sha256, Archive, Program};
use sutro_copy_search::Mt;
use sutro_layout::weave::{decode, pairs, Board, Limits, Problem, Settings};
const HELP: &str = r#"weave [--parent SHA|best|seed] [--at ID | --axis row|column|both] [--wide]
      [--seed N] [--start N] [--count N] [--expect SHA] [--submit] [--keep N]

Price all in-band pairs. Each ID is 16*i+j for rows or 256+16*i+j for columns.
  --slots 0..2   Extra raw copy opportunities
  --folds 0..2   Optional additions immediately after a multiplication
  --relays       Permit arithmetic copies instead of additions
  --raw-free Z   Borrow spare tiers up to Z for inputs
  --sum-free Z   Borrow spare tiers up to Z for reductions
  --states N     Reverse state limit per paired reduction
  --slack N      Keep individual table entries up to N extra points
  --identity     Replay the best plans for the original product labels

  --solve        Match tables and construct schedules
  --budget N     Accept up to N extra points in direct search only
  --nodes N      Cap search over the non-affine tables
  --draws N      Maximum proposals per pair
  --min N        Require N swapped pairs after removing full reversal
  --partial      Require partial masks on both sides
  --vary         Randomize ties between optimal reduction assignments
  --hold         Require unchanged product identities
  --whole        Exchange whole reductions only

  --crossed      Solve two perpendicular grids with four shared output groups
  --rows ID --cols ID --axes 0..2  Minimum changed domain classes
                 --slide N can advance any of the 64 intersection products

  --live-inputs  Recompute raw lifetimes with --crossed --hold --slide
  --refetch      Read a cheaper carrier of the input if it is already live
  --groups MODE  Select four outputs along lines or near one another in time
  --outputs IDS  Four comma-separated output IDs in increasing order
  --collapse N   Remove a raw copy costing up to N extra points to bypass
  --cohorts N    Try up to N sets of surrounding reductions per removed copy
  --control       Apply the same repairs to the parent for comparison
  --restore       Price the next required set of live sums
  --resident IDS Reassign nearby intervals among 2 or 3 increasing tiers
                 through tier 5. At most 13 slots for a triple
  --pool          Reassign the two input tiers together after a contraction
  --capture Z     Try capturing the input again in tier 1..Z or its old tier
  --redirect      Include nearby users of its predecessor in the switch
  --all-copies    Also move a capture with readers outside the four outputs
  --share A,B     Choose provisional tiers under one combined slot limit
  --shadow        Include marginal prices for --share during beam ranking
  --slope N       Seek supporting per-cut prices bounded by N
  --forward       Let earlier outside readers use the predecessor
  --paired N      Reconsider two captures at most N operations apart
  --forked N      Reconsider two linked captures at most N operations apart
  --siblings N    Reconsider two captures sharing the same predecessor
  --separate N    Require N intervening product ranks and lock the gap
  --birth N      Try a new input copy covering up to N final users
  --donor ID     Old source of the new input copy
  --trigger ID   First old user assigned to the new copy
  --relay-gap N  Select inputs within N instructions of a partial-sum copy
  --retire       Forbid copies of each affected output's partial sums
  --fold-gap N   Select two nearby products entering one local reduction
  --join ID      Select a particular old intermediate for --fold-gap
  --fuse         Join both terms in a cheaper provisional tier
  --rewire MODE  Try split, chain or reverse links for related copies
  --divide N     Split ordered readers again, moving up to N users
  --reader ID    First old reader assigned to the later capture
  --supply N     Seek a different predecessor within N operations
  --supplier ID  Select the raw alias to try as a new predecessor
  --trade N      Exchange product readers of two aliases within N operations
  --ring N       Cycle two to four readers, default two. With --paired,
                 swap two readers per capture simultaneously
  --terms IDS    Select traded products by original value numbers
  --carry        Route product windows along with the readers
  --firm         Require every traded reader to use its new supplier
  --partner ID    Specify the second copy in a pair
  --carrier ID   Select one copy by its original value number
  --cube         Search 2 x 2 x 2 product permutations
  --rows ID --cols ID --inner-pair ID  Restrict the chosen pairs (16*i+j)
  --spread N     Max distance between k labels, zero for aligned pairs
  --axes N       Require changes in at least N of i, j and k
  --moved N      Minimum number of changed product sites
  --braid        Exclude full reversals of any coordinate
  --from N --until N  Require a site in this product interval

  --swap         Pool the four inputs and two reductions at two product sites
  --corridor N   Match original carriers beyond N operations on each side
  --slide N      Move the two products by up to N original instructions
  --dense N      Offer copies and arithmetic at every nearby cut
  --either       Permit either relative order, or adjacent exchanges in crossed search
  --borrow N     Move disjoint exterior intervals within N instructions
  --distance D   Maximum difference between old and new storage tiers
  --premium P    Maximum read surcharge per exterior assignment
  --greedy       Omit the future price estimate when ranking the beam
  --rectangle    Reassign four products, six inputs and two reductions
  --pattern N    Target order in lexicographic order, 0 to 23
  --gap N        Maximum gap between the two product ranks
  --left P --right Q  Restrict the ranks directly
  --axes N       Require differences along N or more axes

  --pivot        Share slots between operands and reductions at one crossing
  --project      Relax two domains and test new classes of whole-grid masks
  --trellis      Search these classes within the joint routing beam
                 Add --slide N for a movable intersection, --gap G for its range
  --inner K      Restrict the crossing to contraction label K
  --other M      Restrict the crossing to opposite row or column M
  --free Z       Allow idle slots at tiers up to Z for joint routing

  --sites N      Extra captures and folds at events of the other half
  --exchange     Keep only crossings with nonzero operand fee change
  --apart        Keep the two capacity reservations separate
  --bridge N     Up to N passes of directed repairs after a crossing
  --repair-beam N  Beam width for bridge repairs

  --walk N       Compose up to N stages (feature repair)
  --period N     Attempt the pair operator every N stages
  --no-grid      Skip paired changes
  --stir N       Neutral window attempts per stage before matching
  --width N      Maximum width of those windows, in products
  --rotate N     Maximum number of tier pairs to rotate per stage
  --settle N     Optimize tier pairs up to this difference
  --targets N    Number of directed repair windows per stage
  --reach N      Width of directed repair windows in products
  --focus N      Weights for changes to charges and free slots
  --beam N       Fragment beam width
  --relay-sum N --relay-raw N --delay N
  --neutral      Keep neutral repairs between stages
  --tandem N     Try N crossings near each line mutation
  --trellis      Choose grid and schedule together at each crossing
                 --from and --until restrict these crossing ranks
  --rectangles N  Try N four-product moves near each stage
  --quartets N    Try N perpendicular pairs of grids at each stage
  --route-beam N --debt N --repay N  Beam, allowed increase and repair passes
  --post N       Append N structured fragment search steps
  --trail N      Try N volatile captures inside the fragment walk
  --method MASK  Fragment walk operators for these extra steps
  --post-mode MASK --post-focus MASK --post-targets N --post-flow N --post-span N
  --detail       Include stages for non-improving walks
"#;
struct Flags {
    args: Vec<String>,
    map: BTreeMap<String, String>,
}
impl Flags {
    fn parse(args: Vec<String>) -> Result<Self, String> {
        let mut map = BTreeMap::new();
        let mut iter = args.iter();
        while let Some(t) = iter.next() {
            let k = t
                .strip_prefix("--")
                .ok_or_else(|| format!("unexpected argument {t}"))?;
            let v = match k {
                "solve" | "wide" | "identity" | "relays" | "whole" | "hold" | "partial"
                | "vary" | "submit" | "detail" | "neutral" | "no-grid" | "pivot" | "apart"
                | "exchange" | "trellis" | "project" | "crossed" | "cube" | "braid" | "swap"
                | "all-copies" | "retire" | "firm" | "carry" | "control" | "restore" | "fuse"
                | "shadow" | "forward" | "redirect" | "pool" | "greedy" | "either"
                | "rectangle" | "live-inputs" | "refetch" => String::new(),
                "parent" | "axis" | "expect" | "at" | "seed" | "start" | "count" | "keep"
                | "slots" | "folds" | "raw-free" | "sum-free" | "states" | "slack" | "budget"
                | "nodes" | "draws" | "min" | "walk" | "period" | "stir" | "width" | "rotate"
                | "settle" | "targets" | "reach" | "focus" | "beam" | "relay-sum" | "relay-raw"
                | "delay" | "free" | "inner" | "other" | "bridge" | "repair-beam" | "sites"
                | "tandem" | "post" | "trail" | "method" | "post-mode" | "post-focus"
                | "post-targets" | "post-flow" | "rows" | "cols" | "inner-pair" | "spread"
                | "axes" | "moved" | "from" | "until" | "gap" | "left" | "right" | "corridor"
                | "slide" | "dense" | "pattern" | "rectangles" | "quartets" | "route-beam"
                | "debt" | "repay" | "capture" | "forked" | "siblings" | "separate" | "paired"
                | "partner" | "trade" | "ring" | "terms" | "supply" | "supplier" | "divide"
                | "reader" | "rewire" | "resident" | "birth" | "trigger" | "donor"
                | "relay-gap" | "fold-gap" | "join" | "collapse" | "cohorts" | "carrier"
                | "post-span" | "borrow" | "distance" | "premium" | "groups" | "share"
                | "slope" | "outputs" => {
                    let v = iter
                        .next()
                        .filter(|v| !v.starts_with("--"))
                        .ok_or_else(|| format!("missing value for {t}"))?;
                    if !matches!(
                        k,
                        "axis"
                            | "parent"
                            | "expect"
                            | "groups"
                            | "share"
                            | "resident"
                            | "terms"
                            | "outputs"
                            | "rewire"
                    ) {
                        let value = v
                            .parse::<usize>()
                            .map_err(|_| format!("expected number after {t}"))?;
                        if !matches!(k, "post-mode" | "method") && value > u32::MAX as usize {
                            return Err("number too large".into());
                        }
                    }
                    v.clone()
                }
                _ => return Err(format!("unknown option {t}")),
            };
            if map.insert(k.to_owned(), v).is_some() {
                return Err(format!("repeated {t}"));
            }
        }
        let a = Self { args, map };
        for (k, min, max) in [
            ("count", 1, u32::MAX as usize),
            ("collapse", 0, 512),
            ("paired", 1, 512),
            ("supply", 1, 65536),
            ("trade", 1, 65536),
            ("ring", 2, 4),
            ("birth", 1, 128),
            ("relay-gap", 1, 256),
            ("divide", 1, 128),
            ("reader", 512, 65536),
            ("fold-gap", 1, 4096),
            ("join", 512, 65536),
            ("slope", 1, 10000),
            ("forked", 1, 65536),
            ("siblings", 1, 65536),
            ("separate", 1, 4095),
            ("capture", 1, 30),
            ("cohorts", 1, 1000),
            ("period", 1, 100000),
            ("walk", 1, 100000),
            ("slots", 0, 2),
            ("folds", 0, 2),
            ("raw-free", 0, 30),
            ("sum-free", 0, 30),
            ("states", 1, 10_000_000),
            ("slack", 0, 32),
            ("budget", 0, 32),
            ("nodes", 1, 1_000_000),
            ("draws", 1, 4096),
            ("min", 0, 128),
            ("reach", 3, 24),
            ("width", 3, 24),
            ("rotate", 0, 64),
            ("settle", 0, 30),
            ("targets", 0, 4096),
            ("beam", 1, 100000),
            ("relay-raw", 0, 15),
            ("relay-sum", 0, 7),
            ("delay", 0, 7),
            ("inner", 0, 15),
            ("other", 0, 15),
            ("free", 0, 30),
            ("bridge", 1, 100),
            ("repair-beam", 1, 100000),
            ("sites", 0, 31),
            ("tandem", 0, 256),
            ("post", 0, 2000),
            ("post-targets", 0, 4096),
            ("post-flow", 0, 30),
            ("spread", 0, 15),
            ("axes", 0, 3),
            ("moved", 0, 8),
            ("from", 0, 4095),
            ("until", 1, 4096),
            ("gap", 1, 4095),
            ("left", 0, 4095),
            ("right", 0, 4095),
            ("slide", 0, 4096),
            ("dense", 0, 128),
            ("pattern", 0, 23),
            ("rectangles", 1, 1000),
            ("quartets", 1, 1000),
            ("trail", 1, 512),
            ("route-beam", 1, 100000),
            ("debt", 0, 32),
            ("repay", 0, 16),
            ("post-span", 0, 128),
            ("borrow", 0, 512),
            ("distance", 1, 16),
            ("premium", 0, 128),
        ] {
            if !(min..=max).contains(&a.num(k, min)) {
                return Err(format!("--{k} must be in {min}..={max}"));
            }
        }
        if !matches!(a.text("axis", "both"), "row" | "column" | "both") {
            return Err("invalid axis".into());
        }
        if a.has("at") {
            decode(a.num("at", 0))?;
        }
        if a.has("walk") && (a.has("solve") || a.has("identity") || a.has("budget")) {
            return Err("select either walk or direct search".into());
        }
        if a.has("swap") {
            if !a.has("rectangle") && (a.has("pattern") || a.has("axis") || a.has("spread")) {
                return Err("swap patterns and axis selection need --rectangle".into());
            }
            if [
                "pivot", "solve", "identity", "walk", "partial", "whole", "at", "cube", "sum-free",
                "raw-free",
            ]
            .iter()
            .any(|k| a.has(k))
            {
                return Err("select one mode and use --free for swap".into());
            }
            if a.num("from", 0) >= a.num("until", 4096) {
                return Err("empty product band".into());
            }
        } else if (a.has("crossed") || a.has("quartets")) && a.num("slide", 0) > 0 {
            if [
                "left",
                "right",
                "rectangle",
                "pattern",
                "borrow",
                "premium",
                "distance",
                "gap",
                "greedy",
            ]
            .iter()
            .any(|k| a.has(k))
                || a.has("corridor") && !a.has("collapse")
            {
                return Err("use --slide and --dense for crossed motion".into());
            }
        } else if a.has("trellis") && a.has("pivot") && a.num("slide", 0) > 0 {
            if ["left", "right", "rectangle", "pattern"]
                .iter()
                .any(|k| a.has(k))
            {
                return Err("select mobile crossings with --at --inner --other".into());
            }
        } else if !a.has("rectangles")
            && [
                "gap",
                "left",
                "right",
                "corridor",
                "greedy",
                "slide",
                "dense",
                "either",
                "rectangle",
                "pattern",
                "borrow",
                "distance",
                "premium",
            ]
            .iter()
            .any(|k| a.has(k))
        {
            return Err("product site options need --swap".into());
        }
        if (a.has("crossed") || a.has("quartets"))
            && ([
                "cube",
                "swap",
                "inner-pair",
                "spread",
                "moved",
                "braid",
                "sites",
                "raw-free",
                "sum-free",
                "slots",
            ]
            .iter()
            .any(|k| a.has(k))
                || a.num("axes", 0) > 2
                || a.has("hold") && a.num("axes", 0) > 0)
        {
            return Err("select one row and column search using --free and --axes 0..2".into());
        }
        if a.has("refetch") && !a.has("live-inputs")
            || a.has("live-inputs")
                && (!(a.has("crossed") || a.has("quartets"))
                    || !a.has("hold")
                    || a.num("slide", 0) == 0)
        {
            return Err(
                "select --crossed --hold --slide N --live-inputs for input lifetimes".into(),
            );
        }
        if a.has("share") && (a.tier_pair("share").is_none() || !a.has("collapse") || a.has("pool"))
            || a.has("slope") && !a.has("shadow")
            || a.has("shadow") && (!a.has("share") || !cfg!(feature = "repair"))
        {
            return Err("use --share A,B with 1 <= A < B <= 30, --collapse and optionally --shadow (repair)".into());
        }
        if a.has("trade")
            && (!a.has("all-copies")
                || a.has("paired") && a.num("ring", 2) > 2
                || a.has("divide")
                || a.has("separate")
                || a.has("supply")
                || a.has("fold-gap")
                || a.has("redirect")
                || a.text("rewire", "") == "reverse")
            || !a.has("trade")
                && (a.has("carry") || a.has("terms") || a.has("ring") || a.has("firm"))
            || a.has("terms") && (!a.has("carrier") || a.terms().is_none())
        {
            return Err(
                "use --trade N with a cycle of related aliases or two independent swaps".into(),
            );
        }
        if a.has("supply")
            && (!a.has("all-copies")
                || a.has("paired")
                || a.has("forked")
                || a.has("siblings")
                || a.has("fold-gap"))
            || a.has("supplier") && !(a.has("supply") && a.has("carrier"))
        {
            return Err("use --supply N with --all-copies and no pair".into());
        }
        if a.has("divide")
            && (!(a.has("siblings") || a.has("forked"))
                || a.has("redirect")
                || a.text("rewire", "") == "reverse")
            || a.has("reader") && !(a.has("divide") && a.has("partner"))
        {
            return Err("use --divide N on related copies without redirect or reverse".into());
        }
        if a.has("rewire")
            && !match a.text("rewire", "") {
                "chain" => a.has("siblings"),
                "split" => a.has("forked"),
                "reverse" => a.has("siblings") || a.has("forked"),
                _ => false,
            }
        {
            return Err(
                "use --rewire split on --forked, chain on --siblings, or reverse on either".into(),
            );
        }
        if a.has("control") && (!a.has("crossed") || !a.has("bridge")) {
            return Err("select --crossed and --bridge for repair controls".into());
        }
        if a.has("restore") && (!a.has("collapse") || a.num("corridor", 0) == 0) {
            return Err("select --collapse and a corridor for restoration".into());
        }
        if a.has("resident")
            && (a.residents().is_none()
                || a.has("share")
                || a.has("pool")
                || !a.has("collapse")
                || a.num("corridor", 0) == 0)
        {
            return Err(
                "select --resident A,B[,C] through tier 5 with up to 13 slots in a triple, a corridor and no pooled assignment"
                    .into(),
            );
        }
        if a.has("birth")
            && (!a.has("relay-gap")
                || !a.has("forward")
                || a.has("paired")
                || a.has("forked")
                || a.has("siblings")
                || a.has("trade")
                || a.has("supply")
                || a.has("fold-gap")
                || a.has("pool")
                || a.has("redirect"))
            || !a.has("birth") && (a.has("donor") || a.has("trigger"))
        {
            return Err("select --birth N with forwarding and one transfer neighborhood".into());
        }
        if a.has("relay-gap") && !a.has("all-copies") || a.has("retire") && !a.has("relay-gap") {
            return Err(
                "select a positive --relay-gap N and --all-copies for partial-sum transfers".into(),
            );
        }
        if a.has("fold-gap")
            && (!a.has("all-copies") || a.has("paired") || a.has("siblings") || a.has("forked"))
            || !a.has("fold-gap") && (a.has("join") || a.has("fuse"))
            || a.has("join") && !a.has("carrier")
        {
            return Err("select --fold-gap with --all-copies and no paired captures".into());
        }
        if a.has("collapse")
            && (a.has("carrier") && a.has("walk")
                || !a.has("live-inputs")
                || a.has("groups")
                || a.has("rows")
                || a.has("cols"))
            || !a.has("collapse")
                && (a.has("paired")
                    || a.has("cohorts")
                    || a.has("carrier")
                    || a.has("pool")
                    || a.has("capture"))
            || (a.has("forked") || a.has("siblings")) && (!a.has("all-copies") || a.has("paired"))
            || a.has("forked") && a.has("siblings")
            || a.has("separate")
                && (!a.has("forked") && !a.has("siblings") || a.num("corridor", 0) == 0)
            || a.has("forward") && !a.has("all-copies")
            || a.has("partner")
                && (!a.has("paired") && !a.has("forked") && !a.has("siblings") || !a.has("carrier"))
            || !a.has("capture") && (a.has("redirect") || a.has("all-copies"))
        {
            return Err(
                "select --crossed --hold --live-inputs --collapse N for copy contraction".into(),
            );
        }
        if (a.has("groups") || a.has("outputs"))
            && (!a.has("live-inputs")
                || a.has("rows")
                || a.has("cols")
                || a.has("outputs") && (a.has("groups") || a.has("walk")))
        {
            return Err("select one group of four outputs with --live-inputs".into());
        }
        if a.has("trail") && (!a.has("quartets") || a.num("post", 0) == 0 || !a.has("all-copies")) {
            return Err("select --post, --quartets and --all-copies for --trail".into());
        }
        if a.has("quartets") && (a.has("rectangles") || a.num("from", 0) >= a.num("until", 4096)) {
            return Err("select one rectangle mode and a nonempty product band".into());
        }
        if a.has("cube") || a.has("crossed") {
            if [
                "pivot", "solve", "identity", "walk", "partial", "whole", "axis", "at",
            ]
            .iter()
            .any(|k| a.has(k))
            {
                return Err("select one mode for cube search".into());
            }
            for k in ["rows", "cols", "inner-pair"] {
                let id = a.num(k, 0);
                if a.has(k) && (id >= 256 || decode(id).is_err()) {
                    return Err(format!("invalid cube pair --{k}"));
                }
            }
            if a.num("from", 0) >= a.num("until", 4096) {
                return Err("empty product band".into());
            }
        } else if ["rows", "cols", "inner-pair", "moved", "braid"]
            .iter()
            .any(|k| a.has(k))
        {
            return Err("cube selections need --cube".into());
        }
        if !a.has("cube")
            && !a.has("crossed")
            && !a.has("swap")
            && !a.has("quartets")
            && !a.has("rectangles")
            && (a.has("axes")
                || a.has("spread")
                || (a.has("from") || a.has("until")) && !(a.has("walk") && a.has("trellis")))
        {
            return Err("these options need --cube or --swap".into());
        }
        if a.has("pivot")
            && [
                "solve", "identity", "walk", "partial", "whole", "raw-free", "sum-free",
            ]
            .iter()
            .any(|k| a.has(k))
        {
            return Err("select one routing mode and use --free for pivot".into());
        }
        if !a.has("walk")
            && [
                "tandem",
                "post",
                "rectangles",
                "quartets",
                "route-beam",
                "debt",
                "repay",
                "post-span",
                "method",
                "post-mode",
                "post-focus",
                "post-targets",
                "post-flow",
            ]
            .iter()
            .any(|k| a.has(k))
        {
            return Err("composed search options need --walk".into());
        }
        if !a.has("pivot")
            && !a.has("swap")
            && !a.has("crossed")
            && !a.has("tandem")
            && !a.has("trellis")
            && !a.has("quartets")
            && !a.has("rectangles")
            && (a.has("sites") || a.has("free"))
        {
            return Err("use --sites or --free with --pivot or --tandem".into());
        }
        if !a.has("pivot")
            && !a.has("swap")
            && !a.has("cube")
            && !a.has("crossed")
            && (a.has("bridge") || a.has("repair-beam"))
        {
            return Err("bridge needs --pivot or --cube".into());
        }
        if !a.has("pivot")
            && ["inner", "other", "apart", "exchange", "project"]
                .iter()
                .any(|k| a.has(k))
        {
            return Err("crossing options need --pivot".into());
        }
        if a.has("trellis") && !(a.has("pivot") || a.has("walk")) {
            return Err("select --pivot or --walk with a trellis".into());
        }
        if a.has("trellis")
            && a.has("walk")
            && (a.num("from", 0) >= a.num("until", 4096) || a.num("tandem", 6) == 0)
        {
            return Err("empty band or crossing count".into());
        }
        if a.has("trellis")
            && ["apart", "hold", "project", "min", "nodes", "draws"]
                .iter()
                .any(|k| a.has(k))
        {
            return Err("select either a trellis or a fixed projection strategy".into());
        }
        if a.has("hold") && a.has("project") {
            return Err("select either unchanged labels or a new projected class".into());
        }
        if a.has("partial") && (a.has("hold") || a.has("whole"))
            || a.has("hold") && a.num("min", 0) > 0
        {
            return Err("incompatible mask constraints".into());
        }
        let key = a.text("expect", "");
        if a.has("expect")
            && (!(8..=64).contains(&key.len()) || !key.bytes().all(|v| v.is_ascii_hexdigit()))
        {
            return Err("invalid expected digest".into());
        }
        Ok(a)
    }
    fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }
    fn text<'a>(&'a self, k: &str, d: &'a str) -> &'a str {
        self.map.get(k).map_or(d, String::as_str)
    }
    fn num(&self, k: &str, d: usize) -> usize {
        self.map
            .get(k)
            .map_or(d, |v| v.parse().expect("checked integer"))
    }
    fn settings(&self) -> Settings {
        Settings {
            slots: self.num("slots", 0),
            raw_free: self.num("raw-free", 0),
            sum_free: self.num("sum-free", 0),
            folds: self.num("folds", 0),
            slack: self.num("slack", 0) as i32,
            states: self.num("states", 200_000),
            relays: self.has("relays"),
        }
    }
    fn limits(&self) -> Limits {
        Limits {
            nodes: self.num("nodes", 512),
            draws: self.num("draws", 4),
            seed: self.num("seed", 1234) as u64,
            whole: self.has("whole"),
            identity: self.has("hold"),
            minimum: self.num("min", 0),
            partial: self.has("partial"),
        }
    }
    #[cfg(feature = "repair")]
    fn trial_options(&self) -> sutro_layout::weave::trial::Options {
        let a = self;
        let pivot = a.has("pivot") || a.has("cube") || a.has("swap") || a.has("crossed");
        sutro_layout::weave::trial::Options {
            ids: a.ids(),
            pricing: a.settings(),
            search: a.limits(),
            steps: a.num(if pivot { "bridge" } else { "walk" }, 1),
            period: a.num("period", 2),
            stir: a.num("stir", 48),
            width: a.num("width", 6),
            beam: a.num(if pivot { "repair-beam" } else { "beam" }, 160),
            targets: a.num("targets", 118),
            reach: a.num("reach", 10),
            relays: [a.num("relay-raw", 0), a.num("relay-sum", 1)],
            delay: a.num("delay", 1),
            focus: a.num("focus", 137),
            rotate: a.num("rotate", 9),
            settle: a.num("settle", 1),
            neutral: a.has("neutral"),
            vary: a.has("vary"),
            no_grid: a.has("no-grid"),
            tandem: a.num("tandem", if a.has("trellis") { 6 } else { 0 }),
            trellis_band: a
                .has("trellis")
                .then(|| [a.num("from", 0), a.num("until", 4096)]),
            free: a.num("free", 0),
            sites: a.num("sites", 0),
            post: a.num("post", 0),
            trail: a.num("trail", 0),
            method: a.num("method", 15),
            post_mode: a.has("post-mode").then(|| a.num("post-mode", 0)),
            post_focus: a.num("post-focus", 7),
            post_targets: a.num("post-targets", 107),
            post_flow: a.num("post-flow", 7),
            post_span: a.num("post-span", 7),
            rectangles: (a.has("rectangles") || a.has("quartets")).then(|| {
                sutro_layout::weave::trial::Rectangle {
                    attempts: a.num("rectangles", a.num("quartets", 0)),
                    live: a.has("live-inputs").then(|| a.has("refetch")),
                    contractions: a
                        .has("collapse")
                        .then(|| (a.request(None), a.capture_policy())),
                    groups: a.has("groups").then(|| a.text("groups", "").to_owned()),
                    wide: a.has("wide"),
                    classes: a
                        .has("quartets")
                        .then(|| a.num("axes", usize::from(!a.has("hold")))),
                    width: a.num("route-beam", 48),
                    axis: a.text("axis", "both").to_owned(),
                    spread: a.num("spread", 0),
                    gap: a.num("gap", 12),
                    band: [a.num("from", 0), a.num("until", 4096)],
                    pattern: a.num("pattern", 0),
                    debt: a.num("debt", 0) as i32,
                    repay: a.num("repay", 1),
                    motion: a.motion(),
                }
            }),
        }
    }
    fn request(
        &self,
        outputs: Option<[usize; 4]>,
    ) -> sutro_layout::weave::crossed::lifetimes::contract::Request {
        sutro_layout::weave::crossed::lifetimes::contract::Request {
            limit: self.num("collapse", 0) as i32,
            cohorts: self.num("cohorts", 1),
            band: [self.num("from", 0), self.num("until", 4096)],
            carrier: self.has("carrier").then(|| self.num("carrier", 0)),
            outputs,
            external: self.has("all-copies"),
            gap: self.num("paired", self.num("forked", self.num("siblings", 0))),
            siblings: self.has("siblings"),
            separate: self.num("separate", 0),
            fork: self.has("forked"),
            partner: self.has("partner").then(|| self.num("partner", 0)),
            birth: self.num("birth", 0),
            donor: self.has("donor").then(|| self.num("donor", 0)),
            trigger: self.has("trigger").then(|| self.num("trigger", 0)),
            relay_gap: self.num("relay-gap", 0),
            retire: self.has("retire"),
            trade: self.num("trade", 0),
            ring: self.num("ring", 2),
            firm: self.has("firm"),
            terms: self.terms(),
            carry: self.has("carry"),
            supply: self.num("supply", 0),
            supplier: self.has("supplier").then(|| self.num("supplier", 0)),
            divide: self.num("divide", 0),
            reader: self.has("reader").then(|| self.num("reader", 0)),
            fold_gap: self.num("fold-gap", 0),
            join: self.has("join").then(|| self.num("join", 0)),
            fuse: self.has("fuse"),
        }
    }
    fn terms(&self) -> Option<[usize; 4]> {
        let n = if self.has("paired") {
            4
        } else {
            self.num("ring", 2)
        };
        let mut ids = [0usize; 4];
        let mut words = self.text("terms", "").split(',');
        for i in 0..n {
            let v = words.next()?.parse::<usize>().ok()?;
            if v < 512 || ids[..i].contains(&v) {
                return None;
            }
            ids[i] = v;
        }
        words.next().is_none().then_some(ids)
    }
    fn residents(&self) -> Option<[usize; 3]> {
        use sutro_layout::weave::crossed::lifetimes::contract::resident_tiers;
        let mut words = self.text("resident", "").split(',');
        let a = words.next()?.parse().ok()?;
        let b = words.next()?.parse().ok()?;
        let c = match words.next() {
            None => 0,
            Some(t) => t.parse::<usize>().ok().filter(|&v| v > 0)?,
        };
        let tiers = [a, b, c];
        (words.next().is_none() && resident_tiers(tiers)).then_some(tiers)
    }
    fn tier_pair(&self, key: &str) -> Option<[usize; 2]> {
        let (a, b) = self.text(key, "").split_once(',')?;
        let (a, b) = (a.parse::<usize>().ok()?, b.parse::<usize>().ok()?);
        (a > 0 && a < b && b <= 30).then_some([a, b])
    }
    fn capture_policy(&self) -> sutro_layout::weave::crossed::lifetimes::contract::Policy {
        use sutro_layout::weave::crossed::lifetimes::contract::Links;
        sutro_layout::weave::crossed::lifetimes::contract::Policy {
            links: match self.text("rewire", "") {
                "chain" => Links::Chain,
                "split" => Links::Split,
                "reverse" => Links::Reverse,
                _ => Links::Keep,
            },
            refetch: self.has("refetch"),
            pool: self.has("pool"),
            capture: self.num("capture", 0),
            redirect: self.has("redirect"),
            forward: self.has("forward"),
            share: self.tier_pair("share"),
            shadow: self.has("shadow"),
            slope: self.num("slope", 0) as i32,
            resident: self.residents(),
            restore: self.has("restore"),
        }
    }
    fn motion(&self) -> sutro_layout::weave::swap::Motion {
        let a = self;
        sutro_layout::weave::swap::Motion {
            slide: a.num("slide", 0),
            corridor: a.num("corridor", 0),
            borrow: a.num("borrow", 0),
            distance: a.num("distance", 1),
            premium: a.num("premium", 1) as i32,
            dense: a.num("dense", 0),
            greedy: a.has("greedy"),
            either: a.has("either"),
        }
    }
    fn ids(&self) -> Vec<usize> {
        if self.has("at") {
            return vec![self.num("at", 0)];
        }
        let mut ids = pairs(self.has("wide"));
        match self.text("axis", if self.has("walk") { "row" } else { "both" }) {
            "row" => ids.retain(|&id| id < 256),
            "column" => ids.retain(|&id| id >= 256),
            _ => {}
        }
        ids
    }
}
struct Run<'a> {
    a: &'a Flags,
    db: Archive,
    key: String,
    before: usize,
    best: usize,
    seen: bool,
    kept: usize,
    tested: usize,
    feasible: usize,
    receipts: usize,
    clock: Instant,
}
impl Run<'_> {
    fn record(
        &mut self,
        old: &Program,
        q: &Program,
        info: &mut Value,
        note: &str,
        time: Instant,
    ) -> Result<(), String> {
        let score = q.verify()?;
        let body = q.emit()?;
        let key = sha256(&body);
        self.best = self.best.min(score);
        self.feasible += 1;
        let expected = self.a.text("expect", "");
        self.seen |= key[..expected.len()].eq_ignore_ascii_case(expected);
        info["score"] = json!(score);
        info["sha"] = json!(key);
        if q != old
            && self.a.has("submit")
            && (score < self.before || score == self.before && self.kept < self.a.num("keep", 0))
        {
            let r = self.db.submit(
                &body,
                &self.key,
                "rust_layout",
                note,
                time.elapsed().as_secs_f64(),
            )?;
            if r.score != score || r.sha != key {
                return Err("incorrect archive receipt".into());
            }
            info["receipt"] = json!([r.status, r.seq]);
            self.kept += usize::from(score == self.before);
            self.receipts += 1;
        }
        Ok(())
    }
    fn crossed(&mut self, old: Program) -> Result<(), String> {
        use sutro_layout::weave::{crossed, joint, Projection};
        let a = self.a;
        #[cfg(not(feature = "repair"))]
        if a.has("bridge") {
            return Err("--bridge requires --features repair".into());
        }
        let p = Problem::new(old)?;
        #[derive(Clone, Copy, Debug)]
        enum Selection<'c> {
            Grid([usize; 2]),
            Outputs([usize; 4]),
            Drop(&'c crossed::lifetimes::contract::Candidate),
        }
        let ids = pairs(a.has("wide"));
        let mut keys = Vec::new();
        let band = [a.num("from", 0), a.num("until", 4096)];
        let rows = if a.has("rows") {
            vec![a.num("rows", 0)]
        } else {
            ids.iter().copied().filter(|&i| i < 256).collect()
        };
        let cols = if a.has("cols") {
            vec![a.num("cols", 0) + 256]
        } else {
            ids.iter().copied().filter(|&i| i >= 256).collect()
        };
        let given = if a.has("outputs") {
            Some(
                a.text("outputs", "")
                    .split(',')
                    .map(str::parse::<usize>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid output ID")?
                    .try_into()
                    .map_err(|_| "select four output IDs")?,
            )
        } else {
            None
        };
        let choices;
        if a.has("collapse") {
            choices = crossed::lifetimes::contract::candidates(&p, a.request(given))?;
            if a.has("carrier") && choices.is_empty() {
                return Err("the specified copy has no eligible complete set of users".into());
            }
            keys.extend(choices.iter().map(Selection::Drop));
        } else if a.has("groups") {
            keys.extend(
                crossed::lifetimes::groups(&p, a.text("groups", ""), a.has("wide"), band)?
                    .into_iter()
                    .map(Selection::Outputs),
            );
        } else if let Some(outputs) = given {
            keys.push(Selection::Outputs(outputs));
        } else {
            for &r in &rows {
                for &s in &cols {
                    if crossed::touches(&p, [r, s], band)? {
                        keys.push(Selection::Grid([r, s]));
                    }
                }
            }
        }
        let seed = a.num("seed", 1234) as u64;
        if a.has("seed") {
            Mt::native(seed as u32).shuffle(&mut keys);
        }
        let mut cache = BTreeMap::new();
        for selection in keys
            .into_iter()
            .skip(a.num("start", 0))
            .take(a.num("count", usize::MAX))
        {
            let time = Instant::now();
            let split = seed
                ^ match selection {
                    Selection::Grid([r, s]) => ((r as u64) << 16) ^ s as u64,
                    Selection::Outputs(ids) => ids.into_iter().fold(0, |x, y| x << 8 ^ y as u64),
                    Selection::Drop(r) => {
                        r.outputs
                            .into_iter()
                            .fold(r.copy() as u64, |x, y| x << 8 ^ y as u64)
                            ^ ((r.partner().unwrap_or(0) as u64) << 48)
                    }
                };
            let c = joint::Limits {
                settings: a.settings(),
                width: a.num("beam", 256),
                budget: a.num("budget", 0) as i32,
                seed: if a.has("vary") { split } else { 0 },
                hold: a.has("hold"),
                free: a.num("free", 0),
                sites: 0,
            };
            let axes = a.num("axes", usize::from(!c.hold));
            let (q, mut report) = match selection {
                Selection::Drop(r) => r.search(&p, c, a.motion(), a.capture_policy()),
                Selection::Outputs(outputs) => {
                    crossed::lifetimes::group(&p, outputs, c, a.motion(), a.has("refetch"))
                }
                Selection::Grid(ids) if a.has("live-inputs") => {
                    crossed::lifetimes::search(&p, ids, c, a.motion(), a.has("refetch"))
                }
                Selection::Grid([r, s]) => {
                    for id in [r, s] {
                        if let std::collections::btree_map::Entry::Vacant(slot) = cache.entry(id) {
                            slot.insert(Projection::new(&p, id)?);
                        }
                    }
                    crossed::search(&p, [&cache[&r], &cache[&s]], c, axes, a.motion())
                }
            }
            .map_err(|e| format!("crossed {selection:?} - {e}"))?;
            if let Some(q) = q {
                #[cfg(feature = "repair")]
                let q = if a.has("bridge") {
                    let (q, repair) = sutro_layout::weave::trial::bridge_compared(
                        &p.trace.p,
                        q,
                        &a.trial_options(),
                        split,
                        a.has("control"),
                    )?;
                    report["bridge"] = repair;
                    if a.has("relay-gap") {
                        report["final_relays"] = crossed::lifetimes::final_relays(&q)?;
                    }
                    q
                } else {
                    q
                };
                if a.has("live-inputs") {
                    report["copies_change"] =
                        json!(q.ops.len() as i32 - p.trace.p.ops.len() as i32);
                }
                let target = match selection {
                    Selection::Grid([r, s]) => format!("row pair {r} and column pair {}", s - 256),
                    Selection::Outputs(ids) => format!("outputs {ids:?}"),
                    Selection::Drop(r) => {
                        format!(
                            "outputs {:?} and try deleting input copy {}{}",
                            r.outputs,
                            r.copy(),
                            r.partner()
                                .map_or_else(String::new, |v| format!(" and {v}"))
                        )
                    }
                };
                let note=format!("Replan four reductions across {target}. Exchange {} products. Test {} follow-ups. Seed {seed}.",report["products"],a.num("bridge",0));
                self.record(&p.trace.p, &q, &mut report, &note, time)?;
            }
            self.tested += 1;
            report["elapsed"] = json!(time.elapsed().as_secs_f64());
            println!("{report}");
        }
        Ok(())
    }
    fn cube(&mut self, old: Program) -> Result<(), String> {
        use sutro_layout::weave::cube::{Catalog, Cube, Limits};
        let a = self.a;
        #[cfg(not(feature = "repair"))]
        if a.has("bridge") {
            return Err("--bridge requires --features repair".into());
        }
        let problem = Problem::new(old)?;
        let fixed = ["rows", "cols", "inner-pair"].map(|k| a.has(k).then(|| a.num(k, 0)));
        let mut keys = Cube::keys(a.has("wide"), a.num("spread", 0), fixed);
        let seed = a.num("seed", 1234) as u64;
        if a.has("seed") {
            Mt::native(seed as u32).shuffle(&mut keys);
        }
        let band = a.num("from", 0)..a.num("until", 4096);
        let hold = a.has("hold");
        let settings = a.settings();
        let c = Limits {
            settings,
            axes: a.num("axes", usize::from(!hold)),
            moved: a.num("moved", usize::from(!hold)),
            budget: a.num("budget", 0) as i32,
            braid: a.has("braid"),
            seed,
            vary: a.has("vary"),
            hold,
            draws: a.num("draws", 1),
        };
        let mut cache = Catalog::new(&problem, c);
        let mut skip = a.num("start", 0);
        let count = a.num("count", usize::MAX);
        for ids in keys {
            let cube = Cube::new(&problem, ids)?;
            if !cube.ticks.iter().any(|v| band.contains(v)) {
                continue;
            }
            if skip > 0 {
                skip -= 1;
                continue;
            }
            if self.tested >= count {
                break;
            }
            let t = Instant::now();
            let (proposals, stats) = cache.candidates(cube);
            let mut report = stats.report();
            report["cube"] = json!(cube.ids);
            report["positions"] = json!(cube.ticks);
            let mut proposals_checked = vec![];
            for candidate in proposals {
                let mut info = candidate.report();
                if let Some(q) = cache.replay(cube, candidate)? {
                    #[cfg(feature = "repair")]
                    let q = if a.has("bridge") {
                        let split = seed ^ cube.code() ^ u64::from_le_bytes(candidate.permutation);
                        let (q, repair) = sutro_layout::weave::trial::bridge(
                            &problem.trace.p,
                            q,
                            &a.trial_options(),
                            split,
                        )?;
                        info["bridge"] = repair;
                        q
                    } else {
                        q
                    };
                    let note=format!("Replan six role pairs over cube {:?}. Permute {} product sites. Test {} repair passes. Seed {seed}.",cube.ids,candidate.moved,a.num("bridge",0));
                    self.record(&problem.trace.p, &q, &mut info, &note, t)?;
                } else {
                    info["rejected"] = json!(true);
                }
                proposals_checked.push(info);
            }
            report["proposals"] = json!(proposals_checked);
            report["elapsed"] = json!(t.elapsed().as_secs_f64());
            println!("{report}");
            self.tested += 1;
        }
        Ok(())
    }
    fn swap(&mut self, old: Program) -> Result<(), String> {
        use sutro_layout::weave::{joint, swap::Sites};
        let a = self.a;
        #[cfg(not(feature = "repair"))]
        if a.has("bridge") {
            return Err("--bridge requires --features repair".into());
        }
        let problem = Problem::new(old)?;
        let sites = Sites::new(&problem);
        let seed = a.num("seed", 1234) as u64;
        let rectangle = a.has("rectangle");
        let gap = a.num(
            "gap",
            if a.has("right") {
                4095
            } else if rectangle {
                16
            } else {
                8
            },
        );
        let end = a.num("until", 4096);
        let start = a.num("from", 0);
        let mut keys = if rectangle {
            sites
                .rectangles(a.text("axis", "both"), a.num("spread", 0), gap)
                .into_iter()
                .filter(|&[x, _, _, y]| {
                    x >= start && y < end && a.num("left", x) == x && a.num("right", y) == y
                })
                .collect::<Vec<_>>()
        } else {
            let mut keys = Vec::new();
            for x in start..end {
                if a.num("left", x) != x {
                    continue;
                }
                for y in x + 1..end.min(x + gap + 1) {
                    if a.num("right", y) == y
                        && sites.legal([x, y])
                        && sites.axes([x, y]) >= a.num("axes", 1)
                    {
                        keys.push([x, y, 0, 0]);
                    }
                }
            }
            keys
        };
        if a.has("seed") {
            Mt::native(seed as u32).shuffle(&mut keys);
        }
        let settings = a.settings();
        for xy in keys
            .into_iter()
            .skip(a.num("start", 0))
            .take(a.num("count", usize::MAX))
        {
            let t = Instant::now();
            let xy = &xy[..if rectangle { 4 } else { 2 }];
            let split = xy
                .chunks_exact(2)
                .fold(seed, |salt, p| salt ^ ((p[0] as u64) << 16) ^ p[1] as u64);
            let c = joint::Limits {
                settings,
                width: a.num("beam", 96),
                budget: a.num("budget", 0) as i32,
                seed: if a.has("vary") { split } else { 0 },
                hold: a.has("hold"),
                free: a.num("free", 0),
                sites: a.num("sites", 0),
            };
            let motion = a.motion();
            let (q, stats) = sites
                .solve(
                    xy,
                    a.num("pattern", if rectangle { 23 } else { 1 }),
                    c,
                    motion,
                )
                .map_err(|e| format!("sites {xy:?} - {e}"))?;
            let mut report = stats.report();
            report["sites"] = json!(xy);
            report["axes"] = json!(if rectangle {
                2
            } else {
                sites.axes([xy[0], xy[1]])
            });
            if let Some(q) = q {
                #[cfg(feature = "repair")]
                let q = if a.has("bridge") {
                    let (q, repair) = sutro_layout::weave::trial::bridge(
                        &problem.trace.p,
                        q,
                        &a.trial_options(),
                        split,
                    )?;
                    report["bridge"] = repair;
                    q
                } else {
                    q
                };
                let note=format!("Replan all inputs and two reductions simultaneously at product sites {xy:?}. Slide up to {} instructions. Hold order {}. Test {} repair passes. Seed {seed}.",motion.slide,c.hold,a.num("bridge",0));
                self.record(&problem.trace.p, &q, &mut report, &note, t)?;
            }
            report["elapsed"] = json!(t.elapsed().as_secs_f64());
            println!("{report}");
            self.tested += 1;
        }
        Ok(())
    }
    fn pivot(&mut self, old: Program) -> Result<(), String> {
        use sutro_layout::weave::joint;
        let a = self.a;
        let problem = Problem::new(old)?;
        let mut crossings = Vec::new();
        for id in a.ids() {
            for k in 0..16 {
                if a.num("inner", k) != k {
                    continue;
                }
                for m in 0..16 {
                    if a.num("other", m) == m {
                        crossings.push((id, k, m));
                    }
                }
            }
        }
        let seed = a.num("seed", 1234) as u64;
        if a.has("seed") {
            Mt::native(seed as u32).shuffle(&mut crossings);
        }
        let c = joint::Limits {
            settings: a.settings(),
            width: a.num("beam", 192),
            budget: a.num("budget", 0) as i32,
            seed: if a.has("vary") { seed } else { 0 },
            hold: a.has("hold"),
            free: a.num("free", 0),
            sites: a.num("sites", 0),
        };
        let separate = a.has("apart");
        #[cfg(not(feature = "repair"))]
        if a.has("bridge") {
            return Err("--bridge requires --features repair".into());
        }
        let mut subset = crossings
            .into_iter()
            .skip(a.num("start", 0))
            .take(a.num("count", usize::MAX))
            .collect::<Vec<_>>();
        let mut cached = None;
        let active = a.has("project") || a.has("trellis");
        if active {
            subset.sort_by_key(|&(id, _, _)| id);
        }
        for (id, k, m) in subset {
            let t = Instant::now();
            let split = seed ^ ((id as u64) << 16) ^ ((k as u64) << 8) ^ m as u64;
            let mut report = json!({});
            let mut choices = Vec::new();
            let mut arrivals = Vec::new();
            if active {
                use sutro_layout::weave::Projection;
                if cached
                    .as_ref()
                    .is_none_or(|p: &Projection| p.board.id != id)
                {
                    cached = Some(Projection::new(&problem, id)?);
                }
                let projection = cached.as_ref().unwrap();
                if a.has("trellis") {
                    let (q, mut data) = if a.has("slide") {
                        sutro_layout::weave::swap::flex::search(
                            &problem,
                            projection,
                            [k, m],
                            c,
                            a.motion(),
                            a.num("gap", 4095),
                        )
                    } else {
                        joint::trellis::search(&problem, projection, [k, m], c)
                    }
                    .map_err(|e| format!("trellis {id} {k} {m} - {e}"))?;
                    if let Some(q) = q {
                        let quote = data["quotes"].as_array_mut().unwrap().pop().unwrap();
                        let defect = quote["class"].as_u64().unwrap() as u32;
                        arrivals.push((defect, Some(q), quote));
                    }
                    report = data;
                } else {
                    let limits = Limits {
                        seed: split,
                        ..a.limits()
                    };
                    let q = projection.classes(k, m, limits, a.has("vary"));
                    report = json!({"rank":q.rank, "kernel":q.kernel, "examined":q.examined,
                    "single":q.single,"restricted":projection.restricted, "quotes":[]});
                    for (d, s) in q.proposals {
                        choices.push((d, Some((&projection.board, s))));
                    }
                }
            } else {
                choices.push((0, None));
            }
            for (defect, projection) in choices {
                let (q, stats) = joint::quote(&problem, id, [k, m], c, separate, projection)
                    .map_err(|e| format!("crossing {id} {k} {m} - {e}"))?;
                let mut quote = stats.report();
                if let Some((_, s)) = projection {
                    quote["class"] = json!(defect);
                    quote["outside"] = json!(stats.outside);
                    quote["products"] = json!(s.flips() * 2);
                    quote["active"] = json!([s.mask[k], s.mask[16 + m]]);
                    if q.is_some() {
                        quote["mask"] = json!(&s.mask[..16]);
                    }
                }
                arrivals.push((defect, q, quote));
            }
            for (defect, q, mut quote) in arrivals {
                if let Some(q) = q.filter(|_| {
                    !a.has("exchange")
                        || quote["fees"][0] != 0
                        || quote["delta"].as_i64().is_some_and(|d| d < 0)
                }) {
                    #[cfg(feature = "repair")]
                    let q = if a.has("bridge") {
                        let (q, repair) = sutro_layout::weave::trial::bridge(
                            &problem.trace.p,
                            q,
                            &a.trial_options(),
                            split ^ defect as u64,
                        )?;
                        quote["bridge"] = repair;
                        q
                    } else {
                        q
                    };
                    let way = if separate { "separately" } else { "jointly" };
                    let movement = if active {
                        format!(
                            "Lift class {defect} on {} products with slide {}.",
                            quote["products"],
                            a.num("slide", 0)
                        )
                    } else {
                        format!("Hold labels {}.", c.hold)
                    };
                    let note=format!("Route two operands and two sums {way} at line pair {id}, inner {k}, opposite {m}. {movement} Use {} repair passes. Seed {seed}.",a.num("bridge",0));
                    self.record(&problem.trace.p, &q, &mut quote, &note, t)?;
                }
                if active {
                    report["quotes"].as_array_mut().unwrap().push(quote);
                } else {
                    report = quote;
                }
            }
            report["crossing"] = json!([id, k, m]);
            report["elapsed"] = json!(t.elapsed().as_secs_f64());
            println!("{report}");
            self.tested += 1;
        }
        Ok(())
    }
    fn direct(&mut self, old: Program) -> Result<(), String> {
        let a = self.a;
        let problem = Problem::new(old)?;
        let mut ids = a.ids();
        if a.has("seed") {
            Mt::native(a.num("seed", 1234) as u32).shuffle(&mut ids)
        }
        let search = a.limits();
        for id in ids
            .into_iter()
            .skip(a.num("start", 0))
            .take(a.num("count", usize::MAX))
        {
            let t = Instant::now();
            let b = Board::new(&problem, id, a.settings())?;
            let mut report = b.report();
            if a.has("identity") {
                let (q, cost) = b.assign(&problem.trace.p, [0; 32], 0)?;
                report["identity"] = json!(cost);
                report["feasible"] = json!(q.addresses().is_ok());
            }
            if a.has("solve") {
                let (solutions, stats) = b.solve(search, a.num("budget", 0) as i32);
                report["solver"] = stats.report();
                let mut candidates = vec![];
                for (i, s) in solutions.iter().enumerate() {
                    let (q, cost) = b.assign(
                        &problem.trace.p,
                        s.mask,
                        if a.has("vary") {
                            search.seed ^ i as u64
                        } else {
                            0
                        },
                    )?;
                    if cost != s.delta {
                        return Err(format!("price mismatch {cost} vs {} pair {id}", s.delta));
                    }
                    let mut info = s.report();
                    let feasible = q.addresses().is_ok();
                    info["feasible"] = json!(feasible);
                    if feasible {
                        let note=format!("Replan input routes and all paired sums at line pair {id} under independent product swaps. {} positions changed. Seed {}.",2*s.flips(),search.seed);
                        self.record(&problem.trace.p, &q, &mut info, &note, t)?;
                    }
                    candidates.push(info)
                }
                report["candidates"] = json!(candidates);
            }
            report["elapsed"] = json!(t.elapsed().as_secs_f64());
            println!("{report}");
            self.tested += 1;
        }
        Ok(())
    }
    #[cfg(feature = "repair")]
    fn walk(&mut self, old: Program) -> Result<(), String> {
        use sutro_layout::weave::trial;
        let a = self.a;
        let c = a.trial_options();
        let start = a.num("start", 0);
        for i in start..start + a.num("count", 1) {
            let t = Instant::now();
            let seed = (c.search.seed + i as u64) & u32::MAX as u64;
            let (q, mut report) = trial::run(&old, &c, seed)?;
            let note=format!("Route {} lines, {} crossings, {} rectangles and {} quartets. Exchange {} products. Test {} follow-up fragments. Seed {seed}.",report["lines"],report["crossings"],report["rectangles"],report["quartets"],report["products"],report["tested"]);
            self.record(&old, &q, &mut report, &note, t)?;
            if !a.has("detail") && q.score() == self.before {
                report.as_object_mut().unwrap().remove("frames");
            }
            report["before"] = json!(self.before);
            report["parent"] = json!(&self.key[..16]);
            report["elapsed"] = json!(t.elapsed().as_secs_f64());
            println!("{report}");
            self.tested += 1;
        }
        Ok(())
    }
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!("{HELP}");
        return Ok(());
    }
    let a = Flags::parse(args)?;
    let mut db = Archive::open()?;
    let key = match a.text("parent", "best") {
        "best" => db.best()?,
        "seed" => db.identify("f975e0d3ef376c5a")?,
        k => db.identify(k)?,
    };
    let p = Program::parse(&db.fetch(&key)?)?;
    let before = p.verify()?;
    let mut r = Run {
        a: &a,
        db,
        key,
        before,
        best: before,
        seen: false,
        kept: 0,
        tested: 0,
        feasible: 0,
        receipts: 0,
        clock: Instant::now(),
    };
    if a.has("walk") {
        #[cfg(feature = "repair")]
        r.walk(p)?;
        #[cfg(not(feature = "repair"))]
        return Err("--walk requires --features repair".into());
    } else if a.has("swap") {
        r.swap(p)?;
    } else if a.has("pivot") {
        r.pivot(p)?;
    } else if a.has("crossed") {
        r.crossed(p)?;
    } else if a.has("cube") {
        r.cube(p)?;
    } else {
        r.direct(p)?;
    }
    println!(
        "{}",
        json!({"args":a.args,"parent":r.key,"before":before,"patterns":r.tested,"best":r.best,
        "feasible":r.feasible,"receipts":r.receipts,"elapsed":r.clock.elapsed().as_secs_f64()})
    );
    if r.tested == 0 {
        return Err("no matching search patterns".into());
    }
    if a.has("expect") && !r.seen {
        return Err("expected digest was not reproduced".into());
    }
    Ok(())
}
