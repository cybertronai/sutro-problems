//! Add a common raw relay for two different outputs, optionally moving
//! a third chain into the vacancy. Exact operation and slot checks precede
//! publication. Inputs supplied via --ir are for read-only diagnostics.
#[path = "bridges/align.rs"]
mod align;
#[path = "bridges/assign.rs"]
mod assign;
#[path = "bridges/balance.rs"]
mod balance;
#[path = "bridges/bank.rs"]
mod bank;
#[path = "bridges/chunks.rs"]
mod chunks;
#[path = "bridges/collapse.rs"]
mod collapse;
#[path = "bridges/colour.rs"]
mod colour;
#[path = "bridges/columns.rs"]
mod columns;
#[path = "bridges/drain.rs"]
mod drain;
#[path = "bridges/endpoint.rs"]
mod endpoint;
#[path = "bridges/engine.rs"]
mod engine;
#[path = "bridges/fuse.rs"]
mod fuse;
#[path = "bridges/gather.rs"]
mod gather;
#[path = "bridges/inner.rs"]
mod inner;
#[path = "bridges/ladder.rs"]
mod ladder;
#[path = "bridges/lift.rs"]
mod lift;
#[path = "bridges/motion.rs"]
mod motion;
#[path = "bridges/pieces.rs"]
mod pieces;
#[path = "bridges/pricing.rs"]
mod pricing;
#[path = "bridges/prune.rs"]
mod prune;
#[path = "bridges/remote.rs"]
mod remote;
#[path = "bridges/retire.rs"]
mod retire;
#[path = "bridges/reverse.rs"]
mod reverse;
#[path = "bridges/roles.rs"]
mod roles;
#[path = "bridges/settle.rs"]
mod settle;
#[path = "bridges/splice.rs"]
mod splice;
#[path = "bridges/split.rs"]
mod split;
#[path = "bridges/stream.rs"]
mod stream;
use engine::{Engine, Index, Patch, Plan};
use serde_json::{json, Value};
use std::time::Instant;
use sutro16::{sha256, Archive, Code, Program};

const N: usize = 512;
const Z: usize = 32;
const W: usize = 64;

#[derive(Clone)]
struct Config {
    bank: bank::Params,
    gather: gather::Params,
    chunks: chunks::Params,
    roles: roles::Params,
    collapse: usize,
    collapse_tier: usize,
    collapse_tail: usize,
    collapse_single: bool,
    collapse_stage: usize,
    collapse_pivot: usize,
    collapse_cross: usize,
    inner: usize,
    inner_tight: usize,
    inner_relay: usize,
    inner_merge: usize,
    align: usize,
    align_gap: usize,
    align_mode: usize,
    align_cuts: usize,
    align_prune: usize,
    align_stage: usize,
    align_probe: usize,
    align_cycles: usize,
    align_flow: usize,
    align_shadow: bool,
    align_order: usize,
    align_chain: usize,
    align_lines: usize,
    align_shape: usize,
    align_span: usize,
    align_checks: usize,
    align_bias: usize,
    align_drop: usize,
    align_sweep: usize,
    align_dual: usize,
    align_other: usize,
    align_turn: usize,
    align_spare: usize,
    align_room: usize,
    align_carry: usize,
    align_rotate: bool,
    align_end: usize,
    align_run: usize,
    align_places: usize,
    align_style: usize,
    align_width: usize,
    align_row: usize,
    align_look: usize,
    align_flex: usize,
    align_insert: usize,
    align_take: usize,
    align_distance: usize,
    align_range: usize,
    align_shift: usize,
    align_loss: usize,
    align_limit: usize,
    align_pool: [usize; 2],
    drain: usize,
    drain_turn: usize,
    drain_mode: usize,
    inner_mode: usize,
    endpoint: endpoint::Params,
    fuse: usize,
    reach_tier: usize,
    fast: bool,
    costed: bool,
    path: Option<String>,
    stream: stream::Params,
    loan: balance::Options,
    batch: Option<String>,
    parent: String,
    axis: usize,
    low: usize,
    high: usize,
    reach: usize,
    margin: usize,
    prior: usize,
    mate_tier: usize,
    enter: bool,
    double: bool,
    retire: usize,
    only_retire: bool,
    columns: usize,
    only_columns: bool,
    lift: usize,
    lift_tier: usize,
    only_lift: bool,
    split: usize,
    split_tier: usize,
    only_split: bool,
    settle: usize,
    reverse: usize,
    forge: usize,
    splice: usize,
    splice_tier: usize,
    relax: usize,
    ladder: usize,
    stages: usize,
    reverse_tier: usize,
    only_settle: bool,
    repair: usize,
    move_product: usize,
    pad: usize,
    extend: usize,
    exchange: usize,
    top: usize,
    tier: usize,
    hops: usize,
    twins: usize,
    allowance: usize,
    side: usize,
    span: usize,
    min: usize,
    max: usize,
    chain: usize,
    nodes: usize,
    neutral: bool,
    submit: bool,
    brief: bool,
    keep: bool,
    pair: Option<[usize; 2]>,
    expected: Option<String>,
    receipt: Option<Value>,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            bank: bank::Params::default(),
            roles: roles::Params::default(),
            collapse: 0,
            collapse_tier: 2,
            collapse_tail: 0,
            collapse_single: false,
            collapse_stage: 0,
            collapse_pivot: 0,
            collapse_cross: 0,
            gather: gather::Params::default(),
            chunks: chunks::Params::default(),
            inner: 0,
            inner_tight: 0,
            inner_relay: 0,
            inner_merge: 0,
            align: 0,
            align_gap: 0,
            align_mode: 0,
            align_cuts: 0,
            align_prune: 0,
            align_stage: 0,
            align_probe: 0,
            align_cycles: 1,
            align_flow: 0,
            align_shadow: false,
            align_order: 0,
            align_chain: 0,
            align_lines: 0,
            align_shape: 0,
            align_span: 0,
            align_checks: 128,
            align_bias: 0,
            align_drop: 0,
            align_sweep: 0,
            align_dual: 0,
            align_other: 0,
            align_turn: 0,
            align_spare: 0,
            align_room: 6,
            align_carry: 0,
            align_rotate: false,
            align_end: 0,
            align_run: 1,
            align_places: 0,
            align_style: 0,
            align_width: 128,
            align_row: 0,
            align_look: 0,
            align_flex: 0,
            align_insert: 0,
            align_take: 0,
            align_distance: 16,
            align_range: 72,
            align_shift: 0,
            align_loss: 0,
            align_limit: 150_000,
            align_pool: [0, 0],
            drain: 0,
            drain_turn: 0,
            drain_mode: 0,
            inner_mode: 0,
            endpoint: endpoint::Params::default(),
            fuse: 0,
            reach_tier: 0,
            fast: false,
            costed: false,
            path: None,
            stream: stream::Params::default(),
            loan: balance::Options {
                smooth: 0,
                tighten: 0,
                feedback: 0,
                chase: 0,
                levels: [[0; 2]; 4],
                reflow: 0,
                pool: false,
                exact: false,
                debt: 0,
                tier: 0,
                partner: 0,
                distance: 3,
                limit: 500,
                scans: 16,
            },
            batch: None,
            parent: String::new(),
            axis: 1,
            low: 0,
            high: 4096,
            reach: 24,
            margin: 3,
            prior: 14,
            mate_tier: 0,
            enter: false,
            double: false,
            retire: 0,
            only_retire: false,
            columns: 0,
            only_columns: false,
            lift: 0,
            lift_tier: 2,
            only_lift: false,
            split: 0,
            split_tier: 2,
            only_split: false,
            settle: 0,
            reverse: 0,
            forge: 0,
            splice: 0,
            splice_tier: 3,
            relax: 0,
            ladder: 0,
            stages: 3,
            reverse_tier: 2,
            only_settle: false,
            repair: 3,
            move_product: 0,
            pad: 0,
            extend: 0,
            exchange: 0,
            top: 7,
            tier: 0,
            hops: 320,
            twins: 0,
            allowance: 2,
            side: 2,
            span: 0,
            min: 3,
            max: 8,
            chain: 3,
            nodes: 96,
            neutral: false,
            submit: false,
            brief: false,
            keep: false,
            pair: None,
            expected: None,
            receipt: None,
        }
    }
}
fn parse(args: impl IntoIterator<Item = String>) -> Result<Config, String> {
    let mut args = args.into_iter();
    let mut c = Config::default();
    while let Some(k) = args.next() {
        let mut next = || {
            args.next()
                .ok_or_else(|| format!("missing argument to {k}"))
        };
        let mut number = || next()?.parse::<usize>().map_err(|_| format!("invalid {k}"));
        match k.as_str() {
            "--parent" => c.parent = next()?,
            "--ir" => c.path = Some(next()?),
            "--stream" => c.stream.steps = number()?,
            "--exact-pair" => c.loan.exact = true,
            "--costed" => c.costed = true,
            "--debt" => c.loan.debt = number()?,
            "--smooth" => c.loan.smooth = number()?,
            "--tighten" => c.loan.tighten = number()?,
            "--feedback" => c.loan.feedback = number()?,
            "--chase" => c.loan.chase = number()?,
            "--shorter" => c.bank.shorter = true,
            "--reflow" => c.loan.reflow = number()?,
            "--level" => {
                let a = number()?;
                let b = number()?;
                if a == 0 || a >= b || b >= Z {
                    return Err("invalid disjoint tier pair".into());
                }
                let slot = c
                    .loan
                    .levels
                    .iter_mut()
                    .find(|p| p[0] == 0)
                    .ok_or("too many disjoint pairs")?;
                *slot = [a, b];
            }
            "--pool" => {
                c.loan.pool = true;
                c.loan.tier = number()?;
                c.loan.partner = number()?;
            }
            "--loan" => c.loan.tier = number()?,
            "--fuse" => c.fuse = number()?,
            "--reach-tier" => c.reach_tier = number()?,
            "--direct" => c.fast = true,
            "--pieces" => c.bank.choice.pieces = Some((number()?, number()?)),
            "--raw-pieces" => c.bank.choice.raw = true,
            "--drop-pieces" => c.bank.choice.drop = true,
            "--fraction" => c.bank.choice.fraction = Some(number()?),
            "--salt" => c.bank.choice.salt = number()?,
            "--sweep" => c.bank.sweep = number()?,
            "--rescue" => c.bank.rescue = number()?,
            "--aliases" => c.bank.aliases = true,
            "--dots" => c.bank.dots = true,
            "--prune" => c.bank.prune = number()?,
            "--bulk" => c.bank.bulk = number()?,
            "--ties" => c.bank.ties = number()?,
            "--bundle" => c.bank.passes = number()?,
            "--bins" => c.bank.bin = number()?,
            "--take" => c.bank.take = number()?,
            "--favor" => c.bank.favor = number()?,
            "--pre-flow" => c.bank.price = number()?,
            "--partner" => c.loan.partner = number()?,
            "--distance" => c.loan.distance = number()?,
            "--loan-limit" => c.loan.limit = number()?,
            "--scans" => c.loan.scans = number()?,
            "--seed" => c.stream.seed = number()?,
            "--rounds" => c.stream.rounds = number()?,
            "--mask" => c.stream.mask = number()?,
            "--targets" => c.stream.targets = number()?,
            "--focus" => c.stream.focus = number()?,
            "--width" => c.stream.width = number()?,
            "--beam" => c.stream.beam = number()?,
            "--flow" => c.stream.flow = number()?,
            "--polish" => c.stream.polish = number()?,
            "--delay" => c.stream.delay = number()?,
            "--walk-span" => c.stream.span = number()?,
            "--sample" => c.stream.sample = number()?,
            "--every" => c.stream.every = number()?,
            "--only" => c.stream.only = number()?,
            "--ablate" => c.stream.ablate = true,
            "--trim-repairs" => c.stream.trim = true,
            "--observe" => c.stream.view = stream::View::parse(&next()?)?,
            "--band" => c.stream.band = Some((number()?, number()?)),
            "--raw-copies" => c.stream.aliases = number()?,
            "--sum-copies" => c.stream.sums = number()?,
            "--batch" => c.batch = Some(next()?),
            "--axis" => c.axis = number()?,
            "--low" => c.low = number()?,
            "--high" => c.high = number()?,
            "--min" => c.min = number()?,
            "--max" => c.max = number()?,
            "--prior" => c.prior = number()?,
            "--mate-tier" => c.mate_tier = number()?,
            "--enter" => c.enter = true,
            "--double" => c.double = true,
            "--retire" => c.retire = number()?,
            "--only-retire" => c.only_retire = true,
            "--columns" => c.columns = number()?,
            "--only-columns" => c.only_columns = true,
            "--lift" => c.lift = number()?,
            "--lift-tier" => c.lift_tier = number()?,
            "--only-lift" => c.only_lift = true,
            "--split" => c.split = number()?,
            "--split-tier" => c.split_tier = number()?,
            "--only-split" => c.only_split = true,
            "--ladder" => c.ladder = number()?,
            "--stages" => c.stages = number()?,
            "--relax" => c.relax = number()?,
            "--splice" => c.splice = number()?,
            "--splice-tier" => c.splice_tier = number()?,
            "--forge" => c.forge = number()?,
            "--pair-search" => c.endpoint.tries = Some(number()?),
            "--pair-budget" => c.endpoint.pairs = number()?,
            "--pair-radius" => c.endpoint.radius = number()?,
            "--pair-limit" => c.endpoint.limit = number()?,
            "--pair-debt" => c.endpoint.debt = number()?,
            "--pair-variants" => c.endpoint.variants = number()?,
            "--pair-ration" => c.endpoint.ration = number()?,
            "--chunks" => c.chunks.count = number()?,
            "--chunk-size" => c.chunks.size = number()?,
            "--chunk-stride" => c.chunks.stride = number()?,
            "--chunk-mode" => c.chunks.mode = number()?,
            "--chunk-debt" => c.chunks.debt = number()?,
            "--chunk-slots" => c.chunks.slots = number()?,
            "--chunk-cross" => c.chunks.cross = number()?,
            "--chunk-width" => c.chunks.width = number()?,
            "--chunk-terms" => c.chunks.terms = number()?,
            "--chunk-drop" => c.chunks.drop = number()?,
            "--chunk-pick" => c.chunks.pick = number()?,
            "--chunk-turn" => c.chunks.turn = number()?,
            "--chunk-inventory" => c.chunks.inventory = number()?,
            "--chunk-local" => c.chunks.local = number()?,
            "--chunk-exits" => c.chunks.exits = number()?,
            "--chunk-rescue" => c.chunks.rescue = number()?,
            "--chunk-price" => c.chunks.price = number()?,
            "--chunk-loss" => c.chunks.loss = number()?,
            "--gather" => c.gather.width = number()?,
            "--gather-mode" => c.gather.modes = number()?,
            "--gather-keep" => c.gather.keep = number()?,
            "--gather-pad" => c.gather.pad = number()?,
            "--gather-slots" => c.gather.slots = number()?,
            "--gather-loss" => c.gather.loss = number()?,
            "--gather-turn" => c.gather.turn = number()?,
            "--gather-share" => c.gather.share = number()?,
            "--gather-reach" => c.gather.reach = number()?,
            "--gather-channels" => c.gather.channels = number()?,
            "--gather-join" => c.gather.join = true,
            "--collapse" => c.collapse = number()?,
            "--collapse-tier" => c.collapse_tier = number()?,
            "--collapse-tail" => c.collapse_tail = number()?,
            "--collapse-single" => c.collapse_single = true,
            "--collapse-stage" => c.collapse_stage = number()?,
            "--collapse-pivot" => c.collapse_pivot = number()?,
            "--collapse-cross" => c.collapse_cross = number()?,
            "--inner" => c.inner = number()?,
            "--inner-tight" => c.inner_tight = number()?,
            "--inner-relay" => c.inner_relay = number()?,
            "--inner-merge" => c.inner_merge = number()?,
            "--align" => c.align = number()?,
            "--align-gap" => c.align_gap = number()?,
            "--align-mode" => c.align_mode = number()?,
            "--align-cuts" => c.align_cuts = number()?,
            "--align-prune" => c.align_prune = number()?,
            "--align-stage" => c.align_stage = number()?,
            "--align-probe" => c.align_probe = number()?,
            "--align-cycles" => c.align_cycles = number()?,
            "--align-flow" => c.align_flow = number()?,
            "--align-shadow" => c.align_shadow = true,
            "--align-order" => c.align_order = number()?,
            "--align-chain" => c.align_chain = number()?,
            "--align-lines" => c.align_lines = number()?,
            "--align-shape" => c.align_shape = number()?,
            "--align-span" => c.align_span = number()?,
            "--align-checks" => c.align_checks = number()?,
            "--align-bias" => c.align_bias = number()?,
            "--align-drop" => c.align_drop = number()?,
            "--align-sweep" => c.align_sweep = number()?,
            "--align-dual" => c.align_dual = number()?,
            "--align-other" => c.align_other = number()?,
            "--align-turn" => c.align_turn = number()?,
            "--align-spare" => c.align_spare = number()?,
            "--align-room" => c.align_room = number()?,
            "--align-carry" => c.align_carry = number()?,
            "--align-rotate" => c.align_rotate = true,
            "--align-end" => c.align_end = number()?,
            "--align-run" => c.align_run = number()?,
            "--align-places" => c.align_places = number()?,
            "--align-style" => c.align_style = number()?,
            "--align-width" => c.align_width = number()?,
            "--align-row" => c.align_row = number()?,
            "--align-look" => c.align_look = number()?,
            "--align-flex" => c.align_flex = number()?,
            "--align-insert" => c.align_insert = number()?,
            "--align-take" => c.align_take = number()?,
            "--align-distance" => c.align_distance = number()?,
            "--align-range" => c.align_range = number()?,
            "--align-shift" => c.align_shift = number()?,
            "--align-loss" => c.align_loss = number()?,
            "--align-limit" => c.align_limit = number()?,
            "--align-pool" => c.align_pool = [number()?, number()?],
            "--drain" => c.drain = number()?,
            "--drain-turn" => c.drain_turn = number()?,
            "--drain-mode" => c.drain_mode = number()?,
            "--inner-mode" => c.inner_mode = number()?,
            "--roles" => c.roles.width = number()?,
            "--role-relay" => c.roles.relay = number()?,
            "--role-weave" => c.roles.weave = number()?,
            "--role-tight" => c.roles.tight = number()?,
            "--role-share" => c.roles.share = number()?,
            "--role-regroup" => c.roles.regroup = number()?,
            "--role-motion" => c.roles.motion = number()?,
            "--role-subset" => c.roles.subset = number()?,
            "--role-cycle" => c.roles.cycle = number()?,
            "--role-axis" => c.roles.axis = number()?,
            "--role-edges" => c.roles.edges = number()?,
            "--role-flex" => c.roles.flex = number()?,
            "--role-mode" => c.roles.mode = number()?,
            "--reverse" => c.reverse = number()?,
            "--reverse-tier" => c.reverse_tier = number()?,
            "--settle" => c.settle = number()?,
            "--only-settle" => c.only_settle = true,
            "--repair" => c.repair = number()?,
            "--move-product" => c.move_product = number()?,
            "--pad" => c.pad = number()?,
            "--extend" => c.extend = number()?,
            "--exchange" => c.exchange = number()?,
            "--top" => c.top = number()?,
            "--tier" => c.tier = number()?,
            "--hops" => c.hops = number()?,
            "--twins" => c.twins = number()?,
            "--allowance" => c.allowance = number()?,
            "--side" => c.side = number()?,
            "--span" => c.span = number()?,
            "--margin" => c.margin = number()?,
            "--reach" => c.reach = number()?,
            "--nodes" => c.nodes = number()?,
            "--chain" => c.chain = number()?,
            "--pair" => c.pair = Some([number()?, number()?]),
            "--neutral" => c.neutral = true,
            "--submit" => c.submit = true,
            "--brief" => c.brief = true,
            "--keep" => c.keep = true,
            "--expect" => c.expected = Some(next()?),
            "--help" => {
                println!("bridges --replay\nbridges --replay-lines\nbridges (--parent SHA|--ir FILE|--batch KEYS) [--axis 1|2|3] [--low N --high N --pair I J] [--min Z --max Z --margin N --reach N --prior N --side N --mate-tier Z --enter --double --retire Z --only-retire --columns N --only-columns --lift D --only-lift --split N --split-tier Z --only-split --settle N --only-settle --roles N --chunks K --chunk-size S --chunk-stride D --chunk-mode M --chunk-debt D --chunk-slots T --chunk-cross B --chunk-width W --chunk-terms M --chunk-drop D --chunk-pick P --chunk-turn T --chunk-inventory N --chunk-local L --chunk-exits E --chunk-rescue R --chunk-price P --chunk-loss L --gather W --gather-mode M --gather-keep K --gather-pad P --gather-slots S --gather-loss L --gather-turn T --gather-join --gather-share N --gather-reach R --gather-channels K --collapse M --collapse-tier Z --collapse-tail R --collapse-single --collapse-stage L --collapse-pivot P --collapse-cross K --inner K --inner-tight T --inner-relay D --inner-merge L --inner-mode M --align W --align-gap D --align-mode M --align-cuts K --align-prune F --align-pool Z W --align-stage N --align-probe P --align-cycles R --align-flow W --align-shadow --align-order M --align-chain K --align-lines L --align-shape S --align-span R --align-checks B --align-bias P --align-drop D --align-sweep M --align-dual F --align-other I --align-turn R --align-spare Z --align-room K --align-carry F --align-rotate --align-end Z --align-run L --align-places K --align-style M --align-width W --align-row I --align-look F --align-flex Z --align-insert T --align-take M --align-distance D --align-range D --align-shift R --align-loss L --align-limit M --drain L --drain-turn T --drain-mode M --pair-search N --pair-budget K --pair-radius R --pair-limit M --pair-debt D --pair-variants V --pair-ration R --role-axis A --role-cycle K --role-motion M --role-regroup R --role-relay D --role-weave N --role-tight K --role-share L --role-subset S --role-edges E --role-mode M --role-flex F --reverse N --reverse-tier Z --forge Z --splice N --splice-tier Z --relax N --ladder N --stages D --lift-tier Z --repair N --move-product N --pad N --extend N --exchange D --top Z --tier Z --hops N --twins N --allowance N --span N --chain N --nodes N] [--fuse N --reach-tier Z --direct] [--bundle N --pieces A B --raw-pieces --drop-pieces --fraction N --salt S --bulk N --prune N --dots --aliases --rescue K --ties N --bins N --take N --favor N --pre-flow N] [--pool Z W --level Z W --costed --debt K --smooth M --reflow R --tighten K --feedback F --chase C --shorter --exact-pair --sweep Z --loan Z --partner Z --distance D --loan-limit N --scans N] [--stream N --seed S --rounds N --mask M --targets N --focus N --width N --beam N --flow N --polish N --delay N --walk-span N --sample N --every N --only N --observe before|edited|priced|endpoint|all --band A B --raw-copies N --sum-copies N --trim-repairs --ablate] [--neutral --keep --submit --brief --expect SHA]");
                std::process::exit(0)
            }
            _ => return Err(format!("unknown argument {k}")),
        }
    }
    if usize::from(!c.parent.is_empty())
        + usize::from(c.path.is_some())
        + usize::from(c.batch.is_some())
        != 1
        || c.batch.is_some() && c.expected.is_some()
        || c.path.is_some() && c.submit
        || !c.stream.valid()
        || c.brief
            && (!c.submit
                || c.batch.is_some()
                || c.stream.steps == 0 && c.bank.passes == 0 && c.align_probe == 0)
        || c.align_shape > 3
        || c.align_lines > 4
        || c.align_span > 4096
        || c.align_take > if c.align_dual == 0 { 3840 } else { 28800 }
        || c.align_take > 0 && c.align_sweep == 0
        || c.align_insert > 7
        || c.align_distance > 16384
        || c.align_insert > 0 && (c.align_sweep != 4 || c.align_mode & 1 != 0)
        || c.align_flex > 12
        || c.align_flex > 0 && c.align_sweep < 2
        || c.align_look > 7
        || c.align_look > 0 && c.align_sweep == 0
        || c.align_rotate && (c.align_turn == 0 || c.align_end > 1 || c.align_style & 1 != 0)
        || c.align_carry > 3
        || c.align_carry > 0 && c.align_spare == 0
        || c.align_carry & 2 != 0 && c.align_end != 0
        || c.align_spare == 1
        || c.align_spare > 8
        || c.align_spare > 0 && c.align_turn == 0
        || !(1..=24).contains(&c.align_room)
        || c.align_spare == 0 && c.align_room != 6
        || c.align_end > 7
        || c.align_end > 0 && c.align_turn == 0
        || c.align_turn > 4096
        || !(1..=12).contains(&c.align_run)
        || c.align_style > 31
        || c.align_turn > 0 && c.align_sweep == 0
        || c.align_turn == 0 && (c.align_run > 1 || c.align_places > 0 || c.align_style != 0)
        || c.align_style & 1 != 0 && (c.align_dual == 0 || c.align_style & 16 != 0)
        || c.align_style & 2 != 0 && c.align_style & 8 != 0
        || c.align_style & 4 != 0 && c.align_run == 1
        || c.align_dual > 2
        || c.align_dual > 0 && c.align_sweep == 0
        || c.align_dual == 2 && c.align_sweep != 4
        || c.align_other > 16
        || c.align_other > 0 && (c.align_dual == 0 || c.align_other <= c.align_row)
        || c.align_sweep > 4
        || c.align_width == 0
        || c.align_width > 4194304
        || c.align_row > 16
        || c.align_sweep == 0 && c.align_row > 0
        || c.align_sweep > 0
            && (c.align != 1
                || c.align_lines > 0
                || c.align_pool != [0, 0]
                || c.align_cuts > 0
                || c.align_chain > 0
                || c.align_prune > 0
                || c.align_mode > 7
                || c.pair.is_some_and(|[k, l]| k >= l || l >= 16))
        || c.align_drop > 16
        || c.align_drop > 0
            && (c.align_lines == 0
                || c.align_shape < 2
                || c.align_stage > 0
                || c.align_mode & 1 != 0)
        || c.align_bias > 3
        || c.align_bias > 0 && (c.align_lines == 0 && c.align_sweep == 0 || c.align_stage == 0)
        || c.align_checks == 0
        || c.align_lines == 0 && (c.align_shape > 0 || c.align_span > 0 && c.align_sweep == 0)
        || c.align_lines > 0
            && (c.align == 0
                || c.align_stage > 0 && c.align_pool != [0, 0]
                || c.align_cuts > 0
                || c.align_chain > 0
                || c.align_prune > 0
                || c.align_mode & !17 != 0
                || c.align_shape >= 2 && c.align != 1)
        || c.align_chain > 8
        || c.align_range == 0
        || c.align_range > 512
        || c.align_loss > 32
        || c.align_limit == 0
        || c.align_shift > 5
        || c.align_chain > 0
            && (c.align == 0
                || c.align_stage > 0
                || c.align_cuts > 0
                || c.align_prune > 0
                || c.align_pool != [0, 0])
        || (c.align_loss > 0 || c.align_shift > 0) && c.align_chain == 0
        || c.align_probe > 8192
        || c.align_probe > 0 && c.align_stage == 0
        || !(1..=64).contains(&c.align_cycles)
        || c.align_flow > 30
        || c.align_order > 3
        || c.align_probe == 0
            && (c.align_cycles != 1 || c.align_flow > 0 || c.align_shadow || c.align_order != 0)
        || c.align_stage > 64
        || c.align_stage > 0
            && (c.align == 0
                || c.align_cuts == 0 && c.align_lines == 0 && c.align_sweep == 0
                || c.stream.steps == 0 && c.bank.passes == 0 && c.align_probe == 0
                || c.fuse > 0)
        || c.align > 16
        || c.align_gap > 16384
        || c.align_pool != [0, 0]
            && (c.align_cuts == 0 && c.align_lines == 0
                || c.align_pool[0] == 0
                || c.align_pool[0] >= c.align_pool[1]
                || c.align_pool[1] >= Z)
        || c.align_mode > 31
        || c.align_prune > 32
        || c.align_prune != 0 && c.align == 0
        || c.align_cuts > 1024
        || c.align_cuts != 0 && c.align == 0
        || (c.align_gap > 0 || c.align_mode > 0) && c.align == 0
        || c.align > 0
            && c.align_stage == 0
            && (c.bank.passes > 0
                || c.loan.pool
                || c.endpoint.tries.is_some()
                || c.roles.width > 0
                || c.drain > 0
                || c.collapse > 0
                || c.inner > 0
                || c.gather.width > 0
                || c.fuse > 0)
        || !c.chunks.valid()
        || c.chunks.count > 0
            && (c.chunks.rescue == 0 && (c.bank.bulk > 0 || c.loan.tier > 0)
                || c.chunks.rescue > 0 && (!c.loan.pool || c.bank.passes > 0 && c.bank.bulk == 0)
                || c.endpoint.tries.is_some()
                || c.align > 0 && (c.align_lines == 0 && c.align_sweep == 0 || c.align_stage == 0)
                || c.fuse > 0)
        || !c.gather.valid()
        || c.drain > 4096
        || c.drain_turn > 720
        || c.drain_mode > 1
        || c.drain_turn != 0 && c.drain == 0
        || c.drain_mode != 0 && c.drain_turn == 0
        || c.inner > 1024
        || c.inner_tight > 128
        || c.inner_mode > 63
        || c.inner_merge > 4096
        || c.inner_merge > 0
            && (c.inner == 0 || c.collapse > 0 || c.inner_relay > 0 || c.inner_tight > 0)
        || c.inner_mode & 32 != 0 && c.inner_merge == 0
        || c.inner_relay > 63
        || (c.inner_mode & 8 != 0 && c.inner_relay == 0)
        || ((c.inner_tight > 0 || c.inner_mode > 0 || c.inner_relay > 0) && c.inner == 0)
        || c.collapse_tail > 64
        || c.collapse_stage > 64
        || c.collapse_pivot > 24
        || c.collapse_cross > 128
        || (c.collapse_cross > 0 && (c.collapse_stage > 0 || c.collapse == 0))
        || (c.collapse_tail > 0
            || c.collapse_stage > 0
            || c.collapse_pivot > 0
            || c.collapse_single)
            && c.collapse == 0
        || c.collapse > 16384
        || !(1..Z).contains(&c.collapse_tier)
        || !c.roles.valid()
        || !c.endpoint.valid()
        || c.endpoint.tries.is_some()
            && (c.roles.width == 0
                && c.collapse == 0
                && c.inner == 0
                && c.drain == 0
                && c.gather.width == 0
                || c.bank.passes > 0
                || c.loan.tier > 0
                || c.exchange > 0)
        || c.fuse > 32
        || c.reach_tier >= Z
        || c.fuse > 0 && (c.bank.passes > 0 || c.stream.steps > 0)
        || c.costed && !c.loan.pool
        || c.loan.smooth > 13
        || c.loan.chase > 8
        || c.loan.chase > 0 && (c.loan.tighten == 0 || c.bank.bulk == 0)
        || c.bank.shorter && c.bank.passes == 0
        || c.loan.feedback > 8
        || c.loan.feedback > 0 && c.loan.tighten == 0
        || c.loan.tighten > 129
        || c.loan.tighten > 0 && !c.costed
        || c.loan.multi()
            && (!c.loan.pool
                || !c.costed
                || !c.loan.disjoint()
                || c.bank.sweep > 0
                || c.bank.bulk > 0 && c.bank.prune == 0)
        || c.loan.reflow > 2
        || c.loan.reflow == 2 && c.bank.prune == 0
        || (c.loan.smooth > 0 || c.loan.reflow > 0)
            && !c.loan.pool
            && c.align_pool[0] == 0
            && c.align_stage == 0
            && c.endpoint.tries.is_none()
        || c.loan.debt > 12
        || (c.loan.debt > 0 || c.loan.exact) && !c.loan.pool
        || c.bank.sweep >= Z
        || c.bank.sweep > 0
            && (c.bank.bulk == 0 || c.bank.sweep + c.loan.partner >= Z + c.loan.tier)
        || !c.bank.choice.valid()
        || c.bank.choice.enabled() && (c.bank.bulk != 0 || c.bank.passes == 0)
        || (c.bank.dots || c.bank.aliases) && c.bank.bulk == 0
        || c.bank.rescue > 4096
        || c.bank.rescue > 0 && (!c.bank.aliases || c.bank.prune == 0)
        || c.bank.dots && c.bank.aliases
        || c.bank.prune > 3
        || c.bank.prune > 0 && c.bank.bulk == 0
        || c.bank.bulk > 1024
        || c.bank.ties > 2
        || c.bank.ties > 0 && c.bank.bulk == 0
        || c.bank.bulk > 0 && (!c.loan.pool || c.bank.passes == 0)
        || c.bank.passes > 32
        || c.bank.bin == 0
        || c.bank.bin > 1024
        || c.bank.take == 0
        || c.bank.favor > 4
        || c.bank.price > 32
        || c.bank.price > 0 && c.bank.passes == 0
        || c.loan.pool && (c.loan.tier == 0 || c.loan.tier >= c.loan.partner || c.exchange > 0)
        || c.loan.tier >= Z
        || c.loan.partner >= Z
        || c.loan.distance >= Z
        || c.loan.scans == 0
        || c.loan.scans > 4096
        || c.loan.limit == 0
        || c.expected.is_some() && c.stream.rounds != 1
        || !(1..=3).contains(&c.axis)
        || c.high > 4096
        || c.low > c.high
        || c.max >= Z
        || c.mate_tier >= Z
        || c.only_settle
            && (c.settle == 0 || c.only_retire || c.only_split || c.only_columns || c.only_lift)
        || c.split_tier >= Z
        || c.only_split && (c.split == 0 || c.only_lift || c.only_retire || c.only_columns)
        || c.lift > 64
        || c.repair > 24
        || c.lift_tier >= Z
        || c.move_product > 64
        || c.pad > 32
        || c.only_lift && (c.lift == 0 || c.only_retire || c.only_columns)
        || c.extend > 32
        || c.only_columns && (c.columns == 0 || c.only_retire)
        || c.ladder > 100000
        || c.stages > 3
        || c.relax > 15
        || c.relax > 0 && c.splice == 0
        || c.splice > 10000
        || c.splice_tier >= Z
        || c.splice_tier == 0
        || c.forge >= Z
        || c.forge > 0 && c.reverse == 0
        || c.reverse_tier >= Z
        || c.reverse > 100000
        || c.retire >= Z
        || c.only_retire && c.retire == 0
        || c.exchange >= Z
        || c.top >= Z
        || c.tier >= Z
        || c.twins > 1024
        || c.allowance > 12
        || c.hops == 0
        || c.min > c.max
        || c.margin > 64
        || c.reach > 64
        || c.prior > 64
        || c.span > 24
        || c.side > 4
        || c.nodes == 0
        || !(1..=4).contains(&c.chain)
    {
        return Err("invalid parameter bounds".into());
    }
    Ok(c)
}
fn search(p: &Program, c: &Config) -> Result<(Option<Patch>, Value), String> {
    if c.align > 0 && c.align_stage == 0 {
        return align::search(p, c);
    }
    search_with(p, c, &mut bank::Bank::default())
}
fn search_with(
    p: &Program,
    c: &Config,
    bank: &mut bank::Bank,
) -> Result<(Option<Patch>, Value), String> {
    let t = Index::new(p)?;
    let mut e = Engine::new(p, c.loan);
    e.costed = c.costed && c.loan.pool;
    e.endpoint.cfg = c.endpoint;
    e.endpoint.smooth = c.loan.smooth;
    e.endpoint.reflow = c.loan.reflow;
    e.endpoint.cfg.neutral = c.neutral;
    e.bank = std::mem::take(bank);
    let mut best = None;
    let mut target = if c.neutral { 0 } else { 1 };
    let mut pairs = 0usize;
    let mut tried = 0usize;
    let mut edges = vec![];
    for (i, &op) in p.ops.iter().enumerate() {
        if c.chunks.count > 0 || c.only_retire || c.only_lift || c.only_split || c.only_settle {
            break;
        }
        if op.code != Code::Mul || t.rank[i] < c.low || t.rank[i] >= c.high {
            continue;
        }
        for (src, b) in [(op.a, op.b), (op.b, op.a)] {
            let axis = if (t.tags[src] as usize % N) < 256 {
                1
            } else {
                2
            };
            if c.axis & axis == 0 || !(c.min..=c.max).contains(&p.tiers[src]) {
                continue;
            }
            for j in i + 1..(i + c.reach + 1).min(p.ops.len()) {
                if c.pair.is_some_and(|pair| pair != [i, j]) {
                    continue;
                }
                let other = p.ops[j];
                if other.code != Code::Mul || ![other.a, other.b].contains(&src) {
                    continue;
                }
                let b2 = if other.a == src { other.b } else { other.a };
                if c.mate_tier != 0 && (p.tiers[b] != c.mate_tier || p.tiers[b2] != c.mate_tier)
                    || c.enter && t.lives[b2].0 <= i
                {
                    continue;
                }
                edges.push((i, j, src, b, b2));
            }
        }
    }
    let mut column_counts = None;
    if c.columns > 0 {
        let r = columns::search(&t, &mut e, c, &edges, target)?;
        pairs += r.layouts;
        tried += r.tried;
        column_counts = Some((r.layouts, r.tried));
        if let Some(q) = r.best {
            target = q.saving + 1;
            best = Some(q);
        }
    }
    if c.only_columns {
        edges.clear();
    }
    let routes = remote::collect(p, c, edges.iter().map(|x| (x.0, x.1 + 1)).collect())?;
    for (i, j, src, b, b2) in edges {
        let left = t.chain(i, (j + c.margin).min(p.ops.len()));
        let right = t.chain(j, (j + c.margin + 4).min(p.ops.len()));
        let mut options = vec![];
        if !c.double {
            options.push((None, None));
        }
        for s in i.saturating_sub(c.prior)..i {
            let edge = p.ops[s];
            if edge.code != Code::Mul
                || ![edge.a, edge.b].contains(&b)
                || !c.double && p.tiers[N + s] <= 1
            {
                continue;
            }
            let row = t.chain(s, i);
            if !c.double {
                for l in 1..=row.len.min(c.side) {
                    options.push((Some(row.prefix(l)), None));
                }
                continue;
            }
            // Search for another row using the same two raw mates.
            let other_src = if edge.a == b { edge.b } else { edge.a };
            if !(c.min..=c.max).contains(&p.tiers[other_src]) || other_src == src {
                continue;
            }
            for mate in t.lives[b2].0.max(i + 1)..(j + c.prior + 1).min(p.ops.len()) {
                let m = p.ops[mate];
                if m.code != Code::Mul
                    || ![m.a, m.b].contains(&other_src)
                    || ![m.a, m.b].contains(&b2)
                {
                    continue;
                }
                let other_row = t.chain(mate, (j + c.prior + 4).min(p.ops.len()));
                for a in 1..=row.len.min(c.side) {
                    for d in 1..=other_row.len.min(c.side) {
                        for forward in [true, false] {
                            options.push((
                                Some(row.prefix(a)),
                                Some((other_src, other_row.prefix(d), forward)),
                            ));
                        }
                    }
                }
            }
        }
        if options.is_empty() {
            continue;
        }
        pairs += 1;
        let start = t.lives[b2].0.max(j.saturating_sub(c.margin)).max(i);
        let end = (j + c.margin).min(p.ops.len());
        let offers = routes.get(&(i, j + 1));
        for offer in std::iter::once(None).chain(offers.into_iter().flatten().map(Some)) {
            e.activate(p, offer);
            for gap in start..=end {
                for l in 1..=left.len.min(c.chain) {
                    for r in 1..=right.len.min(c.chain) {
                        // Skip equivalent gaps inside a contiguous run of removed operations.
                        if gap > start
                            && (left.slice()[..l].contains(&(gap - 1))
                                || right.slice()[..r].contains(&(gap - 1)))
                        {
                            continue;
                        }
                        for &(extra, double) in &options {
                            let radius = if extra.is_some() { c.span as i32 } else { 0 };
                            for offset in -radius..=radius {
                                for invert in [false, true] {
                                    let plan = Plan {
                                        left: left.prefix(l),
                                        right: right.prefix(r),
                                        extra,
                                        double,
                                        plain: false,
                                        rotate: false,
                                        closed: false,
                                        split: 0,
                                        source: src,
                                        gap,
                                        invert,
                                        offset,
                                    };
                                    tried += 1;
                                    if let Some(q) = e.try_plan(&t, plan, target, c.nodes) {
                                        target = q.saving + 1;
                                        best = Some(q);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut offers = routes.values().map(Vec::len).sum::<usize>();
    if c.retire > 0 && !c.only_settle && !c.only_lift && !c.only_split && !c.only_columns {
        let r = retire::search(&t, &mut e, c, target)?;
        pairs += r.pairs;
        tried += r.tried;
        offers += r.offers;
        if let Some(q) = r.best {
            target = q.saving + 1;
            best = Some(q);
        }
    }
    if c.lift > 0 && !c.only_settle && !c.only_retire && !c.only_columns && !c.only_split {
        let r = lift::search(&t, &mut e, c, target)?;
        pairs += r.pairs;
        tried += r.tried;
        offers += r.offers;
        if let Some(q) = r.best {
            target = q.saving + 1;
            best = Some(q);
        }
    }
    if c.split > 0 && !c.only_settle && !c.only_retire && !c.only_columns && !c.only_lift {
        let r = split::search(&t, &mut e, c, target)?;
        pairs += r.pairs;
        tried += r.tried;
        offers += r.offers;
        if let Some(q) = r.best {
            target = q.saving + 1;
            best = Some(q);
        }
    }
    if c.settle > 0 && !c.only_retire && !c.only_columns && !c.only_lift && !c.only_split {
        let r = settle::search(&t, &mut e, c, target)?;
        pairs += r.pairs;
        tried += r.tried;
        offers += r.offers;
        if let Some(q) = r.best {
            target = q.saving + 1;
            best = Some(q);
        }
    }
    if c.reverse > 0
        && !c.only_retire
        && !c.only_columns
        && !c.only_lift
        && !c.only_split
        && !c.only_settle
    {
        let r = reverse::search(&t, &mut e, c, target)?;
        pairs += r.pairs;
        tried += r.tried;
        offers += r.offers;
        if let Some(q) = r.best {
            target = q.saving + 1;
            best = Some(q);
        }
    }
    if c.splice > 0
        && !c.only_retire
        && !c.only_columns
        && !c.only_lift
        && !c.only_split
        && !c.only_settle
    {
        let r = splice::search(&t, &mut e, c, target);
        pairs += r.pairs;
        tried += r.tried;
        if let Some(q) = r.best {
            target = q.saving + 1;
            best = Some(q);
        }
    }
    if c.ladder > 0
        && !c.only_retire
        && !c.only_columns
        && !c.only_lift
        && !c.only_split
        && !c.only_settle
    {
        let r = ladder::search(&t, &mut e, c, target);
        pairs += r.pairs;
        tried += r.tried;
        if r.best.is_some() {
            best = r.best;
        }
    }
    if c.collapse > 0 {
        let r = collapse::search(
            &t,
            &mut e,
            c,
            best.as_ref().map_or(target, |q| q.saving + 1),
        );
        pairs += r.pairs;
        tried += r.tried;
        if r.best.is_some() {
            best = r.best;
        }
    }
    if c.drain > 0 {
        let r = drain::search(
            &t,
            &mut e,
            c,
            best.as_ref().map_or(target, |q| q.saving + 1),
        );
        pairs += r.pairs;
        tried += r.tried;
        if r.best.is_some() {
            best = r.best
        }
    }
    let mut chunk_stats = None;
    let mut choice = Value::Null;
    if c.chunks.count > 0 {
        let r = chunks::search(
            &t,
            &mut e,
            c,
            best.as_ref().map_or(target, |q| q.saving + 1),
        );
        tried += r.edges;
        pairs += r.windows;
        e.ordered += r.affordable;
        e.nodes += r.nodes;
        chunk_stats = Some(r.report());
        if r.best.is_some() {
            choice = r.choice;
            best = r.best;
        }
    }
    let mut gathering = None;
    if c.gather.width > 0 {
        let r = gather::search(
            &t,
            &mut e,
            c,
            best.as_ref().map_or(target, |q| q.saving + 1),
        );
        pairs += r.pairs;
        tried += r.tried;
        gathering = Some(json!([r.pairs, r.graphs, r.expanded, r.finished, r.tried]));
        if r.best.is_some() {
            best = r.best;
        }
    }
    let mut inner = None;
    if c.inner > 0 {
        let r = inner::search(
            &t,
            &mut e,
            c,
            best.as_ref().map_or(target, |q| q.saving + 1),
        );
        pairs += r.pairs;
        tried += r.tried;
        inner = Some(json!([r.pairs, r.links, r.shifts, r.tried]));
        if r.best.is_some() {
            best = r.best
        }
    }
    let mut roles = None;
    if c.roles.width > 0 {
        let r = roles::search(
            &t,
            &mut e,
            c,
            best.as_ref().map_or(target, |q| q.saving + 1),
        );
        pairs += r.closed;
        tried += r.tried;
        roles = Some(json!([
            r.closed,
            r.paired,
            r.repriced,
            r.unsymmetric,
            r.tried
        ]));
        if r.best.is_some() {
            best = r.best
        }
    }
    let mut stats =
        json!({"offers":offers,"pairs":pairs,"tried":tried,"ordered":e.ordered,"nodes":e.nodes});
    if c.endpoint.tries.is_some() {
        stats["pairing"] = e.endpoint.report();
    }
    if let Some(x) = chunk_stats {
        stats["chunks"] = x;
    }
    if let Some(x) = gathering {
        stats["gather"] = x;
    }
    if let Some(x) = inner {
        stats["inner"] = x;
    }
    if let Some(x) = roles {
        stats["roles"] = x;
    }
    if !e.prices.is_empty() {
        stats["pool"] = json!([
            e.prices.iter().map(|p| p.gap).sum::<i32>(),
            e.counts.screened
        ]);
        if e.prices.len() > 1 {
            stats["levels"] = json!(c
                .loan
                .pairs()
                .zip(&e.prices)
                .map(|(z, r)| (z, r.profile()))
                .collect::<Vec<_>>())
        }
    }
    if c.loan.chase > 0 {
        stats["chase"] = json!(e.chase);
    }
    if c.loan.feedback > 0 {
        stats["feedback"] = json!(e.feedback);
    }
    if c.loan.tighten > 0 {
        stats["tighten"] = json!(e.slacks);
    }
    if c.loan.tier > 0 {
        stats["loans"] = json!([e.counts.candidates, e.counts.probes, e.counts.repaired]);
    }
    if let Some(x) = column_counts {
        stats["columns"] = json!(x);
    }
    if let Some(q) = &best {
        let i = q.plan.left.head();
        let j = q.plan.right.head();
        let v = q.plan.source;
        stats["move"] = json!({"key":q.plan.key(),"left_first":q.plan.invert,"raw":t.tags[v]as usize%N,"rank":[t.rank[i]+1,t.rank[j]+1],"cuts":[q.lo,q.hi],"order":q.order,"tiers":q.tiers,"saving":q.saving});
        let removed = q.hi - q.lo + q.plan.copies() - q.order.len();
        if removed > 0 {
            stats["move"]["removed"] = json!(removed);
        }
        if !q.balanced.is_empty() {
            stats["move"]["recolored"] = json!(q.balanced);
        }
        if (152..=155).contains(&q.plan.split) {
            stats["move"]["chunks"] = choice;
        } else if (149..=151).contains(&q.plan.split) {
            stats["move"]["gather"] = json!(q.plan.split - 148);
        } else if (141..=146).contains(&q.plan.split) {
            stats["move"]["drain_turn"] = json!([q.plan.split % 4, (q.plan.split - 140) / 4]);
        } else if (137..=138).contains(&q.plan.split) {
            stats["move"]["drain"] = json!(q.plan.split % 4);
        } else if (129..=134).contains(&q.plan.split) {
            stats["move"]["merged_inner"] = json!([q.plan.split % 4, (q.plan.split - 128) / 4]);
        } else if (109..=126).contains(&q.plan.split) {
            stats["move"]["inner"] = json!([q.plan.split % 4, (q.plan.split - 108) / 4]);
        } else if (105..=106).contains(&q.plan.split) {
            stats["move"]["cross"] = json!(q.plan.split - 104);
        } else if (57..=58).contains(&q.plan.split) || (97..=98).contains(&q.plan.split) {
            stats["move"]["stage"] = json!([q.plan.split % 4, q.plan.copies()]);
        } else if (53..=54).contains(&q.plan.split) {
            stats["move"]["collapse_tail"] = json!(q.plan.split - 52);
        } else if (49..=50).contains(&q.plan.split) {
            stats["move"]["collapse"] = json!(q.plan.split - 48);
        } else if (33..=34).contains(&q.plan.split) {
            stats["move"]["share"] = json!(q.plan.split - 32);
        } else if (16..=18).contains(&q.plan.split) || q.plan.split >= 80 {
            stats["move"]["weave"] = json!(q.plan.split % 64 - 16);
        } else if q.plan.split >= 64 {
            stats["move"]["role_relay"] = json!(q.plan.split - 64);
        } else if q.plan.plain && q.plan.split > 0 {
            stats["move"]["role"] = json!(1 + (q.plan.split - 1) % 2);
            if q.plan.split > 2 {
                stats["move"]["cycle"] = json!([3, if q.plan.split > 4 { 2 } else { 1 }]);
            }
        } else if q.plan.split > 0 {
            stats["move"]["split"] = json!(q.plan.split);
        }
        if q.plan.rotate {
            stats["move"]["rotation"] = json!([i, j, v]);
            stats["move"]["raw"] = Value::Null;
            stats["move"]["rank"] = json!([t.rank[i], t.rank[j]]);
        } else if q.plan.closed {
            stats["move"]["column"] = json!(true);
        } else if q.plan.plain {
            stats["move"]["retirement"] = json!(true);
        }
        if !q.flips.is_empty() {
            stats["move"]["remote"] = json!(q.remote);
            stats["move"]["flips"] = json!(q.flips);
        }
    }
    *bank = e.bank;
    Ok((best, stats))
}

fn check(c: &Config, row: &Value) -> Result<(), String> {
    if c.expected
        .as_ref()
        .is_some_and(|e| !row["sha"].as_str().is_some_and(|s| s.starts_with(e)))
    {
        return Err("unexpected digest".into());
    }
    if let Some(fields) = &c.receipt {
        for (key, value) in fields.as_object().ok_or("missing receipt fields")? {
            if row[key] != *value {
                return Err(format!("bridge replay mismatch at {key} for {}", c.parent));
            }
        }
        println!(
            "{}",
            json!({"parent":row["parent"],"seed":row["seed"],"sha":row["sha"],"score":row["score"]})
        );
    } else {
        println!("{row}");
    }
    Ok(())
}
fn replay() -> Result<(), String> {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("../../bridges.json")).map_err(|e| e.to_string())?;
    let mut db = Archive::open()?;
    for row in &rows {
        let text = row["args"].as_str().ok_or("missing replay arguments")?;
        let mut c = parse(text.split_whitespace().map(str::to_owned))?;
        let fields = &row["fields"];
        if c.submit
            || c.keep
            || c.path.is_some()
            || c.batch.is_some()
            || c.stream.rounds != 1
            || c.parent.len() != 64
            || fields["parent"] != c.parent
            || fields["sha"].as_str().is_none_or(|x| x.len() != 64)
        {
            return Err("unexpected bridge receipt".into());
        }
        c.receipt = Some(fields.clone());
        run(&c, &mut db)?;
    }
    println!("{}", json!({"bridge_replays":rows.len()}));
    Ok(())
}

fn replay_lines() -> Result<(), String> {
    let rows: Vec<Value> =
        serde_json::from_str(include_str!("../../lines-exact.json")).map_err(|e| e.to_string())?;
    let mut db = Archive::open()?;
    for row in &rows {
        let text = row["flags"].as_str().ok_or("missing line replay flags")?;
        let mut c = parse(text.split_whitespace().map(str::to_owned))?;
        if c.submit
            || c.keep
            || c.batch.is_some()
            || c.path.is_some()
            || c.align_lines == 0
            || c.parent.len() != 64
            || row["parent"] != c.parent
            || row["stats"]["lines"]["clipped"] != 0
            || row["stats"]["pool"]["stopped"].as_u64().unwrap_or(0) != 0
        {
            return Err("unexpected line replay record".into());
        }
        let mut fields = row.clone();
        fields.as_object_mut().unwrap().remove("flags");
        c.receipt = Some(fields);
        run(&c, &mut db)?;
    }
    println!("{}", json!({"line_replays":rows.len()}));
    Ok(())
}
fn main() -> Result<(), String> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args == ["--replay-lines"] {
        return replay_lines();
    }
    if args == ["--replay"] {
        return replay();
    }
    let mut c = parse(args)?;
    let mut db = Archive::open()?;
    if let Some(path) = &c.batch {
        for line in std::fs::read_to_string(path)
            .map_err(|e| e.to_string())?
            .lines()
        {
            if line.trim().is_empty() {
                continue;
            }
            c.parent = line.trim().to_owned();
            run(&c, &mut db)?;
        }
        Ok(())
    } else {
        run(&c, &mut db)
    }
}
fn run(c: &Config, db: &mut Archive) -> Result<(), String> {
    let text = if let Some(path) = &c.path {
        std::fs::read_to_string(path).map_err(|e| e.to_string())?
    } else {
        let key = db.identify(&c.parent)?;
        db.fetch(&key)?
    };
    let parent = sha256(&text);
    let p = Program::parse(&text)?;
    let initial = p.verify()?;
    p.addresses()?;
    if c.batch.is_none() && db.official(&text)?["score"] != initial {
        return Err("invalid parent".into());
    }
    if c.fuse > 0 {
        return fuse::run(c, db, &p, &parent);
    }
    if c.stream.steps != 0 || c.bank.passes != 0 || c.align_probe > 0 {
        return stream::run(c, db, &p, &parent);
    }
    let start = Instant::now();
    let (result, stats) = search(&p, c)?;
    let mut row = json!({"parent":parent,"initial":initial,"stats":stats});
    if let Some(patch) = result {
        let q = patch.apply(&p)?;
        let score = q.score();
        let ir = q.emit()?;
        let sha = sha256(&ir);
        if Program::parse(&ir)?.verify()? != score || db.official(&ir)?["score"] != score {
            return Err("failed bridge verification".into());
        }
        row["score"] = json!(score);
        row["sha"] = json!(sha);
        if c.submit && (score < initial || c.keep && sha != parent) {
            let note = if c.align_sweep > 0 {
                format!("Choose k labels, reads and copy suppliers across a complete line with a reverse sweep at width {}.",c.align_width)
            } else if c.align_lines > 0 {
                format!("Exchange two k labels across {} interacting lines and jointly select the new raw suppliers.", c.align_lines)
            } else if c.align > 0 {
                format!("Match contracted labels within a {}-line raw support and check the new aliases.",c.align)
            } else {
                format!(
                "Reposition and recolor chains beginning at {} and {}, with {} common raw copies.",
                patch.plan.left.head(),
                patch.plan.right.head(),
                patch.plan.copies()
            )
            };
            let rec = db.submit(
                &ir,
                &parent,
                "rust_migration",
                &note,
                start.elapsed().as_secs_f64(),
            )?;
            if rec.sha != sha || rec.score != score {
                return Err("submission mismatch".into());
            }
            row["receipt"] = json!({"status":rec.status,"seq":rec.seq});
        }
    }
    row["seconds"] = json!(start.elapsed().as_secs_f64());
    check(c, &row)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_charge_for_new_common_copy() {
        // Make one old read deliberately expensive without changing
        // its dependencies. The source must then benefit from sharing.
        let mut p = Program::parse(include_str!("../../../../seeds/best_62036.ir")).unwrap();
        let (i, j, src) = p
            .ops
            .iter()
            .enumerate()
            .find_map(|(i, a)| {
                if a.code != Code::Mul {
                    return None;
                }
                let src = if p.tags().unwrap()[a.a] as usize % N < 256 {
                    a.a
                } else {
                    a.b
                };
                (i + 1..(i + 9).min(p.ops.len()))
                    .find(|&j| {
                        p.ops[j].code == Code::Mul && [p.ops[j].a, p.ops[j].b].contains(&src)
                    })
                    .map(|j| (i, j, src))
            })
            .unwrap();
        p.tiers[src] = 30;
        p.addresses().unwrap();
        let c = Config {
            min: 30,
            max: 30,
            pair: Some([i, j]),
            ..Config::default()
        };
        let (patch, stats) = search(&p, &c).unwrap();
        assert_eq!(stats["pairs"], 1);
        let patch = patch.unwrap();
        let q = patch.apply(&p).unwrap();
        assert_eq!(q.ops.len(), p.ops.len() + 1);
        assert!(q.verify().unwrap() < p.score());
        assert_eq!(
            Program::parse(&q.emit().unwrap())
                .unwrap()
                .verify()
                .unwrap(),
            q.score()
        );
    }
    #[test]
    fn reject_unsafe_or_ambiguous_cli() {
        for text in [
            "--ir private --submit",
            "--parent a --ir b",
            "--parent a --axis 0",
            "--parent a --gather 4097",
            "--parent a --chunks 1",
            "--parent a --chunks 15",
            "--parent a --chunks 4 --chunk-size 65",
            "--parent a --chunks 4 --pool 1 2",
            "--parent a --chunks 4 --chunk-slots 8",
            "--parent a --chunks 4 --chunk-cross 4",
            "--parent a --chunks 4 --chunk-width 0",
            "--parent a --chunks 4 --chunk-terms 8",
            "--parent a --chunks 4 --chunk-drop 4",
            "--parent a --chunks 4 --chunk-pick 0",
            "--parent a --chunks 4 --chunk-turn 4",
            "--parent a --chunks 4 --chunk-turn 1 --chunk-inventory 1",
            "--parent a --chunks 4 --chunk-inventory 1025",
            "--parent a --chunks 4 --chunk-local 2",
            "--parent a --chunks 4 --chunk-exits 2",
            "--parent a --chunks 4 --chunk-price 1",
            "--parent a --chunks 4 --chunk-rescue 1",
            "--parent a --chunks 4 --chunk-rescue 4 --pool 1 2",
            "--parent a --gather 2 --gather-share 65",
            "--parent a --gather 2 --gather-channels 4",
            "--parent a --gather 2 --gather-join",
            "--parent a --gather 1 --gather-mode 8",
            "--parent a --gather 1 --gather-slots 0",
            "--parent a --align-probe 3",
            "--parent a --align-cycles 2",
            "--parent a --align-flow 3",
            "--parent a --align-shadow",
            "--parent a --align-order 2",
            "--parent a --align-dual 1",
            "--parent a --align 1 --align-sweep 4 --align-other 2",
            "--parent a --align 1 --align-sweep 3 --align-dual 2",
            "--parent a --align 1 --align-sweep 4 --align-dual 3",
            "--parent a --align 1 --align-sweep 4 --align-dual 1 --align-other 2 --align-row 3",
            "--parent a --align-turn 3",
            "--parent a --align 1 --align-sweep 4 --align-style 1",
            "--parent a --align 1 --align-sweep 4 --align-turn 1 --align-style 4",
            "--parent a --align 1 --align-sweep 4 --align-turn 1 --align-run 14",
            "--parent a --align-end 3",
            "--parent a --align-rotate",
            "--parent a --align-spare 2",
            "--parent a --align 1 --align-sweep 4 --align-turn 1 --align-spare 1",
            "--parent a --align-room 3",
            "--parent a --align-carry 1",
            "--parent a --align 1 --align-sweep 4 --align-turn 1 --align-spare 2 --align-end 2 --align-carry 2",
            "--parent a --align-gap 1",
            "--parent a --align-chain 3",
            "--parent a --align-lines 2",
            "--parent a --align 1 --align-sweep 5",
            "--parent a --align 1 --align-sweep 1 --align-flex 2",
            "--parent a --align 1 --align-sweep 3 --align-insert 1",
            "--parent a --align 1 --align-sweep 4 --align-insert 8",
            "--parent a --align 1 --align-sweep 1 --pair 13 12",
            "--parent a --align 1 --align-sweep 2 --align-lines 2",
            "--parent a --align 1 --align-lines 2 --align-drop 1",
            "--parent a --align 1 --align-lines 2 --align-shape 2 --align-drop 18",
            "--parent a --align 1 --align-lines 2 --align-bias 1",
            "--parent a --align 1 --align-lines 2 --align-stage 3 --stream 4 --align-pool 1 2",
            "--parent a --align 1 --align-shape 2",
            "--parent a --align 1 --align-lines 5",
            "--parent a --align 1 --align-lines 2 --align-cuts 1",
            "--parent a --align 2 --align-lines 2 --align-shape 3",
            "--parent a --align 2 --align-chain 3 --align-cuts 6",
            "--parent a --align 2 --align-cuts 1 --align-stage 1",
            "--parent a --brief --stream 4",
            "--parent a --smooth 1",
            "--parent a --tighten 1",
            "--parent a --feedback 1",
            "--parent a --chase 1",
            "--parent a --shorter",
            "--parent a --level 4 5",
            "--parent a --level 2 3 --pool 1 2 --costed",
            "--parent a --pool 4 5 --level 7 8",
            "--parent a --reflow 1",
            "--parent a --pool 1 2 --reflow 2",
            "--parent a --align 2 --align-pool 1 4",
            "--parent a --align 2 --align-cuts 4 --align-pool 2 1",
            "--parent a --align 17",
            "--parent a --align 2 --drain 2",
            "--parent a --drain-turn 1",
            "--parent a --drain 2 --drain-mode 1",
            "--parent a --span 65",
            "--parent a --stream 2 --only 4",
            "--parent a --observe all",
            "--parent a --stream 129 --observe all",
            "--parent a --exchange 32",
            "--parent a --pool 6 4",
            "--parent a --pool 4 4",
            "--parent a --pool 4 6 --exchange 2",
            "--parent a --costed",
            "--parent a --pair-search 1",
            "--parent a --roles 4 --pair-search 2 --pool 4 5",
            "--parent a --roles 4 --pair-search 2 --pair-budget 5",
            "--parent a --roles 33",
            "--parent a --aliases",
            "--parent a --dots",
            "--parent a --prune 1",
            "--parent a --prune 4 --bulk 3 --pool 3 6 --bundle 3",
            "--parent a --sweep 6",
            "--parent a --bulk 4 --bundle 1",
            "--parent a --bulk 4 --pool 3 6",
            "--parent a --forge 3",
            "--parent a --splice-tier 0",
            "--parent a --bundle 2 --bins 0",
            "--parent a --bundle 6 --favor 5",
            "--parent a --pre-flow 8",
            "--parent a --fuse 1 --bundle 1",
            "--parent a --fuse 1 --reach-tier 72",
        ] {
            assert!(
                parse(text.split_whitespace().map(str::to_owned)).is_err(),
                "{text}"
            );
        }
    }
}
