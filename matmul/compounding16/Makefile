# Run from the repository root with make -C matmul/compounding16 <target>.
# The default only checks the published files. No service is started here.
JOBS ?= 3
CARGO ?= cargo
CARGO_FLAGS ?= --release --locked
PYTHON ?= python3
PY = $(PYTHON) -BSm
R = matmul.compounding16
ROOT := $(abspath ../..)
SMALL = rust lab
SOLVERS = packing orders migration/rent
CRATES = $(SMALL) $(SOLVERS) fragment joint
.PHONY: score proof build solvers test native-tests verify studies swap-study swap-control rotation-control rotation-study adjacent-study wide-study triple-study quad-study five-study replay-copies

score:
	cd "$(ROOT)" && $(PY) $(R).verify --quick

# Repeat the unrestricted-input proof using the independent single-copy DP.
replay-copies:
	$(CARGO) build $(CARGO_FLAGS) -j $(JOBS) --manifest-path packing/Cargo.toml --no-default-features --bin one-copy

proof: replay-copies
	cd "$(ROOT)" && $(PY) $(R).verify --quick --proof

build:
	@set -e; for dir in $(SMALL); do \
		$(CARGO) build $(CARGO_FLAGS) -j $(JOBS) --manifest-path "$$dir/Cargo.toml" --bins; \
	done

solvers:
	@set -e; for dir in $(SOLVERS); do \
		$(CARGO) build $(CARGO_FLAGS) -j $(JOBS) --manifest-path "$$dir/Cargo.toml" --bins; \
	done

test:
	cd "$(ROOT)" && $(PY) unittest $(R).test_archive $(R).test_receipts $(R).test_snapshot $(R).test_relays $(R).test_walksets

native-tests:
	@set -e; for dir in $(CRATES); do \
		$(CARGO) test $(CARGO_FLAGS) -j $(JOBS) --manifest-path "$$dir/Cargo.toml"; \
	done

verify: replay-copies
	cd "$(ROOT)" && $(PY) $(R).verify --all --current-studies --jobs $(JOBS)

SWAP_PRICES = packing/transfers/923063af7ee7262c52a1d2e0214b3605b800f0d1c6cfeb753c624dc48e08466a.json.gz
PACK = packing/target/release

swap-study:
	@set -eu; temp=$$(mktemp -d); trap 'rm -rf -- "$$temp"' EXIT; \
	gzip -dc $(SWAP_PRICES) > "$$temp/prices"; \
	$(PACK)/calendar "$$temp/prices" study:5a360c5e $(JOBS) > "$$temp/report"; \
	cmp packing/slots.json "$$temp/report"; \
	$(PACK)/calendar "$$temp/prices" scan $(JOBS) 4 > "$$temp/scan"; \
	$(PACK)/neighborhoods plan "$$temp/scan" 16 > "$$temp/plan"; \
	cmp packing/group-plan.json "$$temp/plan"; \
	$(PACK)/neighborhoods check "$$temp/scan" packing/nearby.jsonl 16

# Only the first search uses an LP. The audit reconstructs and checks
# the integer bounds directly from the order and saved nonnegative prices.
adjacent-study: SWAP_GROUPS = cross within
wide-study: SWAP_GROUPS = cross within cross4 within4 cross16 within16
adjacent-study wide-study:
	@set -eu; temp=$$(mktemp -d); trap 'rm -rf -- "$$temp"' EXIT; \
	gzip -dc $(SWAP_PRICES) > "$$temp/prices"; \
	for group in $(SWAP_GROUPS); do \
		$(PACK)/calendar "$$temp/prices" "audit:packing/adjacent/$$group.json" $(JOBS) > "$$temp/report"; \
		cmp "packing/adjacent/$$group.report.json" "$$temp/report"; \
	done

# The two adjacent and two distance 2–4 pair reports are part of the
# interactive table. Run wide-study to independently regenerate them.
triple-study: WIDTH = 3
triple-study: AUDIT = triples
quad-study: WIDTH = 4
five-study: WIDTH = 5
quad-study five-study: AUDIT = window-audit
triple-study quad-study five-study:
	@set -eu; temp=$$(mktemp -d); trap 'rm -rf -- "$$temp"' EXIT; \
	gzip -dc $(SWAP_PRICES) > "$$temp/prices"; \
	$(PACK)/calendar "$$temp/prices" $(AUDIT):packing/rotations/local$(WIDTH).json $(JOBS) > "$$temp/report"; \
	cmp packing/rotations/local$(WIDTH).report.json "$$temp/report"; \
	$(PACK)/calendar "$$temp/prices" catalogue:packing 1 $(WIDTH) > "$$temp/table"; \
	cmp packing/rotations/orders$(WIDTH).json "$$temp/table"

# Recompute the rotation candidates and check the coverage of the local
# solver logs. The span 8 scan includes the smaller radius, so skip it once.
rotation-study:
	@set -eu; temp=$$(mktemp -d); trap 'rm -rf -- "$$temp"' EXIT; \
	gzip -dc $(SWAP_PRICES) > "$$temp/prices"; \
	$(PACK)/calendar "$$temp/prices" rotate $(JOBS) 4 > "$$temp/small"; \
	$(PACK)/neighborhoods check "$$temp/small" packing/rotations/triples4.jsonl 4; \
	$(PACK)/calendar "$$temp/prices" rotate $(JOBS) 8 > "$$temp/all"; \
	$(PACK)/neighborhoods check "$$temp/all" packing/rotations/outer8.jsonl 4 4

# Generate a one-point regression outside the archive. Restore the exact
# winning order with no access to the original program in the solver.
RECOVER = $(PACK)/rent "@$$c/control.ir" --trees --all-cuts --tight --pool --relays sums --many-inputs all \
  --twists "$$c/choices.json" --center "$$c/prices.json" --out "$$c" --jobs 1 --rounds 1200 \
  --seconds 1000 --nearby 2 --mip 10 --dive 50 --screen --defer --stabilize 0.00005 --seed-swaps

swap-control:
	@set -eu; temp=$$(mktemp -d); trap 'rm -rf -- "$$temp"' EXIT; \
	gzip -dc $(SWAP_PRICES) > "$$temp/prices"; \
	c="$$temp/test"; $(PACK)/calendar "$$temp/prices" "control:$$c" 1; \
	$(RECOVER) > "$$c/result"; \
	cd "$$c"; printf '%s  %s\n' 650eaee6b2819c66b21d792b100cc875beaf92f2406360560471ddb4115cf2e1 control.ir \
	  ac5102741b7156772436aa791b391171d1dbc5301ef63b82c1cf095c92019c83 650eaee6b2819c66.winner.ir | sha256sum -c -

rotation-control:
	@set -eu; temp=$$(mktemp -d); trap 'rm -rf -- "$$temp"' EXIT; \
	gzip -dc $(SWAP_PRICES) > "$$temp/prices"; \
	i=0; for start in 645 713 1920 2053 2325; do \
	  c="$$temp/test$$i"; $(PACK)/calendar "$$temp/prices" "cycle-control:$$c" 1 "$$i"; \
	  $(RECOVER) > "$$c/result"; set -- "$$c"/*.winner.ir; test "$$#" -eq 1; \
	  $(PACK)/exchange --cycle "@$$c/control.ir" "@$$1" "$$start" $$((start+1)) $$((start+2)) >> "$$temp/checks"; \
	  $(PACK)/exchange --same ac510274 "@$$1"; i=$$((i+1)); \
	done; cmp packing/cycle-checks.jsonl "$$temp/checks"

studies: swap-study swap-control rotation-control
	cd "$(ROOT)" && $(PY) $(R).twist_study --jobs $(JOBS)
	packing/target/release/exchange --check packing/crossings.json
	packing/target/release/serialize --study packing/starts/92dbbedb.relaxed.json 92dbbedb a39f74d9 ac510274 --check packing/conflict.json
	migration/rent/target/release/prefetch --parent 92dbbedb --seed 10521541 --relaxed packing/starts/92dbbedb.relaxed.json --resolve 12 --expect ac5102741b7156772436aa791b391171d1dbc5301ef63b82c1cf095c92019c83
	migration/rent/target/release/prefetch --parent 11cd415d --seed 10521541 --relaxed packing/starts/11cd415d.relaxed.json --resolve 12 --expect d7005d4fb0cac7b9f2dd89e69baec1a6030664c41fc9dd5ef5c872c959827684
	packing/target/release/lex-bound packing/compact/*.compact.json
	cd "$(ROOT)" && $(PY) $(R).lexproof matmul/compounding16/packing/compact/*.compact.json
	cd "$(ROOT)" && $(PY) $(R).relay_study --jobs $(JOBS)
	cd "$(ROOT)" && $(PY) $(R).cover_study --jobs $(JOBS)
	cd "$(ROOT)" && $(PY) $(R).movement --jobs $(JOBS)
	cd "$(ROOT)" && $(PY) $(R).tight_study --jobs $(JOBS)
	cd "$(ROOT)" && $(PY) $(R).clock_study --jobs $(JOBS)
	cd "$(ROOT)" && $(PY) $(R).timing --jobs $(JOBS)
	cd "$(ROOT)" && $(PY) $(R).timing_pairs --jobs $(JOBS)
