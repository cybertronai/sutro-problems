"""Spatial computer (pitch 128) score from exact block multiplicities and transfer counts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from struct import pack
from time import perf_counter

from program import ARITY, CAP, COLS, HUB, OPS, PITCH, REPEATS, D, N, Program


def coordinates():
    """Index in this list is a tile-local physical slot. Reserve slot 0 on all tiles."""
    result = sorted(
        (abs(u - 64) + abs(v - 63), u, v)
        for u in range(128)
        for v in range(128)
        if not (32 <= u < 96 and 32 <= v < 96)
    )
    assert len(result) == CAP and result[0][0] == 32 and result[-1][0] == 128
    return result


def placement(freq):
    hot = sorted(freq, key=lambda x: (-freq[x], x))
    slots = {cell: slot for slot, cell in enumerate(hot, start=1)}
    slots[0] = 0  # unused operand fields
    return slots


def transfers(local, hub_words):
    """A compressed replay. Charge all hub endpoints through the hub histogram."""
    incoming, outgoing = N * (81 * 2 + 1), N
    assert incoming % COLS == outgoing % COLS == 0
    tape = incoming + outgoing
    distance_sum = sum(abs(i - HUB) for i in range(COLS))
    tape_links = (tape // COLS) * distance_sum
    # The issuing tile is the input owner or the output-producing hub.
    # The one endpoint in the hub histogram always costs one local cycle.
    # Every nonlocal write adds L + 1 cycles beyond the destination's local cycle.
    remote_tape_writes = tape - tape // COLS
    wire_io = PITCH * 2 * tape_links
    port = 64 * tape
    ingress = 2 * local[0][0] * 2 * tape
    extra_io_cycles = tape * 3 + tape_links + remote_tape_writes

    # Tiles alternate left/right of the hub. Full row j occupies D consecutive
    # slots, starting after the ingress. Each address is written once, read once.
    words = [1] * COLS
    words[HUB] += hub_words
    links = cache = 0
    for residue in range(30):
        rows = len(range(residue, N, 30))
        offset = (residue // 2 + 1) * (1 if residue % 2 else -1)
        words[HUB + offset] += rows * D
        links += rows * D * abs(offset)
        cache += 4 * sum(d for d, _, _ in local[1 : 1 + rows * D])
    assert sum(words) == COLS + hub_words + D * N and max(words) <= CAP
    # Per feature, store L+2 and retrieve 2L+1. Their hub endpoints are separate.
    extra_cache_cycles = 3 * (links + N * D)
    return {
        "input_words": incoming,
        "output_words": outgoing,
        "tape_copy_link_distance": tape_links,
        "cache_one_way_link_distance": links,
        "remote_writes": remote_tape_writes + N * D,
        "remote_reads": N * D,
        "nonhub_histogram_traffic": {
            "ingress_scratch": ingress,
            "cache_scratch": cache,
            "bottom_link": port,
            "tape_copy_mesh": wire_io,
            "cache_mesh": 4 * PITCH * links,
        },
        "cycles_beyond_hub": {"tape_and_ingress": extra_io_cycles, "cache": extra_cache_cycles},
        "processors": COLS,
        "peak_bytes": sum(words) * 4,
        "heaviest_tile_bytes": max(words) * 4,
        "hub_bytes_including_ingress": words[HUB] * 4,
        "words_by_tile_including_ingress": words,
    }


def digest_ordered(values):
    return sha256(b"".join(pack("<Q", n) for n in values)).hexdigest()


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    prog = Program().generate()
    freq, histograms, operations = prog.check_blocks()
    local = coordinates()
    slots = placement(freq)
    destination = directory / "cf36.bin"
    prog.write(destination, slots)
    score = transfers(local, prog.n)
    hub_accesses = sum(freq.values())
    hub_hops = sum(2 * local[slots[i]][0] * count for i, count in freq.items())
    hops = hub_hops + sum(score["nonhub_histogram_traffic"].values())
    cycles = hub_accesses + sum(score["cycles_beyond_hub"].values())
    operations.update(recv=N * 163, send=N, copy=(164 + 2 * D) * N)
    reads = sum(ARITY[OPS.index(op)] * count for op, count in operations.items() if op in OPS)
    reads += operations["send"]
    writes = sum(operations.values()) - operations["send"]
    assert reads + writes == hub_accesses + 2 * N * 164 + 2 * N * D
    assert cycles == reads + writes + 164 * N + score["tape_copy_link_distance"] + (
        score["remote_writes"] + 3 * score["cache_one_way_link_distance"]
    )
    ordered = sorted(freq, key=slots.get)
    score.update(
        hub_slots=prog.n,
        hub_accesses=hub_accesses,
        hub_hops=hub_hops,
        physical_scratch_reads=reads,
        physical_scratch_writes=writes,
        instructions=sum(operations.values()),
        op_totals=dict(operations),
        repeats=REPEATS,
        instructions_per_block=histograms,
        hub_access_vector_sha256=digest_ordered(freq[i] for i in ordered),
        bytecode_sha256=sha256(destination.read_bytes()).hexdigest(),
        word_node_hops=hops,
        femtojoules=hops,
        cycles=cycles,
        energy_mJ=hops / 1e12,
        elapsed_ms=cycles / 1e6,
    )
    score["host_seconds"] = perf_counter() - start
    (directory / "grid.json").write_text(json.dumps(score, indent=2) + "\n", encoding="ascii")
    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", type=Path)
    result = build(ap.parse_args().directory)
    for key in (
        "bytecode_sha256",
        "hub_slots",
        "hub_accesses",
        "peak_bytes",
        "word_node_hops",
        "cycles",
        "energy_mJ",
        "elapsed_ms",
        "host_seconds",
    ):
        print(f"{key} = {result[key]}")


if __name__ == "__main__":
    main()
