"""Verify the frozen 661-cost 4×4 matrix multiplication program."""

import hashlib
import sys
from collections import Counter
from pathlib import Path

IR_PATH = Path(__file__).with_suffix(".ir")
EXPECTED_SHA256 = "20428f17943d31f94bf62b05b6ade69282cd1f107fb89fb9761323d103575f19"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from matmul import _cost, _parse, score_4x4

    data = IR_PATH.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"unexpected SHA-256 {digest}")

    ir = data.decode("utf-8")
    score = score_4x4(ir)
    if score != 661:
        raise ValueError(f"expected 661 weighted reads, got {score}")

    _, operations, outputs = _parse(ir)
    costs = Counter()
    for opcode, operands in operations:
        sources = operands[1:] if opcode == "copy" or len(operands) == 3 else operands
        costs[opcode] += sum(_cost(address) for address in sources)
    costs["output"] = sum(_cost(address) for address in outputs)
    if sum(costs.values()) != score:
        raise ValueError(f"read costs do not sum to {score}: {dict(costs)}")

    print(f"{IR_PATH.name}: score={score}, sha256={digest}")
    for source, cost in sorted(costs.items()):
        print(f"{source}: {cost}")


if __name__ == "__main__":
    main()
