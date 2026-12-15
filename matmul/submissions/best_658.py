"""Verify the frozen 658-cost 4×4 matrix multiplication program."""

import hashlib
import sys
from pathlib import Path

IR_PATH = Path(__file__).with_suffix(".ir")
EXPECTED_SHA256 = "ac3cdf1b6234467a2a2547442eafbbab6a6f1a3001889662b4c21b5dab851449"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from matmul import score_4x4
    from matmul.submissions.best_681 import _breakdown

    data = IR_PATH.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"unexpected SHA-256 {digest}")

    ir = data.decode("utf-8")
    score = score_4x4(ir)
    if score != 658:
        raise ValueError(f"expected score 658, got {score}")

    counts, costs = _breakdown(ir)
    if counts != {"mul": 64, "add": 48, "copy": 26}:
        raise ValueError(f"unexpected operation counts {dict(counts)}")
    if costs != {"mul": 225, "add": 257, "copy": 124, "output": 52}:
        raise ValueError(f"unexpected read costs {dict(costs)}")

    print(f"{IR_PATH.name}: score={score}, sha256={digest}")
    print(f"operations: {dict(counts)}")
    print(f"weighted reads: {dict(costs)}")


if __name__ == "__main__":
    main()
