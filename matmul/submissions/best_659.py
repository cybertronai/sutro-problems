"""Verify the frozen 659-cost 4×4 matrix multiplication program."""

import hashlib
import sys
from pathlib import Path

IR_PATH = Path(__file__).with_suffix(".ir")
EXPECTED_SHA256 = "df56133a2fd8a2a9fdbf4ddafb28b67ab4f4108824b6bb14169d53c21b387658"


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
    if score != 659:
        raise ValueError(f"expected score 659, got {score}")

    counts, costs = _breakdown(ir)
    if counts != {"mul": 64, "add": 48, "copy": 25}:
        raise ValueError(f"unexpected operation counts {dict(counts)}")
    if costs != {"mul": 227, "add": 260, "copy": 121, "output": 51}:
        raise ValueError(f"unexpected read costs {dict(costs)}")

    print(f"{IR_PATH.name}: score={score}, sha256={digest}")
    print(f"operations: {dict(counts)}")
    print(f"weighted reads: {dict(costs)}")


if __name__ == "__main__":
    main()
