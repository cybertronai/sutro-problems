"""Verify the submitted 664-cost 4×4 matrix multiplication program."""

import hashlib
import sys
from pathlib import Path

IR_PATH = Path(__file__).with_suffix(".ir")
EXPECTED_SHA256 = "69f8b429c72d3834b2e17fed4d9ca387680b7887a3f4ebbc0ac0dc54a0f4208f"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from matmul import score_4x4

    program = IR_PATH.read_bytes()
    digest = hashlib.sha256(program).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {IR_PATH.name}: {digest}")
    score = score_4x4(program.decode("utf-8"))
    if score != 664:
        raise ValueError(f"Expected a score of 664, got {score}")
    print(f"{IR_PATH.name}: score={score}")


if __name__ == "__main__":
    main()
