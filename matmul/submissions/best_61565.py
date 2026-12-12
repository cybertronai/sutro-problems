import hashlib
import json
import runpy
from pathlib import Path

artifact = Path(__file__).with_suffix(".ir")
manifest = json.loads(artifact.with_suffix(".json").read_text())
scorer = artifact.resolve().parents[1] / "matmul.py"

if hashlib.sha256(scorer.read_bytes()).hexdigest() != manifest["scorer_sha256"]:
    raise ValueError("Scorer hash mismatch")
body = artifact.read_bytes()
if hashlib.sha256(body).hexdigest() != manifest["sha256"]:
    raise ValueError("IR hash mismatch")

score_16x16 = runpy.run_path(str(scorer), run_name="verification")["score_16x16"]
score = score_16x16(body.decode("utf-8"))
if score != manifest["score"]:
    raise ValueError(f"Expected {manifest['score']:,} weighted reads, got {score:,}")
print(score)
