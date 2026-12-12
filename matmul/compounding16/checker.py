"""Line-oriented adapter to the original two symbolic checkers. No search runs here."""
import json
import sys
from .archive import check_scorer
from matmul.submissions.search_64431 import core


def main():
    check_scorer()
    for line in sys.stdin.buffer:
        try:
            ir=json.loads(line)
            if not isinstance(ir,str):
                raise TypeError("Expected text IR")
            verdict=core.verify_ir(ir)
        except Exception as exc:
            verdict=dict(error=f"{type(exc).__name__} {exc}"[:280])
        print(json.dumps(verdict,separators=(',',':')),flush=True)


if __name__=="__main__":
    main()
