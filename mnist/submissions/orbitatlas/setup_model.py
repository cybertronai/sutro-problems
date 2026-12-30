"""Original-split training constants. No learned parameters are supplied."""
from collections import namedtuple
View=namedtuple('View','site seed first second shift shear width')
VIEWS=(
    View(124,98,4,2,.46,.145,2.12),
    View(121,77,3,3,.52,.155,2.0),
    View(127,91,4,3,.55,.17,1.96))
WARP_COUNT=192
SEED=8119
EPOCHS=36
BATCH=50
LEAK=.1
RATE=.0055
C1=8
C=16
H=32
STRIDE=5
