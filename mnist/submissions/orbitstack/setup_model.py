"""Geometry and data-independent initialization of the multi-view model."""
from collections import namedtuple
View=namedtuple('View','site seed first second shift shear width')
VIEWS=(
    View(124,91,3,2,.26,.11,1.72),
    View(121,64,4,2,.32,.16,1.65),
    View(127,77,3,3,.28,.115,1.55),
    View(118,133,4,2,.30,.135,1.41),
    View(130,84,3,3,.32,.165,1.56))
WARP_COUNT=192
SEED=8119
EPOCHS=36
BATCH=50
LEAK=.1
RATE=.0075
C1=8
C=16
H=24
STRIDE=4
