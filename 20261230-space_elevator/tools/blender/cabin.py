"""The section of the climber's cabin, which its shell and its lounge share. Metres, from the middle of the floor."""

from kit import azimuth
from shapes import Shell

N = 16
STEP = 360 / N
HALF = STEP / 2
SECTORS = [azimuth(k * STEP) for k in range(N)]


def glass(y):
    """Radius of the panes at a height above the floor."""
    return 5.35 + 0.8656 * y - 0.1336 * y * y


DOME = Shell([(6.86, 3.16), (6.62, 3.72), (6.08, 4.36), (5.2, 4.98), (4.05, 5.5), (2.72, 5.9)])
BOWL = Shell([(2.02, -1.42), (2.7, -1.25), (3.5, -1.02), (4.4, -0.72), (5.05, -0.42), (5.33, -0.14)])
WINDOW = 7.2  # Half the width of a floor window in degrees.
IN, OUT = 3.55, 5.05
