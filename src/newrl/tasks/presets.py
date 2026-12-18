"""Register the built-in task presets."""

from . import drive, tabletop, upright
from .hiking import configs as hiking
from .locomotion import configs as locomotion
from .motion_tracking import configs as motion_tracking
from .maneuver import configs as maneuver

__all__ = ["drive", "hiking", "locomotion", "motion_tracking", "maneuver", "tabletop", "upright"]
