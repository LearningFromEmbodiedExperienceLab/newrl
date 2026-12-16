"""Marker definitions shared by playback and project visualization code."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

type Pose = tuple[float, float, float, float, float, float, float]


def check_pose(pose: Pose) -> None:
    if len(pose) != 7 or not all(isfinite(value) for value in pose):
        raise ValueError("Marker poses must contain finite XYZ and XYZW values")
    if abs(sum(value * value for value in pose[3:]) - 1) > 1e-5:
        raise ValueError("Marker orientations must be unit quaternions")


@dataclass(frozen=True)
class Marker:
    """Draw a frame, a +X arrow, a point, a trajectory, or Bézier curves.

    ``size`` is in metres: the axis length of a frame, the length of a unit
    arrow, the radius of a point, and the line width of a trajectory or curve.
    A trajectory is a polyline per world through the latest ``length``
    positions its producer reported, kept by the playback and drawn in world
    coordinates. A ``bezier`` marker draws any number of curves per world from
    their world-space control points, each as ``segments`` straight pieces.
    """

    name: str
    kind: Literal["frame", "arrow", "point", "points", "trajectory", "bezier"]
    pose: Pose = (0, 0, 0, 0, 0, 0, 1)
    size: float = 0.25
    color: int = 0xFFBA68
    group: str | None = None
    section: str | None = None
    """Markers panel subsection, such as Sensors, Task, Estimators, or Scene."""
    body: int | None = None
    visible: bool = True
    length: int = 256
    """Positions a trajectory keeps per world; older ones are dropped."""
    segments: int = 16
    """Straight pieces each Bézier curve is drawn with."""

    signed_limit: float | None = None
    """Full scale for a signed arrow meter. Supply origin, positive axis and
    signed scalar per world. Arrow length uses a square root scale up to size.
    """

    def __post_init__(self) -> None:
        check_pose(self.pose)
        if self.signed_limit is not None and (
            self.kind != "arrow" or self.body is not None
            or not isfinite(self.signed_limit) or self.signed_limit <= 0
        ):
            raise ValueError("Signed meters require a world-space arrow and a positive limit")
        if self.kind not in ("frame", "arrow", "point", "points", "trajectory", "bezier"):
            raise ValueError("Unknown marker kind")
        if self.section is not None and not self.section.strip():
            raise ValueError("Marker section must be a non-empty name")
        if self.kind in ("points", "trajectory", "bezier") and self.body is not None:
            raise ValueError("Batched point, trajectory and curve markers use world coordinates")
        if self.kind == "bezier" and (type(self.segments) is not int or self.segments < 1):
            raise ValueError("A Bézier marker draws each curve with at least one segment")
        if self.kind == "trajectory" and (type(self.length) is not int or self.length < 2):
            raise ValueError("A trajectory keeps at least two positions")
        if not isfinite(self.size) or self.size <= 0 or not 0 <= self.color <= 0xFFFFFF:
            raise ValueError("Markers require a positive size and an RGB color")


@dataclass(frozen=True)
class RobotGhost:
    """A translucent copy of an entity's visual meshes driven by body poses."""

    name: str
    entity: str
    color: int = 0x55DDEE
    opacity: float = 0.34
    section: str | None = None
