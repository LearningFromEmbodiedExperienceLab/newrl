"""Built-in MDP reward terms."""

from .body import BodyAngularVelocity2, BodyLinearVelocity2, BodyUpright
from .common import ActionRate, JointTerm, Survival, weighted_range
from .contact import FootSlip, SoftLandingForce, SoftLandingSpeed, UndesiredContact
from .gait import (
    FeetAirTimeInRange,
    FeetAirTimeOnContact,
    FeetDutyCycle,
    FeetTimingVariance,
    FootClearance,
    RaibertHeuristic,
)
from .joints import JointAcc2, JointDeviation2, JointEnergy1, JointLimit, JointVel2
from .tracking import TrackBodyMotion, TrackVelocity, VelocityCommandError

# Tests and serializers historically used the leading-underscore name.
_JointTerm = JointTerm
_weighted_range = weighted_range

__all__ = (
    "ActionRate",
    "BodyAngularVelocity2",
    "BodyLinearVelocity2",
    "BodyUpright",
    "FeetAirTimeInRange",
    "FeetAirTimeOnContact",
    "FeetDutyCycle",
    "FeetTimingVariance",
    "FootClearance",
    "FootSlip",
    "JointAcc2",
    "JointDeviation2",
    "JointEnergy1",
    "JointLimit",
    "JointTerm",
    "JointVel2",
    "RaibertHeuristic",
    "SoftLandingForce",
    "SoftLandingSpeed",
    "Survival",
    "TrackBodyMotion",
    "TrackVelocity",
    "UndesiredContact",
    "VelocityCommandError",
    "_JointTerm",
    "_weighted_range",
)