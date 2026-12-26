"""Built-in MDP reward terms."""

from .body import BodyAngularVelocity2, BodyLinearVelocity2, BodyUpright
from .common import ActionClip, ActionRate, JointTerm, Survival, weighted_bounds
from .contact import FootSlip, SoftLandingForce, SoftLandingSpeed, StanceFootTilt, UndesiredContact
from .gait import (
    FeetAirTimeInRange,
    FeetAirTimeOnContact,
    FeetDutyCycle,
    FeetTimingVariance,
    FootClearance,
    RaibertHeuristic,
)
from .joints import JointAcc2, JointDeviation2, JointEnergy1, JointLimit, JointVel2

# Tests and serializers historically used the leading-underscore name.
_JointTerm = JointTerm

__all__ = (
    "ActionClip",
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
    "StanceFootTilt",
    "Survival",
    "UndesiredContact",
    "_JointTerm",
    "weighted_bounds",
)
