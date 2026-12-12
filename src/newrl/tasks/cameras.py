"""Give a Spot task its onboard cameras."""

from newrl.assets.robots import spot_cameras
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import ObservationGroup
from newrl.mdp.observations import DepthCameraObservation, RGBCameraObservation


def mount_cameras(task: EnvironmentConfig, outputs: tuple[str, ...], *, wrist: bool = True) -> None:
    """Mount the robot's head and optional wrist cameras and observe their images.

    An empty ``outputs`` leaves the task blind, which costs nothing: a sensor
    no reader asks for is never built, so a blind task renders nothing and
    allocates no image buffers. ``frame_index`` rides along with every image,
    so a reader can tell a fresh capture from the frame a world is still
    holding between captures.

    Each output kind becomes one spatial observation group that concatenates
    the head and wrist along channels. RGB and depth stay separate because
    their dtypes differ, and a spatial group must share one. The policy reads
    its own named groups, so these are visible to recorders and replay
    buffers without changing what a trained controller consumes.
    """
    cameras = spot_cameras(outputs)
    if not wrist and cameras:
        cameras = {"head": cameras["head"]}
    task.sensors = {**task.sensors, **cameras}
    task.output_physical_fields = (*task.output_physical_fields, *(
        (name, field)
        for name, camera in cameras.items()
        for field in (*camera.outputs, "frame_index")
    ))
    if "rgb" in outputs:
        task.mdp.observations["extero_rgb"] = ObservationGroup({
            f"{name}_rgb": RGBCameraObservation(name) for name in cameras
        })
    if "depth" in outputs:
        task.mdp.observations["extero_depth"] = ObservationGroup({
            f"{name}_depth": DepthCameraObservation(name) for name in cameras
        })
