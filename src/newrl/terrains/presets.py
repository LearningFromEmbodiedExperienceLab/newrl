"""Built-in terrain presets."""

from newrl.utils.config import cs
from .core import BorderConfig, GeneratedTerrainConfig, PlaneTerrainConfig, ReconstructedTerrainConfig
from .heightfields import HfPyramidSlope, HfRandomUniform, HfWave
from .hiking import HikingTrackTerrainConfig
from .office import OfficeTerrainConfig
from .primitives import BoxFlat, BoxGrid, BoxSpread, BoxStairs, BoxSteppingStones


cs.store("wall", BorderConfig(), group="terrain.border")
cs.store("apron", BorderConfig(kind="apron", width=5.0), group="terrain.border")
cs.store("plane", PlaneTerrainConfig(), group="terrain")
cs.store("office", OfficeTerrainConfig(), group="terrain")
cs.store("recon", ReconstructedTerrainConfig, group="terrain")
cs.store("hiking_track", HikingTrackTerrainConfig(), group="terrain")
cs.store(
    "flat_tiles",
    GeneratedTerrainConfig(tiles={"flat": BoxFlat()}),
    group="terrain",
)
cs.store(
    "rough_easy",
    GeneratedTerrainConfig(
        rows=4,
        tiles={
            "fine": HfRandomUniform(amplitude=0.04, noise_spacing=0.30),
            "coarse": HfRandomUniform(amplitude=0.06, noise_spacing=0.55),
            "slope": HfPyramidSlope(slope=0.25),
            "slope_inverted": HfPyramidSlope(slope=0.25, inverted=True),
        },
        border=BorderConfig(width=10., height=0.2, kind="apron")
    ),
    group="terrain",
)
def rough_hard() -> GeneratedTerrainConfig:
    return GeneratedTerrainConfig(
        rows=5,
        tiles={
            "rough": HfRandomUniform(amplitude=0.10, noise_spacing=0.40),
            "stairs": BoxStairs(step_height=(0.05, 0.2), step_width=0.40),
            "stairs_inverted": BoxStairs(
                step_height=(0.05, 0.2), step_width=0.40, inverted=True
            ),
            "slope": HfPyramidSlope(slope=(0.15, 0.35)),
            "grid": BoxGrid(height_range=(0.05, 0.15)),
            "slope_inverted": HfPyramidSlope(slope=(0.15, 0.35), inverted=True),
        },
        border=BorderConfig(width=10., height=0.2, kind="apron")
    )


cs.store("rough_hard", rough_hard, group="terrain", factory=True)
cs.store(
    "parkour",
    GeneratedTerrainConfig(
        rows=4,
        tiles={
            "waves": HfWave(amplitude=(0.04, 0.16)),
            "clutter": BoxSpread(),
            "open": BoxStairs(step_height=(0.08, 0.16), thickness=0.05, holes=True),
            "random": BoxStairs(step_height=(0.05, 0.20), random_risers=True),
            "gaps": BoxSteppingStones(
                stone_size=(0.40, 0.80),
                floor_depth=1.0,
                height_variation=0.10,
                size_variation=0.10,
                displacement=0.10,
            ),
            "tilt": BoxGrid(cell_width=1.0, tilt_range=0.35, floor_depth=1.0),
        },
        border=BorderConfig(width=10.0, height=0.2, kind="apron"),
    ),
    group="terrain",
)
cs.store(
    "stepping_stones",
    GeneratedTerrainConfig(
        tiles={
            "stones": BoxSteppingStones(),
            "stones_tall": BoxSteppingStones(
                stone_size=0.45, gap=0.28, height_range=(0.05, 0.20)
            ),
        }
    ),
    group="terrain",
)
cs.store(
    "random_grid",
    GeneratedTerrainConfig(
        tiles={
            "grid_easy": BoxGrid(height_range=(0.0, 0.10)),
            "grid_hard": BoxGrid(cell_width=0.65, height_range=(0.0, 0.20)),
        }
    ),
    group="terrain",
)
cs.store("waves", GeneratedTerrainConfig(tiles={"waves": HfWave(amplitude=(0.04, 0.16))}), group="terrain")
cs.store("spread_boxes", GeneratedTerrainConfig(tiles={"clutter": BoxSpread()}), group="terrain")
cs.store(
    "open_stairs",
    GeneratedTerrainConfig(
        tiles={
            "open": BoxStairs(step_height=(0.08, 0.18), step_width=(0.35, 0.55), thickness=0.05, holes=True),
            "open_inverted": BoxStairs(
                step_height=(0.08, 0.18), step_width=(0.35, 0.55), thickness=0.05, holes=True, inverted=True
            ),
        }
    ),
    group="terrain",
)
cs.store(
    "random_stairs",
    GeneratedTerrainConfig(tiles={"random": BoxStairs(step_height=(0.05, 0.20), random_risers=True)}),
    group="terrain",
)
cs.store(
    "gap_stones",
    GeneratedTerrainConfig(
        tiles={
            "stones": BoxSteppingStones(
                stone_size=(0.40, 0.80),
                floor_depth=1.0,
                height_variation=0.10,
                size_variation=0.10,
                displacement=0.10,
            )
        }
    ),
    group="terrain",
)
cs.store(
    "tilted_grid",
    GeneratedTerrainConfig(tiles={"tilt": BoxGrid(cell_width=1.0, tilt_range=0.35, floor_depth=1.0)}),
    group="terrain",
)
