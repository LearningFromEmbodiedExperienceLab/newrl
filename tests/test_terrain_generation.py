"""CPU checks for generated terrain geometry and preset resolution."""

import unittest
from dataclasses import replace

import newton
import numpy as np

from newrl.visualizations.configs import viewer_world_offsets
from newrl.commands.train import TrainConfig
from newrl.terrains import (
    BoxGrid,
    BoxSpread,
    BoxStairs,
    BoxSteppingStones,
    GeneratedTerrainConfig,
    HfPyramidSlope,
    HfWave,
    PlaneTerrainConfig,
    lerp_param,
)
from newrl.utils.config import cs, dump, load, resolve


class GeneratedTerrainTests(unittest.TestCase):
    def test_presets_choose_native_geometry_and_spawn_anchors(self):
        for name, types in (
            ("flat_tiles", {newton.GeoType.BOX}),
            ("rough_easy", {newton.GeoType.HFIELD, newton.GeoType.BOX}),
            ("rough_hard", {newton.GeoType.HFIELD, newton.GeoType.BOX}),
        ):
            with self.subTest(name=name):
                terrain = cs.get("terrain", name)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                built = terrain.build(builder)
                anchors = built.spawn_locations
                self.assertEqual(built.tile_origins, anchors)
                self.assertEqual(len(anchors), terrain.rows * len(terrain.tiles))
                self.assertEqual(set(builder.shape_type), types)
                self.assertEqual(set(builder.shape_world), {-1})
                if name == "rough_hard":
                    self.assertEqual(anchors[0][2], 0.0)
                    self.assertGreater(anchors[1][2], 0.0)
                    self.assertLess(anchors[2][2], 0.0)
                    self.assertGreater(anchors[3][2], 0.0)
                    self.assertEqual(anchors[4][2], 0.0)
                    self.assertLess(anchors[5][2], 0.0)

    def test_viewer_keeps_shared_terrain_aligned(self):
        self.assertEqual(viewer_world_offsets(PlaneTerrainConfig(), 4), (2.0, 2.0, 0.0))
        self.assertEqual(viewer_world_offsets("plane", 4), (2.0, 2.0, 0.0))
        self.assertEqual(viewer_world_offsets(PlaneTerrainConfig(), 1), (0.0, 0.0, 0.0))
        for name in ("flat_tiles", "rough_easy", "rough_hard"):
            self.assertEqual(viewer_world_offsets(cs.get("terrain", name), 4), (0.0, 0.0, 0.0))

    def test_heightfield_seed_and_level_spawn_pad_and_edges(self):
        cfg = replace(cs.get("terrain", "rough_easy"), rows=1)
        heights = []
        for terrain in (cfg, cfg, replace(cfg, seed=cfg.seed + 1)):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            terrain.build(builder)
            source = builder.shape_source[0]
            heights.append(source.min_z + source.data * (source.max_z - source.min_z))
        np.testing.assert_array_equal(heights[0], heights[1])
        self.assertFalse(np.array_equal(heights[0], heights[2]))
        grid = heights[0]
        axis = np.linspace(-cfg.tile_size / 2, cfg.tile_size / 2, grid.shape[0])
        center = np.abs(axis) <= cfg.spawn_pad_width / 2
        np.testing.assert_allclose(grid[np.ix_(center, center)], 0.0, atol=1e-7)
        np.testing.assert_allclose(grid[[0, -1], :], 0.0, atol=1e-7)
        np.testing.assert_allclose(grid[:, [0, -1]], 0.0, atol=1e-7)

    def test_cli_selects_and_round_trips_terrain_preset(self):
        cfg = resolve(
            TrainConfig,
            [
                "task=AnymalLocoFlat",
                "task.terrain=rough_hard",
                "task.terrain.rows=1",
                "task.terrain.tiles.stairs.step_height=0.1",
                "algo=ppo",
            ],
        )
        self.assertIsInstance(cfg.task.terrain, GeneratedTerrainConfig)
        self.assertEqual(cfg.task.terrain.tiles["stairs"].step_height, 0.1)
        self.assertEqual(cfg.task.terrain.rows, 1)
        self.assertEqual(load(dump(cfg.task)).terrain, cfg.task.terrain)

    def test_stairs_platform_sign_and_box_thickness(self):
        terrain = GeneratedTerrainConfig(
            tiles={
                "up": BoxStairs(step_height=0.1, step_width=0.4),
                "down": BoxStairs(step_height=0.1, step_width=0.4, inverted=True),
            },
            rows=1,
            border_width=0.0,
        )
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        anchors = terrain.build(builder).spawn_locations
        self.assertGreater(anchors[0][2], 0.0)
        self.assertLess(anchors[1][2], 0.0)
        self.assertAlmostEqual(anchors[0][2], -anchors[1][2])
        for transform, scale in zip(builder.shape_transform, builder.shape_scale, strict=True):
            self.assertGreater(scale[2], 0.0)
            top = transform.p[2] + scale[2]
            bottom = transform.p[2] - scale[2]
            self.assertGreaterEqual(top - bottom, 0.25 - 1e-6)
            self.assertLessEqual(bottom, -0.25 + 1e-6)

    def test_slope_platform_edges_and_outer_walls(self):
        terrain = GeneratedTerrainConfig(
            tiles={
                "up": HfPyramidSlope(slope=0.25),
                "down": HfPyramidSlope(slope=0.25, inverted=True),
            },
            rows=1,
            border_width=0.3,
            border_height=1.5,
        )
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        anchors = terrain.build(builder).spawn_locations
        for index, sign in ((0, 1), (1, -1)):
            field = builder.shape_source[index]
            grid = field.min_z + field.data * (field.max_z - field.min_z)
            axis = np.linspace(-terrain.tile_size / 2, terrain.tile_size / 2, len(grid))
            center = np.abs(axis) <= terrain.spawn_pad_width / 2
            np.testing.assert_allclose(grid[np.ix_(center, center)], anchors[index][2], atol=1e-6)
            np.testing.assert_allclose(grid[[0, -1], :], 0.0, atol=1e-6)
            np.testing.assert_allclose(grid[:, [0, -1]], 0.0, atol=1e-6)
            self.assertGreater(sign * anchors[index][2], 0)
        self.assertEqual(builder.shape_label[-4:], [
            "border_west", "border_east", "border_south", "border_north"
        ])
        self.assertTrue(all(kind == newton.GeoType.BOX for kind in builder.shape_type[-4:]))
        no_border = replace(terrain, border_width=0.0)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        no_border.build(builder)
        self.assertEqual(len(builder.shape_type), 2)

    def test_border_presets_build_at_expected_height(self):
        for name, expected_width, expected_top in (
            ("wall", 0.25, 1.5),
            ("apron", 5.0, 0.0),
        ):
            with self.subTest(border=name):
                cfg = resolve(
                    TrainConfig,
                    [
                        "task=AnymalLocoFlat",
                        "task.terrain=rough_easy",
                        f"task.terrain.border={name}",
                        "algo=ppo",
                    ],
                )
                terrain = cfg.task.terrain
                self.assertEqual(terrain.border.width, expected_width)
                self.assertEqual(load(dump(terrain)), terrain)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                terrain.build(builder)
                for transform, scale in zip(
                    builder.shape_transform[-4:], builder.shape_scale[-4:], strict=True
                ):
                    self.assertAlmostEqual(transform.p[2] + scale[2], expected_top)
                    self.assertAlmostEqual(
                        transform.p[2] - scale[2], -terrain.border.thickness
                    )

    def test_mjlab_style_primitive_terrain_presets(self):
        for name in ("stepping_stones", "random_grid", "spread_boxes", "gap_stones", "tilted_grid"):
            with self.subTest(name=name):
                terrain = cs.get("terrain", name)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                anchors = terrain.build(builder).spawn_locations
                self.assertEqual(len(anchors), terrain.rows * len(terrain.tiles))
                self.assertTrue(all(anchor[2] == 0 for anchor in anchors))
                self.assertTrue(all(kind == newton.GeoType.BOX for kind in builder.shape_type))
                second = newton.ModelBuilder(up_axis=newton.Axis.Z)
                terrain.build(second)
                np.testing.assert_array_equal(builder.shape_scale, second.shape_scale)

    def test_lerp_param_keeps_scalars_and_interpolates_ranges(self):
        self.assertEqual(lerp_param(0.12, 0.0), 0.12)
        self.assertEqual(lerp_param(0.12, 1.0), 0.12)
        self.assertAlmostEqual(lerp_param((0.05, 0.15), 0.0), 0.05)
        self.assertAlmostEqual(lerp_param((0.05, 0.15), 1.0), 0.15)
        self.assertAlmostEqual(lerp_param((0.05, 0.15), 0.5), 0.10)

    def test_curriculum_stairs_heights_increase_along_rows(self):
        terrain = GeneratedTerrainConfig(
            tiles={"stairs": BoxStairs(step_height=(0.05, 0.15), step_width=0.4)},
            rows=4,
            border_width=0.0,
        )
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        heights = [anchor[2] for anchor in terrain.build(builder).spawn_locations]
        self.assertEqual(heights, sorted(heights))
        self.assertLess(heights[0], heights[-1])
        self.assertAlmostEqual(heights[0] / 0.05, heights[-1] / 0.15)

    def test_scalar_step_height_ignores_difficulty(self):
        terrain = GeneratedTerrainConfig(
            tiles={"stairs": BoxStairs(step_height=0.1, step_width=0.4)},
            rows=3,
            border_width=0.0,
        )
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        heights = [anchor[2] for anchor in terrain.build(builder).spawn_locations]
        self.assertTrue(all(height == heights[0] for height in heights))
        self.assertGreater(heights[0], 0.0)

    def test_random_difficulty_varies_within_column_and_respects_seed(self):
        terrain = GeneratedTerrainConfig(
            tiles={"stairs": BoxStairs(step_height=(0.02, 0.20), step_width=0.4)},
            rows=6,
            curriculum=False,
            border_width=0.0,
        )
        first = newton.ModelBuilder(up_axis=newton.Axis.Z)
        second = newton.ModelBuilder(up_axis=newton.Axis.Z)
        other_seed = newton.ModelBuilder(up_axis=newton.Axis.Z)
        heights = [anchor[2] for anchor in terrain.build(first).spawn_locations]
        replay = [anchor[2] for anchor in terrain.build(second).spawn_locations]
        shuffled = [
            anchor[2]
            for anchor in replace(terrain, seed=terrain.seed + 1).build(other_seed).spawn_locations
        ]
        self.assertEqual(heights, replay)
        self.assertGreater(max(heights) - min(heights), 1e-6)
        self.assertNotEqual(heights, shuffled)

    def test_ported_tiles_build_and_replay(self):
        terrain = GeneratedTerrainConfig(
            tiles={
                "waves": HfWave(amplitude=(0.04, 0.12)),
                "clutter": BoxSpread(num_boxes=20),
                "open": BoxStairs(step_height=(0.08, 0.16), thickness=0.05, holes=True),
                "open_inv": BoxStairs(step_height=0.1, thickness=0.05, holes=True, inverted=True),
                "random": BoxStairs(step_height=(0.05, 0.20), random_risers=True),
                "gaps": BoxSteppingStones(stone_size=(0.40, 0.80), floor_depth=1.0),
                "tilt": BoxGrid(cell_width=1.0, tilt_range=0.35, floor_depth=1.0),
                "holes": BoxStairs(step_height=0.1, holes=True),
            },
            rows=3,
            border_width=0.0,
        )
        first = newton.ModelBuilder(up_axis=newton.Axis.Z)
        second = newton.ModelBuilder(up_axis=newton.Axis.Z)
        built = terrain.build(first)
        replay = terrain.build(second)
        self.assertEqual(built.spawn_locations, replay.spawn_locations)
        self.assertEqual(len(built.spawn_locations), 3 * len(terrain.tiles))
        np.testing.assert_array_equal(
            np.asarray(built.mesh.vertices), np.asarray(replay.mesh.vertices)
        )
        np.testing.assert_array_equal(
            np.asarray(built.mesh.indices), np.asarray(replay.mesh.indices)
        )
        kinds = set(first.shape_type)
        self.assertIn(newton.GeoType.HFIELD, kinds)
        self.assertIn(newton.GeoType.BOX, kinds)
        heights = [anchor[2] for anchor in built.spawn_locations]
        self.assertGreater(max(heights), 0.0)
        self.assertLess(min(heights), 0.0)
        self.assertTrue(any(label.endswith("_pit") for label in first.shape_label))

    def test_parkour_preset_round_trip(self):
        cfg = resolve(
            TrainConfig,
            ["task=AnymalLocoFlat", "task.terrain=parkour", "algo=ppo"],
        )
        self.assertEqual(load(dump(cfg.task)).terrain, cfg.task.terrain)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        built = cfg.task.terrain.build(builder)
        self.assertEqual(len(built.spawn_locations), cfg.task.terrain.rows * len(cfg.task.terrain.tiles))

    def test_generated_terrain_scan_mesh_covers_tiles(self):
        for name in ("flat_tiles", "rough_easy", "open_stairs", "gap_stones", "stepping_stones"):
            with self.subTest(name=name):
                terrain = replace(cs.get("terrain", name), rows=1, border_width=0.0)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                built = terrain.build(builder)
                verts = np.asarray(built.mesh.vertices, dtype=np.float32).reshape(-1, 3)
                self.assertGreater(len(built.mesh.indices), 0)
                self.assertTrue(np.isfinite(verts).all())
                half = terrain.tile_size * len(terrain.tiles) / 2
                self.assertLessEqual(verts[:, 1].min(), -half + 1e-4)
                self.assertGreaterEqual(verts[:, 1].max(), half - 1e-4)

    def test_open_stairs_and_stones_include_pit_floor(self):
        terrain = GeneratedTerrainConfig(
            tiles={
                "open": BoxStairs(step_height=0.1, thickness=0.05, holes=True),
                "stones": BoxSteppingStones(),
            },
            rows=1,
            border_width=0.0,
        )
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        built = terrain.build(builder)
        pits = [label for label in builder.shape_label if label.endswith("_pit")]
        self.assertEqual(len(pits), 2)
        verts = np.asarray(built.mesh.vertices, dtype=np.float32).reshape(-1, 3)
        self.assertTrue(np.any(np.abs(verts[:, 2] + 1.0) < 1e-4))
        half = terrain.tile_size / 2
        pit_top = verts[np.abs(verts[:, 2] + 1.0) < 1e-4]
        self.assertLessEqual(pit_top[:, 0].min(), -half + 1e-4)
        self.assertGreaterEqual(pit_top[:, 0].max(), half - 1e-4)
