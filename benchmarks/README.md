# Environment benchmarks

## Collision modes

Compare Newton contacts, native MuJoCo Warp contacts, and NewRL's hybrid
detector through the production stateful environment. The default sweep
uses 2,048 and 4,096 ANYmal worlds on a plane, a dense flat slab, and a mixed
scene with a slab, heightfields, and box terrain.

```sh
uv run python scripts/benchmark_environments.py --suite collision --profile \
  --machine-id runner-01 --output benchmark-results/runner-01/collision-001.json
```

Each detector uses the same MuJoCo Warp settings, reset seed, and synthetic
action trace. Each repeat restores its case's initial checkpoint. The
benchmark refreshes contacts every physics substep and times stepping without
resets. It reports the number of
candidate pairs handled by NewRL and the number of worlds initially placed
on the mesh, plus a final root-height sanity check. The workload measures
stepping throughput and does not evaluate locomotion quality.

By default, throughput uses CUDA graphs. `--profile` adds a separate eager
pass for stage timings. With native MuJoCo Warp collision, detector time is
included in `solver_including_collision`. Warp pool peak usage and PyTorch
peak allocated memory are measured independently in a fresh process per case.
They are allocator metrics and do not represent total GPU memory usage.

Use `--terrain mesh mixed hiking`, `--collision newton newrl`, or `--num-envs 4096` to
select cases. `hiking` builds `AnymalHikingTrack` with its random spawns.
Each case also reports terrain contacts per touching robot shape, MuJoCo
contacts, constraint rows (`nefc`) and solver iterations per world, rows
reaching `njmax`, and the newrl face-cache fallback rate. Use `--mesh-resolution` to set the grid cells per side and
`--graph off` for eager throughput. A quick validation run can use
`--num-envs 4 --steps 10 --warmup 4 --repeats 1`.

## Environment stepping

Run the default ANYmal sweep at 4, 2,048, and 4,096 worlds to compare the
stateful and stateless APIs. Each run uses the plane scene and exercises both
eager stepping and CUDA graphs.

```sh
uv run python scripts/benchmark_environments.py \
  --machine-id runner-01 \
  --output benchmark-results/runner-01/run-001.json
```

Use a different anonymous runner number for each physical machine and a new
file for each run. Add `--profile` to include stage timings from a separate
instrumented pass. Throughput samples exclude that pass. Use `--reset-every 0`
to measure stepping alone.

Add `--contact-observation` to include ANYmal's terrain contact sensor and
privileged load flags. With `--graph off --profile`, `contact_sensor` measures
the reduction, while force export is timed in `solver`. With graphs enabled,
both are included in `physics_graph`.

Compare revisions on the same runner with the same workload and power mode.
Use the individual trial samples to judge run-to-run variation. Cross-machine
results show hardware scaling. Keep the full history in a separate results
branch or repository, and profiler traces in artifact storage. Commit selected
reference JSON files under [reference](reference/). A dirty revision marks a
development reference whose exact source tree may differ from the recorded commit.

JSON metadata is limited to hardware models, versions, workload parameters,
anonymous runner labels, revision hashes, and dirty flags. The exporter omits
usernames, hostnames, local paths, raw command lines, environment variables,
device UUIDs, and serial numbers. Share the JSON export. Review raw logs and
profiler traces separately before sharing them.

The `runner-01.json` file is a development reference. The solver emitted
iteration-limit warnings during the sweep. Console warning overhead is included
in the wall-clock results for affected cases.
