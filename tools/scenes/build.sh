#!/usr/bin/env bash
# Run in the NewRL checkout. Each selected scene gets a fresh output directory.
set -euo pipefail
out=$(realpath -m "${1:?pass an output directory followed by scene names}")
shift
if (($# == 0)); then
    set -- courtyard server_hall aster_hall robohome_studio robohome_corridor
fi
mkdir -p "$out"
work=$(mktemp -d "$out/sources.XXXXXXXX")
blender_run=(blender -b --factory-startup --disable-autoexec -noaudio -t 8 --python-exit-code 1)
for scene in "$@"; do
    root=$out/$scene
    if [[ -e "$root" ]]; then echo "Choose a fresh directory for $scene" >&2; exit 1; fi
    case "$scene" in
    courtyard|server_hall)
        if [[ ! -f "$work/courtyard.blend" ]]; then
            "${blender_run[@]}" -P tools/interiors/fixtures.py -- "$work"
        fi
        if [[ $scene == courtyard ]]; then
            src=courtyard
            bounds=(-3.85 -4.85 -0.09 3.85 4.85 0.1)
        else
            src=servers
            bounds=(-4 -5.2 -0.09 4 5.2 0.1)
        fi
        scripts/optix.sh tools/interiors/cook.py "$work/$src.blend" "$root" --newrl --optix --bounds "${bounds[@]}"
        ;;
    aster_hall)
        python3 tools/mansion/fetch.py
        (cd .cache/archviz && sha256sum -c ../../tools/scenes/aster.sha256)
        "${blender_run[@]}" -P tools/mansion/build.py -- "$root"
        .venv/bin/python tools/interiors/prepare.py "$root" --no-probes --bounds 0 0 -.08 60 30 .08 \
            --cell .2 --radius .45 --height 1.2 --frames 160
        .venv/bin/python tools/interiors/terrain_check.py "$root"
        "${blender_run[@]}" "$root/Aster.blend" -P tools/mansion/bake.py -- "$root"
        "${blender_run[@]}" "$root/Aster.blend" -P tools/interiors/bake.py -- "$root" --direct reference
        scripts/optix.sh tools/mansion/pack.py "$root"
        ;;
    robohome_studio|robohome_corridor)
        rh=$(realpath "${ROBOHOME_ROOT:-../references/RoboHome}")
        if [[ $(git -C "$rh" rev-parse HEAD) != b57f7b3866488c800da79873db0afb6681eed9cd ]]; then
            echo "Use the RoboHome revision in skills/reproduce-scenes/SKILL.md" >&2
            exit 1
        fi
        unset RHG_RPLAN_SEEDS
        export RHG_BLENDER="$(command -v blender)"
        name=${scene#robohome_}
        description="A home with 1 bedroom, a kitchen and a living room"
        if [[ $name == corridor ]]; then
            description="A home with 2 bedrooms, a kitchen, a living room, and a balcony"
        fi
        case_dir="$rh/src/engine/runs/$(basename "$work")-$name"
        .venv/bin/python "$rh/scene_workflow.py" build-shell --case "$case_dir" \
            --description "$description" --blender "$RHG_BLENDER" --execute
        "${blender_run[@]}" "$case_dir"/layout/*/*.blend -P tools/interiors/robohome_demo.py -- "$work/$name.blend"
        scripts/optix.sh tools/interiors/cook.py "$work/$name.blend" "$root" \
            --robohome --bounds 0 0 -0.1 11 11 0.15 --frames 96
        ;;
    *) echo "Unknown scene $scene" >&2; exit 1 ;;
    esac
done
