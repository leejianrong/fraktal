"""Print a hash per stage of the heroes scenario, to find where two machines first differ (FRK-209).

Usage: python scripts/stage_hashes.py WORKDIR   (prints one JSON object, stage -> hash)
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from fraktal import biomes, cli, scenario, sim, simrun
from fraktal.procedural import generate_world


def file_hashes(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def main() -> None:
    work = Path(sys.argv[1])
    world = work / "w"
    generate_world(world, (104.0, 1.5), 3, biomes.resolve("manila_quezon", {"size_m": 1200.0}))
    out: dict[str, object] = {"numpy": np.__version__, "files": file_hashes(world)}
    spec = scenario.load(Path("scenarios/heroes_recorded.yaml"))
    graph, crossings, config, _ = cli._scenario_setup(world, spec)
    out["graph"] = simrun.graph_sha256(graph)[:16]
    out["crossings"] = simrun.crossings_sha256(crossings)[:16]
    w = sim.World(graph, spec.seed, config, crossings)
    out["tick0"] = w.sim_sha256[:16]
    arrays: dict[int, dict[str, str]] = {}
    while w.tick < 10:
        w.step()
        names = ["s", "v", "waited", "factor", "avatar", "barriers", *sim.PEOPLE_STATE]
        arrays[w.tick] = {n: hashlib.sha256(getattr(w, n).tobytes()).hexdigest()[:8] for n in names}
    out["arrays"] = arrays
    steps = {}
    for target in (1, 10, 50, 100, 300, 600, 1200):
        while w.tick < target:
            w.step()
        steps[target] = w.sim_sha256[:16]
    out["steps_no_commands"] = steps
    json.dump(out, sys.stdout, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
