"""Biome presets and their config schema (V4).

A biome is a named, complete :class:`~fraktal.procedural.ProceduralConfig`. ``resolve`` turns a
name plus optional overrides into one config, rejecting unknown biomes and unknown keys loudly so a
typo never silently falls back to a default. Overrides are nested like the config itself, for
example ``{"aridity": 0.8, "roads": {"local_spacing_m": 60}}``. Later biome stories register their
presets in ``BIOMES``; each preset is just data that the existing generators already read.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from fraktal.carparks import CarParkConfig
from fraktal.coast import CoastConfig
from fraktal.fields import FieldConfig
from fraktal.highways import HighwayConfig
from fraktal.industrial import IndustrialConfig
from fraktal.procedural import DEFAULT_BIOME, ProceduralConfig
from fraktal.rivers import WaterConfig
from fraktal.roads import RoadConfig
from fraktal.settlement import BuildingConfig, ParcelConfig
from fraktal.subdivision import SubdivisionConfig
from fraktal.terrain_gen import TerrainConfig


class BiomeError(ValueError):
    pass


@dataclass(frozen=True)
class Biome:
    name: str
    description: str
    config: ProceduralConfig


BIOMES: dict[str, Biome] = {
    DEFAULT_BIOME: Biome(
        DEFAULT_BIOME,
        "Dry, low-rise Sahelian city: dusty ground, sparse trees (the SpaceNet Khartoum look).",
        ProceduralConfig(biome=DEFAULT_BIOME),
    ),
    "dense_urban": Biome(
        "dense_urban",
        "Tropical city core: close street grid, tight parcels, tall mixed-height buildings.",
        ProceduralConfig(
            biome="dense_urban",
            relief_m=15.0,
            aridity=0.35,
            roads=RoadConfig(
                drive_side="left",
                arterial_width_m=16.0,
                local_width_m=7.0,
                min_centre_separation_m=250.0,
                centres_per_km2=4.0,
                local_spacing_m=70.0,
                local_length_m=(150.0, 500.0),
                local_probability=1.0,
                local_wander_deg=3.0,  # a close grid: gentle bends, a few short alleys
                local_curl_deg=4.0,
                branch_rate=0.3,
                branch_length_m=(25.0, 70.0),
            ),
            parcels=ParcelConfig(
                frontage_m=(9.0, 15.0),
                depth_m=(28.0, 33.0),
                min_area_m2=120.0,
                skew_deg=16.0,  # slanted cuts between lots, so plots are not all square
                blocks=True,
                block_depth_m=30.0,
            ),
            buildings=BuildingConfig(
                built_probability_core=0.99,
                built_probability_edge=0.9,
                core_radius_m=900.0,
                front_setback_m=0.6,
                side_setback_m=0.25,
                height_core_m=(12.0, 45.0),
                height_edge_m=(6.0, 18.0),
                width_share=(0.93, 1.0),
                depth_share=(0.88, 0.98),
                shape_mix=(0.12, 0.08, 0.04),
                step_share=0.12,
                size_tail=0.15,
            ),
            industrial=IndustrialConfig(
                sites_per_km=1.5, frontage_m=(45.0, 90.0), depth_m=(30.0, 46.0)
            ),
        ),
    ),
    "khartoum_city": Biome(
        "khartoum_city",
        "Khartoum at street level (FRK-148): wide roads, low flat-roofed blocks, bare tan ground.",
        ProceduralConfig(
            biome="khartoum_city",
            relief_m=8.0,
            aridity=0.9,
            roads=RoadConfig(
                drive_side="right",
                arterial_width_m=22.0,
                local_width_m=9.0,
                min_centre_separation_m=350.0,
                centres_per_km2=2.0,
                local_spacing_m=110.0,
                local_length_m=(120.0, 400.0),
                local_probability=0.9,
                local_wander_deg=3.0,
                local_curl_deg=3.0,
                branch_rate=0.15,
            ),
            parcels=ParcelConfig(
                frontage_m=(12.0, 22.0),
                depth_m=(22.0, 34.0),
                min_area_m2=220.0,
                skew_deg=10.0,
                blocks=True,
                block_depth_m=32.0,
            ),
            buildings=BuildingConfig(
                built_probability_core=0.85,
                built_probability_edge=0.6,
                core_radius_m=600.0,
                front_setback_m=2.0,
                side_setback_m=0.6,
                height_core_m=(6.0, 12.0),
                height_edge_m=(3.5, 8.0),
            ),
        ),
    ),
    "manila_quezon": Biome(
        "manila_quezon",
        "Quezon City street (FRK-149): wide sealed roads, low painted blocks, heavy tree canopy.",
        ProceduralConfig(
            biome="manila_quezon",
            relief_m=10.0,
            aridity=0.2,
            roads=RoadConfig(
                drive_side="right",
                arterial_width_m=24.0,
                local_width_m=10.0,
                min_centre_separation_m=350.0,
                centres_per_km2=2.0,
                local_spacing_m=110.0,
                local_length_m=(120.0, 400.0),
                local_probability=0.9,
                local_wander_deg=4.0,
                local_curl_deg=4.0,
                branch_rate=0.2,
                footpath_rate=0.1,
            ),
            parcels=ParcelConfig(
                frontage_m=(10.0, 20.0),
                depth_m=(25.0, 40.0),
                min_area_m2=200.0,
                skew_deg=10.0,
                blocks=True,
                block_depth_m=35.0,
            ),
            buildings=BuildingConfig(
                built_probability_core=0.45,
                built_probability_edge=0.3,
                core_radius_m=600.0,
                front_setback_m=10.0,  # photos show 5% building in frame; 6 m still gave 16%
                side_setback_m=0.6,
                height_core_m=(6.0, 14.0),
                height_edge_m=(4.0, 9.0),
            ),
        ),
    ),
    "nairobi_centre": Biome(
        "nairobi_centre",
        "Nairobi centre (FRK-150): wide multi-lane roads, mid-rise concrete blocks, street trees.",
        ProceduralConfig(
            biome="nairobi_centre",
            relief_m=12.0,
            aridity=0.4,
            roads=RoadConfig(
                drive_side="left",
                arterial_width_m=26.0,
                local_width_m=12.0,
                min_centre_separation_m=300.0,
                centres_per_km2=3.0,
                local_spacing_m=100.0,
                local_length_m=(120.0, 380.0),
                local_probability=1.0,
                local_wander_deg=2.0,
                local_curl_deg=2.0,
                branch_rate=0.1,
            ),
            parcels=ParcelConfig(
                frontage_m=(18.0, 40.0),
                depth_m=(30.0, 50.0),
                min_area_m2=400.0,
                skew_deg=8.0,
                blocks=True,
                block_depth_m=40.0,
            ),
            buildings=BuildingConfig(
                built_probability_core=0.96,
                built_probability_edge=0.85,
                core_radius_m=700.0,
                front_setback_m=3.0,
                side_setback_m=0.3,
                height_core_m=(18.0, 40.0),
                height_edge_m=(9.0, 24.0),
            ),
        ),
    ),
    "informal_settlement": Biome(
        "informal_settlement",
        "Dense self-built housing: small sheared plots, footpaths not streets, tin and tile roofs.",
        ProceduralConfig(
            biome="informal_settlement",
            relief_m=12.0,
            aridity=0.3,
            roads=RoadConfig(
                drive_side="left",
                arterial_width_m=5.0,
                local_width_m=2.5,
                min_centre_separation_m=250.0,
                centres_per_km2=3.0,
                local_spacing_m=22.0,
                local_length_m=(80.0, 300.0),
                local_probability=1.0,
                local_wander_deg=18.0,  # self-built lanes: winding, branching, footpaths between
                local_curl_deg=25.0,
                branch_rate=1.2,
                branch_length_m=(20.0, 90.0),
                footpath_rate=2.0,
                footpath_length_m=(10.0, 45.0),
            ),
            parcels=ParcelConfig(
                frontage_m=(5.0, 9.0),
                depth_m=(9.0, 16.0),
                min_area_m2=40.0,
                skew_deg=18.0,
                blocks=True,
                block_depth_m=32.0,
            ),
            buildings=BuildingConfig(
                built_probability_core=0.97,
                built_probability_edge=0.85,
                core_radius_m=500.0,
                front_setback_m=0.4,
                side_setback_m=0.3,
                height_core_m=(2.5, 5.0),
                height_edge_m=(2.5, 4.0),
                width_share=(0.85, 1.0),
                depth_share=(0.8, 0.97),
                roof_materials=True,
                tin_share=0.65,
                shape_mix=(0.14, 0.04, 0.22),
                size_tail=0.3,
            ),
        ),
    ),
    "planned_suburb": Biome(
        "planned_suburb",
        "Planned subdivision (FRK-188): rigid street grid, uniform lots, near-identical houses.",
        ProceduralConfig(
            biome="planned_suburb",
            relief_m=6.0,
            aridity=0.7,
            subdivision=SubdivisionConfig(
                enabled=True, pattern="grid", frontage_m=(13.0, 15.0), depth_m=26.0, block_lots=10
            ),
            buildings=BuildingConfig(
                built_probability_core=0.97,
                built_probability_edge=0.97,
                core_radius_m=40.0,
                front_setback_m=5.0,
                side_setback_m=1.8,
                height_core_m=(5.0, 7.5),
                height_edge_m=(5.0, 7.5),
                width_share=(0.8, 0.84),
                depth_share=(0.56, 0.6),
                roof_materials=True,
                tin_share=0.0,  # all tile: a subdivision repeats one roof
            ),
        ),
    ),
    "planned_cul_de_sac": Biome(
        "planned_cul_de_sac",
        "Planned subdivision (FRK-188): dead-end spurs with turning circles, uniform lots.",
        ProceduralConfig(
            biome="planned_cul_de_sac",
            relief_m=6.0,
            aridity=0.6,
            subdivision=SubdivisionConfig(
                enabled=True,
                pattern="cul_de_sac",
                frontage_m=(13.0, 15.0),
                depth_m=26.0,
                block_lots=10,
                bulb_radius_m=12.0,
            ),
            buildings=BuildingConfig(
                built_probability_core=0.97,
                built_probability_edge=0.97,
                core_radius_m=40.0,
                front_setback_m=5.0,
                side_setback_m=1.8,
                height_core_m=(5.0, 7.5),
                height_edge_m=(5.0, 7.5),
                width_share=(0.8, 0.84),
                depth_share=(0.56, 0.6),
                roof_materials=True,
                tin_share=0.0,  # all tile: a subdivision repeats one roof
            ),
        ),
    ),
    "arid_badlands": Biome(
        "arid_badlands",
        "Dry badlands (FRK-187): ridges and gullies, bare rock and pale wadis, almost no cover.",
        ProceduralConfig(
            biome="arid_badlands",
            relief_m=170.0,
            aridity=0.97,
            terrain=TerrainConfig(style="arid"),
            roads=RoadConfig(centres_per_km2=1.0, local_probability=0.3, max_local_slope_deg=12.0),
            buildings=BuildingConfig(built_probability_core=0.8, built_probability_edge=0.3),
            highways=HighwayConfig(count=1),
            car_parks=CarParkConfig(count=3),
            industrial=IndustrialConfig(
                sites_per_km=2.0, frontage_m=(60.0, 110.0), depth_m=(40.0, 70.0)
            ),
        ),
    ),
    "river_plain": Biome(
        "river_plain",
        "Temperate river plain (FRK-187): meandering rivers and lakes with green banks, farmland.",
        ProceduralConfig(
            biome="river_plain",
            relief_m=14.0,
            aridity=0.35,
            water=WaterConfig(rivers=2, lakes=2),
            highways=HighwayConfig(count=1, median_m=6.0),
            car_parks=CarParkConfig(count=3),
        ),
    ),
    "planned_patchwork": Biome(
        "planned_patchwork",
        "Planned subdivisions (FRK-188): grid and cul-de-sac districts with collectors between.",
        ProceduralConfig(
            biome="planned_patchwork",
            relief_m=6.0,
            aridity=0.7,
            subdivision=SubdivisionConfig(
                enabled=True,
                pattern="mixed",
                districts=6,
                frontage_m=(13.0, 17.0),
                depth_m=26.0,
                block_lots=10,
                bulb_radius_m=12.0,
            ),
            buildings=BuildingConfig(
                built_probability_core=0.97,
                built_probability_edge=0.97,
                core_radius_m=40.0,
                front_setback_m=5.0,
                side_setback_m=1.8,
                height_core_m=(5.0, 7.5),
                height_edge_m=(5.0, 7.5),
                width_share=(0.8, 0.84),
                depth_share=(0.56, 0.6),
                roof_materials=True,
                tin_share=0.0,
            ),
            car_parks=CarParkConfig(count=4),
        ),
    ),
    "farmed_plain": Biome(
        "farmed_plain",
        "Farmed plain (FRK-187, FRK-136): rectilinear crop blocks with rows, canals, a river.",
        ProceduralConfig(
            biome="farmed_plain",
            relief_m=5.0,
            aridity=0.4,
            roads=RoadConfig(centres_per_km2=1.2, local_probability=0.5, local_wander_deg=4.0),
            fields=FieldConfig(
                crop_zones=8,
                crop_zone_radius_m=900.0,
                crop_cell_m=(80.0, 220.0),
                canal_share=0.3,
                strip_m=22.0,
                track_share=0.5,
            ),
            water=WaterConfig(rivers=1),
            industrial=IndustrialConfig(
                sites_per_km=3.0, frontage_m=(60.0, 110.0), depth_m=(40.0, 70.0)
            ),
        ),
    ),
    "oil_palm_plantation": Biome(
        "oil_palm_plantation",
        "Estate land: big oil palm blocks in staggered rows with access tracks, few settlements.",
        ProceduralConfig(
            biome="oil_palm_plantation",
            relief_m=25.0,
            aridity=0.2,
            roads=RoadConfig(
                drive_side="left",
                centres_per_km2=1.0,
                local_probability=0.4,
                local_wander_deg=12.0,  # village tracks: loose bends, spurs, a few footpaths
                local_curl_deg=15.0,
                branch_rate=0.5,
                footpath_rate=0.8,
            ),
            buildings=BuildingConfig(built_probability_core=0.8, built_probability_edge=0.3),
            fields=FieldConfig(palm_count=9),
        ),
    ),
    "paddy_terraces": Biome(
        "paddy_terraces",
        "Rice country: bunded paddy blocks on the flats, stepped terraces on the hillsides.",
        ProceduralConfig(
            biome="paddy_terraces",
            relief_m=60.0,
            aridity=0.15,
            roads=RoadConfig(
                drive_side="left",
                centres_per_km2=1.0,
                local_probability=0.4,
                local_wander_deg=12.0,  # village tracks: loose bends, spurs, a few footpaths
                local_curl_deg=15.0,
                branch_rate=0.5,
                footpath_rate=0.8,
            ),
            buildings=BuildingConfig(built_probability_core=0.8, built_probability_edge=0.3),
            fields=FieldConfig(paddy_zones=5, paddy_zone_radius_m=550.0, terrace_count=5),
        ),
    ),
    "mangrove_coast": Biome(
        "mangrove_coast",
        "Tidal coast: sea, mud flats, a mangrove belt cut by creeks, fish ponds behind it.",
        ProceduralConfig(
            biome="mangrove_coast",
            relief_m=6.0,
            aridity=0.1,
            roads=RoadConfig(
                drive_side="left",
                centres_per_km2=1.0,
                local_probability=0.5,
                local_wander_deg=12.0,  # village tracks: loose bends, spurs, a few footpaths
                local_curl_deg=15.0,
                branch_rate=0.5,
                footpath_rate=0.8,
            ),
            buildings=BuildingConfig(built_probability_core=0.8, built_probability_edge=0.35),
            fields=FieldConfig(pond_zones=3),
            coast=CoastConfig(sea_share=0.35),
        ),
    ),
}


def _city(
    name: str,
    base: str,
    description: str,
    drive_side: str,
    roads: dict[str, Any],
    parcels: dict[str, Any],
    buildings: dict[str, Any],
) -> Biome:
    """A city biome that is one of the pilots with the changes the city's photos ask for."""
    cfg = BIOMES[base].config
    return Biome(
        name,
        description,
        dataclasses.replace(
            cfg,
            biome=name,
            roads=dataclasses.replace(cfg.roads, drive_side=drive_side, **roads),
            parcels=dataclasses.replace(cfg.parcels, **parcels),
            buildings=dataclasses.replace(cfg.buildings, **buildings),
        ),
    )


# City lookalikes (FRK-151): each is a pilot's biome with what the city's photos change. The
# per-biome style tables (soil, props, trees, wires, lighting) carry the rest of the profile.
_CITY_VARIANTS: tuple[tuple[Any, ...], ...] = (
    (
        "accra",
        "manila_quezon",
        "Accra (FRK-151): wide asphalt, red-earth verges, low painted blocks, markets.",
        "right",
        {"arterial_width_m": 17.0, "local_width_m": 8.0},
        {},
        {
            "built_probability_core": 0.7,
            "built_probability_edge": 0.5,
            "front_setback_m": 4.0,
            "height_core_m": (5.0, 12.0),
            "height_edge_m": (3.5, 8.0),
        },
    ),
    (
        "cebu",
        "manila_quezon",
        "Cebu City (FRK-151): narrow streets, shopfronts to the pavement, wires, tricycles.",
        "right",
        {"arterial_width_m": 16.0, "local_width_m": 7.0, "local_spacing_m": 90.0},
        {"frontage_m": (6.0, 12.0)},
        {
            "built_probability_core": 0.9,
            "built_probability_edge": 0.75,
            "front_setback_m": 2.5,
            "side_setback_m": 0.3,
            "height_core_m": (8.0, 18.0),
            "height_edge_m": (5.0, 12.0),
        },
    ),
    (
        "dar_es_salaam",
        "nairobi_centre",
        "Dar es Salaam (FRK-151): mid-rise arcaded blocks, palms, pale sandy ground.",
        "left",
        {"arterial_width_m": 17.0, "local_width_m": 8.0},
        {},
        {
            "built_probability_core": 0.9,
            "built_probability_edge": 0.7,
            "height_core_m": (18.0, 40.0),
            "height_edge_m": (6.0, 18.0),
        },
    ),
    (
        "jakarta",
        "manila_quezon",
        "Jakarta (FRK-151): dense low blocks, motorbike streets, bundled wires, big trees.",
        "left",
        {"arterial_width_m": 19.0, "local_width_m": 8.0},
        {"frontage_m": (8.0, 16.0)},
        {
            "built_probability_core": 0.9,
            "built_probability_edge": 0.75,
            "front_setback_m": 4.0,
            "height_core_m": (8.0, 22.0),
            "height_edge_m": (4.0, 12.0),
        },
    ),
    (
        "kampala",
        "nairobi_centre",
        "Kampala (FRK-151): red earth verges, mid-rise blocks, boda-boda motorbikes.",
        "left",
        {"arterial_width_m": 16.0, "local_width_m": 8.0},
        {},
        {
            "built_probability_core": 0.8,
            "built_probability_edge": 0.6,
            "front_setback_m": 4.0,
            "height_core_m": (12.0, 30.0),
            "height_edge_m": (6.0, 16.0),
        },
    ),
    (
        "mandalay",
        "nairobi_centre",
        "Mandalay (FRK-151): wide dusty boulevards, motorbikes, mid-rise blocks.",
        "right",
        {"arterial_width_m": 22.0, "local_width_m": 9.0},
        {},
        {
            "built_probability_core": 0.85,
            "built_probability_edge": 0.6,
            "front_setback_m": 5.0,
            "height_core_m": (12.0, 28.0),
            "height_edge_m": (5.0, 12.0),
        },
    ),
)
for _args in _CITY_VARIANTS:
    BIOMES[_args[0]] = _city(*_args)


def names() -> list[str]:
    return sorted(BIOMES)


def _coerce(path: str, current: Any, value: Any) -> Any:
    """``value`` as the type of ``current``, or a BiomeError naming the key."""
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise BiomeError(f"{path} must be true or false, got {value!r}")
        return value
    if isinstance(current, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BiomeError(f"{path} must be a number, got {value!r}")
        return float(value) if isinstance(current, float) else int(value)
    if isinstance(current, tuple):
        if not isinstance(value, (list, tuple)) or len(value) != len(current):
            raise BiomeError(f"{path} must be a list of {len(current)} numbers, got {value!r}")
        pairs = zip(current, value, strict=True)
        return tuple(_coerce(f"{path}[{i}]", c, v) for i, (c, v) in enumerate(pairs))
    if isinstance(current, str):
        if not isinstance(value, str):
            raise BiomeError(f"{path} must be text, got {value!r}")
        return value
    raise BiomeError(f"{path} cannot be overridden")


def _apply(obj: Any, overrides: dict[str, Any], path: str = "") -> Any:
    fields = {f.name for f in dataclasses.fields(obj)}
    changes: dict[str, Any] = {}
    for key, value in overrides.items():
        where = f"{path}{key}"
        if key not in fields or (not path and key == "biome"):
            allowed = sorted(fields - {"biome"})
            raise BiomeError(f"unknown biome setting {where!r}; allowed: {allowed}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise BiomeError(f"{where} must be an object of settings")
            changes[key] = _apply(current, value, f"{where}.")
        else:
            changes[key] = _coerce(where, current, value)
    return dataclasses.replace(obj, **changes)


def resolve(name: str, overrides: dict[str, Any] | None = None) -> ProceduralConfig:
    """The config for biome ``name`` with ``overrides`` applied on top."""
    if name not in BIOMES:
        raise BiomeError(f"unknown biome {name!r}; choose from {', '.join(names())}")
    config = BIOMES[name].config
    return _apply(config, overrides) if overrides else config
