"""Call layer of the scenario generator (module 4): expected demand of every scenario and stage year, and calls sampled
from it on demand.

Three planning classes replace the eleven FY2025 call groups (CALL_CLASS_OF_GROUP): structure_fire (multi-unit),
other_fire (first-due coverage) and ems_other (high-frequency load). For a scenario row, a stage year t and a block b:
  other_fire  = base_b x w_b(t) + new_residents_b(t) x r_other
  ems_other   = (base_b x w_b(t) + new_residents_b(t) x r_ems x new_housing_call_rate_ratio) x gamma(t),
                gamma(t) = 1 + (medical_rate_factor - 1) x (t - 2025) / 20
  structure_fire = stock_b + dwellings_new_b(t) x new_housing_fire_rate_ratio x r_dwelling
base_b counts the FY2025 templates of the class located in the block; w_b(t) is the block's residents in existing
housing over its 2025 residents (the county ratio below 30 residents); new_residents_b = dwellings_new_b / the row's
dwellings per added resident; r_other and r_ems are FY2025 calls per county resident; stock_b is the building-fire
intensity of the block's buildings (single stock rate per building group x tract factor, fire_rates) levelled so the
county's 2025 total is the 385 FY2025 structure fires; r_dwelling is that intensity per existing dwelling. The 27
templates outside every county block form the tract "outside_county_blocks" (2025 count x the county ratio x gamma).
Expected on-scene unit-hours are expected calls x the class's mean on-scene unit-hours per FY2025 template
(template_onscene.parquet, exported once from the dispatch simulator).
Outputs in research_v3/data/scenarios_v4: demand_rates.parquet (scenario x stage year x tract x side x class),
diurnal_profiles.parquet (class x hour), block_demand_weights.parquet (block x class, the 2025 weights), and one year of
sampled calls for ref_med_trend 2025 and ref_high_west 2045. sample_calls(scenario_id, stage_year, n_days, seed) draws calls
as a non-homogeneous Poisson process from the same rates: the same arguments give the same table.
Run from research_v3/code with: python -m scenarios.call_generator
"""
from __future__ import annotations

import functools
import json
import zlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from scenarios import call_rates as cr
from scenarios import fire_rates as fr
from scenarios import landing

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = landing.PROJECT_ROOT                                   # [DESIGN]
DATA_DIR = PROJECT_ROOT / "research_v3" / "data"                      # [DESIGN]
V4_DIR = landing.V4_DIR                                               # [DESIGN] every input of this module from the
                                                                      # reworked layers and every output
UNITS_CSV = DATA_DIR / "units.csv"                                    # [SOURCE] W1 unit table: category of every unit
BLOCKS_2020_GPKG = landing.BLOCKS_2020_GPKG                           # [SOURCE] 2020 blocks
ADDRESS_POINTS_CSV = PROJECT_ROOT / "data" / "raw" / "alachua_parcels" / "address_points.csv"  # [SOURCE] county E911 address points
ADDRESS_POINT_COLUMNS = ["PARCEL", "Xlongitude", "Ylatitude"]   # [DESIGN] coordinates and parcel only; no address text is read
FIRE_RATES_CSV = V4_DIR / "fire_rates.csv"                            # [SOURCE] fire_rates.py: rate per group and class
FIRE_TRACT_FACTORS_CSV = V4_DIR / "fire_tract_factors.csv"            # [SOURCE] fire_rates.py: factor per tract
URBAN_STATE_PARQUET = V4_DIR / "urban_state.parquet"                  # [SOURCE] population_housing.py
SCENARIO_PARAMS_PARQUET = V4_DIR / "scenario_params.parquet"          # [SOURCE] scenario_table.py
TEMPLATE_REQUIREMENTS_PARQUET = V4_DIR / "template_requirements.parquet"   # [SOURCE] exported once from the simulator
TEMPLATE_ONSCENE_PARQUET = V4_DIR / "template_onscene.parquet"        # [SOURCE] exported once from the simulator
DEMAND_RATES_PARQUET = V4_DIR / "demand_rates.parquet"                # [DESIGN] output A
DIURNAL_PROFILES_PARQUET = V4_DIR / "diurnal_profiles.parquet"        # [DESIGN] output A
BLOCK_DEMAND_WEIGHTS_PARQUET = V4_DIR / "block_demand_weights.parquet"   # [DESIGN] output A
SAMPLE_CALLS_FILE = V4_DIR / "sample_calls_{scenario}_{year}.parquet"  # [DESIGN] one year of sampled calls
SAMPLE_STATES = [("ref_med_trend", 2025), ("ref_high_west", 2045)]   # [SOURCE] work plan D2: the two reference states
                                             # with one exported year (the 2025 baseline and ref_high_west 2045)

# --- Classes -------------------------------------------------------------------------------------
STRUCTURE_FIRE, OTHER_FIRE, EMS_OTHER = "structure_fire", "other_fire", "ems_other"   # [DESIGN] planning classes
CALL_CLASSES = [STRUCTURE_FIRE, OTHER_FIRE, EMS_OTHER]                 # [DESIGN]
CALL_CLASS_OF_GROUP = {                                                # [DESIGN] the 11 FY2025 call groups -> 3 classes
    "structure fire": STRUCTURE_FIRE,
    "alarms": OTHER_FIRE, "outside and brush fires": OTHER_FIRE, "vehicle fires": OTHER_FIRE,
    "gas, fuel, hazmat, odor, smoke": OTHER_FIRE, "structure-fire code, not a structure fire": OTHER_FIRE,
    "medical": EMS_OTHER, "vehicle accidents": EMS_OTHER, "citizen assist": EMS_OTHER,
    "other fire-service codes": EMS_OTHER, "no protocol code": EMS_OTHER}
OUTSIDE_TRACT = "outside_county_blocks"                               # [DESIGN] tract id of templates outside every block
NOT_FIRE_BASED_CATEGORIES = ["transport_ambulance", "community_health", "unknown"]  # [DESIGN] these units occupy no fire vehicle
TRACT_ID_LENGTH = 11                                                  # [STANDARD] digits of a tract GEOID
GEOGRAPHIC_CRS = "EPSG:4326"                                          # [STANDARD]

# --- Rates -----------------------------------------------------------------------------------------
BASE_YEAR = 2025                                  # [SOURCE] the recorded year (fiscal year 2025)
STAGE_YEARS = [2025, 2030, 2035, 2040, 2045]      # [SOURCE] population_housing stage years
COUNTY_RESIDENTS_2025 = cr.COUNTY_RESIDENTS_2025  # [SOURCE] official estimate, 298,485
DAYS_PER_YEAR = 365                               # [SOURCE] fiscal year 2025 has 365 days
HOURS_PER_DAY = 24                                # [STANDARD]
SECONDS_PER_HOUR = 3_600                          # [STANDARD]
MEDICAL_TREND_SPAN_YEARS = 20                     # [DESIGN] medical_rate_factor is reached after 20 years (2045)
MIN_BLOCK_RESIDENTS = 30                          # [DESIGN] blocks with fewer 2025 residents follow the county ratio
STRUCTURE_FIRES_2025 = 385                        # [SOURCE] FY2025 structure fires (assembly_per_fire.csv rows): the
                                                  # county's 2025 level of structure_fire
FIRE_OUTCOME = "building fires"                   # [SOURCE] outcome definition of fire_rates.csv used for structure fires
NON_RESIDENTIAL_UNITS = 1                         # [SOURCE] fire_rates exposure of a non-residential building
TEMPLATE_PEAK_TO_TROUGH_RATIO = 3.1126            # [SOURCE] busiest over quietest hour of the FY2025 templates
TEMPLATE_DAILY_DISPERSION = 1.5058                # [SOURCE] variance / mean of the 365 daily counts of the FY2025 templates
                                                  # (sample variance); frozen (work plan D12), checked at load
DISPERSION_CHECK_TOLERANCE = 5e-5                 # [DESIGN] the templates must reproduce the frozen value within this
POINT_SAMPLE_ROUNDS = 10_000                      # [DESIGN] rejection rounds before a random point in a block gives up
STUDY_PERIOD_START = cr.STUDY_PERIOD_START        # [SOURCE] 1 October 2024, the first day of sampled calendars
VERBOSE = True                                    # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Inputs
# =============================================================================================
def show(label: str, table: pd.DataFrame, rows: int = 5) -> None:
    """Print a table's name, shape and first rows (verbose log of inputs and outputs).

    Used after every read and every built table.
    Input: label (str), table (DataFrame), rows (int). Output: None; prints e.g. "[templates] shape (42856, 12)" + head.
    """
    cr.show(label, table, rows)

def locate_in_blocks(longitude: pd.Series, latitude: pd.Series, blocks: gpd.GeoDataFrame) -> pd.Series:
    """2020 block that contains each point (missing when the point lies in no block, e.g. outside the county).

    Used for templates and for the side of blocks.
    Input: longitude, latitude (Series of degrees, same index, n values), blocks (read_blocks).
    Output: Series of n block ids (str or <NA>), same index.
    """
    points = gpd.GeoDataFrame(index=longitude.index, geometry=gpd.points_from_xy(longitude, latitude), crs=GEOGRAPHIC_CRS)
    joined = gpd.sjoin(points, blocks[["geometry"]].reset_index(), how="left", predicate="within")
    return joined[~joined.index.duplicated(keep="first")]["census_block"].reindex(longitude.index)

def build_templates(blocks: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The FY2025 templates: located incidents with at least one fire-based unit, with group, side, block and time.

    Used by load_generator_inputs. Call groups follow call_rates part 3; the 385 structure fires carry their line.
    Input: blocks (read_blocks); reads unit_responses.parquet, units.csv, assembly_per_fire.csv via call_rates.
    Output: (templates, left_out, located_incidents).
            templates: one row per template (42,856): template_incident_id, call_received_at, seconds_of_day (0-86,399),
            hour, longitude, latitude, call_group, protocol (the record's protocol code, "" without), side ("GFR" /
            "ACFR", the record's jurisdiction), census_block, census_tract.
            left_out: one row per call group: incidents, no_fire_based_unit, no_location, templates.
            located_incidents: every located incident (55,036) with side and census_block, for the side checks.
    """
    unit_rows, incidents = cr.read_fy2025_records()
    assembly = cr.read_assembly_per_fire()
    grouped = cr.assign_call_groups(incidents, set(assembly["incident_id"]))
    units = pd.read_csv(UNITS_CSV)
    show("read units", units[["unit_id", "unit_type", "category", "agency"]])
    category = unit_rows["unit_id"].map(units.set_index("unit_id")["category"])
    fire_based_ids = set(unit_rows.loc[~category.isin(NOT_FIRE_BASED_CATEGORIES), "incident_id"])
    grouped["fire_based"] = grouped["incident_id"].isin(fire_based_ids)
    grouped["located"] = grouped["incident_lon"].notna() & grouped["incident_lat"].notna()
    left_out = grouped.groupby("call_group").agg(incidents=("incident_id", "size"),
                                                 no_fire_based_unit=("fire_based", lambda s: int((~s).sum())),
                                                 templates=("fire_based", "size"))
    left_out["no_location"] = grouped[grouped["fire_based"]].groupby("call_group")["located"].apply(lambda s: int((~s).sum()))
    left_out["templates"] = grouped[grouped["fire_based"] & grouped["located"]].groupby("call_group").size()
    left_out = left_out.fillna(0).astype(int).reset_index()[["call_group", "incidents", "no_fire_based_unit",
                                                             "no_location", "templates"]]
    located = grouped[grouped["located"]].copy()
    located["census_block"] = locate_in_blocks(located["incident_lon"], located["incident_lat"], blocks)
    located["side"] = located["jurisdiction"].astype(str)
    chosen = located[located["fire_based"]].merge(assembly[["incident_id", "line"]], on="incident_id", how="left")
    received = chosen["call_received_at"]
    templates = pd.DataFrame({
        "template_incident_id": chosen["incident_id"].astype(str), "call_received_at": received,
        "seconds_of_day": (received - received.dt.normalize()).dt.total_seconds().astype(int),
        "hour": received.dt.hour, "longitude": chosen["incident_lon"], "latitude": chosen["incident_lat"],
        "call_group": chosen["call_group"], "protocol": chosen["protocol"].fillna("").astype(str), "side": chosen["side"],
        "census_block": chosen["census_block"], "census_tract": chosen["census_block"].str[:TRACT_ID_LENGTH]})
    print(f"  templates: {len(templates)}; outside every block: {int(templates['census_block'].isna().sum())}")
    return templates, left_out, located[["incident_id", "side", "census_block", "hour"]]

def read_buildings() -> pd.DataFrame:
    """Buildings with a fire rate: the exposure groups of fire_rates.read_housing_stock with their units.

    Used by load_generator_inputs.
    Input: housing_stock.parquet via fire_rates.read_housing_stock (108,929 parcels).
    Output: DataFrame, one row per building parcel standing in 2025 (house, mobile_home, multi_family,
            non_residential_building; a recorded year built after 2025 is left out):
            parcel_id, longitude, latitude, census_block, census_tract, rate_group, known_year_built (Int64 or <NA>),
            units (dwelling units, or 1 for a non-residential building). A dwelling parcel without a dwelling count
            raises ValueError.
    """
    stock = fr.read_housing_stock(verbose=False)
    show("read housing stock (fire_rates groups)", stock[["parcel_id", "census_block", "rate_group", "dwelling_units",
                                                          "known_year_built"]])
    built_later = (stock["known_year_built"] > BASE_YEAR).fillna(False).to_numpy(dtype=bool)   # not standing in 2025
    buildings = stock[stock["rate_group"].isin(fr.EXPOSURE_GROUPS).to_numpy() & ~built_later].copy()
    dwelling = buildings["rate_group"] != fr.NON_RESIDENTIAL_GROUP
    missing = dwelling & buildings["dwelling_units"].isna()
    if missing.any():
        raise ValueError(f"dwelling parcels without a dwelling count: {buildings.loc[missing, 'parcel_id'].head(5).tolist()}")
    buildings["units"] = np.where(dwelling, buildings["dwelling_units"].astype(float), NON_RESIDENTIAL_UNITS)
    return buildings[["parcel_id", "longitude", "latitude", "census_block", "census_tract", "rate_group",
                      "known_year_built", "units"]].reset_index(drop=True)

def read_address_points(buildings: pd.DataFrame, blocks: gpd.GeoDataFrame) -> dict:
    """The county address points of every building parcel that lie in the building's block, as index ranges into
    coordinate arrays.

    Parcel ids are matched as in build_building_fires.py and the housing stock (text, stripped). Only PARCEL and the two
    coordinates are read. A point outside the building's block (a parcel that straddles blocks) is dropped, so a fire
    placed at a point keeps the block, tract and side of its building; a building without a point keeps its centroid,
    which lies in its block.
    Used by load_generator_inputs; calls_of_day places a call drawn on a parcel at one of its points.
    Input: ADDRESS_POINTS_CSV (153,636 active points), buildings (read_buildings), blocks (read_blocks).
    Output: dict address_start, address_count (int arrays aligned with buildings; count 0 = no point, the call keeps the
            centroid), address_lon, address_lat (float arrays of the points, grouped by building).
    """
    points = pd.read_csv(ADDRESS_POINTS_CSV, usecols=ADDRESS_POINT_COLUMNS, dtype={"PARCEL": str})
    show("read address points (parcel and coordinates only)", points)
    points["parcel_id"] = points["PARCEL"].fillna("").astype(str).str.strip()
    points = points[points["parcel_id"] != ""]
    position = pd.Series(np.arange(len(buildings)), index=buildings["parcel_id"].to_numpy())
    points = points[points["parcel_id"].isin(position.index)].assign(building=lambda frame: position.reindex(frame["parcel_id"]).to_numpy())
    located = locate_in_blocks(points["Xlongitude"], points["Ylatitude"], blocks).astype(object).fillna("").to_numpy()
    in_block = located == buildings["census_block"].to_numpy()[points["building"].to_numpy()]
    print(f"  address points outside their building's block (dropped): {int((~in_block).sum())} of {len(points)}")
    points = points[in_block]
    points = points.sort_values(["building", "Xlongitude", "Ylatitude"], kind="stable")
    count = np.bincount(points["building"].to_numpy(), minlength=len(buildings))
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    print(f"  building parcels with at least one address point: {int((count > 0).sum())} of {len(buildings)} "
          f"({(count > 0).mean():.1%}); points on building parcels: {len(points)}")
    return {"address_start": start, "address_count": count, "address_lon": points["Xlongitude"].to_numpy(),
            "address_lat": points["Ylatitude"].to_numpy()}

def hour_weights(template_hour_counts: np.ndarray, template_hours: np.ndarray, peak_to_trough_ratio: float,
                 reference_ratio: float = TEMPLATE_PEAK_TO_TROUGH_RATIO) -> tuple[np.ndarray, float]:
    """Hour weight of each template: the templates' own hourly profile raised to a power, averaging 1 over the templates.

    The power is ln(target / real value) / ln(measured template ratio). The real value is the measured ratio (3.1126),
    so the power is 0 and every weight 1 at the real value, and the re-weighted profile's busiest-over-quietest ratio
    equals the target.
    Input: template_hour_counts (24 counts), template_hours (n ints 0-23), peak_to_trough_ratio (e.g. 4.0),
           reference_ratio (the parameter value at which the power is 0, the real value).
    Output: (weights, power). weights: n floats with mean 1; power: float (0.0 at the real value).
    """
    profile = template_hour_counts / template_hour_counts.mean()
    measured_ratio = profile.max() / profile.min()
    power = np.log(peak_to_trough_ratio / reference_ratio) / np.log(measured_ratio)
    weights = profile[template_hours] ** power
    return weights / weights.mean(), float(power)

def random_points_in_blocks(block_positions: np.ndarray, geometries: np.ndarray, bounds: np.ndarray,
                            rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One uniform random point inside the polygon of each listed block (rejection sampling in the block's bounds).

    Used for calls from new housing and fires in new dwellings.
    Input: block_positions (n positions into geometries, blocks may repeat), geometries (array of block polygons),
           bounds (array of (minx, miny, maxx, maxy) per block), rng (the day's stream).
    Output: (longitude, latitude), two arrays of n degrees in the order of block_positions.
    """
    longitude, latitude = np.empty(len(block_positions)), np.empty(len(block_positions))
    pending = np.arange(len(block_positions))
    for _ in range(POINT_SAMPLE_ROUNDS):
        if pending.size == 0:
            return longitude, latitude
        box = bounds[block_positions[pending]]
        x, y = rng.uniform(box[:, 0], box[:, 2]), rng.uniform(box[:, 1], box[:, 3])
        inside = shapely.contains_xy(geometries[block_positions[pending]], x, y)
        longitude[pending[inside]], latitude[pending[inside]] = x[inside], y[inside]
        pending = pending[~inside]
    raise ValueError(f"no point found inside {pending.size} block polygons after {POINT_SAMPLE_ROUNDS} rounds")

def draw_with_cdf(cumulative: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """Draw positions with probability proportional to the weights whose running sum is given (with replacement).

    Used for every weighted draw of the generator. Input: cumulative (running sum of n weights), size (int), rng.
    Output: array of size positions 0..n-1.
    """
    return np.minimum(np.searchsorted(cumulative, rng.random(size) * cumulative[-1], side="right"), len(cumulative) - 1)


def read_blocks(side_2025: pd.Series) -> gpd.GeoDataFrame:
    """2020 census blocks with tract and side_2025 (from the population-and-housing layer), geometry in degrees.

    Used for the block of every template and building and for random points in blocks.
    Input:  side_2025 (Series indexed by census_block, "GFR" / "ACFR", every 2020 block).
    Output: GeoDataFrame indexed by census_block: census_tract, side, geometry (EPSG:4326).
    """
    blocks = gpd.read_file(BLOCKS_2020_GPKG)[["GEOID", "geometry"]].to_crs(GEOGRAPHIC_CRS)
    blocks = blocks.rename(columns={"GEOID": "census_block"}).set_index("census_block")
    blocks["census_tract"] = blocks.index.str[:TRACT_ID_LENGTH]
    blocks["side"] = side_2025.reindex(blocks.index)
    if blocks["side"].isna().any():
        raise ValueError(f"blocks without side_2025: {blocks.index[blocks['side'].isna()][:5].tolist()}")
    show("read 2020 blocks (with side_2025)", blocks.drop(columns="geometry").reset_index())
    return blocks


def stock_fire_intensity(buildings: pd.DataFrame, verbose: bool = VERBOSE) -> tuple[np.ndarray, float]:
    """Yearly structure fires of every existing building at the 2025 level, and the level per existing dwelling.

    intensity = units x single stock rate of the building's group x its tract's factor, scaled so the county total is
    STRUCTURE_FIRES_2025; r_dwelling = the scaled intensity of the dwelling groups over their dwelling units.
    Input:  buildings (read_buildings).
    Output: (intensity per building, n floats summing to 385), r_dwelling (fires per dwelling and year, e.g. 0.002461).
    """
    rates = pd.read_csv(FIRE_RATES_CSV)
    single = rates[(rates["reading"] == fr.SINGLE_STOCK_READING) & (rates["outcome_definition"] == FIRE_OUTCOME)]
    rate = buildings["rate_group"].map(single.set_index("rate_group")["rate_per_1000"] / fr.RATE_PER_EXPOSURE)
    factors = pd.read_csv(FIRE_TRACT_FACTORS_CSV, dtype={"census_tract": str})
    factors = factors[(factors["reading"] == fr.SINGLE_STOCK_READING) & (factors["outcome_definition"] == FIRE_OUTCOME)]
    factor = buildings["census_tract"].map(factors.set_index("census_tract")["factor"]).fillna(1.0)
    if rate.isna().any():
        raise ValueError(f"building groups without a single stock rate: {sorted(buildings.loc[rate.isna(), 'rate_group'].unique())}")
    raw = buildings["units"].to_numpy() * rate.to_numpy() * factor.to_numpy()
    intensity = raw * STRUCTURE_FIRES_2025 / raw.sum()
    dwelling = (buildings["rate_group"] != fr.NON_RESIDENTIAL_GROUP).to_numpy()
    r_dwelling = float(intensity[dwelling].sum() / buildings.loc[dwelling, "units"].sum())
    if verbose:
        print(f"  structure fires: stock level {STRUCTURE_FIRES_2025} a year over {len(buildings):,} buildings; "
              f"per existing dwelling {r_dwelling:.6f} a year; tract factors set to 1: {int(factor.isna().sum())}")
    return intensity, r_dwelling


@functools.lru_cache(maxsize=1)
def load_demand_inputs() -> dict:
    """Everything the rates and the sampler need that does not depend on the scenario, read once.

    Input:  none (reads the record, the blocks, the housing stock, the fire tables, the static template tables and the
            2025 rows of urban_state for side_2025).
    Output: dict with blocks, templates (with call_class, block position, unit-hours, requirement and on-scene JSON),
            buildings (with stock intensity), address points, r_dwelling, base counts per block x class, outside counts,
            per-resident rates, class unit-hours, hour shares per class.
    """
    first = pd.read_parquet(URBAN_STATE_PARQUET, columns=["scenario_id", "census_block", "side_2025", "residents"],
                            filters=[("stage_year", "=", BASE_YEAR)])
    first = first[first["scenario_id"] == first["scenario_id"].iloc[0]].astype({"census_block": str, "side_2025": str})
    blocks = read_blocks(first.set_index("census_block")["side_2025"])
    templates, _, _ = build_templates(blocks)
    daily = np.bincount((templates["call_received_at"].dt.normalize() - pd.Timestamp(STUDY_PERIOD_START)).dt.days,
                        minlength=DAYS_PER_YEAR)
    if abs(daily.var(ddof=1) / daily.mean() - TEMPLATE_DAILY_DISPERSION) > DISPERSION_CHECK_TOLERANCE:
        raise ValueError(f"templates' daily dispersion {daily.var(ddof=1) / daily.mean():.4f} != {TEMPLATE_DAILY_DISPERSION}")
    templates["call_class"] = templates["call_group"].map(CALL_CLASS_OF_GROUP)
    if templates["call_class"].isna().any():
        raise ValueError(f"call groups without a class: {sorted(templates.loc[templates['call_class'].isna(), 'call_group'].unique())}")
    templates["block_position"] = pd.Index(blocks.index).get_indexer(templates["census_block"].fillna(""))
    onscene = pd.read_parquet(TEMPLATE_ONSCENE_PARQUET)
    requirements = pd.read_parquet(TEMPLATE_REQUIREMENTS_PARQUET)
    templates["onscene_unit_hours"] = templates["template_incident_id"].map(
        onscene.groupby("template_incident_id")["on_scene_seconds"].sum() / SECONDS_PER_HOUR).fillna(0.0)
    templates["required_units_json"] = templates["template_incident_id"].map(
        requirements.sort_values(["template_incident_id", "slot"]).groupby("template_incident_id")["request_pool"].agg(
            lambda pools: json.dumps(list(pools)))).fillna("[]")
    templates["onscene_times_json"] = templates["template_incident_id"].map(
        onscene.groupby("template_incident_id")["on_scene_seconds"].agg(lambda seconds: json.dumps([round(v, 1) for v in seconds]))).fillna("[]")
    buildings = read_buildings()
    buildings["block_position"] = pd.Index(blocks.index).get_indexer(buildings["census_block"])
    intensity, r_dwelling = stock_fire_intensity(buildings)
    buildings["stock_intensity"] = intensity
    inside = templates["block_position"] >= 0
    base = {call_class: np.bincount(templates.loc[inside & (templates["call_class"] == call_class), "block_position"],
                                    minlength=len(blocks)).astype(float) for call_class in [OTHER_FIRE, EMS_OTHER]}
    stock = np.bincount(buildings["block_position"], weights=intensity, minlength=len(blocks))
    outside = templates[~inside & (templates["call_class"] != STRUCTURE_FIRE)].groupby(["call_class", "side"]).size()
    per_resident = {call_class: float((templates["call_class"] == call_class).sum()) / COUNTY_RESIDENTS_2025
                    for call_class in [OTHER_FIRE, EMS_OTHER]}
    unit_hours = templates.groupby("call_class")["onscene_unit_hours"].mean().to_dict()
    hours = {call_class: np.bincount(templates.loc[templates["call_class"] == call_class, "hour"], minlength=HOURS_PER_DAY)
             for call_class in CALL_CLASSES}
    residents_2025 = first.set_index("census_block")["residents"].reindex(blocks.index).to_numpy(dtype=float)
    inputs = {"blocks": blocks, "templates": templates, "buildings": buildings, "r_dwelling": r_dwelling,
              "base": base, "stock": stock, "outside": outside, "per_resident": per_resident, "unit_hours": unit_hours,
              "hour_counts": hours, "residents_2025": residents_2025,
              "geometries": blocks.geometry.to_numpy(), "bounds": shapely.bounds(blocks.geometry.to_numpy()),
              **read_address_points(buildings, blocks)}
    print(f"  templates by class: {templates['call_class'].value_counts().to_dict()}; outside every block "
          f"{int((~inside).sum())}; per-resident rates {({k: round(v, 5) for k, v in per_resident.items()})}; mean on-scene "
          f"unit-hours {({k: round(v, 3) for k, v in unit_hours.items()})}")
    return inputs


# =============================================================================================
# Rates
# =============================================================================================
def medical_trend(medical_rate_factor: float, stage_year: int) -> float:
    """gamma(t) of ems_other: 1 + (factor - 1) x (stage year - 2025) / 20.

    Input: medical_rate_factor (e.g. 1.6), stage_year (e.g. 2035). Output: float, e.g. 1.3.
    """
    return 1 + (medical_rate_factor - 1) * (stage_year - BASE_YEAR) / MEDICAL_TREND_SPAN_YEARS


def block_rates(row: pd.Series, state: pd.DataFrame, inputs: dict) -> dict:
    """Expected yearly calls of every block and class in one stage of one scenario, and the outside-county calls.

    Input:  row (one scenario of scenario_params.parquet), state (urban_state rows of that scenario and one stage year,
            every 2020 block), inputs (load_demand_inputs).
    Output: dict with "blocks" (DataFrame indexed like inputs["blocks"], one column per class: expected calls a year,
            plus new_residents) and "outside" (Series (call_class, side) -> expected calls a year).

    Example:
        >>> block_rates(params.iloc[0], state_2045, inputs)["blocks"].sum()
    """
    stage_year = int(state["stage_year"].iloc[0])
    aligned = state.set_index(state["census_block"].astype(str)).reindex(inputs["blocks"].index)
    if aligned[["residents", "dwellings_new"]].isna().any().any():
        raise ValueError(f"{row['scenario_id']} {stage_year}: urban_state lacks blocks")
    new_residents = aligned["dwellings_new"].to_numpy() / float(row["dwellings_per_added_resident"])
    existing = aligned["residents"].to_numpy() - new_residents
    residents_2025 = inputs["residents_2025"]
    county_ratio = float(existing.sum() / residents_2025.sum())
    ratio = np.where(residents_2025 >= MIN_BLOCK_RESIDENTS, existing / np.where(residents_2025 > 0, residents_2025, 1), county_ratio)
    gamma = medical_trend(float(row["medical_rate_factor"]), stage_year)
    rates = pd.DataFrame(index=inputs["blocks"].index)
    rates[OTHER_FIRE] = inputs["base"][OTHER_FIRE] * ratio + new_residents * inputs["per_resident"][OTHER_FIRE]
    rates[EMS_OTHER] = (inputs["base"][EMS_OTHER] * ratio + new_residents * inputs["per_resident"][EMS_OTHER]
                        * float(row["new_housing_call_rate_ratio"])) * gamma
    rates[STRUCTURE_FIRE] = inputs["stock"] + aligned["dwellings_new"].to_numpy() * float(row["new_housing_fire_rate_ratio"]) \
        * inputs["r_dwelling"]
    rates["new_residents"] = new_residents
    outside = inputs["outside"].astype(float) * county_ratio
    outside.loc[outside.index.get_level_values("call_class") == EMS_OTHER] *= gamma
    return {"blocks": rates, "outside": outside, "county_ratio": county_ratio, "gamma": gamma}


def demand_rows(row: pd.Series, state: pd.DataFrame, inputs: dict) -> pd.DataFrame:
    """demand_rates.parquet rows of one scenario and stage: expected calls and on-scene unit-hours by tract, side and
    class (every tract-side pair of the blocks, zeros kept), plus the outside-county rows.

    Input:  row, state, inputs (as block_rates).
    Output: DataFrame, columns scenario_id, stage_year, census_tract, side_2025, call_class, expected_annual_calls,
            expected_onscene_unit_hours.
    """
    stage_year = int(state["stage_year"].iloc[0])
    result = block_rates(row, state, inputs)
    blocks = inputs["blocks"]
    long = result["blocks"][CALL_CLASSES].assign(census_tract=blocks["census_tract"], side_2025=blocks["side"]).melt(
        id_vars=["census_tract", "side_2025"], var_name="call_class", value_name="expected_annual_calls")
    tracts = long.groupby(["census_tract", "side_2025", "call_class"], as_index=False)["expected_annual_calls"].sum()
    outside = result["outside"].rename("expected_annual_calls").reset_index().rename(columns={"side": "side_2025"})
    outside["census_tract"] = OUTSIDE_TRACT
    table = pd.concat([tracts, outside[tracts.columns]], ignore_index=True)
    table["expected_onscene_unit_hours"] = table["expected_annual_calls"] * table["call_class"].map(inputs["unit_hours"])
    table.insert(0, "stage_year", np.int16(stage_year))
    table.insert(0, "scenario_id", row["scenario_id"])
    return table


def diurnal_profiles(inputs: dict) -> pd.DataFrame:
    """diurnal_profiles.parquet: each class's share of calls in each hour of the day (FY2025 templates).

    Input: inputs (load_demand_inputs). Output: DataFrame, 72 rows, columns call_class, hour (0-23), hour_share
    (summing to 1 per class).
    """
    rows = [{"call_class": call_class, "hour": hour, "hour_share": count / counts.sum()}
            for call_class, counts in inputs["hour_counts"].items() for hour, count in enumerate(counts)]
    return pd.DataFrame(rows)


def block_demand_weights(inputs: dict) -> pd.DataFrame:
    """block_demand_weights.parquet: the 2025 expected calls of every block and class (the weights that map tract
    demand onto blocks and road nodes; new housing adds its own increments, urban_state.dwellings_new).

    Input: inputs (load_demand_inputs). Output: DataFrame, one row per block x class, columns census_block,
    census_tract, side_2025, call_class, expected_annual_calls_2025.
    """
    blocks = inputs["blocks"]
    frame = pd.DataFrame({OTHER_FIRE: inputs["base"][OTHER_FIRE], EMS_OTHER: inputs["base"][EMS_OTHER],
                          STRUCTURE_FIRE: inputs["stock"]}, index=blocks.index)
    frame = frame.assign(census_tract=blocks["census_tract"], side_2025=blocks["side"]).reset_index()
    return frame.melt(id_vars=["census_block", "census_tract", "side_2025"], var_name="call_class",
                      value_name="expected_annual_calls_2025")


# =============================================================================================
# Sampling on demand
# =============================================================================================
def scenario_stream(scenario_id: str, stage_year: int, seed: int) -> np.random.Generator:
    """The random stream of one scenario, stage and seed: numpy SeedSequence of (seed, stage year, CRC-32 of the id).

    Input: scenario_id (str), stage_year (int), seed (non-negative int). Output: numpy Generator; the same arguments
    always give the same stream, different ones differ.
    """
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stage_year), zlib.crc32(scenario_id.encode())]))


def class_hours(inputs: dict, call_class: str, peak_to_trough_ratio: float) -> np.ndarray:
    """Hour-of-day shares of a class for a scenario: the class's FY2025 hour counts times one weight per hour, taken from
    the county profile of all classes raised to the power that turns its busiest-over-quietest ratio (3.1126) into the
    scenario's (hour_weights; power 0, every weight 1, at the measured value). The ratio is a county measure, so every
    class takes the same hour weights; class totals are kept (the shares sum to 1).

    Input: inputs, call_class, peak_to_trough_ratio. Output: 24 shares summing to 1.
    """
    county = sum(inputs["hour_counts"].values()).astype(float)
    weights, _ = hour_weights(county, np.arange(HOURS_PER_DAY), peak_to_trough_ratio)
    shares = inputs["hour_counts"][call_class].astype(float) * weights
    return shares / shares.sum()


def sample_calls(scenario_id: str, stage_year: int, n_days: int, seed: int) -> pd.DataFrame:
    """Synthetic calls of one scenario and stage year on n_days consecutive calendar days from 1 October 2024, drawn as
    a non-homogeneous Poisson process from the scenario's block rates (the same rates as demand_rates.parquet).

    Each day's count of a class has mean expected yearly calls / 365: Poisson for structure_fire, negative binomial with
    variance TEMPLATE_DAILY_DISPERSION x mean for other_fire and ems_other (the FY2025 day-to-day spread, frozen); hours
    follow the class's profile (class_hours). Places: other_fire and ems_other calls of existing areas re-draw a FY2025 template of the
    class in the block (weight = the block's existing-housing ratio, x gamma for ems_other) at its recorded place; calls
    of new residents sit at a random point of their block with a template of the class drawn from the block's side;
    outside-county calls re-draw an outside template; structure fires burn a building (weight = stock intensity) at one
    of its address points, or a new dwelling at a random point of its block; their template is a structure fire of the
    block's side. The template gives protocol, required units and on-scene times.
    Input:  scenario_id (e.g. "ref_high_west"), stage_year (2025-2045), n_days (int >= 1), seed (non-negative int).
    Output: DataFrame, one row per call sorted by call_time: call_id, call_time, lon, lat, census_block, census_tract,
            side_2025, call_class, protocol, required_units_json, onscene_times_json, template_incident_id.

    Example:
        >>> calls = sample_calls("ref_high_west", 2045, 30, 7); calls["call_class"].value_counts()
    """
    inputs = load_demand_inputs()
    row = pd.read_parquet(SCENARIO_PARAMS_PARQUET).set_index("scenario_id").loc[scenario_id].copy()
    row["scenario_id"] = scenario_id
    state = pd.read_parquet(URBAN_STATE_PARQUET, filters=[("scenario_id", "=", scenario_id), ("stage_year", "=", stage_year)])
    result = block_rates(row, state, inputs)
    rng = scenario_stream(scenario_id, stage_year, seed)
    templates, blocks, buildings = inputs["templates"], inputs["blocks"], inputs["buildings"]
    rates = result["blocks"]
    pieces = []
    for call_class in CALL_CLASSES:
        sources, weights = [], []
        pool = templates[templates["call_class"] == call_class]
        if call_class == STRUCTURE_FIRE:
            sources += [("building", position) for position in range(len(buildings))]
            weights += list(buildings["stock_intensity"].to_numpy())
            new = rates[STRUCTURE_FIRE].to_numpy() - inputs["stock"]
            positions = np.flatnonzero(new > 0)
            sources += [("new_dwelling", position) for position in positions]
            weights += list(new[positions])
        else:
            inside = pool[pool["block_position"] >= 0]
            ratio = rates[call_class].to_numpy() - rates["new_residents"].to_numpy() * inputs["per_resident"][call_class] * (
                float(row["new_housing_call_rate_ratio"]) if call_class == EMS_OTHER else 1.0) * (result["gamma"] if call_class == EMS_OTHER else 1.0)
            base = inputs["base"][call_class]
            per_template = np.divide(ratio, base, out=np.zeros_like(ratio), where=base > 0)
            sources += [("template", position) for position in inside.index]
            weights += list(per_template[inside["block_position"].to_numpy()])
            increment = rates[call_class].to_numpy() - ratio
            positions = np.flatnonzero(increment > 0)
            sources += [("new_residents", position) for position in positions]
            weights += list(increment[positions])
            outside_pool = pool[pool["block_position"] < 0]
            for (outside_class, side), expected in result["outside"].items():
                if outside_class != call_class:
                    continue
                members = outside_pool[outside_pool["side"] == side]
                sources += [("template", position) for position in members.index]
                weights += [expected / len(members)] * len(members)
        weights = np.asarray(weights, dtype=float)
        daily_mean = weights.sum() / DAYS_PER_YEAR
        if call_class == STRUCTURE_FIRE:
            per_day = rng.poisson(daily_mean, size=n_days)
        else:
            success = 1 / TEMPLATE_DAILY_DISPERSION
            per_day = rng.negative_binomial(daily_mean * success / (1 - success), success, size=n_days)
        count = int(per_day.sum())
        if count == 0:
            continue
        picks = draw_with_cdf(np.cumsum(weights), count, rng)
        hours = rng.choice(HOURS_PER_DAY, size=count, p=class_hours(inputs, call_class, float(row["peak_to_trough_ratio"])))
        days = np.repeat(np.arange(n_days), per_day)
        seconds = hours * SECONDS_PER_HOUR + rng.integers(0, SECONDS_PER_HOUR, size=count)
        kinds = np.array([sources[pick][0] for pick in picks])
        where = np.array([sources[pick][1] for pick in picks])
        lon, lat = np.empty(count), np.empty(count)
        block_position = np.empty(count, dtype=int)
        template_index = np.empty(count, dtype=int)
        is_template = kinds == "template"
        template_index[is_template] = where[is_template]
        lon[is_template] = templates.loc[where[is_template], "longitude"].to_numpy()
        lat[is_template] = templates.loc[where[is_template], "latitude"].to_numpy()
        block_position[is_template] = templates.loc[where[is_template], "block_position"].to_numpy()
        is_building = kinds == "building"
        if is_building.any():
            chosen = where[is_building]
            plan = {**{key: inputs[key] for key in ["address_start", "address_count", "address_lon", "address_lat"]},
                    "building_lon": buildings["longitude"].to_numpy(), "building_lat": buildings["latitude"].to_numpy()}
            lon[is_building], lat[is_building] = place_on_parcels(plan, chosen, rng)
            block_position[is_building] = buildings["block_position"].to_numpy()[chosen]
        in_block = (kinds == "new_dwelling") | (kinds == "new_residents")
        if in_block.any():
            block_position[in_block] = where[in_block]
            lon[in_block], lat[in_block] = random_points_in_blocks(where[in_block], inputs["geometries"], inputs["bounds"], rng)
        drawn = ~is_template
        sides = np.where(block_position >= 0, blocks["side"].to_numpy()[np.maximum(block_position, 0)], "")
        for side in np.unique(sides[drawn]):
            members = pool[pool["side"] == side].index.to_numpy() if (pool["side"] == side).any() else pool.index.to_numpy()
            slots = np.flatnonzero(drawn & (sides == side))
            template_index[slots] = members[rng.integers(0, len(members), size=len(slots))]
        chosen_templates = templates.loc[template_index]
        inside_block = block_position >= 0
        census_block = np.where(inside_block, blocks.index.to_numpy()[np.maximum(block_position, 0)], OUTSIDE_TRACT)
        pieces.append(pd.DataFrame({
            "call_time": pd.Timestamp(STUDY_PERIOD_START) + pd.to_timedelta(days, unit="D") + pd.to_timedelta(seconds, unit="s"),
            "lon": lon, "lat": lat, "census_block": census_block,
            "census_tract": np.where(inside_block, pd.Series(census_block).str[:TRACT_ID_LENGTH].to_numpy(), OUTSIDE_TRACT),
            "side_2025": np.where(inside_block, sides, chosen_templates["side"].to_numpy()), "call_class": call_class,
            "protocol": chosen_templates["protocol"].to_numpy(), "required_units_json": chosen_templates["required_units_json"].to_numpy(),
            "onscene_times_json": chosen_templates["onscene_times_json"].to_numpy(),
            "template_incident_id": chosen_templates["template_incident_id"].to_numpy()}))
    calls = pd.concat(pieces, ignore_index=True).sort_values(["call_time", "call_class", "template_incident_id", "lon"], kind="stable")
    calls = calls.reset_index(drop=True)
    calls.insert(0, "call_id", [f"{scenario_id}-{stage_year}-{seed}-{number:06d}" for number in range(1, len(calls) + 1)])
    return calls


def place_on_parcels(plan: dict, building: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Location of fires drawn on building parcels: a uniformly chosen address point of the parcel, else its centroid.

    One uniform number is drawn per fire whatever the parcel's number of points, so the rest of the stream does not
    depend on the address points.
    Input: plan (address_start, address_count, address_lon, address_lat, building_lon, building_lat arrays), building
           (n building positions), rng. Output: (longitude, latitude), two arrays of n degrees.
    """
    uniform = rng.random(len(building))
    count = plan["address_count"][building]
    longitude, latitude = plan["building_lon"][building].copy(), plan["building_lat"][building].copy()
    has_point = count > 0
    point = plan["address_start"][building[has_point]] + np.floor(uniform[has_point] * count[has_point]).astype(int)
    longitude[has_point], latitude[has_point] = plan["address_lon"][point], plan["address_lat"][point]
    return longitude, latitude


# =============================================================================================
# Outputs
# =============================================================================================
def write_outputs(verbose: bool = VERBOSE) -> dict:
    """Build and write demand_rates.parquet (every scenario and stage), diurnal_profiles.parquet,
    block_demand_weights.parquet and one year of sampled calls for each of SAMPLE_STATES.

    Input:  verbose (bool).
    Output: dict of the written tables (the sampled years under "samples").
    """
    inputs = load_demand_inputs()
    params = pd.read_parquet(SCENARIO_PARAMS_PARQUET).set_index("scenario_id", drop=False)
    state = pd.read_parquet(URBAN_STATE_PARQUET, columns=["scenario_id", "stage_year", "census_block", "residents", "dwellings_new"])
    state["scenario_id"] = state["scenario_id"].astype(str)
    rows = [demand_rows(params.loc[scenario_id], frame, inputs)
            for (scenario_id, _), frame in state.groupby(["scenario_id", "stage_year"], sort=True)]
    rates = pd.concat(rows, ignore_index=True)
    for column in ["scenario_id", "census_tract", "side_2025", "call_class"]:
        rates[column] = rates[column].astype("category")
    tables = {"demand_rates": rates, "diurnal_profiles": diurnal_profiles(inputs), "block_demand_weights": block_demand_weights(inputs)}
    paths = {"demand_rates": DEMAND_RATES_PARQUET, "diurnal_profiles": DIURNAL_PROFILES_PARQUET,
             "block_demand_weights": BLOCK_DEMAND_WEIGHTS_PARQUET}
    for name, table in tables.items():
        table.to_parquet(paths[name], index=False, compression="zstd")
        show(f"wrote {paths[name].name}", table)
    samples = {}
    for scenario_id, year in SAMPLE_STATES:
        calls = sample_calls(scenario_id, year, DAYS_PER_YEAR, int(params.loc[scenario_id, "seed"]))
        path = Path(str(SAMPLE_CALLS_FILE).format(scenario=scenario_id, year=year))
        calls.to_parquet(path, index=False, compression="zstd")
        samples[(scenario_id, year)] = calls
        show(f"wrote {path.name}", calls)
    written = list(paths.values()) + [Path(str(SAMPLE_CALLS_FILE).format(scenario=s, year=y)) for s, y in samples]
    landing.update_provenance("call_generator", {"outputs": {path.name: landing.file_sha256(path) for path in written}}, verbose)
    return {**tables, "samples": samples}


if __name__ == "__main__":
    write_outputs()
