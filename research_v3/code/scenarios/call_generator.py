"""Call layer of the scenario generator: one scenario and one stage year -> a list of synthetic calls (with test V4).

The fire record places the fires that burn: working fires (structure fires where every unit stayed) come from building
fire rates of the stock. The dispatch record places every other call: all other calls, including structure fires with
units cancelled and structure-fire-code calls that were not structure fires, are re-draws of recorded calls.

A synthetic call is a recorded call of fiscal year 2025 (its template) moved to a new time and, for calls from new
housing and working fires, a new place. The template gives the simulator the units asked for, turnouts, on-scene times
and cancellations. Rules:
  A  templates: every located FY2025 incident that sent at least one fire-based unit, with its call group, side,
     2020 census block, line (structure fires) and time of day;
  B  every call except working fires: existing areas re-draw their own templates (weighted by residents in existing
     housing, a group weight and an hour weight; a block with fewer than 30 real residents, a block the population
     table does not hold and a template outside every block follow the county's ratio); residents of new housing bring
     calls at the county's per-resident rate of each group, placed at a random point of their block; the day's count is
     negative binomial (daily_count_dispersion acts on these calls only). Group weights:
     medical 1 + (medical_rate_factor - 1) x (stage year - 2025) / 20; structure fires with units cancelled (line 2)
     (1 - all_units_stay_share) / (1 - 0.174); every other group 1;
  C  working fires (line 1): every building has a yearly rate (fire_rates.py tables of "building fires": rate group,
     class under the reading, tract factor), new dwellings too; fires on land without a building are building fires'
     own share of the record (4.5%), scaled by residents, drawn at recorded places of working fires: 2.99 of the 66.99
     working fires a year at the real state; the level gives 385 a year at the real 2025 state, times
     all_units_stay_share x structure_fire_rate_factor (67 a year at the real values); the day's count is Poisson (no
     dispersion) and every working fire keeps its template's recorded time of day; a fire on a parcel sits at one of the
     parcel's county address points (the centroid when it has none); under the construction-era reading a dwelling
     built after 2025 keeps the scaled youngest-class rate for good, under ageing it moves to the 10-29 class at age 10;
  D  days: n calendar days of fiscal year 2025 spread over months and weekdays.
Random streams: every calendar day has its own SeedSequence of (seed, stage year, day), spawned into one stream for the
calls of B and one for the working fires (day_streams).
Guards: generate_calls raises when a scenario parameter is missing (no fallback to real values); a building or new
dwelling with exposure but no fitted rate raises; the remaining replacements (tract factor 1 where none is fitted, county
ratios for blocks without a state) are counted in the check "defaults used". Provenance: the inputs are cached by a
fingerprint of every file read, and saved years carry that fingerprint and the code hashes (parquet metadata and
generated_calls/provenance.json; verify_generated_file checks a file against the present generator).
Results of the old rule (all 604 structure-fire-code calls placed by the building model) and of the two adjustments tested
under it and not adopted are kept as records in call_generator_old_rule_records.csv and repeated in the validation table.
The checks at the real values (test V4, call level) go to research_v3/data/scenarios/call_generator_validation.csv.
Run this file with Python; the notebook research_v3/notebooks/W3_call_generator.ipynb imports its functions instead.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from scipy import stats

import call_rates as cr
import fire_rates as fr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # research_v3/code, for the simulator package simulator_link uses
import simulator_link as sl                                    # noqa: E402  side_of_locations: the simulator link's side rule

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]                    # [DESIGN] this file lives in research_v3/code/scenarios/
DATA_DIR = PROJECT_ROOT / "research_v3" / "data"                      # [DESIGN]
SCENARIO_DIR = DATA_DIR / "scenarios"                                 # [DESIGN] inputs of other scenario modules and our outputs
UNITS_CSV = DATA_DIR / "units.csv"                                    # [SOURCE] W1 unit table: category of every unit
BLOCKS_2020_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "census2020_blocks_alachua.gpkg"  # [SOURCE] 2020 blocks
FIRE_RATES_CSV = SCENARIO_DIR / "fire_rates.csv"                      # [SOURCE] fire_rates.py: rate per group and class
FIRE_TRACT_FACTORS_CSV = SCENARIO_DIR / "fire_tract_factors.csv"      # [SOURCE] fire_rates.py: factor per tract
SCENARIO_TABLE_CSV = SCENARIO_DIR / "scenario_table.csv"              # [SOURCE] one row per scenario (other agent)
SCENARIO_PARAMETERS_CSV = SCENARIO_DIR / "scenario_parameters.csv"    # [SOURCE] real values and ranges (other agent)
POPULATION_HOUSING_PARQUET = SCENARIO_DIR / "population_housing.parquet"   # [SOURCE] block state per scenario and stage (other agent)
BLOCK_ZONES_CSV = SCENARIO_DIR / "block_zones.csv"                     # [SOURCE] representative point of every 2020 block
ADDRESS_POINTS_CSV = PROJECT_ROOT / "data" / "raw" / "alachua_parcels" / "address_points.csv"  # [SOURCE] county E911 address points
ADDRESS_POINT_COLUMNS = ["PARCEL", "Xlongitude", "Ylatitude"]   # [DESIGN] coordinates and parcel only; no address text is read
OLD_RULE_RECORDS_CSV = SCENARIO_DIR / "call_generator_old_rule_records.csv"  # [SOURCE] frozen validation rows of the old rule
PROVENANCE_JSON = PROJECT_ROOT / "research_v3" / "data" / "scenarios" / "generated_calls" / "provenance.json"  # [DESIGN]
PROVENANCE_METADATA_KEY = b"call_generator_provenance"  # [DESIGN] parquet schema metadata key of a saved year
HASH_CHUNK_BYTES = 1 << 20                        # [DESIGN] read size when hashing files
GENERATED_CALLS_DIR = SCENARIO_DIR / "generated_calls"                # [DESIGN] the 20 generated real-2025 years
OUTPUT_FILES = {   # [DESIGN] output file -> what one row is
    "call_generator_templates.parquet": "one FY2025 incident used as a template (located, at least one fire-based unit)",
    "call_generator_left_out.csv": "one call group: FY2025 incidents, left out without a fire-based unit or a location, templates",
    "call_template_ranges_fy2025.csv": "one parameter x scope x slice: busiest/quietest hour ratio and daily variance-to-mean of the templates",
    "call_generator_days.csv": "one of the 28 sampled calendar days shared by every scenario and stage",
    "call_generator_validation.csv": "one test x method x metric of test V4 (call level)",
    "call_generator_scenario_check.csv": "one training scenario x stage year x call group: expected and generated calls on the 28 days",
    "call_expectations_real_medium.csv": "one real medium scenario x stage year: residents, new dwellings and expected calls a year by source",
    "call_placement_evidence.csv": "one side x set of calls (distance quantiles to the nearest suppression home) or one side x comparison (Mann-Whitney p)",
    "call_generator_old_rule_records.csv": "one validation row of the old rule (all 604 calls by the building model) or of a test made under it; frozen",
    "fire_dispatch_adjustment_test.csv": "old rule, frozen: one direction x method of the tested, not adopted tract adjustment",
    "call_placement_gap.csv": "old rule, frozen: one 2020 tract, ACFR side: calls and mean distance to the nearest suppression home",
    "fire_dispatch_mix_test.csv": "old rule, frozen: one direction x state x score of the tested, not adopted mix of building kinds",
    "fire_dispatch_mix_test_kinds.csv": "old rule, frozen: one direction x kind with the kind multiplier",
    "call_generator_files.csv": "one output file of call_generator.py",
}

# --- Scenario parameters at their real values ----------------------------------------------------
TEMPLATE_PEAK_TO_TROUGH_RATIO = 3.1126            # [SOURCE] measured on the 42,856 templates (busiest / quietest hour, FY2025); checked at load
TEMPLATE_DAILY_DISPERSION = 1.5058                # [SOURCE] measured on the templates (variance / mean of the 365 daily counts); checked at load
MEASURED_TOLERANCE = 5e-5                         # [DESIGN] the load check allows rounding in the fifth decimal
FIRE_OUTCOME = "building fires"                   # [SOURCE] outcome definition of fire_rates.csv used for working fires
NEW_HOUSING_RATIO_CSV = SCENARIO_DIR / "fire_new_housing_ratio.csv"     # [SOURCE] fire_rates.py: rate of age 0-9 over all dwellings
NEW_HOUSING_RATIO_SUBSET = "all dwellings"        # [SOURCE] row of that file used
REAL_PARAMETERS = {                               # [SOURCE] coordinator decisions of 24-25 Nov 2026; the real value of
                                                  # new_housing_fire_rate_ratio is measured at load (inputs["new_housing_ratio"])
    "medical_rate_factor": 1.00,                  # call_rates: no medical trend at the real value
    "peak_to_trough_ratio": TEMPLATE_PEAK_TO_TROUGH_RATIO,   # on the calls this layer generates; range 2.7-4.2
    "daily_count_dispersion": TEMPLATE_DAILY_DISPERSION,     # on the calls this layer generates; range 1.0-2.2
    "structure_fire_rate_factor": 1.00,
    "age_reading": "ageing",                      # both readings are real; "ageing" is the default here
    "all_units_stay_share": 0.174,                # call_rates parameter_ranges_fy2025.csv: 67 of 385 fires
    "scene_duration_factor": 1.00,
    "random_seed": 20261126,                      # [DESIGN]
}
READINGS = ["ageing", "construction era"]         # [SOURCE] fire_rates.CLASS_COLUMN

# --- A. Templates --------------------------------------------------------------------------------
NOT_FIRE_BASED_CATEGORIES = ["transport_ambulance", "community_health", "unknown"]  # [DESIGN] these units occupy no fire vehicle
GROUP_STRUCTURE_FIRE = cr.GROUP_STRUCTURE_FIRE    # [SOURCE] call_rates group of the 385 assembly fires
GROUP_NOT_STRUCTURE_FIRE = cr.FAMILY_GROUPS["F69"]  # [SOURCE] call_rates group "structure-fire code, not a structure fire"
STRUCTURE_FIRE_CODE_GROUPS = [GROUP_STRUCTURE_FIRE, GROUP_NOT_STRUCTURE_FIRE]  # [DESIGN] the 604 structure-fire-code calls
LINE_WORKING_FIRE = 1                             # [SOURCE] assembly_per_fire.csv line 1: every unit stayed (working fire)
LINE_UNITS_CANCELLED = 2                          # [SOURCE] assembly_per_fire.csv line 2: units cancelled
GROUP_MEDICAL = cr.GROUP_MEDICAL                  # [SOURCE]
SECONDS_PER_DAY = 86_400                          # [STANDARD]
SECONDS_PER_HOUR = 3_600                          # [STANDARD]
HOURS_PER_DAY = 24                                # [STANDARD]
METRIC_CRS = "EPSG:26917"                         # [STANDARD] NAD83 / UTM zone 17N, metres
METRES_PER_KM = 1000                              # [STANDARD]
GEOGRAPHIC_CRS = "EPSG:4326"                      # [STANDARD]
TRACT_ID_LENGTH = 11                              # [STANDARD] digits of a tract GEOID

# --- B. Calls that are not structure-fire-code calls --------------------------------------------
BASE_YEAR = 2025                                  # [SOURCE] the recorded year (fiscal year 2025)
MEDICAL_TREND_SPAN_YEARS = 20                     # [DESIGN] medical_rate_factor is reached after 20 years (2045)
MIN_BLOCK_RESIDENTS = 30                          # [DESIGN] blocks with fewer real residents follow the county ratio
BLOCK_STATE_COLUMNS = ["census_block", "residents", "residents_in_new_dwellings", "residents_real_2025",
                       "existing_stock_weight"]   # [SOURCE] population_housing.parquet columns the generator reads
DAYS_PER_YEAR = 365                               # [SOURCE] fiscal year 2025 has 365 days
COUNTY_RESIDENTS_2025 = cr.COUNTY_RESIDENTS_2025  # [SOURCE] official estimate, 298,485

# --- C. Working fires ------------------------------------------------------------------------------
STRUCTURE_FIRES_2025 = 385                        # [SOURCE] assembly_per_fire.csv rows; the level of working fires before the stay share
NEW_DWELLING_KIND_GROUP = {"house": "house", "multi_family": "multi_family", "mobile_home": "mobile_home"}  # [DESIGN] column kind -> rate group
NEW_DWELLING_COLUMN = re.compile(r"^new_(house|multi_family|mobile_home)_(\d{4})$")  # [SOURCE] population_housing.parquet columns
YOUNGEST_CLASS = {"ageing": "0-9", "construction era": "built 2006+"}  # [SOURCE] fire_rates.AGE_CLASSES / ERA_CLASSES
AGEING_CLASS_AFTER_YOUNG = "10-29"                # [SOURCE] fire_rates.AGE_CLASSES
YOUNG_MAX_AGE = 9                                 # [SOURCE] fire_rates.AGE_CLASSES: 0-9 years
RATE_PER_EXPOSURE = fr.RATE_PER_EXPOSURE          # [SOURCE] fire_rates.csv rates are per 1,000 unit-years
NON_RESIDENTIAL_UNITS = 1                         # [SOURCE] fire_rates exposure of a non-residential building
SOURCE_EXISTING = "existing area"                 # [DESIGN] labels of the source column
SOURCE_NEW_HOUSING = "new housing"
SOURCE_BUILDING = "building"
SOURCE_NEW_DWELLING = "new dwelling"
SOURCE_NO_BUILDING = "land without a building"

# --- D. Days -------------------------------------------------------------------------------------
STUDY_PERIOD_START = cr.STUDY_PERIOD_START        # [SOURCE] 1 October 2024
STUDY_PERIOD_END = cr.STUDY_PERIOD_END            # [SOURCE] 1 October 2025 (exclusive)
DAY_SAMPLE_SIZE = 28                              # [DESIGN] days per scenario and stage
DAY_SAMPLE_SEED = 20261127                        # [DESIGN] one seed: the same days for every scenario and stage
MONTHS_PER_YEAR = 12                              # [STANDARD]
DAYS_PER_WEEK = 7                                 # [STANDARD]
DAY_SAMPLE_ATTEMPTS = 1000                        # [DESIGN] reshuffles before giving up
CALL_TIME_DTYPE = "datetime64[us]"                # [DESIGN] dtype of call_time in every output (as the saved years)
POINT_SAMPLE_ROUNDS = 10_000                      # [DESIGN] rejection rounds before a random point in a block gives up

# --- Checks (test V4) ------------------------------------------------------------------------------
VALIDATION_YEARS = 20                             # [DESIGN] generated full years per reading
VALIDATION_SEED_BASE = 1000                       # [DESIGN] seeds 1000..1019
REFERENCE_DRAWS = 1000                            # [DESIGN] multinomial draws of the "if nothing changed" references
REFERENCE_SEED = 20261128                         # [DESIGN]
CONFIDENCE_LEVEL = 0.95                           # [DESIGN]
PERCENT = 100                                     # [STANDARD]
RESPONSE_MEDICAL_FACTOR = 1.6                     # [DESIGN] check 5 values
RESPONSE_MEDICAL_YEAR = 2045
RESPONSE_PEAK_RATIO = 4.2                         # [DESIGN] top of the new range 2.7-4.2
RESPONSE_DISPERSION = 2.2                         # [DESIGN] top of the new range 1.0-2.2
RESPONSE_FIRE_FACTOR = 1.3
RESPONSE_STAY_SHARE = 0.30                        # [DESIGN] all_units_stay_share response (about 115 working fires, 270 cancelled)
NEW_HOUSING_RATIO_RESPONSE_FACTOR = 2.0           # [DESIGN] new_housing_fire_rate_ratio doubled
REAL_SCENARIOS = {"ageing": "real_medium_ageing", "construction era": "real_medium_era"}  # [SOURCE] scenario_table.csv real rows
GROWTH_CHECK_YEAR = 2045                          # [DESIGN] check 5, new housing: the real medium scenarios at 2045
STAGE_YEARS = [2025, 2030, 2035, 2040, 2045]      # [SOURCE] population_housing.parquet stage years
TRAINING_CHECK_SCENARIOS = 3                      # [DESIGN] check 6: training scenarios drawn
TRAINING_CHECK_SEED = 20261129                    # [DESIGN] seed of that draw
Z_95 = 1.96                                       # [STANDARD] two-sided 95% normal quantile
CHECK_MONTHS_START = cr.CHECK_PERIOD_START        # [SOURCE] April - September 2025
FIRE_RECORD_MAIN_DEPARTMENTS = ["11012", "11062"]  # [SOURCE] building_fires.parquet department ids of GFR and ACFR
DISTANCE_QUANTILES = {"median km": 0.5, "75th percentile km": 0.75, "90th percentile km": 0.9}  # [DESIGN]
STREAM_CHECK_SEED = 4242                          # [DESIGN] seed of the stream proofs
STREAM_CHECK_DAY = 5                              # [DESIGN] position of the proof day among the 28 sampled days
SELF_CHECK_NEW_HOUSING_RATIO = 0.5                # [PLACEHOLDER] any value: the self-check only needs the key present
REQUIRED_PARAMETERS = ["medical_rate_factor", "peak_to_trough_ratio", "daily_count_dispersion", "structure_fire_rate_factor",
                       "age_reading", "new_housing_fire_rate_ratio", "all_units_stay_share", "scene_duration_factor"]  # [DESIGN] generate_calls raises without one
PARAMETER_COLUMNS = ["medical_rate_factor", "peak_to_trough_ratio", "daily_count_dispersion",
                     "structure_fire_rate_factor", "new_housing_fire_rate_ratio", "all_units_stay_share",
                     "scene_duration_factor"]       # [SOURCE] numeric scenario parameters this layer reads
RECORD_TEMPLATE_NOTE = "record = templates (fire-based, located); the parameter's real value is measured on them"  # [DESIGN]


# =============================================================================================
# Helpers
# =============================================================================================
def show(label: str, table: pd.DataFrame, rows: int = 5) -> None:
    """Print a table's name, shape and first rows (verbose log of inputs and outputs).

    Used after every read and every built table.
    Input: label (str), table (DataFrame), rows (int). Output: None; prints e.g. "[templates] shape (42856, 12)" + head.
    """
    cr.show(label, table, rows)


def write_output(table: pd.DataFrame, file_name: str) -> Path:
    """Write one output table (CSV or parquet by extension) into SCENARIO_DIR and print it.

    Used by write_all_outputs.
    Input: table (DataFrame), file_name (str, e.g. "call_generator_validation.csv").
    Output: the written Path.
    """
    path = SCENARIO_DIR / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        table.to_parquet(path, index=False)
    else:
        table.to_csv(path, index=False)
    show(f"wrote {file_name}", table)
    return path


# =============================================================================================
# A. Templates, blocks, buildings
# =============================================================================================
def read_blocks() -> gpd.GeoDataFrame:
    """2020 census blocks with tract, representative point and side.

    Used by load_generator_inputs (block of every template and building, random points, block side). The side of a
    block is the simulator link's rule, simulator_link.side_of_locations (2026 city limits), at the block's
    representative point from block_zones.csv.
    Input: BLOCKS_2020_GPKG (5,897 polygons), BLOCK_ZONES_CSV (census_block, longitude, latitude).
    Output: GeoDataFrame indexed by census_block (15-digit str): census_tract, pop_2020, land_area_m2, point_lon,
            point_lat, side ("GFR" / "ACFR"), geometry (EPSG:4326).
    """
    blocks = gpd.read_file(BLOCKS_2020_GPKG)[["GEOID", "POP100", "AREALAND", "geometry"]].to_crs(GEOGRAPHIC_CRS)
    show("read 2020 blocks", blocks.drop(columns="geometry"))
    blocks = blocks.rename(columns={"GEOID": "census_block", "POP100": "pop_2020", "AREALAND": "land_area_m2"})
    blocks["census_tract"] = blocks["census_block"].str[:TRACT_ID_LENGTH]
    zones = pd.read_csv(BLOCK_ZONES_CSV, dtype={"census_block": str, "census_tract": str})
    show("read block zones", zones)
    points = zones.set_index("census_block")[["longitude", "latitude"]]
    blocks = blocks.set_index("census_block")
    blocks["point_lon"], blocks["point_lat"] = points["longitude"], points["latitude"]
    blocks["side"] = sl.side_of_locations(blocks["point_lon"], blocks["point_lat"])
    print(f"  block sides (simulator_link.side_of_locations at the representative point): {blocks['side'].value_counts().to_dict()}")
    return blocks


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
            hour, longitude, latitude, call_group, side ("GFR" / "ACFR", the record's jurisdiction), line (1/2 for
            structure fires, else <NA>), census_block, census_tract.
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
        "call_group": chosen["call_group"], "side": chosen["side"], "line": chosen["line"].astype("Int64"),
        "census_block": chosen["census_block"], "census_tract": chosen["census_block"].str[:TRACT_ID_LENGTH]})
    print(f"  templates: {len(templates)}; outside every block: {int(templates['census_block'].isna().sum())}")
    return templates, left_out, located[["incident_id", "side", "census_block", "hour"]]


def read_buildings() -> pd.DataFrame:
    """Buildings with a fire rate: the exposure groups of fire_rates.read_housing_stock with their units.

    Used by load_generator_inputs.
    Input: housing_stock.parquet via fire_rates.read_housing_stock (108,929 parcels).
    Output: DataFrame, one row per building parcel (house, mobile_home, multi_family, non_residential_building):
            parcel_id, longitude, latitude, census_block, census_tract, rate_group, known_year_built (Int64 or <NA>),
            units (dwelling units, or 1 for a non-residential building). A dwelling parcel without a dwelling count
            raises ValueError.
    """
    stock = fr.read_housing_stock(verbose=False)
    show("read housing stock (fire_rates groups)", stock[["parcel_id", "census_block", "rate_group", "dwelling_units",
                                                          "known_year_built"]])
    buildings = stock[stock["rate_group"].isin(fr.EXPOSURE_GROUPS)].copy()
    dwelling = buildings["rate_group"] != fr.NON_RESIDENTIAL_GROUP
    missing = dwelling & buildings["dwelling_units"].isna()
    if missing.any():
        raise ValueError(f"dwelling parcels without a dwelling count: {buildings.loc[missing, 'parcel_id'].head(5).tolist()}")
    buildings["units"] = np.where(dwelling, buildings["dwelling_units"].astype(float), NON_RESIDENTIAL_UNITS)
    return buildings[["parcel_id", "longitude", "latitude", "census_block", "census_tract", "rate_group",
                      "known_year_built", "units"]].reset_index(drop=True)


def read_fire_tables() -> tuple[dict, dict]:
    """Rates per group and class, and tract factors, of the outcome "building fires" (working fires), for both readings.

    Used by load_generator_inputs.
    Input: FIRE_RATES_CSV, FIRE_TRACT_FACTORS_CSV.
    Output: (rates, factors). rates: reading -> Series indexed by (rate_group, class), fires per unit-year (e.g.
            ("house", "0-9") -> 0.000844). factors: reading -> Series indexed by census_tract (e.g. 0.70).
    """
    rates_table = pd.read_csv(FIRE_RATES_CSV)
    factors_table = pd.read_csv(FIRE_TRACT_FACTORS_CSV, dtype={"census_tract": str})
    show("read fire rates", rates_table)
    show("read fire tract factors", factors_table)
    rates, factors = {}, {}
    for reading in READINGS:
        chosen = rates_table[(rates_table["reading"] == reading) & (rates_table["outcome_definition"] == FIRE_OUTCOME)]
        rates[reading] = chosen.set_index(["rate_group", "class"])["rate_per_1000"] / RATE_PER_EXPOSURE   # NaN = no exposure in the fit
        chosen = factors_table[(factors_table["reading"] == reading)
                               & (factors_table["outcome_definition"] == FIRE_OUTCOME)]
        factors[reading] = chosen.set_index("census_tract")["factor"]
    return rates, factors


def read_new_housing_ratio() -> float:
    """Measured fire rate of dwellings up to 9 years old over all dwellings (building fires, all dwellings).

    Read by load_generator_inputs, so it is tied to the input fingerprint like every other input; it is the real value
    of new_housing_fire_rate_ratio and the divisor R of new_dwelling_rates.
    Input: NEW_HOUSING_RATIO_CSV (outcome_definition, subset, ratio, ...).
    Output: float, e.g. 0.4481.
    """
    table = pd.read_csv(NEW_HOUSING_RATIO_CSV)
    chosen = table[(table["outcome_definition"] == FIRE_OUTCOME) & (table["subset"] == NEW_HOUSING_RATIO_SUBSET)]
    if len(chosen) != 1:
        raise ValueError(f"{NEW_HOUSING_RATIO_CSV.name}: expected one row for {FIRE_OUTCOME}, {NEW_HOUSING_RATIO_SUBSET}; found {len(chosen)}")
    return float(chosen["ratio"].iloc[0])


def no_building_fire_share() -> float:
    """Share of the no_building group among the building fires of the fire record (2012-2025, located on a parcel).

    Used by load_generator_inputs.
    Input: building_fires.parquet and housing_stock.parquet via fire_rates.read_fires.
    Output: float, e.g. 0.02.
    """
    fires = fr.outcome_fires(fr.read_fires(fr.read_housing_stock(verbose=False), verbose=False), FIRE_OUTCOME)
    share = float((fires["rate_group"] == fr.NO_BUILDING_GROUP).mean())
    print(f"  fire record ({FIRE_OUTCOME}, on a parcel): {len(fires)} fires, no_building share {share:.4f}")
    return share


def input_files() -> list[Path]:
    """Every file load_generator_inputs reads (directly or through call_rates, fire_rates and simulator_link).

    Used by input_fingerprint. Output: list of Paths.
    """
    return [BLOCKS_2020_GPKG, BLOCK_ZONES_CSV, cr.UNIT_RESPONSES_PARQUET, cr.ASSEMBLY_PER_FIRE_CSV, UNITS_CSV,
            fr.HOUSING_STOCK_PARQUET, fr.BUILDING_FIRES_PARQUET, FIRE_RATES_CSV, FIRE_TRACT_FACTORS_CSV,
            NEW_HOUSING_RATIO_CSV, POPULATION_HOUSING_PARQUET, ADDRESS_POINTS_CSV, Path(sl.CITY_LIMITS_GPKG)]


_FILE_HASHES: dict = {}                           # (path, size, modification time) -> sha256, so unchanged files are hashed once
_INPUT_CACHE: dict = {}                           # fingerprint -> inputs (one entry kept)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, remembered while the file's size and modification time stay the same.

    Used by input_fingerprint and code_hashes. Input: path. Output: hex string, e.g. "3fa1...".
    """
    status = Path(path).stat()
    key = (str(path), status.st_size, status.st_mtime_ns)
    if key not in _FILE_HASHES:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
                digest.update(chunk)
        _FILE_HASHES[key] = digest.hexdigest()
    return _FILE_HASHES[key]


def input_fingerprint() -> tuple[str, dict]:
    """Fingerprint of the generator's inputs: SHA-256 over the sorted (file, file hash) pairs of input_files.

    Used by load_generator_inputs (cache key) and the provenance of saved years.
    Output: (fingerprint, {relative path: file hash}).
    """
    hashes = {os.path.relpath(Path(path).resolve(), PROJECT_ROOT): file_sha256(path) for path in input_files()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), hashes


def code_hashes() -> dict:
    """SHA-256 of this module and of the modules it takes rules from (call_rates, fire_rates, simulator_link).

    Used by the provenance of saved years. Output: {file name: hash}.
    """
    return {Path(module.__file__).name: file_sha256(Path(module.__file__)) for module in [sys.modules[__name__], cr, fr, sl]}


def load_generator_inputs() -> dict:
    """Everything generate_calls needs that does not depend on the scenario, read once per input fingerprint and kept.

    The cache key is input_fingerprint (the hash of every file read), so a changed input file is read again.
    Used by generate_calls (when no inputs are passed), the checks and the notebook.
    Input: none (reads the record, the blocks, the housing stock and the fire tables).
    Output: dict with templates, left_out, blocks (GeoDataFrame with side), buildings, located, rates, factors (tract
            factor per reading), no_building_share, template_hour_counts (24 counts of the templates), group_rates_per_day
            (Series: calls per resident per day of every group of B, line-2 structure fires included), level (reading ->
            constant of the working-fire model: 385 a year at the real state before the stay share), address_start,
            address_count (per building: its address points in address_lon / address_lat), new_housing_ratio (float, the
            measured ratio R), fingerprint, input_hashes. Nothing is read at import: every data file is read here.
    """
    fingerprint, hashes = input_fingerprint()
    if fingerprint in _INPUT_CACHE:
        return _INPUT_CACHE[fingerprint]
    clear_city_limits = getattr(sl.city_limits_polygon, "cache_clear", None)
    if clear_city_limits is not None:
        clear_city_limits()                                      # simulator_link keeps the city limits polygon in memory
    blocks = read_blocks()
    templates, left_out, located = build_templates(blocks)
    buildings = read_buildings()
    rates, factors = read_fire_tables()
    hour_counts = np.bincount(templates["hour"].to_numpy(dtype=int), minlength=HOURS_PER_DAY).astype(float)
    measured = day_and_hour_statistics(templates["call_received_at"])
    print(f"  measured on the templates: peak ratio {measured['peak_to_trough_ratio']:.6f}, daily variance-to-mean "
          f"{measured['daily_variance_to_mean']:.6f}")
    assert abs(measured["peak_to_trough_ratio"] - TEMPLATE_PEAK_TO_TROUGH_RATIO) < MEASURED_TOLERANCE
    assert abs(measured["daily_variance_to_mean"] - TEMPLATE_DAILY_DISPERSION) < MEASURED_TOLERANCE
    other = templates[~working_fire_mask(templates)]
    group_rates = other.groupby("call_group").size() / COUNTY_RESIDENTS_2025 / DAYS_PER_YEAR
    inputs = {"templates": templates, "left_out": left_out, "blocks": blocks, "buildings": buildings, "located": located,
              "block_geometries": blocks.geometry.to_numpy(), "block_bounds": shapely.bounds(blocks.geometry.to_numpy()),
              "rates": rates, "factors": factors, "no_building_share": no_building_fire_share(),
              "new_housing_ratio": read_new_housing_ratio(),
              "template_hour_counts": hour_counts, "group_rates_per_day": group_rates}
    real_state = read_block_state(REAL_SCENARIOS["ageing"], BASE_YEAR)
    inputs["level"] = fire_levels(buildings, real_state, rates, factors, inputs["no_building_share"])
    print(f"  level constants: { {reading: round(value, 4) for reading, value in inputs['level'].items()} }")
    inputs.update(read_address_points(buildings))
    inputs.update({"fingerprint": fingerprint, "input_hashes": hashes})
    _INPUT_CACHE.clear()
    _INPUT_CACHE[fingerprint] = inputs
    print(f"  input fingerprint {fingerprint[:16]}... over {len(hashes)} files")
    return inputs


def read_address_points(buildings: pd.DataFrame) -> dict:
    """The county address points of every building parcel, as index ranges into coordinate arrays.

    Parcel ids are matched as in build_building_fires.py and the housing stock (text, stripped). Only PARCEL and the two
    coordinates are read.
    Used by load_generator_inputs; calls_of_day places a call drawn on a parcel at one of its points.
    Input: ADDRESS_POINTS_CSV (153,636 active points), buildings (read_buildings).
    Output: dict address_start, address_count (int arrays aligned with buildings; count 0 = no point, the call keeps the
            centroid), address_lon, address_lat (float arrays of the points, grouped by building).
    """
    points = pd.read_csv(ADDRESS_POINTS_CSV, usecols=ADDRESS_POINT_COLUMNS, dtype={"PARCEL": str})
    show("read address points (parcel and coordinates only)", points)
    points["parcel_id"] = points["PARCEL"].fillna("").astype(str).str.strip()
    points = points[points["parcel_id"] != ""]
    position = pd.Series(np.arange(len(buildings)), index=buildings["parcel_id"].to_numpy())
    points = points[points["parcel_id"].isin(position.index)].assign(building=lambda frame: position.reindex(frame["parcel_id"]).to_numpy())
    points = points.sort_values(["building", "Xlongitude", "Ylatitude"], kind="stable")
    count = np.bincount(points["building"].to_numpy(), minlength=len(buildings))
    start = np.concatenate([[0], np.cumsum(count)[:-1]])
    print(f"  building parcels with at least one address point: {int((count > 0).sum())} of {len(buildings)} "
          f"({(count > 0).mean():.1%}); points on building parcels: {len(points)}")
    return {"address_start": start, "address_count": count, "address_lon": points["Xlongitude"].to_numpy(),
            "address_lat": points["Ylatitude"].to_numpy()}


def fire_levels(buildings: pd.DataFrame, real_state: pd.DataFrame, rates: dict, factors: dict, no_building_share: float) -> dict:
    """Level constant of each reading: the real 2025 state gives 385 a year (structure fires, before the stay share).

    Used by load_generator_inputs.
    Input: buildings, real_state (real 2025 rows), rates, factors (tract factor per reading), no_building_share.
    Output: dict reading -> constant, e.g. {"ageing": 2.62, "construction era": 2.73}.
    """
    levels = {}
    for reading in READINGS:
        building_part = existing_building_rates(buildings, real_state, reading, BASE_YEAR, rates, factors)["rate"].sum()
        levels[reading] = (1 - no_building_share) * STRUCTURE_FIRES_2025 / building_part
    return levels


# =============================================================================================
# Block states
# =============================================================================================
def read_scenarios() -> pd.DataFrame:
    """The scenario table, one row per scenario.

    Used by the checks (real and training rows). Input: SCENARIO_TABLE_CSV.
    Output: DataFrame indexed by scenario_id with scenario_set, random_seed, the parameters and age_reading.
    """
    table = pd.read_csv(SCENARIO_TABLE_CSV).set_index("scenario_id")
    show("read scenario table", table.reset_index())
    return table


def read_block_state(scenario_id: str, stage_year: int | None = None) -> pd.DataFrame:
    """Block state of one scenario (one stage year, or all) from population_housing.parquet, read with a filter.

    Used by load_generator_inputs (real 2025 rows fix the fire level) and the checks. Blocks without residents in 2020
    are not in the table (1,202 of 5,897); generate_calls gives them the county place ratio and stock weight 1.
    Input: scenario_id (e.g. "real_medium_ageing"), stage_year (e.g. 2045, or None for every stage).
    Output: DataFrame, one row per block (and stage): scenario_id, stage_year, census_block, census_tract, residents,
            residents_real_2025, residents_in_new_dwellings, existing_stock_weight, new_<kind>_<stage> columns.
    """
    filters = [("scenario_id", "=", scenario_id)] + ([("stage_year", "=", stage_year)] if stage_year is not None else [])
    return pd.read_parquet(POPULATION_HOUSING_PARQUET, filters=filters)


# =============================================================================================
# B. Weights of calls that are not structure-fire-code calls
# =============================================================================================
def place_weights(block_state: pd.DataFrame) -> tuple[pd.Series, float]:
    """Residents in existing housing over real 2025 residents, per block; the county ratio for small blocks.

    Used by generate_calls for the templates of existing areas.
    Input: block_state (one row per block: census_block, residents, residents_in_new_dwellings, residents_real_2025).
    Output: (weights, county_ratio). weights: Series indexed by census_block (blocks under MIN_BLOCK_RESIDENTS real
            residents get the county ratio); county_ratio: float, e.g. 1.0 in the real state. Templates in blocks the
            table does not hold and templates outside every block also take the county ratio (plan_calls).
    """
    state = block_state.set_index("census_block")
    existing = state["residents"] - state["residents_in_new_dwellings"]
    real = state["residents_real_2025"]
    county_ratio = float(existing.sum() / real.sum())
    weights = (existing / real.where(real > 0)).where(real >= MIN_BLOCK_RESIDENTS, county_ratio)
    return weights, county_ratio


def medical_group_weight(medical_rate_factor: float, stage_year: int) -> float:
    """Weight of medical calls in a stage year: 1 + (factor - 1) x (stage year - 2025) / 20.

    Used by generate_calls; every other group has weight 1.
    Input: medical_rate_factor (e.g. 1.6), stage_year (e.g. 2045). Output: float, e.g. 1.6.
    """
    return 1 + (medical_rate_factor - 1) * (stage_year - BASE_YEAR) / MEDICAL_TREND_SPAN_YEARS


def hour_weights(template_hour_counts: np.ndarray, template_hours: np.ndarray, peak_to_trough_ratio: float,
                 reference_ratio: float = REAL_PARAMETERS["peak_to_trough_ratio"]) -> tuple[np.ndarray, float]:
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


# =============================================================================================
# C. Rates of structure-fire-code calls
# =============================================================================================
def existing_building_rates(buildings: pd.DataFrame, block_state: pd.DataFrame, reading: str, stage_year: int,
                            rates: dict, factors: dict) -> pd.DataFrame:
    """Yearly model fires of every existing building in a stage year, before the level constant.

    rate = units x rate(group, class) x tract factor x existing_stock_weight of the block. A building in a block the
    population table does not hold (blocks without residents) follows the county: its weight is the scenario's county
    ratio, sum(existing_stock_weight x residents_real_2025) / sum(residents_real_2025) over the table's blocks. Class
    under "ageing": the age class in the stage year; under "construction era": the era class. A building built after the
    stage year has rate 0. A building with exposure (units > 0, standing) whose group and class have no fitted rate
    raises ValueError; replacements are counted in attrs["defaults"].
    Input: buildings (read_buildings), block_state, reading ("ageing" / "construction era"), stage_year, rates and
           factors (read_fire_tables).
    Output: DataFrame aligned with buildings: fire_class (str), rate (model fires a year), e.g. ("30-49", 0.0021);
            attrs["defaults"]: counts of buildings given rate 0, tract factor 1 or the county stock ratio.
    """
    built = buildings["known_year_built"]
    if reading == "ageing":
        fire_class = fr.age_class((stage_year - built).astype("Float64"))
    else:
        fire_class = fr.era_class(built)
    keys = pd.MultiIndex.from_arrays([buildings["rate_group"], fire_class])
    rate = rates[reading].reindex(keys).to_numpy(dtype=float, copy=True)
    standing = (built.isna() | (built <= stage_year)).fillna(True).astype(bool).to_numpy()
    exposed = (buildings["units"].to_numpy() > 0) & standing
    no_rate = np.isnan(rate)
    if (no_rate & exposed).any():
        raise ValueError(f"buildings with exposure but no fitted rate ({reading}, {stage_year}): {sorted(set(keys[no_rate & exposed]))}")
    rate[no_rate] = 0.0                                          # only buildings without exposure in this stage year
    factor = buildings["census_tract"].map(factors[reading])
    county_stock_ratio = float((block_state["existing_stock_weight"] * block_state["residents_real_2025"]).sum()
                               / block_state["residents_real_2025"].sum())
    weight = buildings["census_block"].map(block_state.set_index("census_block")["existing_stock_weight"])
    model = (buildings["units"].to_numpy() * rate * factor.fillna(1.0).to_numpy()
             * weight.fillna(county_stock_ratio).to_numpy() * standing)
    result = pd.DataFrame({"fire_class": fire_class.to_numpy(), "rate": model})
    result.attrs["defaults"] = {"rate 0: no fitted rate and no exposure": int(no_rate.sum()),
                                "tract factor 1: no fitted factor": int(factor.isna().sum()),
                                "stock weight = county ratio: block not in the state": int(weight.isna().sum())}
    return result


def new_dwelling_rates(block_state: pd.DataFrame, reading: str, stage_year: int, new_housing_ratio: float,
                       measured_ratio: float, rates: dict, factors: dict) -> pd.DataFrame:
    """Yearly model fires of the dwellings built after 2025, per block, kind and stage built, before the level constant.

    Dwellings of stage s are taken as built in year s [DESIGN]. Under "ageing": youngest class rate x ratio / R while
    0-9 years old, the 10-29 rate afterwards; under "construction era": the youngest class (built 2006+) rate x ratio / R
    for good (the dwelling never moves to an older class). R = measured_ratio (building fires, all dwellings, 0.448, read
    at load). Each carries its tract's factor. A missing count of new dwellings raises ValueError naming the column and
    blocks (the state table holds none); dwellings of a kind and class with no fitted rate raise ValueError; tract
    factors set to 1 are counted in attrs["defaults"].
    Input: block_state (columns new_<kind>_<stage>, cumulative units), reading, stage_year, new_housing_ratio (the
           scenario's value, e.g. 0.448), measured_ratio (inputs["new_housing_ratio"], e.g. 0.448), rates and factors
           (read_fire_tables).
    Output: DataFrame, one row per block x kind x stage built with units > 0: census_block, census_tract, rate_group,
            built_stage, units, fire_class, rate (model fires a year). Empty when the state has no new dwellings.
    """
    rows, defaults = [], {"tract factor 1: no fitted factor": 0}
    for column in block_state.columns:
        match = NEW_DWELLING_COLUMN.match(column)
        if not match or int(match.group(2)) > stage_year:
            continue
        group, built_stage = NEW_DWELLING_KIND_GROUP[match.group(1)], int(match.group(2))
        missing = block_state[column].isna()
        if missing.any():
            raise ValueError(f"missing count of new dwellings in {column} for blocks {block_state.loc[missing, 'census_block'].head(5).tolist()}")
        units = block_state[column].to_numpy(dtype=float)
        keep = units > 0
        young = stage_year - built_stage <= YOUNG_MAX_AGE
        if reading == "ageing" and not young:
            fire_class, multiplier = AGEING_CLASS_AFTER_YOUNG, 1.0
        else:
            fire_class, multiplier = YOUNGEST_CLASS[reading], new_housing_ratio / measured_ratio
        blocks = block_state.loc[keep, "census_block"].to_numpy()
        tracts = pd.Series(blocks).str[:TRACT_ID_LENGTH]
        fitted = rates[reading].get((group, fire_class), np.nan)
        if keep.any() and pd.isna(fitted):
            raise ValueError(f"new dwellings with no fitted rate: {group}, {fire_class} ({reading})")
        factor = tracts.map(factors[reading])
        defaults["tract factor 1: no fitted factor"] += int(factor.isna().sum())
        rate = units[keep] * (fitted if keep.any() else 0.0) * multiplier * factor.fillna(1.0).to_numpy()
        rows.append(pd.DataFrame({"census_block": blocks, "census_tract": tracts.to_numpy(), "rate_group": group,
                                  "built_stage": built_stage, "units": units[keep], "fire_class": fire_class,
                                  "rate": rate}))
    columns = ["census_block", "census_tract", "rate_group", "built_stage", "units", "fire_class", "rate"]
    result = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
    result.attrs["defaults"] = defaults
    return result


# =============================================================================================
# D. Days
# =============================================================================================
def sample_days(n: int, seed: int) -> pd.DatetimeIndex:
    """n calendar days of fiscal year 2025 spread evenly over months and weekdays.

    Each month gets n // 12 days and n % 12 random months one more; each weekday n // 7 and n % 7 random weekdays one
    more; days are picked from a seeded shuffle while both quotas allow (reshuffled until n are found). For n = 28:
    every weekday four times, two or three days in every month. n = 365 returns every day.
    Used for the shared 28 days (seed DAY_SAMPLE_SEED) of every scenario and stage.
    Input: n (int, 1-365), seed (int). Output: DatetimeIndex of n sorted days, e.g. 2024-10-03, 2024-10-19, ...
    """
    all_days = pd.date_range(STUDY_PERIOD_START, STUDY_PERIOD_END, freq="D", inclusive="left")
    if n == len(all_days):
        return all_days
    rng = np.random.default_rng(seed)
    month_quota = {month: n // MONTHS_PER_YEAR for month in range(1, MONTHS_PER_YEAR + 1)}
    for month in rng.choice(list(month_quota), size=n % MONTHS_PER_YEAR, replace=False):
        month_quota[int(month)] += 1
    weekday_quota = {weekday: n // DAYS_PER_WEEK for weekday in range(DAYS_PER_WEEK)}
    for weekday in rng.choice(list(weekday_quota), size=n % DAYS_PER_WEEK, replace=False):
        weekday_quota[int(weekday)] += 1
    for _ in range(DAY_SAMPLE_ATTEMPTS):
        months, weekdays, picked = dict.fromkeys(month_quota, 0), dict.fromkeys(weekday_quota, 0), []
        for day in all_days[rng.permutation(len(all_days))]:
            if months[day.month] < month_quota[day.month] and weekdays[day.dayofweek] < weekday_quota[day.dayofweek]:
                picked.append(day)
                months[day.month] += 1
                weekdays[day.dayofweek] += 1
        if len(picked) == n:
            return pd.DatetimeIndex(sorted(picked))
    raise ValueError(f"no spread sample of {n} days found in {DAY_SAMPLE_ATTEMPTS} attempts")


# =============================================================================================
# The generator
# =============================================================================================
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


def day_streams(seed: int, stage_year: int, day: pd.Timestamp) -> tuple[np.random.Generator, np.random.Generator]:
    """The two random streams of one calendar day: other calls and structure-fire-code calls.

    Scheme: numpy SeedSequence with entropy (seed, stage year, proleptic ordinal of the day), spawned into two children;
    child 0 drives the calls that are not structure-fire-code calls, child 1 the structure-fire-code calls. So a day's
    calls do not depend on which other days are generated with it, differ between days and between stage years, and
    repeat exactly for the same seed, stage year and day.
    Input: seed (non-negative int), stage_year (int), day (Timestamp). Output: (other_stream, fire_stream) Generators.
    """
    sequence = np.random.SeedSequence(entropy=[int(seed), int(stage_year), day.toordinal()])
    other_child, fire_child = sequence.spawn(2)
    return np.random.default_rng(other_child), np.random.default_rng(fire_child)


def validate_block_state(block_state: pd.DataFrame) -> None:
    """Raise when a block state lacks a value the generator reads (no missing value becomes zero or one silently).

    Used by plan_calls. The new-dwelling columns are checked by new_dwelling_rates.
    Input: block_state (columns BLOCK_STATE_COLUMNS). Output: None; ValueError naming the column and up to five blocks.
    """
    absent = [column for column in BLOCK_STATE_COLUMNS if column not in block_state.columns]
    if absent:
        raise ValueError(f"block state lacks columns {absent}")
    for column in BLOCK_STATE_COLUMNS:
        missing = block_state[column].isna()
        if missing.any():
            raise ValueError(f"missing {column} for blocks {block_state.loc[missing, 'census_block'].head(5).tolist()}")


def working_fire_mask(templates: pd.DataFrame) -> np.ndarray:
    """Which templates are working fires (structure fires where every unit stayed, line 1).

    Used by plan_calls and load_generator_inputs. Input: templates. Output: boolean array, one per template.
    """
    return ((templates["call_group"] == GROUP_STRUCTURE_FIRE) & (templates["line"] == LINE_WORKING_FIRE)).fillna(False).to_numpy(dtype=bool)


def plan_calls(parameters: dict, block_state: pd.DataFrame, stage_year: int, inputs: dict) -> dict:
    """Everything that is the same on every day of one scenario and stage: weights, pools, running sums, expectations.

    Used by generate_calls (rules B and C of the module docstring).
    Input: parameters (dict of scenario values), block_state, stage_year, inputs (load_generator_inputs).
    Output: dict of arrays and numbers read by calls_of_day, plus expected (dict), expected_by_group_per_day (dict) and
            expected_working_fires_per_day (float).
    """
    templates, blocks = inputs["templates"], inputs["blocks"]
    validate_block_state(block_state)
    block_position = pd.Series(np.arange(len(blocks)), index=blocks.index)
    is_working = working_fire_mask(templates)
    other_positions = np.flatnonzero(~is_working)
    other = templates.iloc[other_positions].reset_index(drop=True)

    # B. every call except working fires: existing areas and new housing
    place, county_ratio = place_weights(block_state)
    place_of_template = other["census_block"].map(place).fillna(county_ratio).to_numpy()
    medical_weight = medical_group_weight(parameters["medical_rate_factor"], stage_year)
    cancelled_weight = (1 - parameters["all_units_stay_share"]) / (1 - REAL_PARAMETERS["all_units_stay_share"])
    weight_of_group = {GROUP_MEDICAL: medical_weight, GROUP_STRUCTURE_FIRE: cancelled_weight}
    group_weight = other["call_group"].map(weight_of_group).fillna(1.0).to_numpy(dtype=float)
    hour_weight, power = hour_weights(inputs["template_hour_counts"], other["hour"].to_numpy(), parameters["peak_to_trough_ratio"])
    existing_expected = place_of_template * group_weight * hour_weight / DAYS_PER_YEAR
    new_residents = block_state.set_index("census_block")["residents_in_new_dwellings"]
    new_residents = new_residents[new_residents > 0]
    new_cells = pd.DataFrame([(block, group, residents * rate * weight_of_group.get(group, 1.0))
                              for block, residents in new_residents.items()
                              for group, rate in inputs["group_rates_per_day"].items()],
                             columns=["census_block", "call_group", "expected"])
    new_cells["side"] = blocks["side"].reindex(new_cells["census_block"]).to_numpy()
    new_expected = new_cells["expected"].to_numpy(dtype=float)
    other_pools = {}
    for key, rows in other.groupby(["call_group", "side"]).indices.items():
        other_pools[key] = (other_positions[rows], np.cumsum(hour_weight[rows]))

    # C. working fires
    reading = parameters["age_reading"]
    working_scale = parameters["all_units_stay_share"] * parameters["structure_fire_rate_factor"]
    level = inputs["level"][reading]
    existing = existing_building_rates(inputs["buildings"], block_state, reading, stage_year, inputs["rates"], inputs["factors"])
    new = new_dwelling_rates(block_state, reading, stage_year, parameters["new_housing_fire_rate_ratio"],
                             inputs["new_housing_ratio"], inputs["rates"], inputs["factors"])
    state = block_state.set_index("census_block")
    residents_ratio = float(state["residents"].sum() / state["residents_real_2025"].sum())
    no_building = inputs["no_building_share"] * STRUCTURE_FIRES_2025 * residents_ratio * working_scale
    fire_weights = np.concatenate([level * working_scale * existing["rate"].to_numpy(dtype=float),
                                   level * working_scale * new["rate"].to_numpy(dtype=float), [no_building]])
    working_positions = np.flatnonzero(is_working)
    working_sides = templates["side"].to_numpy()[working_positions]
    working_pools_by_side = {side: working_positions[working_sides == side] for side in np.unique(working_sides)}
    expected = {"other_calls_per_day_existing": float(existing_expected.sum()),
                "other_calls_per_day_new_housing": float(new_expected.sum()), "hour_weight_power": power,
                "medical_group_weight": medical_weight, "cancelled_group_weight": cancelled_weight,
                "county_place_ratio": county_ratio,
                "working_fires_per_year_buildings": float(fire_weights[:len(existing)].sum()),
                "working_fires_per_year_new_dwellings": float(fire_weights[len(existing):-1].sum()),
                "working_fires_per_year_no_building": float(no_building), "fire_level_constant": level}
    fire_per_day = fire_weights.sum() / DAYS_PER_YEAR
    by_group = pd.Series(existing_expected).groupby(other["call_group"].to_numpy()).sum()
    if len(new_cells):
        by_group = by_group.add(new_cells.groupby("call_group")["expected"].sum(), fill_value=0.0)
    by_group[GROUP_STRUCTURE_FIRE] = by_group.get(GROUP_STRUCTURE_FIRE, 0.0) + fire_per_day
    buildings = inputs["buildings"]
    return {"parameters": parameters, "n_existing": len(existing_expected),
            "item_cdf": np.cumsum(np.concatenate([existing_expected, new_expected])),
            "other_positions": other_positions, "other_pools": other_pools,
            "mean_per_day": float(existing_expected.sum() + new_expected.sum()),
            "new_block": new_cells["census_block"].to_numpy(), "new_block_position": block_position.reindex(new_cells["census_block"]).to_numpy(),
            "new_group": new_cells["call_group"].to_numpy(), "new_side": new_cells["side"].to_numpy(),
            "fire_cdf": np.cumsum(fire_weights), "fire_per_day": fire_per_day, "n_buildings": len(existing),
            "n_new_dwellings": len(new),
            "building_lon": buildings["longitude"].to_numpy(), "building_lat": buildings["latitude"].to_numpy(),
            "address_start": inputs["address_start"], "address_count": inputs["address_count"],
            "address_lon": inputs["address_lon"], "address_lat": inputs["address_lat"],
            "building_block": buildings["census_block"].to_numpy(), "building_group": buildings["rate_group"].to_numpy(),
            "building_class": existing["fire_class"].to_numpy(),
            "building_side": blocks["side"].reindex(buildings["census_block"]).to_numpy(),
            "new_dwelling_block": new["census_block"].to_numpy(),
            "new_dwelling_block_position": block_position.reindex(new["census_block"]).to_numpy(),
            "new_dwelling_group": new["rate_group"].to_numpy(), "new_dwelling_class": new["fire_class"].to_numpy(),
            "new_dwelling_side": blocks["side"].reindex(new["census_block"]).to_numpy(),
            "working_pools_by_side": working_pools_by_side, "working_pool_county": working_positions,
            "geometries": inputs["block_geometries"], "bounds": inputs["block_bounds"],
            "expected": expected, "expected_by_group_per_day": {group: float(value) for group, value in by_group.items()},
            "expected_working_fires_per_day": float(fire_per_day)}


def place_on_parcels(plan: dict, building: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Location of calls drawn on building parcels: a uniformly chosen address point of the parcel, else its centroid.

    Used by calls_of_day. One uniform number is drawn per call whatever the parcel's number of points, so the rest of the
    day's stream does not depend on the address points.
    Input: plan (plan_calls: address_start, address_count, address_lon, address_lat, building_lon, building_lat),
           building (n building positions), rng (the day's fire stream).
    Output: (longitude, latitude), two arrays of n degrees.
    """
    uniform = rng.random(len(building))
    count = plan["address_count"][building]
    longitude, latitude = plan["building_lon"][building].copy(), plan["building_lat"][building].copy()
    has_point = count > 0
    point = plan["address_start"][building[has_point]] + np.floor(uniform[has_point] * count[has_point]).astype(int)
    longitude[has_point], latitude[has_point] = plan["address_lon"][point], plan["address_lat"][point]
    return longitude, latitude


def calls_of_day(plan: dict, templates: pd.DataFrame, day: pd.Timestamp, seed: int, stage_year: int) -> pd.DataFrame:
    """The synthetic calls of one calendar day, drawn from the day's own two streams (day_streams).

    Calls of B (everything but working fires): the count is negative binomial with variance daily_count_dispersion x mean
    (Poisson when the dispersion is 1 or less); each call is a template of an existing area (at its own place) or a
    new-housing cell (a template of the cell's group and side drawn by hour weight, at a random point of the block).
    Working fires: the count is Poisson by design (they do not take the dispersion); each fire is a building, a
    new-dwelling cell or land without a building; the last is building fires' reserved share of the record scaled by
    residents (not by building rates) and re-draws a recorded working fire at its own place. A fire on a parcel sits at
    one of the parcel's address points (uniform, from the day's fire stream; one draw per fire even when the parcel has
    one or none), else at the centroid; its template is a recorded working fire of the same side.
    Input: plan (plan_calls), templates, day (Timestamp), seed, stage_year.
    Output: DataFrame of the day's calls with columns template_position, day, longitude, latitude, census_block, side,
            call_group, line (0 when not a structure fire), source, fire_rate_group, fire_class, from_new_housing.
    """
    parameters = plan["parameters"]
    other_stream, fire_stream = day_streams(seed, stage_year, day)
    dispersion = parameters["daily_count_dispersion"]
    if dispersion <= 1:
        count = other_stream.poisson(plan["mean_per_day"])
    else:
        success = 1 / dispersion
        count = other_stream.negative_binomial(plan["mean_per_day"] * success / (1 - success), success)
    items = draw_with_cdf(plan["item_cdf"], count, other_stream)
    from_existing = items < plan["n_existing"]
    position = np.empty(count, dtype=int)
    position[from_existing] = plan["other_positions"][items[from_existing]]
    cells = items[~from_existing] - plan["n_existing"]
    new_slots = np.flatnonzero(~from_existing)
    for key in sorted(set(zip(plan["new_group"][cells], plan["new_side"][cells]))):
        chosen = (plan["new_group"][cells] == key[0]) & (plan["new_side"][cells] == key[1])
        pool, cumulative = plan["other_pools"][key]
        position[new_slots[chosen]] = pool[draw_with_cdf(cumulative, int(chosen.sum()), other_stream)]
    new_lon, new_lat = random_points_in_blocks(plan["new_block_position"][cells], plan["geometries"], plan["bounds"], other_stream)
    chosen_templates = templates.iloc[position]
    longitude, latitude = chosen_templates["longitude"].to_numpy().copy(), chosen_templates["latitude"].to_numpy().copy()
    longitude[~from_existing], latitude[~from_existing] = new_lon, new_lat
    block = chosen_templates["census_block"].to_numpy().copy()
    block[~from_existing] = plan["new_block"][cells]
    other_calls = pd.DataFrame({"template_position": position, "longitude": longitude, "latitude": latitude,
                                "census_block": block, "side": chosen_templates["side"].to_numpy(),
                                "call_group": chosen_templates["call_group"].to_numpy(),
                                "line": chosen_templates["line"].fillna(0).astype(int).to_numpy(),
                                "source": np.where(from_existing, SOURCE_EXISTING, SOURCE_NEW_HOUSING),
                                "fire_rate_group": None, "fire_class": None, "from_new_housing": ~from_existing})

    fire_count = fire_stream.poisson(plan["fire_per_day"])
    picks = draw_with_cdf(plan["fire_cdf"], fire_count, fire_stream)
    is_building = picks < plan["n_buildings"]
    is_new = (picks >= plan["n_buildings"]) & (picks < plan["n_buildings"] + plan["n_new_dwellings"])
    is_land = ~is_building & ~is_new
    building, dwelling = picks[is_building], picks[is_new] - plan["n_buildings"]
    side = np.empty(fire_count, dtype=object)
    side[is_building], side[is_new] = plan["building_side"][building], plan["new_dwelling_side"][dwelling]
    fire_position = np.empty(fire_count, dtype=int)
    for slot in range(fire_count):
        pool = plan["working_pool_county"] if is_land[slot] else plan["working_pools_by_side"][side[slot]]
        fire_position[slot] = pool[fire_stream.integers(len(pool))]
    new_lon, new_lat = random_points_in_blocks(plan["new_dwelling_block_position"][dwelling], plan["geometries"], plan["bounds"], fire_stream)
    chosen_templates = templates.iloc[fire_position]
    longitude, latitude = chosen_templates["longitude"].to_numpy().copy(), chosen_templates["latitude"].to_numpy().copy()
    longitude[is_building], latitude[is_building] = place_on_parcels(plan, building, fire_stream)
    longitude[is_new], latitude[is_new] = new_lon, new_lat
    block = chosen_templates["census_block"].to_numpy().copy()
    block[is_building], block[is_new] = plan["building_block"][building], plan["new_dwelling_block"][dwelling]
    side[is_land] = chosen_templates["side"].to_numpy()[is_land]
    rate_group = np.full(fire_count, fr.NO_BUILDING_GROUP, dtype=object)
    rate_group[is_building], rate_group[is_new] = plan["building_group"][building], plan["new_dwelling_group"][dwelling]
    fire_class = np.full(fire_count, None, dtype=object)
    fire_class[is_building], fire_class[is_new] = plan["building_class"][building], plan["new_dwelling_class"][dwelling]
    fire_calls = pd.DataFrame({"template_position": fire_position, "longitude": longitude, "latitude": latitude,
                               "census_block": block, "side": side, "call_group": GROUP_STRUCTURE_FIRE, "line": LINE_WORKING_FIRE,
                               "source": np.select([is_building, is_new], [SOURCE_BUILDING, SOURCE_NEW_DWELLING], SOURCE_NO_BUILDING),
                               "fire_rate_group": rate_group, "fire_class": fire_class, "from_new_housing": is_new})
    calls = pd.concat([other_calls, fire_calls], ignore_index=True)
    calls["day"] = day
    return calls


def generate_calls(scenario_row: pd.Series | dict, block_state: pd.DataFrame, stage_year: int, days, seed: int,
                   inputs: dict | None = None) -> pd.DataFrame:
    """Synthetic calls of one scenario and stage year on the given calendar days.

    Rules B and C of the module docstring; every day has its own random streams (day_streams: SeedSequence of seed,
    stage year and day), so a day's calls are the same alone or in a list of days.
    Input: scenario_row (Series or dict with every one of REQUIRED_PARAMETERS: medical_rate_factor,
           peak_to_trough_ratio, daily_count_dispersion, structure_fire_rate_factor, age_reading,
           new_housing_fire_rate_ratio, all_units_stay_share, scene_duration_factor; a missing or empty one raises
           KeyError naming it, there is no fallback to real values), block_state (population_housing.parquet rows of one scenario and stage: census_block,
           residents, residents_in_new_dwellings, residents_real_2025, existing_stock_weight, new_<kind>_<stage>),
           stage_year (2025-2045), days (dates of fiscal year 2025, e.g. sample_days(28, DAY_SAMPLE_SEED)),
           seed (non-negative int), inputs (load_generator_inputs(), read when None).
    Output: DataFrame, one row per call, sorted by call_time, columns call_id ("c20241030-0001": day and number within
            the day), template_incident_id, call_time (Timestamp), longitude, latitude, scene_time_factor, call_group,
            side ("GFR"/"ACFR"), census_block, census_tract, from_new_housing (bool), line (1/2 for structure fires,
            else <NA>), source, fire_rate_group, fire_class (fire calls only). attrs["expected"] holds the expected
            counts per day / year, attrs["expected_by_group_per_day"] the expected calls a day of every call group.
    """
    inputs = load_generator_inputs() if inputs is None else inputs
    missing = [name for name in REQUIRED_PARAMETERS if name not in scenario_row or pd.isna(scenario_row[name])]
    if missing:
        raise KeyError(f"scenario row lacks parameters {missing}; generate_calls does not fall back to real values")
    parameters = dict(scenario_row)
    templates = inputs["templates"]
    plan = plan_calls(parameters, block_state, stage_year, inputs)
    calls = pd.concat([calls_of_day(plan, templates, day, seed, stage_year) for day in pd.DatetimeIndex(days)],
                      ignore_index=True)
    chosen = templates.iloc[calls["template_position"].to_numpy()]
    calls["template_incident_id"] = chosen["template_incident_id"].to_numpy()
    calls["call_time"] = calls["day"] + pd.to_timedelta(chosen["seconds_of_day"].to_numpy(), unit="s")
    calls["census_tract"] = calls["census_block"].str[:TRACT_ID_LENGTH]
    structure_fire = calls["call_group"] == GROUP_STRUCTURE_FIRE
    calls["scene_time_factor"] = np.where(structure_fire, parameters["scene_duration_factor"], 1.0)
    calls["line"] = calls["line"].astype("Int64").where(structure_fire)
    calls = calls.sort_values(["call_time", "template_incident_id"], kind="stable").reset_index(drop=True)
    number_in_day = calls.groupby("day").cumcount() + 1
    calls["call_id"] = "c" + calls["day"].dt.strftime("%Y%m%d") + "-" + number_in_day.map("{:04d}".format)
    calls = calls[["call_id", "template_incident_id", "call_time", "longitude", "latitude", "scene_time_factor",
                   "call_group", "side", "census_block", "census_tract", "from_new_housing", "line", "source",
                   "fire_rate_group", "fire_class"]]
    text_columns = ["call_id", "template_incident_id", "call_group", "side", "census_block", "census_tract", "source",
                    "fire_rate_group", "fire_class"]
    calls[text_columns] = calls[text_columns].astype("str")      # one dtype whatever the mix of days and sources
    calls["call_time"] = calls["call_time"].astype(CALL_TIME_DTYPE)
    calls.attrs["expected"] = plan["expected"]
    calls.attrs["expected_by_group_per_day"] = plan["expected_by_group_per_day"]
    calls.attrs["expected_working_fires_per_day"] = plan["expected_working_fires_per_day"]
    return calls


# =============================================================================================
# Checks at the real values (test V4, call level)
# =============================================================================================
def validation_row(test_name: str, unit_level: str, method: str, metric: str, value: float, ci_low: float = np.nan,
                   ci_high: float = np.nan, n: float = np.nan, note: str = "") -> dict:
    """One tidy row of call_generator_validation.csv.

    Used by every check.
    Input: the column values (ci_low / ci_high hold a range or interval named in note).
    Output: dict with test_id "V4" and the ten columns.
    """
    return {"test_id": "V4", "test_name": test_name, "unit_level": unit_level, "method": method, "metric": metric,
            "value": value, "ci_low": ci_low, "ci_high": ci_high, "n": n, "note": note}


def generate_years(parameters: dict, block_state: pd.DataFrame, stage_year: int, seeds: list[int], inputs: dict) -> list[pd.DataFrame]:
    """Full generated years (all 365 days of fiscal year 2025), one per seed.

    Used by the checks.
    Input: parameters (dict), block_state, stage_year, seeds (list of ints), inputs.
    Output: list of generate_calls tables, one per seed.
    """
    all_days = sample_days(DAYS_PER_YEAR, DAY_SAMPLE_SEED)
    return [generate_calls(parameters, block_state, stage_year, all_days, seed, inputs) for seed in seeds]


def tract_counts(calls: pd.DataFrame, tracts: pd.Index) -> pd.Series:
    """Calls per 2020 tract (calls in no tract are left out).

    Used by check 2. Input: calls (any table with census_tract), tracts (Index of all tracts).
    Output: Series indexed by tract, counts (0 where none).
    """
    return calls.dropna(subset=["census_tract"]).groupby("census_tract").size().reindex(tracts, fill_value=0).astype(float)


def hour_shares(hours: np.ndarray) -> np.ndarray:
    """Share of calls in each hour of the day. Input: hours (ints 0-23). Output: 24 shares summing to 1."""
    counts = np.bincount(np.asarray(hours, dtype=int), minlength=HOURS_PER_DAY).astype(float)
    return counts / counts.sum()


def day_and_hour_statistics(call_times: pd.Series) -> dict:
    """Variance-to-mean ratio of the daily counts and busiest-over-quietest ratio of the hourly means over 365 days.

    Used by checks 3 and 5. Input: call_times (Timestamps of one year of calls).
    Output: dict daily_variance_to_mean, peak_to_trough_ratio, e.g. {"daily_variance_to_mean": 1.5, ...}.
    """
    all_days = sample_days(DAYS_PER_YEAR, DAY_SAMPLE_SEED)
    daily = call_times.dt.normalize().value_counts().reindex(all_days, fill_value=0)
    hourly = np.bincount(call_times.dt.hour.to_numpy(), minlength=HOURS_PER_DAY)
    return {"daily_variance_to_mean": float(daily.var(ddof=1) / daily.mean()),
            "peak_to_trough_ratio": float(hourly.max() / hourly.min())}


def record_halves(templates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The templates split into two halves by alternating calendar days (noise level of the record).

    Used by checks 2 and 3. Input: templates. Output: (half_a, half_b) DataFrames.
    """
    days = templates["call_received_at"].dt.normalize()
    even = days.isin(np.sort(days.unique())[::2])
    return templates[even], templates[~even]


def range_note(values: list[float]) -> tuple[float, float, float]:
    """Mean, minimum and maximum of a list of yearly values. Input: values. Output: (mean, min, max)."""
    return float(np.mean(values)), float(np.min(values)), float(np.max(values))


def check_counts(years: dict, templates: pd.DataFrame) -> list[dict]:
    """Check 1: calls per group in 20 generated years against the record's template counts.

    Input: years (reading -> list of generated years), templates. Output: list of validation rows.
    """
    line_label = {LINE_WORKING_FIRE: "structure fire, all units stayed (line 1)", LINE_UNITS_CANCELLED: "structure fire, units cancelled (line 2)"}
    with_line = lambda frame: frame.assign(line_group=frame["line"].map(line_label))
    record = templates.groupby("call_group").size()
    record = pd.concat([record, with_line(templates)["line_group"].value_counts()])
    record.loc["total"] = len(templates)
    rows = []
    for reading, tables in years.items():
        counts = pd.DataFrame([pd.concat([table["call_group"].value_counts(), with_line(table)["line_group"].value_counts()])
                               for table in tables]).fillna(0)
        counts["total"] = [len(table) for table in tables]
        for group in record.index:
            mean, low, high = range_note(counts[group].tolist())
            inside = low <= record[group] <= high
            rows.append(validation_row("1 calls per group, 20 generated years", "call group", f"generated, {reading}",
                                       f"calls per year: {group}", mean, low, high, len(tables),
                                       f"range over years; record {record[group]}; record inside range: {inside}"))
    return rows


def check_allocation(years: dict, templates: pd.DataFrame, tracts: pd.Index) -> tuple[list[dict], pd.DataFrame]:
    """Check 2: allocation error by tract, generated year vs record, beside record halves and a no-change reference.

    The no-change reference draws as many calls as a generated year from the record's tract shares (multinomial).
    Input: years, templates, tracts (Index of 58 tracts).
    Output: (rows, pooled). pooled: tract shares of the record and of the 20 pooled years, structure-fire-code calls.
    """
    rng = np.random.default_rng(REFERENCE_SEED)
    sets = {"non-structure-fire groups": lambda frame: frame[~frame["call_group"].isin(STRUCTURE_FIRE_CODE_GROUPS)],
            "medical": lambda frame: frame[frame["call_group"] == GROUP_MEDICAL],
            "structure-fire code": lambda frame: frame[frame["call_group"].isin(STRUCTURE_FIRE_CODE_GROUPS)]}
    half_a, half_b = record_halves(templates)
    rows, pooled_tables = [], []
    for name, select in sets.items():
        record = tract_counts(select(templates), tracts)
        noise = fr.allocation_error(tract_counts(select(half_a), tracts), tract_counts(select(half_b), tracts))
        rows.append(validation_row(f"2 where: allocation error by tract, {name}", "2020 tract", "record halves",
                                   "allocation_error", noise, n=int(record.sum()),
                                   note="record split by alternating days; each half has half the calls, so this "
                                        "noise is about 1.4 times that of a full generated year against the record"))
        draws = [fr.allocation_error(pd.Series(rng.multinomial(int(record.sum()), record / record.sum()), index=tracts),
                                     record) for _ in range(REFERENCE_DRAWS)]
        low, high = cr.percentile_interval(np.array(draws))
        rows.append(validation_row(f"2 where: allocation error by tract, {name}", "2020 tract",
                                   "if nothing changed (multinomial from record shares)", "allocation_error",
                                   float(np.mean(draws)), low, high, REFERENCE_DRAWS, "mean and 95% range of the draws"))
        for reading, tables in years.items():
            if name != "structure-fire code" and reading != READINGS[0]:
                continue   # the non-fire calls do not depend on the reading
            errors = [fr.allocation_error(tract_counts(select(table), tracts), record) for table in tables]
            mean, low, high = range_note(errors)
            rows.append(validation_row(f"2 where: allocation error by tract, {name}", "2020 tract",
                                       f"generated year vs record, {reading}", "allocation_error", mean, low, high,
                                       len(tables), "mean and range over 20 generated years"))
            if name == "structure-fire code":
                pooled = tract_counts(pd.concat([select(table) for table in tables]), tracts)
                rows.append(validation_row(f"2 where: allocation error by tract, {name}", "2020 tract",
                                           f"20 pooled generated years vs record, {reading}", "allocation_error",
                                           fr.allocation_error(pooled, record), n=int(pooled.sum()),
                                           note="pattern difference with little generation noise left"))
                draws = [fr.allocation_error(pd.Series(rng.multinomial(int(record.sum()), pooled / pooled.sum()),
                                                       index=tracts), pooled) for _ in range(REFERENCE_DRAWS)]
                low, high = cr.percentile_interval(np.array(draws))
                rows.append(validation_row(f"2 where: allocation error by tract, {name}", "2020 tract",
                                           f"if FY2025 were drawn from the generated pattern, {reading}",
                                           "allocation_error", float(np.mean(draws)), low, high, REFERENCE_DRAWS,
                                           f"{int(record.sum())} calls drawn from the pooled generated shares; compare "
                                           "with the pooled row"))
                pooled_tables.append(pd.DataFrame({"census_tract": tracts, "reading": reading,
                                                   "record_share": (record / record.sum()).to_numpy(),
                                                   "generated_share": (pooled / pooled.sum()).to_numpy()}))
    return rows, pd.concat(pooled_tables, ignore_index=True)


def check_time(years: dict, templates: pd.DataFrame) -> list[dict]:
    """Check 3: hour-of-day shares, daily dispersion and hourly peak ratio of generated years against the record.

    Input: years, templates.
    Output: list of validation rows.
    """
    rng = np.random.default_rng(REFERENCE_SEED)
    record_shares = hour_shares(templates["hour"])
    tables = years[READINGS[0]]
    distances = [cr.total_variation_distance(hour_shares(table["call_time"].dt.hour), record_shares) for table in tables]
    mean, low, high = range_note(distances)
    rows = [validation_row("3 when: hour-of-day shares", "hour of day", "generated year vs record", "total_variation_distance",
                           mean, low, high, len(tables), "mean and range over 20 generated years")]
    size = int(np.mean([len(table) for table in tables]))
    draws = [cr.total_variation_distance(rng.multinomial(size, record_shares) / size, record_shares)
             for _ in range(REFERENCE_DRAWS)]
    low, high = cr.percentile_interval(np.array(draws))
    rows.append(validation_row("3 when: hour-of-day shares", "hour of day", "if nothing changed (multinomial from record shares)",
                               "total_variation_distance", float(np.mean(draws)), low, high, REFERENCE_DRAWS,
                               "a generated year of the same size drawn from the record's own shares"))
    record_statistics = day_and_hour_statistics(templates["call_received_at"])
    for metric, parameter_value in [("daily_variance_to_mean", REAL_PARAMETERS["daily_count_dispersion"]),
                                    ("peak_to_trough_ratio", REAL_PARAMETERS["peak_to_trough_ratio"])]:
        generated = [day_and_hour_statistics(table["call_time"])[metric] for table in tables]
        mean, low, high = range_note(generated)
        rows.append(validation_row(f"3 when: {metric}", "day" if metric.startswith("daily") else "hour of day",
                                   f"generated year, parameter {parameter_value}", metric, mean, low, high, len(tables),
                                   "mean and range over 20 generated years"))
        rows.append(validation_row(f"3 when: {metric}", "day" if metric.startswith("daily") else "hour of day",
                                   "record (templates)", metric, record_statistics[metric], n=len(templates),
                                   note=RECORD_TEMPLATE_NOTE))
    return rows


def record_fires(outcome: str = FIRE_OUTCOME) -> pd.DataFrame:
    """Fires of the fire record (2012-2025, exposure 0, located on a housing-stock parcel) of one outcome definition.

    Used by checks 2 and 4. Input: outcome ("building fires" or "all structure fires").
    Output: DataFrame of fire_rates.read_fires rows (census_tract, rate_group, age_class, era_class, ...).
    """
    return fr.outcome_fires(fr.read_fires(fr.read_housing_stock(verbose=False), verbose=False), outcome)


def record_fire_shares(fires: pd.DataFrame) -> pd.DataFrame:
    """Shares of the fire record's building fires by rate group and by class.

    Used by check 4. Input: fires (record_fires).
    Output: DataFrame: reading, dimension ("rate_group" / "class"), category, record_share. Class shares are among
            fires on buildings (no_building left out), with the age at the fire (ageing) or the era (construction era).
    """
    rows = []
    for reading in READINGS:
        groups = fires["rate_group"].value_counts(normalize=True)
        rows += [(reading, "rate_group", group, share) for group, share in groups.items()]
        on_buildings = fires[fires["rate_group"] != fr.NO_BUILDING_GROUP]
        classes = on_buildings[fr.CLASS_COLUMN[reading]].value_counts(normalize=True)
        rows += [(reading, "class", label, share) for label, share in classes.items()]
    return pd.DataFrame(rows, columns=["reading", "dimension", "category", "record_share"])


def working_fires_of(table: pd.DataFrame) -> pd.DataFrame:
    """The working fires (line-1 structure fires) of a generated or recorded table. Input: table with call_group, line."""
    return table[(table["call_group"] == GROUP_STRUCTURE_FIRE) & (table["line"] == LINE_WORKING_FIRE)]


def check_structure_fires(years: dict, inputs: dict, block_state: pd.DataFrame, fires: pd.DataFrame) -> list[dict]:
    """Check 4: share of line 1, and shares of working fires by rate group and class against the fire record's
    building fires and the model.

    Input: years, inputs, block_state (real), fires (record_fires, building fires). Output: list of validation rows.
    """
    rows = []
    record = record_fire_shares(fires)
    for reading, tables in years.items():
        structure = pd.concat([table[table["call_group"] == GROUP_STRUCTURE_FIRE] for table in tables])
        working = working_fires_of(structure)
        shares = [float((table.loc[table["call_group"] == GROUP_STRUCTURE_FIRE, "line"] == LINE_WORKING_FIRE).mean()) for table in tables]
        rows.append(validation_row("4 structure fires: line-1 share (new rule)", "fire", f"generated, {reading}", "line1_share",
                                   float((structure["line"] == LINE_WORKING_FIRE).mean()), min(shares), max(shares), len(structure),
                                   f"pooled 20 years; range over years; target all_units_stay_share "
                                   f"{REAL_PARAMETERS['all_units_stay_share']}"))
        existing = existing_building_rates(inputs["buildings"], block_state, reading, BASE_YEAR, inputs["rates"], inputs["factors"])
        model = pd.DataFrame({"rate_group": inputs["buildings"]["rate_group"], "class": existing["fire_class"],
                              "rate": existing["rate"] * inputs["level"][reading]})
        model_groups = model.groupby("rate_group")["rate"].sum()
        model_groups.loc[fr.NO_BUILDING_GROUP] = inputs["no_building_share"] * STRUCTURE_FIRES_2025
        model_groups = model_groups / model_groups.sum()
        model_classes = model.groupby("class")["rate"].sum() / model["rate"].sum()
        generated_groups = working["fire_rate_group"].value_counts(normalize=True)
        generated_classes = working.loc[working["fire_rate_group"] != fr.NO_BUILDING_GROUP, "fire_class"].value_counts(normalize=True)
        for dimension, generated, expected in [("rate_group", generated_groups, model_groups),
                                               ("class", generated_classes, model_classes)]:
            reference = record[(record["reading"] == reading) & (record["dimension"] == dimension)].set_index("category")["record_share"]
            for category in sorted(set(reference.index) | set(generated.index)):
                rows.append(validation_row(f"4 working fires: share by {dimension} (new rule)", "fire", f"generated, {reading}",
                                           f"share: {category}", float(generated.get(category, 0.0)),
                                           n=len(working), note=f"fire record building fires 2012-2025 {reference.get(category, 0.0):.4f}; "
                                                                f"model expected in the 2025 stock {expected.get(category, 0.0):.4f}"))
    return rows


def check_responses(inputs: dict, real_years: list[pd.DataFrame], scenarios: pd.DataFrame) -> tuple[list[dict], dict]:
    """Check 5: response to one parameter at a time from the real values (one full year each), and new housing in the
    real medium scenarios at 2045 under both readings.

    Input: inputs, real_years (the 20 real "ageing" years, for the real means), scenarios (read_scenarios).
    Output: (rows, examples). examples holds the 2045 tables of the real medium scenarios for the notebook.
    """
    real_parameters = scenarios.loc[REAL_SCENARIOS["ageing"]].to_dict()
    real_state = read_block_state(REAL_SCENARIOS["ageing"], BASE_YEAR)
    seed = [VALIDATION_SEED_BASE]
    real_medical = np.mean([(table["call_group"] == GROUP_MEDICAL).sum() for table in real_years])
    count_of = lambda table: {"working fires": len(working_fires_of(table)),
                              "units cancelled": int(((table["call_group"] == GROUP_STRUCTURE_FIRE) & (table["line"] == LINE_UNITS_CANCELLED)).sum()),
                              "not a structure fire": int((table["call_group"] == GROUP_NOT_STRUCTURE_FIRE).sum())}
    real_counts = pd.DataFrame([count_of(table) for table in real_years]).mean()
    rows = []
    year = generate_years({**real_parameters, "medical_rate_factor": RESPONSE_MEDICAL_FACTOR}, real_state,
                          RESPONSE_MEDICAL_YEAR, seed, inputs)[0]
    rows.append(validation_row("5 response: medical_rate_factor 1.6 at 2045, no growth", "county", "generated year",
                               "medical calls / real mean", (year["call_group"] == GROUP_MEDICAL).sum() / real_medical,
                               n=1, note=f"target {RESPONSE_MEDICAL_FACTOR}; group weight {year.attrs['expected']['medical_group_weight']:.3f}"))
    year = generate_years({**real_parameters, "peak_to_trough_ratio": RESPONSE_PEAK_RATIO}, real_state, BASE_YEAR, seed, inputs)[0]
    profile = inputs["template_hour_counts"]
    reweighted = profile * (profile / profile.mean()) ** year.attrs["expected"]["hour_weight_power"]
    rows.append(validation_row(f"5 response: peak_to_trough_ratio {RESPONSE_PEAK_RATIO}", "hour of day", "generated year",
                               "peak_to_trough_ratio", day_and_hour_statistics(year["call_time"])["peak_to_trough_ratio"],
                               n=1, note=f"target {RESPONSE_PEAK_RATIO}; the re-weighted template profile has "
                                         f"{reweighted.max() / reweighted.min():.3f}"))
    year = generate_years({**real_parameters, "daily_count_dispersion": RESPONSE_DISPERSION}, real_state, BASE_YEAR, seed, inputs)[0]
    rows.append(validation_row(f"5 response: daily_count_dispersion {RESPONSE_DISPERSION}", "day", "generated year", "daily_variance_to_mean",
                               day_and_hour_statistics(year["call_time"])["daily_variance_to_mean"], n=1,
                               note=f"target {RESPONSE_DISPERSION}"))
    expected_working = lambda table: sum(value for key, value in table.attrs["expected"].items() if key.startswith("working_fires_per_year"))
    for parameter, value, targets in [("structure_fire_rate_factor", RESPONSE_FIRE_FACTOR,
                                       {"working fires": RESPONSE_FIRE_FACTOR, "units cancelled": 1.0, "not a structure fire": 1.0}),
                                      ("all_units_stay_share", RESPONSE_STAY_SHARE,
                                       {"working fires": RESPONSE_STAY_SHARE / REAL_PARAMETERS["all_units_stay_share"],
                                        "units cancelled": (1 - RESPONSE_STAY_SHARE) / (1 - REAL_PARAMETERS["all_units_stay_share"]),
                                        "not a structure fire": 1.0})]:
        year = generate_years({**real_parameters, parameter: value}, real_state, BASE_YEAR, seed, inputs)[0]
        counts = count_of(year)
        for population, target in targets.items():
            rows.append(validation_row(f"5 response: {parameter} {value} (new rule)", "county", "generated year",
                                       f"{population}: calls / real mean", counts[population] / real_counts[population], n=counts[population],
                                       note=f"target {target:.3f}; real mean {real_counts[population]:.1f}; expected working fires "
                                            f"{expected_working(year):.1f} a year"))
    examples = {}
    for reading, scenario_id in REAL_SCENARIOS.items():
        parameters = scenarios.loc[scenario_id].to_dict()
        state = read_block_state(scenario_id, GROWTH_CHECK_YEAR)
        units = state.filter(regex=NEW_DWELLING_COLUMN.pattern).sum()
        target_calls = sum(state["residents_in_new_dwellings"].sum() * rate * DAYS_PER_YEAR
                           * (medical_group_weight(parameters["medical_rate_factor"], GROWTH_CHECK_YEAR) if group == GROUP_MEDICAL else 1.0)
                           for group, rate in inputs["group_rates_per_day"].items())   # stay share real: cancelled weight 1
        label = f"5 response: new housing, {scenario_id}, {GROWTH_CHECK_YEAR}"
        for ratio in [parameters["new_housing_fire_rate_ratio"], parameters["new_housing_fire_rate_ratio"] * NEW_HOUSING_RATIO_RESPONSE_FACTOR]:
            year = generate_years({**parameters, "new_housing_fire_rate_ratio": ratio}, state, GROWTH_CHECK_YEAR, seed, inputs)[0]
            new_dwellings = new_dwelling_rates(state, reading, GROWTH_CHECK_YEAR, ratio, inputs["new_housing_ratio"],
                                               inputs["rates"], inputs["factors"])
            scale = inputs["level"][reading] * parameters["all_units_stay_share"] * parameters["structure_fire_rate_factor"]
            by_class = (new_dwellings.groupby("fire_class")["rate"].sum() * scale).round(2).to_dict()
            rows.append(validation_row(label + " (new rule)", "new dwellings", f"new_housing_fire_rate_ratio {ratio:.4f}",
                                       "expected working fires a year in new dwellings",
                                       year.attrs["expected"]["working_fires_per_year_new_dwellings"],
                                       n=int((year["source"] == SOURCE_NEW_DWELLING).sum()),
                                       note=f"n = calls drawn in one year; expected by class {by_class}; new dwellings "
                                            f"{units.groupby(units.index.str.extract(NEW_DWELLING_COLUMN.pattern)[0].to_numpy()).sum().round(0).to_dict()}"))
            examples[(scenario_id, ratio)] = year
        year = examples[(scenario_id, parameters["new_housing_fire_rate_ratio"])]
        rows.append(validation_row(label, "new housing", "generated year", "calls from new housing (every group of B)",
                                   int((year["source"] == SOURCE_NEW_HOUSING).sum()), n=1,
                                   note=f"target {target_calls:.0f} = {state['residents_in_new_dwellings'].sum():.0f} new "
                                        "residents x county calls per resident x group weight"))
        new_points = year[year["from_new_housing"]]
        differs = int((sl.side_of_locations(new_points["longitude"], new_points["latitude"]) != new_points["side"]).sum())
        rows.append(validation_row(label, "new housing", "generated year", "calls whose point side differs from the block side",
                                   differs, n=len(new_points), note="random points in blocks that the 2026 city limits cut"))
    return rows, examples


def check_training_scenarios(inputs: dict, scenarios: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    """Check 6: three seeded training scenarios, the 28 sampled days at every stage year, expected vs generated per group.

    Interval of a group count over the days: variance mu_g x (1 + p_g x (d - 1)) for the calls of B (negative binomial day
    totals split by group shares p_g, dispersion d >= 1), plus mu_w for the Poisson working fires (in "structure fire").
    Input: inputs, scenarios (read_scenarios).
    Output: (rows, detail). detail: one row per scenario x stage x group: scenario_id, stage_year, call_group, expected,
            generated, z, inside_95.
    """
    training = scenarios[scenarios["scenario_set"] == "training"]
    chosen = np.random.default_rng(TRAINING_CHECK_SEED).choice(training.index.to_numpy(), TRAINING_CHECK_SCENARIOS, replace=False)
    days = sample_days(DAY_SAMPLE_SIZE, DAY_SAMPLE_SEED)
    rows, detail, tables = [], [], []
    for scenario_id in chosen:
        parameters = training.loc[scenario_id].to_dict()
        states = read_block_state(scenario_id)
        for stage_year in STAGE_YEARS:
            calls = generate_calls(parameters, states[states["stage_year"] == stage_year], stage_year, days,
                                   int(parameters["random_seed"]) + stage_year, inputs)
            tables.append(calls)
            expected = pd.Series(calls.attrs["expected_by_group_per_day"]) * len(days)
            generated = calls["call_group"].value_counts().reindex(expected.index, fill_value=0)
            working = pd.Series(0.0, index=expected.index)
            working[GROUP_STRUCTURE_FIRE] = calls.attrs["expected_working_fires_per_day"] * len(days)
            of_b = expected - working
            share = of_b / of_b.sum()
            dispersion = max(float(parameters["daily_count_dispersion"]), 1.0)
            variance = of_b * (1 + share * (dispersion - 1)) + working
            z = (generated - expected) / np.sqrt(variance)
            detail.append(pd.DataFrame({"scenario_id": scenario_id, "stage_year": stage_year, "call_group": expected.index,
                                        "expected": expected.to_numpy(), "generated": generated.to_numpy(),
                                        "z": z.to_numpy(), "inside_95": (z.abs() <= Z_95).to_numpy()}))
            rows.append(validation_row("6 training scenarios: 28 days per stage (new rule)", "scenario x stage",
                                       f"{scenario_id}, {stage_year}", "calls on 28 days: generated / expected",
                                       len(calls) / expected.sum(), n=len(calls),
                                       note=f"expected {expected.sum():.0f}; groups outside 95%: {int((z.abs() > Z_95).sum())} of "
                                            f"{len(z)}; from new housing {int(calls['from_new_housing'].sum())}"))
    detail = pd.concat(detail, ignore_index=True)
    rows.append(validation_row("6 training scenarios: 28 days per stage (new rule)", "scenario x stage x group", "all cells",
                               "share of group counts inside 95%", float(detail["inside_95"].mean()), n=len(detail),
                               note=f"scenarios {', '.join(chosen)} (seeded); expected about 0.95"))
    rows += contract_rows(tables, inputs["templates"], "training scenarios, 28 days x 5 stages")
    return rows, detail


def side_rows(inputs: dict) -> list[dict]:
    """How the simulator link's side rule (2026 city limits at the block's representative point) sits with the record.

    Input: inputs. Output: list of validation rows: blocks per side; blocks with incidents whose majority jurisdiction
    differs from their side; building parcels whose own location side differs from their block's side.
    """
    blocks, located, buildings = inputs["blocks"], inputs["located"], inputs["buildings"]
    majority = located.dropna(subset=["census_block"]).groupby("census_block")["side"].agg(lambda s: s.value_counts().index[0])
    parcel_side = sl.side_of_locations(buildings["longitude"], buildings["latitude"])
    block_side = buildings["census_block"].map(blocks["side"]).to_numpy()
    return [validation_row("0 side rule", "block", "simulator_link.side_of_locations at the representative point",
                           "blocks GFR", int((blocks["side"] == "GFR").sum()), n=len(blocks)),
            validation_row("0 side rule", "block", "majority jurisdiction of the block's located incidents",
                           "blocks whose majority jurisdiction differs from their side",
                           int((majority != blocks.loc[majority.index, "side"]).sum()), n=len(majority),
                           note="blocks with at least one located incident"),
            validation_row("0 side rule", "building parcel", "side of the parcel centroid", "parcels whose side differs from their block's side",
                           int((parcel_side != block_side).sum()), n=len(buildings),
                           note="a fire at such a parcel takes a template of its block's side")]


def distance_to_nearest_suppression_home_km(longitude, latitude) -> np.ndarray:
    """Straight-line distance from each point to the nearest home position of a suppression unit (units.csv), in km.

    Used by check 7 as a proxy of the travel the simulator found too long. Input: longitude, latitude (arrays, degrees).
    Output: array of km, one per point.
    """
    units = pd.read_csv(UNITS_CSV)
    homes = units[(units["category"] == cr.FIRE_SUPPRESSION) & units["home_lon"].notna()]
    homes = gpd.GeoDataFrame(geometry=gpd.points_from_xy(homes["home_lon"], homes["home_lat"]), crs=GEOGRAPHIC_CRS).to_crs(METRIC_CRS)
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(np.asarray(longitude, float), np.asarray(latitude, float)),
                              crs=GEOGRAPHIC_CRS).to_crs(METRIC_CRS)
    joined = gpd.sjoin_nearest(points, homes, distance_col="distance_m")
    return joined[~joined.index.duplicated(keep="first")]["distance_m"].to_numpy() / METRES_PER_KM


def distance_quantile_rows(label: str, calls: pd.DataFrame) -> list[dict]:
    """Distance from structure-fire-code calls to the nearest suppression-unit home: quantiles, all calls and by side.

    Used by placement_rows. Input: label (which calls), calls (with longitude, latitude, side).
    Output: list of validation rows (one per side and quantile).
    """
    distance = distance_to_nearest_suppression_home_km(calls["longitude"], calls["latitude"])
    side = calls["side"].to_numpy()
    rows = []
    for side_label, keep in [("all calls", np.ones(len(calls), dtype=bool)), ("GFR side", side == "GFR"), ("ACFR side", side == "ACFR")]:
        for metric, quantile in DISTANCE_QUANTILES.items():
            rows.append(validation_row(f"8 placement: distance to the nearest suppression-unit home, {side_label}", "call",
                                       label, metric, float(np.quantile(distance[keep], quantile)), n=int(keep.sum()),
                                       note="straight line; homes of the suppression units in units.csv"))
    return rows


def placement_rows(inputs: dict, years: list[pd.DataFrame], fires: pd.DataFrame) -> list[dict]:
    """Check 8: where structure-fire-code calls sit under the new rule, record beside generated.

    Address points (share of building parcels and of expected working fires with one); distance quantiles to the
    nearest suppression-unit home by side for all structure-fire-code calls, for working fires and for the other code
    calls; allocation error by tract of all code calls and of working fires (against the record's 67 a year and the fire
    record's building fires) beside the value expected by chance; the GFR side's share of code calls.
    Input: inputs, years (the 20 real "ageing" years), fires (record_fires, building fires).
    Output: list of validation rows (the old rule's distance rows come from the records file).
    """
    rng = np.random.default_rng(REFERENCE_SEED)
    buildings = inputs["buildings"]
    real_state = read_block_state(REAL_SCENARIOS["ageing"], BASE_YEAR)
    has_point = inputs["address_count"] > 0
    rates = existing_building_rates(buildings, real_state, "ageing", BASE_YEAR, inputs["rates"], inputs["factors"])["rate"].to_numpy()
    rows = [validation_row("8 placement: address points", "building parcel", "county address points matched on parcel id",
                           "share of building parcels with an address point", float(has_point.mean()), n=len(buildings)),
            validation_row("8 placement: address points", "building parcel", "weighted by expected working fires (ageing, real 2025)",
                           "share of expected working fires on buildings with an address point",
                           float(rates[has_point].sum() / rates.sum()), n=len(buildings))]
    templates = inputs["templates"]
    record = templates[templates["call_group"].isin(STRUCTURE_FIRE_CODE_GROUPS)]
    generated = pd.concat([table[table["call_group"].isin(STRUCTURE_FIRE_CODE_GROUPS)] for table in years], ignore_index=True)
    is_working = lambda frame: ((frame["call_group"] == GROUP_STRUCTURE_FIRE) & (frame["line"] == LINE_WORKING_FIRE)).to_numpy(dtype=bool)
    for label, calls in [("record, whole year", record), ("generated, new rule", generated),
                         ("record, working fires", record[is_working(record)]), ("generated, new rule, working fires", generated[is_working(generated)]),
                         ("record, other code calls", record[~is_working(record)]),
                         ("generated, new rule, other code calls", generated[~is_working(generated)])]:
        rows += distance_quantile_rows(label, calls)
    tracts = pd.Index(sorted(inputs["blocks"]["census_tract"].unique()), name="census_tract")
    comparisons = [("all structure-fire-code calls", generated, tract_counts(record, tracts)),
                   ("working fires vs the record's working fires", generated[is_working(generated)], tract_counts(record[is_working(record)], tracts)),
                   ("working fires vs the fire record's building fires", generated[is_working(generated)],
                    fires.groupby("census_tract").size().reindex(tracts, fill_value=0).astype(float))]
    for label, calls, reference in comparisons:
        pooled = tract_counts(calls, tracts)
        draws = [fr.allocation_error(pd.Series(rng.multinomial(int(reference.sum()), pooled / pooled.sum()), index=tracts), pooled)
                 for _ in range(REFERENCE_DRAWS)]
        low, high = cr.percentile_interval(np.array(draws))
        rows.append(validation_row(f"8 placement: allocation error by tract, {label}", "2020 tract", "20 pooled generated years, new rule",
                                   "allocation_error", fr.allocation_error(pooled, reference), low, high, int(reference.sum()),
                                   note=f"ci = 95% range if the record were drawn from the generated pattern (mean {np.mean(draws):.4f})"))
    rows.append(validation_row("8 placement: GFR side share of structure-fire-code calls", "call", "20 pooled generated years, new rule",
                               "share GFR", float((generated["side"] == "GFR").mean()), n=len(generated),
                               note=f"record {float((record['side'] == 'GFR').mean()):.4f} of {len(record)} calls"))
    return rows


def placement_evidence(inputs: dict, years: list[pd.DataFrame]) -> pd.DataFrame:
    """Distance to the nearest suppression-unit home of the sets of calls that motivate the two-population rule, with
    Mann-Whitney comparisons, per side (inside / outside the 2026 city limits, side_of_locations of each point).

    Sets: dispatch record (fiscal year 2025) all units stayed / units cancelled / not a structure fire; fire record
    2012-2025 (located rows of building_fires.parquet, exposure 0) building fires and all structure fires, once for all
    departments and once for GFR and ACFR only; generated under the new rule, working fires and other code calls (20
    years pooled).
    Used by write_all_outputs (call_placement_evidence.csv) and the notebook.
    Input: inputs, years (the 20 real "ageing" years).
    Output: DataFrame, one row per side x set (row_type "distance": n, median_km, p75_km, p90_km) and per side x
            comparison (row_type "mann_whitney": set, compared_with, n, n_compared, p_value).
    """
    templates = inputs["templates"]
    record = templates[templates["call_group"].isin(STRUCTURE_FIRE_CODE_GROUPS)]
    line = record["line"]
    raw = pd.read_parquet(fr.BUILDING_FIRES_PARQUET, columns=["exposure_number", "fire_class", "department_id", "longitude", "latitude"])
    located = raw[(raw["exposure_number"] == fr.FIRST_EXPOSURE) & raw["longitude"].notna() & raw["latitude"].notna()]
    main = located["department_id"].astype(str).isin(FIRE_RECORD_MAIN_DEPARTMENTS)
    building = located["fire_class"].isin(fr.OUTCOMES["building fires"])
    structure = located["fire_class"].isin(fr.OUTCOMES["all structure fires"])
    generated = pd.concat([table[table["call_group"].isin(STRUCTURE_FIRE_CODE_GROUPS)] for table in years], ignore_index=True)
    working = (generated["call_group"] == GROUP_STRUCTURE_FIRE) & (generated["line"] == LINE_WORKING_FIRE)
    sets = {"dispatch: all units stayed": record[line == LINE_WORKING_FIRE],
            "dispatch: units cancelled": record[line == LINE_UNITS_CANCELLED],
            "dispatch: not a structure fire": record[record["call_group"] == GROUP_NOT_STRUCTURE_FIRE],
            "dispatch: other code calls (cancelled + not a structure fire)": record[~(line == LINE_WORKING_FIRE).fillna(False).to_numpy(dtype=bool)],
            "fire record: building fires, all departments": located[building],
            "fire record: all structure fires, all departments": located[structure],
            "fire record: building fires, GFR and ACFR": located[building & main],
            "fire record: all structure fires, GFR and ACFR": located[structure & main],
            "generated (new rule): working fires": generated[working],
            "generated (new rule): other code calls": generated[~working]}
    distances = {}
    rows = []
    for name, calls in sets.items():
        distance = distance_to_nearest_suppression_home_km(calls["longitude"], calls["latitude"])
        side = np.where(sl.in_city_limits(calls["longitude"], calls["latitude"]), "inside city limits", "outside city limits")
        for side_label in ["inside city limits", "outside city limits"]:
            values = distance[side == side_label]
            distances[(name, side_label)] = values
            rows.append({"row_type": "distance", "side": side_label, "set": name, "compared_with": "", "n": len(values),
                         "n_compared": np.nan, "median_km": np.median(values), "p75_km": np.quantile(values, 0.75),
                         "p90_km": np.quantile(values, 0.9), "p_value": np.nan})
    comparisons = [("dispatch: all units stayed", "dispatch: other code calls (cancelled + not a structure fire)"),
                   ("dispatch: units cancelled", "dispatch: not a structure fire"),
                   ("fire record: building fires, all departments", "dispatch: all units stayed"),
                   ("fire record: building fires, GFR and ACFR", "dispatch: all units stayed"),
                   ("fire record: all structure fires, all departments", "dispatch: other code calls (cancelled + not a structure fire)"),
                   ("fire record: all structure fires, GFR and ACFR", "dispatch: other code calls (cancelled + not a structure fire)"),
                   ("generated (new rule): working fires", "dispatch: all units stayed"),
                   ("generated (new rule): other code calls", "dispatch: other code calls (cancelled + not a structure fire)")]
    for side_label in ["inside city limits", "outside city limits"]:
        for first, second in comparisons:
            a, b = distances[(first, side_label)], distances[(second, side_label)]
            rows.append({"row_type": "mann_whitney", "side": side_label, "set": first, "compared_with": second, "n": len(a),
                         "n_compared": len(b), "median_km": np.nan, "p75_km": np.nan, "p90_km": np.nan,
                         "p_value": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)})
    return pd.DataFrame(rows)


def old_rule_rows() -> list[dict]:
    """The frozen validation rows of the old rule and of the two adjustments tested under it (records, not re-run).

    Input: OLD_RULE_RECORDS_CSV. Output: list of validation rows (dicts).
    """
    return pd.read_csv(OLD_RULE_RECORDS_CSV).to_dict("records")


def provenance_record(inputs: dict, scenario_row: dict, scenario_id: str, stage_year: int, seed: int, n_days: int) -> dict:
    """Where a generated table comes from: scenario and its parameter values, reading, stage year, seed, days, input
    fingerprint and code hashes.

    Used by write_generated_year. Output: dict (JSON-serialisable).
    """
    parameters = {name: (scenario_row[name] if isinstance(scenario_row[name], str) else float(scenario_row[name]))
                  for name in REQUIRED_PARAMETERS}
    return {"scenario_id": scenario_id, "reading": scenario_row["age_reading"], "stage_year": int(stage_year), "seed": int(seed),
            "days": int(n_days), "parameters": parameters, "inputs_fingerprint": inputs["fingerprint"], "code_sha256": code_hashes()}


def write_generated_year(table: pd.DataFrame, path: Path, inputs: dict, scenario_row: dict, scenario_id: str,
                         stage_year: int, seed: int, n_days: int) -> dict:
    """Write a generated table as parquet with its provenance in the schema metadata.

    Used by run_checks for the saved real-2025 years. The data columns are those of generate_calls.
    Input: table, path, inputs, scenario_row (its parameters are recorded), scenario_id, stage_year, seed, n_days.
    Output: the provenance record plus file and rows (one entry of provenance.json).
    """
    record = provenance_record(inputs, scenario_row, scenario_id, stage_year, seed, n_days)
    arrow = pa.Table.from_pandas(table, preserve_index=False)
    arrow = arrow.replace_schema_metadata({**(arrow.schema.metadata or {}), PROVENANCE_METADATA_KEY: json.dumps(record).encode()})
    pq.write_table(arrow, path)
    return {"file": Path(path).name, **record, "rows": len(table)}


def write_provenance(records: list[dict], inputs: dict) -> None:
    """Write generated_calls/provenance.json: the input files with their hashes and one entry per saved file.

    Used by run_checks. Input: records (write_generated_year), inputs. Output: None.
    """
    content = {"generator": Path(__file__).name, "inputs_fingerprint": inputs["fingerprint"], "input_files": inputs["input_hashes"],
               "code_sha256": code_hashes(), "files": records}
    PROVENANCE_JSON.write_text(json.dumps(content, indent=2))
    print(f"  wrote {PROVENANCE_JSON} ({len(records)} files)")


def verify_generated_file(path: Path) -> bool:
    """True when a saved table was produced by the present generator: its parquet metadata names the present input
    fingerprint and code hashes. The simulator runs can refuse a file for which this is False.

    Input: path (a parquet written by write_generated_year). Output: bool.
    """
    metadata = pq.read_schema(path).metadata or {}
    if PROVENANCE_METADATA_KEY not in metadata:
        return False
    record = json.loads(metadata[PROVENANCE_METADATA_KEY])
    return record["inputs_fingerprint"] == input_fingerprint()[0] and record["code_sha256"] == code_hashes()


def provenance_rows(seeds: list[int]) -> list[dict]:
    """Check "provenance": the saved real-2025 years verified against the present generator.

    Input: seeds. Output: list of validation rows.
    """
    files = [GENERATED_CALLS_DIR / f"real_2025_ageing_seed{seed}.parquet" for seed in seeds]
    verified = sum(verify_generated_file(path) for path in files if path.exists())
    return [validation_row("0 provenance", "file", "verify_generated_file", "saved years produced by the present generator",
                           verified, n=len(files), note=f"input fingerprint {input_fingerprint()[0][:16]}...; see {PROVENANCE_JSON.name}")]


def defaults_rows(inputs: dict, scenarios: pd.DataFrame) -> list[dict]:
    """Check "defaults used": every replacement of a missing value, counted at the real state and at 2045 of the real
    medium scenarios, both readings.

    Counts: buildings given rate 0 (no fitted rate, no exposure), tract factor 1 (no fitted factor), the county stock
    ratio (block not in the state); new dwellings given tract factor 1; templates of the re-drawn calls on the county
    place ratio (outside every block, block not in the state, block with fewer than 30 real residents); rows of the rate
    table without a rate (no exposure in the fit).
    Input: inputs, scenarios. Output: list of validation rows.
    """
    rows = []
    for reading in READINGS:
        missing_rates = int(inputs["rates"][reading].isna().sum())
        rows.append(validation_row("0 defaults used", "rate table row", f"{FIRE_OUTCOME}, {reading}", "rows without a fitted rate",
                                   missing_rates, n=len(inputs["rates"][reading]), note="a building of such a row with exposure raises"))
    other = inputs["templates"][~working_fire_mask(inputs["templates"])]
    for scenario_id in REAL_SCENARIOS.values():
        reading = scenarios.loc[scenario_id, "age_reading"]
        for stage_year in [BASE_YEAR, GROWTH_CHECK_YEAR]:
            state = read_block_state(scenario_id, stage_year)
            label = f"{scenario_id}, {stage_year}"
            existing = existing_building_rates(inputs["buildings"], state, reading, stage_year, inputs["rates"], inputs["factors"])
            new = new_dwelling_rates(state, reading, stage_year, scenarios.loc[scenario_id, "new_housing_fire_rate_ratio"],
                                     inputs["new_housing_ratio"], inputs["rates"], inputs["factors"])
            for name, count in existing.attrs["defaults"].items():
                rows.append(validation_row("0 defaults used", "building", label, name, count, n=len(inputs["buildings"])))
            for name, count in new.attrs["defaults"].items():
                rows.append(validation_row("0 defaults used", "new-dwelling cell", label, name, count, n=len(new)))
            place, _ = place_weights(state)
            in_state = other["census_block"].isin(state["census_block"])
            real = other["census_block"].map(state.set_index("census_block")["residents_real_2025"])
            for name, count in [("county place ratio: template outside every block", int(other["census_block"].isna().sum())),
                                ("county place ratio: block not in the state", int((other["census_block"].notna() & ~in_state).sum())),
                                ("county place ratio: block with fewer than 30 real residents", int((in_state & (real < MIN_BLOCK_RESIDENTS)).sum()))]:
                rows.append(validation_row("0 defaults used", "template", label, name, count, n=len(other),
                                           note="declared rule: these templates follow the county ratio"))
    return rows


def stream_rows(inputs: dict, scenarios: pd.DataFrame) -> list[dict]:
    """Proofs of the per-day random streams on the real ageing row (value 1 = true, 0 = false).

    Input: inputs, scenarios. Output: list of validation rows: a day alone equals the same day inside a list; two days
    differ; two stage years differ for the same seed and inputs; the same seed and inputs repeat exactly.
    """
    row = scenarios.loc[REAL_SCENARIOS["ageing"]].to_dict()
    state = read_block_state(REAL_SCENARIOS["ageing"], BASE_YEAR)
    days = sample_days(DAY_SAMPLE_SIZE, DAY_SAMPLE_SEED)
    day, other_day = days[STREAM_CHECK_DAY], days[STREAM_CHECK_DAY + 1]
    in_list = generate_calls(row, state, BASE_YEAR, days, STREAM_CHECK_SEED, inputs)
    alone = generate_calls(row, state, BASE_YEAR, [day], STREAM_CHECK_SEED, inputs)
    of_day = in_list[in_list["call_time"].dt.normalize() == day].reset_index(drop=True)
    second = in_list[in_list["call_time"].dt.normalize() == other_day].reset_index(drop=True)
    later_stage = generate_calls(row, state, STAGE_YEARS[1], [day], STREAM_CHECK_SEED, inputs)
    repeat = generate_calls(row, state, BASE_YEAR, days, STREAM_CHECK_SEED, inputs)
    sequence = lambda calls: list(zip(calls["template_incident_id"], calls["call_time"].dt.time))
    proofs = [("a day alone equals the same day inside the 28 days", alone.reset_index(drop=True).equals(of_day), len(alone)),
              ("two days have different calls (templates and times of day)", sequence(of_day) != sequence(second), len(second)),
              (f"stage years {BASE_YEAR} and {STAGE_YEARS[1]} differ (same seed, same state)",
               sequence(alone) != sequence(later_stage), len(later_stage)),
              ("same seed, stage and inputs repeat exactly", repeat.equals(in_list), len(repeat))]
    return [validation_row("0 random streams (per day)", "day", f"real_medium_ageing, seed {STREAM_CHECK_SEED}, day {day.date()}",
                           claim, float(holds), n=n, note="1 = holds") for claim, holds, n in proofs]


def unstated_block_rows(inputs: dict, scenarios: pd.DataFrame) -> list[dict]:
    """Working fires a year of the buildings in blocks the population table does not hold, before (stock weight 1) and
    after (the scenario's county stock ratio), at the real state and in two scenarios far from a population factor of 1.

    Input: inputs, scenarios. Output: list of validation rows.
    """
    buildings = inputs["buildings"]
    training = scenarios[scenarios["scenario_set"] == "training"]
    far = [(training["population_2025_factor"] - 1).abs().idxmax(), (scenarios["population_2025_factor"] - 1).abs().idxmax()]
    rows = []
    for scenario_id in [REAL_SCENARIOS["ageing"]] + far:
        parameters, state = scenarios.loc[scenario_id], read_block_state(scenario_id, BASE_YEAR)
        reading = parameters["age_reading"]
        outside = ~buildings["census_block"].isin(state["census_block"]).to_numpy()
        rates = existing_building_rates(buildings, state, reading, BASE_YEAR, inputs["rates"], inputs["factors"])["rate"]
        after = float(rates[outside].sum() * inputs["level"][reading] * parameters["structure_fire_rate_factor"]
                      * parameters["all_units_stay_share"])
        ratio = float((state["existing_stock_weight"] * state["residents_real_2025"]).sum() / state["residents_real_2025"].sum())
        rows.append(validation_row("0 buildings in blocks without a state", "building", f"{scenario_id}, {BASE_YEAR}",
                                   "working fires a year, after (county stock ratio)", after, n=int(outside.sum()),
                                   note=f"before (stock weight 1) {after / ratio:.2f}; county stock ratio {ratio:.4f}; "
                                        f"population_2025_factor {parameters['population_2025_factor']:.3f}"))
    return rows


def contract_rows(tables: list[pd.DataFrame], templates: pd.DataFrame, label: str = "20 real years, ageing") -> list[dict]:
    """Input contract of the simulator link: unique call_id, known template, location, factor above 0.

    Input: tables (generated tables), templates, label (which tables). Output: list of validation rows (violations).
    """
    known = set(templates["template_incident_id"])
    problems = {"duplicate call_id": sum(int(table["call_id"].duplicated().sum()) for table in tables),
                "template not a FY2025 template": sum(int((~table["template_incident_id"].isin(known)).sum()) for table in tables),
                "missing longitude or latitude": sum(int(table[["longitude", "latitude"]].isna().any(axis=1).sum()) for table in tables),
                "scene_time_factor not above 0": sum(int((table["scene_time_factor"] <= 0).sum()) for table in tables)}
    return [validation_row("0 input contract of the simulator link", "call", label, problem, count,
                           n=sum(len(table) for table in tables), note="violations, 0 expected")
            for problem, count in problems.items()]


def run_checks(inputs: dict | None = None, save_years: bool = True) -> dict:
    """All checks of test V4: the real rows at 2025 (20 years per reading), the responses, the training scenarios.

    Used by main() and the notebook.
    Input: inputs (load_generator_inputs, read when None), save_years (write the 20 "ageing" years as parquet).
    Output: dict with validation (DataFrame; the old rule's frozen rows at the end), years (reading -> list of tables),
            pooled_fire_shares, examples, scenario_check, evidence (DataFrames), seconds_per_year.
    """
    inputs = load_generator_inputs() if inputs is None else inputs
    scenarios = read_scenarios()
    for reading, scenario_id in REAL_SCENARIOS.items():
        real_values = {**REAL_PARAMETERS, "new_housing_fire_rate_ratio": inputs["new_housing_ratio"]}
        table_values = scenarios.loc[scenario_id, PARAMETER_COLUMNS].astype(float)
        assert np.allclose(table_values, [real_values[column] for column in PARAMETER_COLUMNS]), table_values
        assert scenarios.loc[scenario_id, "age_reading"] == reading
    seeds = list(range(VALIDATION_SEED_BASE, VALIDATION_SEED_BASE + VALIDATION_YEARS))
    years, started = {}, time.perf_counter()
    for reading, scenario_id in REAL_SCENARIOS.items():
        years[reading] = generate_years(scenarios.loc[scenario_id].to_dict(), read_block_state(scenario_id, BASE_YEAR),
                                        BASE_YEAR, seeds, inputs)
    seconds_per_year = (time.perf_counter() - started) / (len(READINGS) * VALIDATION_YEARS)
    print(f"  generated {len(READINGS) * VALIDATION_YEARS} years, {seconds_per_year:.2f} s per year")
    if save_years:
        GENERATED_CALLS_DIR.mkdir(parents=True, exist_ok=True)
        records = []
        for seed, table in zip(seeds, years[READINGS[0]]):
            name = f"real_2025_ageing_seed{seed}.parquet"
            records.append(write_generated_year(table, GENERATED_CALLS_DIR / name, inputs, scenarios.loc[REAL_SCENARIOS["ageing"]].to_dict(),
                                                REAL_SCENARIOS["ageing"], BASE_YEAR, seed, DAYS_PER_YEAR))
        write_provenance(records, inputs)
        print(f"  saved {VALIDATION_YEARS} years to {GENERATED_CALLS_DIR} with provenance")
    templates = inputs["templates"]
    tracts = pd.Index(sorted(inputs["blocks"]["census_tract"].unique()), name="census_tract")
    allocation_rows, pooled = check_allocation(years, templates, tracts)
    response_rows, examples = check_responses(inputs, years[READINGS[0]], scenarios)
    training_rows, scenario_check = check_training_scenarios(inputs, scenarios)
    fires = record_fires()
    rows = (stream_rows(inputs, scenarios) + defaults_rows(inputs, scenarios) + provenance_rows(seeds)
            + unstated_block_rows(inputs, scenarios) + side_rows(inputs)
            + contract_rows(years[READINGS[0]], templates) + check_counts(years, templates)
            + allocation_rows + check_time(years, templates)
            + check_structure_fires(years, inputs, read_block_state(REAL_SCENARIOS["ageing"], BASE_YEAR), fires)
            + response_rows + training_rows + placement_rows(inputs, years[READINGS[0]], fires))
    rows.append(validation_row("run time", "generated year", "generate_calls, 365 days", "seconds per year",
                               seconds_per_year, n=len(READINGS) * VALIDATION_YEARS))
    validation = pd.DataFrame(rows + old_rule_rows())
    return {"validation": validation, "years": years, "pooled_fire_shares": pooled, "examples": examples,
            "scenario_check": scenario_check, "evidence": placement_evidence(inputs, years[READINGS[0]]),
            "seconds_per_year": seconds_per_year}


def real_medium_expectations(inputs: dict, scenarios: pd.DataFrame) -> pd.DataFrame:
    """Expected calls a year of the two real medium scenarios at every stage year, from plan_calls (no drawing).

    Used by write_all_outputs (call_expectations_real_medium.csv, a table for the page) and the notebook.
    Input: inputs (load_generator_inputs), scenarios (read_scenarios).
    Output: DataFrame, one row per scenario (real_medium_ageing, real_medium_era) and stage year (2025-2045):
            scenario_id, age_reading, stage_year, residents, residents_in_new_dwellings, new_dwellings (built after
            2025, all kinds), then expected calls a year: working_fires_existing_buildings, working_fires_new_dwellings,
            working_fires_no_building, working_fires_total, structure_fires_units_cancelled_total,
            structure_fire_code_not_a_fire_total, other_calls_existing_areas, other_calls_new_housing, other_calls_total
            (every call of B, the two code groups included), medical_calls_total.
    """
    rows = []
    for reading, scenario_id in REAL_SCENARIOS.items():
        parameters = scenarios.loc[scenario_id].to_dict()
        states = read_block_state(scenario_id)
        for stage_year in STAGE_YEARS:
            state = states[states["stage_year"] == stage_year]
            plan = plan_calls(parameters, state, stage_year, inputs)
            expected, by_group = plan["expected"], plan["expected_by_group_per_day"]
            new_columns = [column for column in state.columns
                           if NEW_DWELLING_COLUMN.match(column) and int(NEW_DWELLING_COLUMN.match(column).group(2)) <= stage_year]
            working = {"working_fires_existing_buildings": expected["working_fires_per_year_buildings"],
                       "working_fires_new_dwellings": expected["working_fires_per_year_new_dwellings"],
                       "working_fires_no_building": expected["working_fires_per_year_no_building"]}
            working_total = sum(working.values())
            other = {"other_calls_existing_areas": expected["other_calls_per_day_existing"] * DAYS_PER_YEAR,
                     "other_calls_new_housing": expected["other_calls_per_day_new_housing"] * DAYS_PER_YEAR}
            rows.append({"scenario_id": scenario_id, "age_reading": reading, "stage_year": stage_year,
                         "residents": float(state["residents"].sum()),
                         "residents_in_new_dwellings": float(state["residents_in_new_dwellings"].sum()),
                         "new_dwellings": float(state[new_columns].to_numpy().sum()), **working,
                         "working_fires_total": working_total,
                         "structure_fires_units_cancelled_total": by_group[GROUP_STRUCTURE_FIRE] * DAYS_PER_YEAR - working_total,
                         "structure_fire_code_not_a_fire_total": by_group[GROUP_NOT_STRUCTURE_FIRE] * DAYS_PER_YEAR,
                         **other, "other_calls_total": sum(other.values()),
                         "medical_calls_total": by_group[GROUP_MEDICAL] * DAYS_PER_YEAR})
    return pd.DataFrame(rows)


def template_ranges(templates: pd.DataFrame) -> pd.DataFrame:
    """Busiest-over-quietest hour ratio and daily variance-to-mean of the templates, by year, month, half-year and side.

    The same spans as call_rates part 2, step 2, now on the calls this layer generates; basis of the ranges of
    peak_to_trough_ratio and daily_count_dispersion. Reuses call_rates.demand_ranges.
    Input: templates (build_templates).
    Output: long DataFrame like parameter_ranges_fy2025.csv: parameter, scope ("medical templates" / "all templates"),
            slice_type, slice, value, n, unit, note. Sides are the record's jurisdiction (GFR / ACFR).
    """
    received = templates["call_received_at"]
    frame = pd.DataFrame({"is_medical": (templates["call_group"] == GROUP_MEDICAL).to_numpy(),
                          "date": received.dt.normalize().to_numpy(), "month": received.dt.to_period("M").to_numpy(),
                          "hour": received.dt.hour.to_numpy(), "side": templates["side"].to_numpy(),
                          "period": np.where(received < cr.CHECK_PERIOD_START, cr.FITTING_MONTHS_LABEL,
                                             cr.CHECK_MONTHS_LABEL)})
    ranges = cr.demand_ranges(frame)
    ranges["scope"] = ranges["scope"].str.replace("incidents", "templates")
    return ranges


def files_table() -> pd.DataFrame:
    """One row per output file with what a row is, its row count and its columns.

    Used by write_all_outputs. Input: the files in OUTPUT_FILES. Output: DataFrame file, row_meaning, rows, columns.
    """
    rows = []
    for file_name, meaning in OUTPUT_FILES.items():
        path = SCENARIO_DIR / file_name
        if path.exists():
            table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
            rows.append({"file": file_name, "row_meaning": meaning, "rows": len(table), "columns": "; ".join(table.columns)})
        else:
            rows.append({"file": file_name, "row_meaning": meaning, "rows": len(OUTPUT_FILES),
                         "columns": "file; row_meaning; rows; columns"})
    rows.append({"file": "generated_calls/real_2025_ageing_seed<k>.parquet", "row_meaning": "one synthetic call",
                 "rows": np.nan, "columns": "columns of generate_calls; one file per seed 1000-1019; provenance in the parquet metadata"})
    rows.append({"file": "generated_calls/provenance.json", "row_meaning": "one saved year (files list) with seed, reading, parameters",
                 "rows": np.nan, "columns": "generator; inputs_fingerprint; input_files; code_sha256; files"})
    return pd.DataFrame(rows)


def write_all_outputs(inputs: dict, checks: dict) -> None:
    """Write templates, left-out table, sampled days, validation table and file list.

    Used by main() and the notebook. Input: inputs (load_generator_inputs), checks (run_checks). Output: None.
    """
    write_output(inputs["templates"], "call_generator_templates.parquet")
    write_output(inputs["left_out"], "call_generator_left_out.csv")
    write_output(template_ranges(inputs["templates"]), "call_template_ranges_fy2025.csv")
    days = sample_days(DAY_SAMPLE_SIZE, DAY_SAMPLE_SEED)
    write_output(pd.DataFrame({"day": days.date, "weekday": days.day_name(), "month": days.month}), "call_generator_days.csv")
    write_output(checks["validation"], "call_generator_validation.csv")
    write_output(checks["scenario_check"], "call_generator_scenario_check.csv")
    write_output(real_medium_expectations(inputs, read_scenarios()), "call_expectations_real_medium.csv")
    write_output(checks["evidence"], "call_placement_evidence.csv")
    write_output(files_table(), "call_generator_files.csv")


def run_self_checks() -> None:
    """Small assert checks of the weight and day helpers. Input: none. Output: None; raises AssertionError on a fault."""
    weights, power = hour_weights(np.arange(1.0, 25.0), np.arange(24), REAL_PARAMETERS["peak_to_trough_ratio"])
    target_weights, _ = hour_weights(np.arange(1.0, 25.0), np.arange(24), 2 * REAL_PARAMETERS["peak_to_trough_ratio"],
                                     reference_ratio=24.0)
    reweighted = np.arange(1.0, 25.0) * target_weights
    assert np.isclose(reweighted.max() / reweighted.min(), 2 * REAL_PARAMETERS["peak_to_trough_ratio"])
    assert power == 0.0 and np.allclose(weights, 1.0)
    assert np.isclose(medical_group_weight(1.6, 2045), 1.6) and medical_group_weight(1.6, 2025) == 1.0
    days = sample_days(DAY_SAMPLE_SIZE, DAY_SAMPLE_SEED)
    assert len(days) == DAY_SAMPLE_SIZE and set(days.dayofweek.value_counts()) == {4}
    assert days.month.value_counts().min() >= 2 and days.month.nunique() == MONTHS_PER_YEAR
    state = pd.DataFrame({"census_block": ["a", "b"], "residents": [200.0, 10.0], "residents_in_new_dwellings": [50.0, 0.0],
                          "residents_real_2025": [100.0, 10.0]})
    place, county = place_weights(state)
    assert np.isclose(place["a"], 1.5) and np.isclose(place["b"], county) and np.isclose(county, 160 / 110)
    try:
        complete = {**REAL_PARAMETERS, "new_housing_fire_rate_ratio": SELF_CHECK_NEW_HOUSING_RATIO}
        generate_calls({name: complete[name] for name in REQUIRED_PARAMETERS if name != "scene_duration_factor"},
                       pd.DataFrame(), BASE_YEAR, [], 0, inputs={})
        raise AssertionError("a missing parameter did not raise")
    except KeyError as error:
        assert "scene_duration_factor" in str(error)
    buildings = pd.DataFrame({"rate_group": ["house"], "known_year_built": pd.array([1990], dtype="Int64"), "units": [1.0],
                              "census_block": ["a"], "census_tract": ["t"]})
    state = pd.DataFrame({"census_block": ["a"], "existing_stock_weight": [1.0], "residents_real_2025": [50.0]})
    empty_rates = {"ageing": pd.Series(dtype=float, index=pd.MultiIndex.from_tuples([], names=["rate_group", "class"]))}
    try:
        existing_building_rates(buildings, state, "ageing", BASE_YEAR, empty_rates, {"ageing": pd.Series({"t": 1.0})})
        raise AssertionError("a building with exposure and no fitted rate did not raise")
    except ValueError:
        pass
    state_with_gap = pd.DataFrame({"census_block": ["120010002011000"], "new_house_2030": [np.nan]})
    try:
        new_dwelling_rates(state_with_gap, "ageing", 2030, SELF_CHECK_NEW_HOUSING_RATIO, SELF_CHECK_NEW_HOUSING_RATIO,
                           {"ageing": pd.Series(dtype=float)}, {"ageing": pd.Series(dtype=float)})
        raise AssertionError("a missing count of new dwellings did not raise")
    except ValueError as error:
        assert "new_house_2030" in str(error) and "120010002011000" in str(error)
    print("self checks passed (hour weight power 0 at the real value, medical weight, 28 spread days, place weights, "
          "missing parameter raises, exposed building without a fitted rate raises, missing new-dwelling count raises)")


def main() -> dict:
    """Self checks, inputs, checks, outputs. Used when this file is run with Python. Output: dict of results."""
    run_self_checks()
    inputs = load_generator_inputs()
    checks = run_checks(inputs)
    write_all_outputs(inputs, checks)
    with pd.option_context("display.width", 250, "display.max_colwidth", 120, "display.max_rows", 300):
        print(checks["validation"].round(4).to_string(index=False))
    return {"inputs": inputs, "checks": checks}


if __name__ == "__main__":
    main()
