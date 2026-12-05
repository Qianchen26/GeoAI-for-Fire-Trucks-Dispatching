"""Where growth lands: hindcast of the housing-landing part of the scenario generator (validation test V1).

A self-contained script. It learns from the dwellings built in 2011-2018 where dwellings get built, predicts where the
dwellings of 2019-2025 landed (the amount is given, only "where" is scored), and compares five methods at 2020 census
block, block group and tract level:
    naive A  block persistence        share = block's new dwellings in the 8 years before
    naive B  block-group persistence  block group keeps its share, spread over its blocks by undeveloped acres
    naive C  land only                share = undeveloped acres
    simple model     Poisson regression on start-of-period features
    learned surface  gradient-boosted trees with Poisson loss, settings chosen by tract cross-validation on 2011-2018
Two supporting pieces: (A) dwellings built 2010-2019 x persons per dwelling against the tract change in residents
2010-2020; (B) the learned surface fitted on both periods and predicted from the state at the end of 2025, with three
zones (core, edge, west corridor).
Land rules. LAND_RULE_MAIN: "undeveloped acres" at a state (end of 2010, 2018 or 2025) is the land of every parcel with
no building at that state, except parcels flagged as likely replaced buildings: built after the state year in a block
that, at that state, has no vacant or farm land and a dwelling density above the state's 75th percentile (the flag is
computed separately for each state from that state's own conditions). LAND_RULE_NO_LATER ("no later information in
the fit"): as the main rule, but at the 2010 state every parcel built after 2018 is left out of the land feature
altogether, so nothing dated in the test period enters the fit-period features. LAND_RULE_ROBUST: developable land
today only. The superseded symmetric rule (LAND_RULE_PLAIN, no flag) is scored once for a note row.
What cannot be isolated (also a note row of landing_validation.csv): the past states are reconstructed from the parcel
roll of 2026, so "built later" and "still vacant" are known only with hindsight; roads and the limits of the other
municipalities are those of 2026; dwelling-unit estimates use medians over all years; agricultural parcels count whole
as undeveloped under every rule.

Inputs (read only): research_v3/data/scenarios/housing_stock.parquet (one row per parcel), the 2020 and 2010 census
blocks, Gainesville city limits and annexation history, the other municipalities, the 2020 urban areas, the
OpenStreetMap drive network, the county E911 road centerlines and the city's new-residential permits.
Outputs: research_v3/data/scenarios/landing_*.{parquet,csv} (listed in landing_files.csv). Run this file with Python;
the notebook research_v3/notebooks/W3_landing.ipynb imports its functions instead.
"""
from __future__ import annotations

from itertools import product
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_poisson_deviance
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KDTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]                    # [DESIGN] this file lives in research_v3/code/scenarios/
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "gnv_alachua"               # [SOURCE] raw downloads, read only
OUTPUT_DIR = PROJECT_ROOT / "research_v3" / "data" / "scenarios"      # [DESIGN] inputs of the scenario generator and all outputs
HOUSING_STOCK_PARQUET = OUTPUT_DIR / "housing_stock.parquet"          # [SOURCE] one row per parcel (housing_stock.py)
BLOCKS_2020_GPKG = RAW_DIR / "census2020_blocks_alachua.gpkg"         # [SOURCE] 2020 blocks: GEOID, AREALAND, POP100, HU100
BLOCKS_2010_CSV = RAW_DIR / "census2010_blocks_alachua.csv"           # [SOURCE] 2010 block points: POP100, HU100, INTPTLON/LAT
CITY_LIMITS_GPKG = RAW_DIR / "gainesville_city_limits_2026.gpkg"      # [SOURCE] Gainesville city limits, 2026
ANNEXATIONS_GPKG = RAW_DIR / "gainesville_annexation_history.gpkg"    # [SOURCE] annexed areas with ANNEX_YEAR (1869-2026)
MUNICIPALITIES_GPKG = RAW_DIR / "alachua_municipalities.gpkg"         # [SOURCE] nine municipal boundaries, 2026
URBAN_AREAS_GPKG = RAW_DIR / "census2020_urban_areas_alachua_bbox.gpkg"   # [SOURCE] 2020 census urban areas
DRIVE_GRAPHML = RAW_DIR / "alachua_drive.graphml"                     # [SOURCE] OpenStreetMap drive network (OSMnx, 2026-10)
CENTERLINES_GPKG = RAW_DIR / "alachua_e911_road_centerlines.gpkg"     # [SOURCE] county E911 centerlines with STROUTE
PERMITS_GPKG = RAW_DIR / "gainesville_permits_residential_new_2011_2023.gpkg"   # [SOURCE] city new-residential permits
OUTPUT_FILES = {                                                      # [DESIGN] output name -> file
    "blocks": OUTPUT_DIR / "landing_blocks.parquet",
    "validation": OUTPUT_DIR / "landing_validation.csv",
    "settings": OUTPUT_DIR / "landing_settings.csv",
    "importance": OUTPUT_DIR / "landing_importance.csv",
    "potential": OUTPUT_DIR / "landing_potential.parquet",
    "residents": OUTPUT_DIR / "landing_dwellings_vs_residents.csv",
    "zones": OUTPUT_DIR / "landing_zones_summary.csv",
    "block_zones": OUTPUT_DIR / "block_zones.csv",
    "files": OUTPUT_DIR / "landing_files.csv"}

# --- Coordinates and units ------------------------------------------------------------------------
GEOGRAPHIC_CRS = "EPSG:4326"                 # [SOURCE] longitude / latitude of every input
METRIC_CRS = "EPSG:3086"                     # [DESIGN] NAD83 / Florida GDL Albers, metres, for distances and areas
SQUARE_METRES_PER_ACRE = 4046.8564224        # [SOURCE] definition of the international acre
METRES_PER_KM = 1000                         # [SOURCE]
DOWNTOWN_LATITUDE, DOWNTOWN_LONGITUDE = 29.6516, -82.3248   # [DESIGN] University Avenue at Main Street, Gainesville
TRACT_DIGITS, BLOCK_GROUP_DIGITS = 11, 12    # [SOURCE] census GEOID lengths (block = 15)

# --- Periods -----------------------------------------------------------------------------------------
FIT_YEARS = (2011, 2018)                     # [DESIGN] fit period: dwellings built in these years (inclusive)
TEST_YEARS = (2019, 2025)                    # [DESIGN] test period
PRIOR_WINDOW_YEARS = 8                       # [DESIGN] "new dwellings in the 8 years before" (2003-2010, 2011-2018, 2018-2025)
SURFACE_STATE_YEAR = 2025                    # [DESIGN] the generator's surface starts from the state at the end of this year
SURFACE_HORIZON_YEARS = 7                    # [DESIGN] the surface predicts new dwellings per this many years
PERIOD_FIT, PERIOD_TEST = "fit 2011-2018", "test 2019-2025"   # [DESIGN] period labels used in every output
LIVING_AREA_SOURCE_PREFIX = "from living area"   # [SOURCE] dwelling_units_source of estimated unit counts
FINAL_STOCK_COLUMN = "dwelling_kind"         # [SOURCE] the housing stock is final only when it has this column

# --- Features ----------------------------------------------------------------------------------------
NEIGHBOURHOOD_RADII_M = (1000, 3000)         # [DESIGN] radii around the block centroid for neighbourhood sums
MAJOR_ROAD_CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary", "motorway_link", "trunk_link",
                      "primary_link", "secondary_link", "tertiary_link"}   # [DESIGN] local streets left out (built with the housing)
MOTORWAY_CLASSES = {"motorway"}              # [DESIGN] carriageways of Interstate 75 (links left out)
GAINESVILLE_NAME = "Gainesville"             # [SOURCE] `municipal` value of Gainesville in the municipalities layer
FEATURES = ["land_acres", "undeveloped_acres", "undeveloped_share", "dwellings", "dwellings_per_acre",
            "new_dwellings_prior_block", "new_dwellings_prior_1km", "new_dwellings_prior_3km",
            "dwellings_1km", "dwellings_3km", "distance_major_road_m", "distance_motorway_m",
            "distance_city_limits_m", "inside_city_limits", "distance_other_municipality_m",
            "distance_downtown_m"]           # [DESIGN] start-of-period features, no raw coordinates
UNLOGGED_FEATURES = ["undeveloped_share", "inside_city_limits"]   # [DESIGN] bounded features the Poisson model uses as they are

# --- Methods -------------------------------------------------------------------------------------------
METHOD_NAIVE_A = "naive A: block persistence"            # [DESIGN] method labels used in every output
METHOD_NAIVE_B = "naive B: block-group persistence"      # [DESIGN]
METHOD_NAIVE_C = "naive C: land only"                    # [DESIGN]
METHOD_POISSON = "simple model: Poisson regression"      # [DESIGN]
METHOD_BOOSTING = "learned surface: boosted trees"       # [DESIGN]
METHODS = [METHOD_NAIVE_A, METHOD_NAIVE_B, METHOD_NAIVE_C, METHOD_POISSON, METHOD_BOOSTING]   # [DESIGN]
MODEL_METHODS = [METHOD_POISSON, METHOD_BOOSTING]        # [DESIGN]
NAIVE_METHODS = [METHOD_NAIVE_A, METHOD_NAIVE_B, METHOD_NAIVE_C]   # [DESIGN]
SHARE_COLUMN = {METHOD_NAIVE_A: "share_naive_a", METHOD_NAIVE_B: "share_naive_b", METHOD_NAIVE_C: "share_naive_c",
                METHOD_POISSON: "share_poisson", METHOD_BOOSTING: "share_boosting"}   # [DESIGN]
POISSON_ALPHA = 1e-4                         # [DESIGN] near-unpenalised L2 strength on standardised features
POISSON_MAX_ITER = 3000                      # [DESIGN] enough for the lbfgs solver to converge here
BOOSTING_GRID = {"max_depth": [2, 3, 5], "learning_rate": [0.03, 0.1], "max_iter": [100, 300]}   # [DESIGN] small grid
BOOSTING_GRID_NEXT_STEP = {"max_depth": (1, 8), "learning_rate": (0.01, 0.3), "max_iter": (30, 1000)}   # [DESIGN] one step
                                             # below / above each end of the grid, used when a corner of the grid is chosen
CV_FOLDS = 5                                 # [DESIGN] GroupKFold folds, tracts as groups (fit period only)
CV_SELECTION_LEVEL = "block"                 # [DESIGN] settings chosen by pooled out-of-fold allocation error at this level
RANDOM_SEED = 20261124                       # [DESIGN] seed of every random step (boosting, bootstrap, permutation)

# --- Scoring -------------------------------------------------------------------------------------------
UNIT_LEVELS = {"block": "census_block", "block_group": "census_block_group", "tract": "census_tract"}   # [DESIGN]
TOP_BLOCK_SHARE = 0.10                       # [DESIGN] "10% of blocks a method ranks highest"
BOOTSTRAP_RESAMPLES = 1000                   # [DESIGN] resamples of tracts
CONFIDENCE_LEVEL = 0.95                      # [DESIGN]
PERMUTATION_REPEATS = 10                     # [DESIGN] shuffles per feature for permutation importance
PERMIT_YEARS = (2019, 2023)                  # [DESIGN] permits issued in these years (file ends 2023-02)
LAND_RULE_MAIN = "no building at the start, likely replaced buildings left out"   # [DESIGN] the rule of every headline score
LAND_RULE_ROBUST = "developable land today only"   # [DESIGN] lower bound: vacant residential, agricultural, acreage today
LAND_RULE_NO_LATER = "no later information in the fit"   # [DESIGN] main rule; at the 2010 state parcels built after
                                                          # 2018 are left out of the land feature altogether
LAND_RULE_PLAIN = "no building at the start (symmetric, superseded)"   # [DESIGN] scored only for one note row
FLAG_STATE_YEARS = (2010, 2018, 2025)        # [DESIGN] states with their own replaced-building flag (fit, test, surface)
RECONSTRUCTION_LIMITS = ("past states are reconstructed from the parcel roll of 2026, so 'built later' and 'still "
                         "vacant' are known only with hindsight; roads and the limits of the other municipalities are "
                         "those of 2026; dwelling-unit estimates use medians over all years; agricultural parcels count "
                         "whole as undeveloped under every rule")   # [DESIGN] what the land rules cannot isolate
NO_BUILDING_TODAY_GROUPS = ["vacant_residential", "vacant_non_residential"]   # [DESIGN] count when the roll lists no building
WHOLE_LAND_GROUPS = ["agricultural", "acreage_not_agricultural"]   # [DESIGN] count whole, with or without a farm home
REDEVELOPMENT_DENSITY_QUANTILE = 0.75        # [DESIGN] a likely replaced building: block density at the start above this
                                             # quantile of the blocks with dwellings, and no undeveloped land other than land built later
ROBUST_PREDICTION_COLUMN = "predicted_new_dwellings_per_7_years_developable_today_only"   # [DESIGN]
NOT_A_LAND_RULE = "not applicable"           # [DESIGN] land_rule of rows that use no land feature
OUTCOME_ALL = "all new dwellings"            # [DESIGN] outcome variants
OUTCOME_NO_ESTIMATES = "living-area estimates removed"   # [DESIGN]
TEST_ID = "V1"                               # [DESIGN]

# --- Supporting pieces ------------------------------------------------------------------------------------
RESIDENT_CHECK_YEARS = (2010, 2019)          # [DESIGN] dwellings built in these years against residents 2010 -> 2020
DISAGREEING_TRACTS_SHOWN = 6                 # [DESIGN] tracts listed where the two disagree most
GAINESVILLE_URBAN_AREA_GEOID = "32167"       # [SOURCE] Gainesville, FL Urban Area (2020)
CORE_MAX_UNDEVELOPED_SHARE = 0.5             # [DESIGN] zone_core: inside the urban area and undeveloped share below this
# zone_edge: every block outside the Gainesville urban area (small towns and rural county)   [DESIGN]
WEST_CORRIDOR_BAND_M = 3000                  # [DESIGN] zone_west_corridor: within this distance of SR 26 or SR 24, west of I-75
WEST_CORRIDOR_ROUTES = ["26", "24"]          # [SOURCE] E911 STROUTE of Newberry Road (SR 26) and Archer Road (SR 24)
INTERSTATE_REF = "I 75"                      # [SOURCE] OpenStreetMap `ref` of Interstate 75
INTERSTATE_PROFILE_ROUNDING = -2             # [DESIGN] northings rounded to 100 m bins, averaging the two carriageways
EXAMPLE_BLOCK_RULE = "core: the zone_core block with most 2019-2025 dwellings; edge: the zone_edge block within " \
                     "EDGE_EXAMPLE_MAX_DISTANCE_M of the urban area with most; rural: the zone_edge block at least " \
                     "RURAL_MIN_DISTANCE_M from it with most"   # [DESIGN]
EDGE_EXAMPLE_MAX_DISTANCE_M = 2000           # [DESIGN] the edge example lies at most this far outside the urban area
RURAL_MIN_DISTANCE_M = 5000                  # [DESIGN] the rural example lies at least this far outside the urban area
CITY_LIMITS_YEAR = 2026                      # [SOURCE] year of the city-limits file (block_zones.csv)
VERBOSE = True                               # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Helpers
# =============================================================================================
def show_table(name: str, table: pd.DataFrame, verbose: bool = VERBOSE, rows: int = 5) -> None:
    """Print a table's name, shape and first rows; used after every read, step and write.

    Input:  name (str), table (DataFrame), rows (int).
    Output: none (prints).

    Example:
        >>> show_table("blocks", blocks)        # --- blocks (5897, 9) + five rows
    """
    if verbose:
        print(f"--- {name} {table.shape}")
        print(table.head(rows).to_string(), "\n")


def example_rows(table: pd.DataFrame, examples: dict[str, str], id_column: str = "census_block") -> pd.DataFrame:
    """Rows of a table for the notebook's example blocks, labelled with the example name; used after every step.

    Input:  table (any DataFrame with id_column), examples ({"core": block id, ...}), id_column (str).
    Output: DataFrame with an `example` column first, one row per example found (more if the id repeats).

    Example:
        >>> example_rows(blocks, {"core": "120010002011001"})       # one row labelled "core"
    """
    labelled = pd.DataFrame({"example": list(examples), id_column: list(examples.values())})
    return labelled.merge(table, on=id_column, how="inner")


def to_shares(values: pd.Series | np.ndarray) -> np.ndarray:
    """Rescale non-negative values so they sum to 1 (all zeros stay zeros); used for every method and outcome.

    Input:  values (n numbers, e.g. [2, 0, 6]).
    Output: ndarray of n shares, e.g. [0.25, 0, 0.75].

    Example:
        >>> to_shares(np.array([2, 0, 6])).tolist()    # [0.25, 0.0, 0.75]
    """
    numbers = np.asarray(values, dtype=float)
    total = numbers.sum()
    return numbers / total if total > 0 else numbers


def period_start_year(period_years: tuple[int, int]) -> int:
    """The state year of a period: the last year before its first year (2010 for 2011-2018).

    Input:  period_years (first, last), e.g. (2011, 2018).
    Output: int, e.g. 2010.

    Example:
        >>> period_start_year((2019, 2025))            # 2018
    """
    return period_years[0] - 1


def prior_window(state_year: int) -> tuple[int, int]:
    """The 8 years up to and including the state year (2003-2010 for state 2010).

    Input:  state_year (int), e.g. 2010.
    Output: (first, last) years, e.g. (2003, 2010).

    Example:
        >>> prior_window(2018)                          # (2011, 2018)
    """
    return state_year - PRIOR_WINDOW_YEARS + 1, state_year


# =============================================================================================
# Inputs
# =============================================================================================
def read_blocks(verbose: bool = VERBOSE) -> gpd.GeoDataFrame:
    """Read the 2020 census blocks with their ids, land area, residents, dwellings and centroid (metric CRS).

    Used as the unit table of every step. The centroid is the polygon centroid in METRIC_CRS.

    Input:  none (reads census2020_blocks_alachua.gpkg).
    Output: GeoDataFrame, one row per block (5,897), columns census_block ("120010019081013"), census_block_group
            ("120010019081"), census_tract ("12001001908"), land_acres (AREALAND in acres), pop_2020, housing_units_2020,
            centroid_x, centroid_y (metres), geometry (polygon, METRIC_CRS).

    Example:
        >>> blocks = read_blocks(verbose=False)
        >>> len(blocks), blocks["census_block"].is_unique      # (5897, True)
    """
    raw = gpd.read_file(BLOCKS_2020_GPKG)
    show_table("2020 census blocks (input)", raw.drop(columns="geometry"), verbose)
    blocks = raw.to_crs(METRIC_CRS)
    blocks = gpd.GeoDataFrame({
        "census_block": blocks["GEOID"].astype(str),
        "census_block_group": blocks["GEOID"].astype(str).str[:BLOCK_GROUP_DIGITS],
        "census_tract": blocks["GEOID"].astype(str).str[:TRACT_DIGITS],
        "land_acres": blocks["AREALAND"].astype(float) / SQUARE_METRES_PER_ACRE,
        "pop_2020": blocks["POP100"].astype(int),
        "housing_units_2020": blocks["HU100"].astype(int),
        "centroid_x": blocks.geometry.centroid.x,
        "centroid_y": blocks.geometry.centroid.y}, geometry=blocks.geometry, crs=METRIC_CRS)
    blocks = blocks.sort_values("census_block").reset_index(drop=True)
    show_table("blocks (unit table)", blocks.drop(columns="geometry"), verbose)
    return blocks


def housing_stock_is_final() -> bool:
    """True when housing_stock.parquet carries the column `dwelling_kind` (the revised, final table).

    Used before anything is computed from dwelling_units.

    Input:  none (reads the parquet schema only).
    Output: bool.

    Example:
        >>> housing_stock_is_final()                    # True once the revision has been written
    """
    return FINAL_STOCK_COLUMN in pq.read_schema(HOUSING_STOCK_PARQUET).names


def read_housing_stock(blocks: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the parcel table, add the parcel point in METRIC_CRS and the year used for dating.

    Parcels with a missing or placeholder year built hold existing dwellings of unknown age: their `dating_year` is
    missing and they count as built before every period. Parcels whose block is not a 2020 block are dropped (none).

    Input:  blocks (from read_blocks, for the id check).
    Output: DataFrame, one row per parcel (108,929), columns parcel_id, census_block, census_block_group,
            census_tract, stock_group, dwelling_kind, dwelling_units (int), dwelling_units_source, land_area_acres
            (float, missing -> 0), is_developable_land (bool), has_building_today (bool, roll lists a building),
            dating_year (Int64; <NA> = before every period), is_living_area_estimate (bool), x, y (metres). The
            replaced-building flags of each state are added by flag_redevelopment (flagged_replaced_<state year>).

    Example:
        >>> stock = read_housing_stock(blocks, verbose=False)
        >>> stock["dwelling_units"].sum()               # all dwellings on the roll
    """
    assert housing_stock_is_final(), "housing_stock.parquet has no dwelling_kind yet: waiting for the housing stock"
    raw = pd.read_parquet(HOUSING_STOCK_PARQUET)
    show_table("housing stock (input)", raw, verbose)
    stock = raw[["parcel_id", "census_block", "census_block_group", "census_tract", "stock_group", FINAL_STOCK_COLUMN,
                 "dwelling_units", "dwelling_units_source", "land_area_acres", "is_developable_land"]].copy()
    stock["dwelling_units"] = raw["dwelling_units"].fillna(0).astype(int)
    stock["land_area_acres"] = raw["land_area_acres"].astype(float).fillna(0.0)
    stock["has_building_today"] = raw["building_count"].fillna(0).to_numpy() > 0
    stock["dating_year"] = raw["actual_year_built"].where(~raw["year_built_is_placeholder"].fillna(False))
    stock["is_living_area_estimate"] = raw["dwelling_units_source"].fillna("").str.startswith(LIVING_AREA_SOURCE_PREFIX)
    points = gpd.GeoSeries(gpd.points_from_xy(raw["longitude"], raw["latitude"]), crs=GEOGRAPHIC_CRS).to_crs(METRIC_CRS)
    stock["x"], stock["y"] = points.x.to_numpy(), points.y.to_numpy()
    unknown_blocks = ~stock["census_block"].isin(blocks["census_block"])
    if verbose:
        print(f"parcels {len(stock):,} | dwellings {stock['dwelling_units'].sum():,} | undated (missing or placeholder "
              f"year) {stock['dating_year'].isna().sum():,} parcels, {stock.loc[stock['dating_year'].isna(), 'dwelling_units'].sum():,} "
              f"dwellings | land area missing -> 0: {raw['land_area_acres'].isna().sum()} | parcels outside 2020 blocks "
              f"{int(unknown_blocks.sum())}")
        show_table("housing stock (used columns)", stock, verbose)
    return stock[~unknown_blocks].reset_index(drop=True)


# =============================================================================================
# Geometry features (no dwelling units needed)
# =============================================================================================
def city_limits_at(year: int, verbose: bool = VERBOSE) -> gpd.GeoSeries:
    """Gainesville city limits at the end of a year: the 2026 limits minus every area annexed after that year.

    Areas of the 2026 limits that the annexation history does not cover count as city in every year.

    Input:  year (int), e.g. 2010.
    Output: GeoSeries with one (multi)polygon in METRIC_CRS.

    Example:
        >>> city_limits_at(2010).area.sum() / 1e6       # km2 of the city at the end of 2010
    """
    limits = gpd.read_file(CITY_LIMITS_GPKG).to_crs(METRIC_CRS).union_all()
    annexations = gpd.read_file(ANNEXATIONS_GPKG).to_crs(METRIC_CRS)
    later = annexations[annexations["ANNEX_YEAR"] > year]
    limits_then = limits.difference(later.union_all()) if len(later) else limits
    if verbose:
        print(f"city limits at end of {year}: {limits_then.area / METRES_PER_KM ** 2:,.1f} km2 "
              f"(2026: {limits.area / METRES_PER_KM ** 2:,.1f} km2; {len(later)} later annexations removed)")
    return gpd.GeoSeries([limits_then], crs=METRIC_CRS)


def read_drive_edges(verbose: bool = VERBOSE) -> gpd.GeoDataFrame:
    """Read the OpenStreetMap drive network as edge lines with their highway class and ref.

    An edge whose `highway` is a list (merged ways) keeps all its classes in `highway_classes`.

    Input:  none (reads alachua_drive.graphml).
    Output: GeoDataFrame, one row per directed edge, columns highway_classes (set of str), ref (str or None),
            geometry (line, METRIC_CRS).

    Example:
        >>> edges = read_drive_edges(verbose=False)
        >>> edges["highway_classes"].iloc[0]            # {'residential'}
    """
    graph = ox.load_graphml(DRIVE_GRAPHML)
    edges = ox.graph_to_gdfs(graph, nodes=False)[["highway", "ref", "geometry"]].reset_index(drop=True)
    edges["highway_classes"] = edges["highway"].apply(lambda value: set(value) if isinstance(value, list) else {value})
    edges = edges.drop(columns="highway").to_crs(METRIC_CRS)
    if verbose:
        counts = pd.Series([c for classes in edges["highway_classes"] for c in classes]).value_counts()
        print(f"drive network: {graph.number_of_nodes():,} nodes, {len(edges):,} edges; classes {counts.to_dict()}")
        show_table("drive edges", edges, verbose)
    return edges


def interstate_x_at(edges: gpd.GeoDataFrame, y_values: np.ndarray) -> np.ndarray:
    """x coordinate of Interstate 75 at each given y (interpolated along its vertices; clamped beyond its ends).

    Used for "centroid west of I-75". I-75 runs NW-SE through the county and is single-valued in y.

    Input:  edges (from read_drive_edges), y_values (n northings in metres).
    Output: ndarray of n eastings in metres.

    Example:
        >>> interstate_x_at(edges, np.array([blocks["centroid_y"].iloc[0]]))
    """
    is_interstate = edges["ref"].astype(str).str.contains(INTERSTATE_REF, regex=False) & \
        edges["highway_classes"].apply(lambda classes: bool(classes & MOTORWAY_CLASSES))
    vertices = np.vstack([np.asarray(line.coords) for line in edges.loc[is_interstate, "geometry"]])
    vertex_y_rounded = np.round(vertices[:, 1], INTERSTATE_PROFILE_ROUNDING)
    profile = pd.DataFrame({"x": vertices[:, 0], "y_bin": vertex_y_rounded}).groupby("y_bin")["x"].mean()
    return np.interp(y_values, profile.index.to_numpy(), profile.to_numpy())


def geometry_features(blocks: gpd.GeoDataFrame, edges: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Distances that do not change between periods: nearest major road, nearest motorway, nearest other
    municipality (0 inside one) and downtown Gainesville, all from the block centroid.

    Roads and municipal boundaries are today's (OpenStreetMap 2026-10, municipalities 2026).

    Input:  blocks (from read_blocks), edges (from read_drive_edges).
    Output: DataFrame, one row per block (same order), columns census_block, distance_major_road_m,
            distance_motorway_m, distance_other_municipality_m, distance_downtown_m (all metres).

    Example:
        >>> geometry_features(blocks, edges, verbose=False).iloc[0]
    """
    centroids = gpd.GeoSeries(gpd.points_from_xy(blocks["centroid_x"], blocks["centroid_y"]), crs=METRIC_CRS)
    is_major = edges["highway_classes"].apply(lambda classes: bool(classes & MAJOR_ROAD_CLASSES))
    is_motorway = edges["highway_classes"].apply(lambda classes: bool(classes & MOTORWAY_CLASSES))
    municipalities = gpd.read_file(MUNICIPALITIES_GPKG).to_crs(METRIC_CRS)
    others = municipalities[municipalities["municipal"] != GAINESVILLE_NAME].union_all()
    downtown = gpd.GeoSeries(gpd.points_from_xy([DOWNTOWN_LONGITUDE], [DOWNTOWN_LATITUDE]),
                             crs=GEOGRAPHIC_CRS).to_crs(METRIC_CRS).iloc[0]
    features = pd.DataFrame({
        "census_block": blocks["census_block"].to_numpy(),
        "distance_major_road_m": centroids.distance(edges.loc[is_major].union_all()).to_numpy(),
        "distance_motorway_m": centroids.distance(edges.loc[is_motorway].union_all()).to_numpy(),
        "distance_other_municipality_m": centroids.distance(others).to_numpy(),
        "distance_downtown_m": centroids.distance(downtown).to_numpy()})
    if verbose:
        print(f"major-road edges {int(is_major.sum()):,} | motorway edges {int(is_motorway.sum())} | other "
              f"municipalities {sorted(municipalities.loc[municipalities['municipal'] != GAINESVILLE_NAME, 'municipal'])}")
        print(features.describe().round(0).to_string(), "\n")
        show_table("geometry features (one row per block)", features, verbose)
    return features


def city_limit_features(blocks: gpd.GeoDataFrame, year: int, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Distance from the block centroid to the Gainesville city limits at the end of a year (0 inside) and the flag.

    Input:  blocks (from read_blocks), year (int, the state year: 2010, 2018 or 2025).
    Output: DataFrame, one row per block, columns census_block, distance_city_limits_m (metres), inside_city_limits (0/1).

    Example:
        >>> city_limit_features(blocks, 2010, verbose=False)["inside_city_limits"].sum()   # blocks inside in 2010
    """
    limits = city_limits_at(year, verbose).iloc[0]
    centroids = gpd.GeoSeries(gpd.points_from_xy(blocks["centroid_x"], blocks["centroid_y"]), crs=METRIC_CRS)
    features = pd.DataFrame({"census_block": blocks["census_block"].to_numpy(),
                             "distance_city_limits_m": centroids.distance(limits).to_numpy(),
                             "inside_city_limits": centroids.within(limits).astype(int).to_numpy()})
    if verbose:
        print(f"state {year}: blocks inside the city {features['inside_city_limits'].sum():,} of {len(features):,}")
    return features


def zone_geometry(blocks: gpd.GeoDataFrame, edges: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Geometry parts of the three zones: inside the Gainesville urban area (2020), distance to its boundary, west of
    I-75 and distance to SR 26 / SR 24.

    Urban areas of 2020 are built from whole blocks, so "inside" uses the block's representative point.

    Input:  blocks (from read_blocks), edges (from read_drive_edges).
    Output: DataFrame, one row per block, columns census_block, inside_urban_area (bool), distance_urban_boundary_m,
            west_of_interstate (bool), distance_sr26_sr24_m.

    Example:
        >>> zone_geometry(blocks, edges, verbose=False)["inside_urban_area"].sum()
    """
    urban_areas = gpd.read_file(URBAN_AREAS_GPKG).to_crs(METRIC_CRS)
    urban_area = urban_areas.loc[urban_areas["GEOID"].astype(str) == GAINESVILLE_URBAN_AREA_GEOID].union_all()
    centroids = gpd.GeoSeries(gpd.points_from_xy(blocks["centroid_x"], blocks["centroid_y"]), crs=METRIC_CRS)
    centerlines = gpd.read_file(CENTERLINES_GPKG).to_crs(METRIC_CRS)
    corridor_roads = centerlines.loc[centerlines["STROUTE"].astype(str).isin(WEST_CORRIDOR_ROUTES)].union_all()
    zones = pd.DataFrame({
        "census_block": blocks["census_block"].to_numpy(),
        "inside_urban_area": blocks.geometry.representative_point().within(urban_area).to_numpy(),
        "distance_urban_boundary_m": centroids.distance(urban_area.boundary).to_numpy(),
        "west_of_interstate": (blocks["centroid_x"].to_numpy() < interstate_x_at(edges, blocks["centroid_y"].to_numpy())),
        "distance_sr26_sr24_m": centroids.distance(corridor_roads).to_numpy()})
    if verbose:
        print(f"blocks inside the Gainesville urban area {int(zones['inside_urban_area'].sum()):,} | west of I-75 "
              f"{int(zones['west_of_interstate'].sum()):,} | within {WEST_CORRIDOR_BAND_M} m of SR 26/24 "
              f"{int((zones['distance_sr26_sr24_m'] <= WEST_CORRIDOR_BAND_M).sum()):,}")
        show_table("zone geometry (one row per block)", zones, verbose)
    return zones


# =============================================================================================
# Parcel features and outcome of each period
# =============================================================================================
def neighbourhood_sums(blocks: pd.DataFrame, stock: pd.DataFrame, weights: pd.DataFrame, radius_m: float) -> pd.DataFrame:
    """Sum parcel weights over the parcels whose point lies within a radius of each block centroid.

    Used for "dwellings within 1 km / 3 km" and "new dwellings in the 8 years before within 1 km / 3 km". The block's
    own parcels count when they lie within the radius. Parcels with all weights 0 are skipped.

    Input:  blocks (n_blocks rows with centroid_x, centroid_y), stock (n_parcels rows with x, y), weights (n_parcels
            rows, k numeric columns, e.g. dwellings_2010), radius_m (metres, e.g. 1000).
    Output: DataFrame, n_blocks rows x the k weight columns (sums).

    Example:
        >>> neighbourhood_sums(blocks, stock, stock[["dwelling_units"]], 1000).iloc[0]   # dwellings within 1 km
    """
    carries_weight = (weights.to_numpy() != 0).any(axis=1)
    parcel_xy = stock.loc[carries_weight, ["x", "y"]].to_numpy()
    parcel_weights = weights.loc[carries_weight].to_numpy(dtype=float)
    tree = KDTree(parcel_xy)
    neighbours = tree.query_radius(blocks[["centroid_x", "centroid_y"]].to_numpy(), r=radius_m)
    block_index = np.repeat(np.arange(len(blocks)), [len(found) for found in neighbours])
    parcel_index = np.concatenate(neighbours)
    sums = np.column_stack([np.bincount(block_index, weights=parcel_weights[parcel_index, column], minlength=len(blocks))
                            for column in range(parcel_weights.shape[1])])
    return pd.DataFrame(sums, columns=weights.columns, index=blocks.index)


def parcel_state(stock: pd.DataFrame, state_year: int, land_rule: str = LAND_RULE_MAIN) -> pd.DataFrame:
    """Per-parcel quantities of the state at the end of a year.

    dwellings: dwelling units of parcels built up to the state year or undated; new_prior: units built in the 8 years
    up to the state year; no_building_today_acres: land of the land groups that hold no building today (vacant
    residential and vacant non-residential without a building; agricultural and acreage parcels whole);
    undeveloped_acres by land rule:
        LAND_RULE_MAIN      parcels built after the state year + no_building_today land (each parcel once), without
                            the parcels flagged at this state (flagged_replaced_<state year>, likely replaced buildings)
        LAND_RULE_NO_LATER  the main rule; at a state before the test period's start, parcels built after that start
                            (2018) are left out altogether
        LAND_RULE_ROBUST    developable land today (is_developable_land)
        LAND_RULE_PLAIN     the main rule with the flagged parcels counted (superseded; note row only)

    Input:  stock (from read_housing_stock), state_year (int, e.g. 2010), land_rule (one of the three).
    Output: DataFrame, one row per parcel, columns census_block, dwellings, new_prior, undeveloped_acres,
            no_building_today_acres.

    Example:
        >>> parcel_state(stock, 2010)["dwellings"].sum()   # dwellings standing at the end of 2010 (as the roll sees them)
    """
    first, last = prior_window(state_year)
    dated = stock["dating_year"]
    built_after = (dated > state_year).fillna(False).to_numpy(dtype=bool)
    in_prior = dated.between(first, last).fillna(False).to_numpy(dtype=bool)
    group = stock["stock_group"]
    no_building_today = ((group.isin(NO_BUILDING_TODAY_GROUPS) & ~stock["has_building_today"])
                         | group.isin(WHOLE_LAND_GROUPS)).to_numpy(dtype=bool)
    if land_rule in (LAND_RULE_MAIN, LAND_RULE_NO_LATER):
        flag_column = f"flagged_replaced_{state_year}"
        assert flag_column in stock, f"{flag_column} missing: run flag_redevelopment first"
        main = (built_after | no_building_today) & ~stock[flag_column].to_numpy(dtype=bool)
    test_start = period_start_year(TEST_YEARS)
    later = (dated > test_start).fillna(False).to_numpy(dtype=bool) if state_year < test_start else np.zeros(len(stock), bool)
    counted = {LAND_RULE_MAIN: lambda: main, LAND_RULE_NO_LATER: lambda: main & ~later,
               LAND_RULE_ROBUST: lambda: stock["is_developable_land"].to_numpy(dtype=bool),
               LAND_RULE_PLAIN: lambda: built_after | no_building_today}[land_rule]()
    return pd.DataFrame({
        "census_block": stock["census_block"].to_numpy(),
        "dwellings": np.where(~built_after, stock["dwelling_units"], 0),
        "new_prior": np.where(in_prior, stock["dwelling_units"], 0),
        "undeveloped_acres": np.where(counted, stock["land_area_acres"], 0.0),
        "no_building_today_acres": np.where(no_building_today, stock["land_area_acres"], 0.0)})


def block_state_features(blocks: pd.DataFrame, stock: pd.DataFrame, geometry: pd.DataFrame, state_year: int,
                         land_rule: str = LAND_RULE_MAIN, verbose: bool = VERBOSE) -> pd.DataFrame:
    """All FEATURES of every block at the end of a state year (2010, 2018 or 2025).

    Undeveloped acres follow the land rule (see parcel_state). The undeveloped share is undeveloped acres over
    the census land acres, capped at 1 (a parcel is placed by its centroid, so a block can hold more parcel land than
    its own area).

    Input:  blocks (from read_blocks), stock (from read_housing_stock), geometry (from geometry_features), state_year,
            land_rule (str).
    Output: DataFrame, one row per block, columns census_block, census_block_group, census_tract, state_year + FEATURES.

    Example:
        >>> features_2010 = block_state_features(blocks, stock, geometry, 2010, verbose=False)
        >>> features_2010[["dwellings", "undeveloped_acres"]].sum()
    """
    parcels = parcel_state(stock, state_year, land_rule)
    per_block = parcels.groupby("census_block")[["dwellings", "new_prior", "undeveloped_acres"]].sum()
    per_block = per_block.reindex(blocks["census_block"]).fillna(0).reset_index(drop=True)
    features = blocks[["census_block", "census_block_group", "census_tract", "land_acres"]].reset_index(drop=True).copy()
    features.insert(3, "state_year", state_year)
    land = features["land_acres"].to_numpy()
    undeveloped = per_block["undeveloped_acres"].to_numpy()
    features["undeveloped_acres"] = undeveloped
    capped_land = np.maximum(land, undeveloped)
    features["undeveloped_share"] = np.divide(undeveloped, capped_land, out=np.zeros_like(land), where=capped_land > 0)
    features["dwellings"] = per_block["dwellings"].to_numpy()
    features["dwellings_per_acre"] = np.divide(features["dwellings"].to_numpy(dtype=float), land,
                                               out=np.zeros_like(land), where=land > 0)
    features["new_dwellings_prior_block"] = per_block["new_prior"].to_numpy()
    for radius in NEIGHBOURHOOD_RADII_M:
        label = f"{radius // METRES_PER_KM}km"
        sums = neighbourhood_sums(blocks.reset_index(drop=True), stock, parcels[["dwellings", "new_prior"]], radius)
        features[f"new_dwellings_prior_{label}"] = sums["new_prior"].to_numpy()
        features[f"dwellings_{label}"] = sums["dwellings"].to_numpy()
    city = city_limit_features(blocks, state_year, verbose)
    features = features.merge(geometry, on="census_block").merge(city, on="census_block")
    features = features[["census_block", "census_block_group", "census_tract", "state_year"] + FEATURES]
    if verbose:
        first, last = prior_window(state_year)
        print(f"state {state_year} ({land_rule}): dwellings {features['dwellings'].sum():,.0f} | new {first}-{last} "
              f"{features['new_dwellings_prior_block'].sum():,.0f} | undeveloped acres {undeveloped.sum():,.0f} | blocks "
              f"with zero land but dwellings {int(((land == 0) & (features['dwellings'] > 0)).sum())}")
        show_table(f"block features at end of {state_year}", features, verbose)
    return features


def block_outcome(blocks: pd.DataFrame, stock: pd.DataFrame, period_years: tuple[int, int],
                  verbose: bool = VERBOSE) -> pd.DataFrame:
    """New dwellings of every block in a period, with and without the parcels whose units are living-area estimates.

    Input:  blocks (from read_blocks), stock (from read_housing_stock), period_years (first, last), e.g. (2019, 2025).
    Output: DataFrame, one row per block, columns census_block, new_dwellings, new_dwellings_no_estimates (counts).

    Example:
        >>> block_outcome(blocks, stock, TEST_YEARS, verbose=False)["new_dwellings"].sum()   # 16,375
    """
    in_period = stock["dating_year"].between(*period_years).fillna(False).to_numpy(dtype=bool)
    units = np.where(in_period, stock["dwelling_units"], 0)
    outcome = pd.DataFrame({"census_block": stock["census_block"], "new_dwellings": units,
                            "new_dwellings_no_estimates": np.where(stock["is_living_area_estimate"], 0, units)})
    outcome = outcome.groupby("census_block")[["new_dwellings", "new_dwellings_no_estimates"]].sum()
    outcome = outcome.reindex(blocks["census_block"]).fillna(0).astype(int).reset_index()
    if verbose:
        print(f"period {period_years[0]}-{period_years[1]}: new dwellings {outcome['new_dwellings'].sum():,} in "
              f"{int((outcome['new_dwellings'] > 0).sum()):,} blocks | without living-area estimates "
              f"{outcome['new_dwellings_no_estimates'].sum():,}")
        show_table(f"outcome {period_years[0]}-{period_years[1]}", outcome, verbose)
    return outcome


def period_table(blocks: pd.DataFrame, stock: pd.DataFrame, geometry: pd.DataFrame, period_years: tuple[int, int],
                 label: str, land_rule: str = LAND_RULE_MAIN, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per block for a period: start-of-period features joined with the period's outcome.

    Input:  blocks, stock, geometry (as above), period_years (e.g. FIT_YEARS), label (e.g. PERIOD_FIT),
            land_rule (see parcel_state).
    Output: DataFrame, one row per block (5,897), columns period, census_block, census_block_group, census_tract,
            state_year, FEATURES..., new_dwellings, new_dwellings_no_estimates.

    Example:
        >>> fit = period_table(blocks, stock, geometry, FIT_YEARS, PERIOD_FIT, verbose=False)
    """
    features = block_state_features(blocks, stock, geometry, period_start_year(period_years), land_rule, verbose)
    table = features.merge(block_outcome(blocks, stock, period_years, verbose), on="census_block")
    table.insert(0, "period", label)
    return table


# =============================================================================================
# Methods: each gives every block a share of the period's new dwellings (shares sum to 1)
# =============================================================================================
def naive_shares(table: pd.DataFrame) -> pd.DataFrame:
    """Shares of the three naive methods for one period table.

    naive A: block's new dwellings in the 8 years before. naive B: block group's share of those, spread over its
    blocks by undeveloped acres (by land acres where the block group has no undeveloped acres, equally where it has
    no land). naive C: undeveloped acres.

    Input:  table (from period_table, one row per block).
    Output: DataFrame, same rows, columns share_naive_a, share_naive_b, share_naive_c (each sums to 1).

    Example:
        >>> naive_shares(test_table).sum()               # 1.0 per column
    """
    group_share = table.groupby("census_block_group")["new_dwellings_prior_block"].transform("sum")
    group_share = group_share / table["new_dwellings_prior_block"].sum()
    within = pd.DataFrame({"group": table["census_block_group"], "undeveloped": table["undeveloped_acres"],
                           "land": table["land_acres"], "one": 1.0})
    weights = within["undeveloped"].copy()
    for fallback in ["land", "one"]:                     # block groups without undeveloped acres, then without land
        group_total = weights.groupby(within["group"]).transform("sum")
        weights = weights.where(group_total > 0, within[fallback])
    within_share = weights / weights.groupby(within["group"]).transform("sum")
    return pd.DataFrame({"share_naive_a": to_shares(table["new_dwellings_prior_block"]),
                         "share_naive_b": to_shares(group_share * within_share),
                         "share_naive_c": to_shares(table["undeveloped_acres"])}, index=table.index)


def log_skewed_features(features: pd.DataFrame) -> pd.DataFrame:
    """log(1 + x) of every feature except the bounded ones (UNLOGGED_FEATURES); the Poisson model's first step.

    Input:  features (DataFrame with the FEATURES columns, non-negative).
    Output: DataFrame of the same shape.

    Example:
        >>> log_skewed_features(pd.DataFrame({"dwellings": [0, 9], "undeveloped_share": [0.2, 1]}))   # [0, 2.30], [0.2, 1]
    """
    transformed = features.copy()
    for column in transformed.columns.difference(UNLOGGED_FEATURES):
        transformed[column] = np.log1p(transformed[column].astype(float))
    return transformed


def make_poisson_model() -> object:
    """The simple model: log(1 + x) of skewed features, standardisation, Poisson regression.

    Input:  none.
    Output: unfitted scikit-learn pipeline; fit(X with FEATURES columns, y counts), predict -> expected counts.

    Example:
        >>> make_poisson_model().fit(fit_table[FEATURES], fit_table["new_dwellings"])
    """
    return make_pipeline(FunctionTransformer(log_skewed_features), StandardScaler(),
                         PoissonRegressor(alpha=POISSON_ALPHA, max_iter=POISSON_MAX_ITER))


def make_boosting_model(settings: dict) -> HistGradientBoostingRegressor:
    """The learned surface: gradient-boosted trees with Poisson loss and given settings (no early stopping).

    Input:  settings (dict with max_depth, learning_rate, max_iter), e.g. {"max_depth": 3, "learning_rate": 0.1,
            "max_iter": 100}.
    Output: unfitted HistGradientBoostingRegressor.

    Example:
        >>> make_boosting_model({"max_depth": 3, "learning_rate": 0.1, "max_iter": 100})
    """
    return HistGradientBoostingRegressor(loss="poisson", early_stopping=False, random_state=RANDOM_SEED, **settings)


def allocation_error(predicted_share: np.ndarray, observed_share: np.ndarray, unit_ids: pd.Series) -> float:
    """0.5 x sum over units of |predicted share - observed share| after summing block shares up to the units.

    0 is perfect, 1 means everything is in the wrong place. Both share vectors are renormalised to sum to 1.

    Input:  predicted_share, observed_share (n_blocks numbers), unit_ids (n_blocks unit ids, e.g. block-group GEOIDs).
    Output: float in [0, 1].

    Example:
        >>> allocation_error(np.array([.5, .5]), np.array([1, 0]), pd.Series(["a", "b"]))     # 0.5
    """
    difference = pd.Series(to_shares(predicted_share) - to_shares(observed_share)).groupby(unit_ids.to_numpy()).sum()
    return float(0.5 * difference.abs().sum())


def cross_validate_grid(fit_table: pd.DataFrame, grid: dict, known: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tract cross-validation of every setting of a boosting grid on the fit period: CV_FOLDS folds with tracts as
    groups, out-of-fold predictions pooled, allocation error at three levels and mean Poisson deviance.

    Input:  fit_table (from period_table for FIT_YEARS), grid (dict of lists, like BOOSTING_GRID), known (scores of
            settings already cross-validated, reused instead of refitted).
    Output: DataFrame, one row per setting, columns max_depth, learning_rate, max_iter, cv_allocation_error_block,
            cv_allocation_error_block_group, cv_allocation_error_tract, cv_mean_poisson_deviance.

    Example:
        >>> cross_validate_grid(fit_table, {"max_depth": [3], "learning_rate": [0.1], "max_iter": [100]})
    """
    folds = list(GroupKFold(n_splits=CV_FOLDS).split(fit_table, groups=fit_table["census_tract"]))
    observed = fit_table["new_dwellings"].to_numpy(dtype=float)
    keys = list(BOOSTING_GRID)
    rows = []
    for values in product(*(grid[key] for key in keys)):
        settings = dict(zip(keys, values))
        if known is not None:
            match = known[(known[keys] == pd.Series(settings)).all(axis=1)]
            if len(match):
                rows.append(match.iloc[0][known.columns.intersection(keys + [c for c in known if c.startswith("cv_")])].to_dict())
                continue
        out_of_fold = np.zeros(len(fit_table))
        for train_index, held_out_index in folds:
            model = make_boosting_model(settings).fit(fit_table.iloc[train_index][FEATURES], observed[train_index])
            out_of_fold[held_out_index] = model.predict(fit_table.iloc[held_out_index][FEATURES])
        row = dict(settings)
        for level, column in UNIT_LEVELS.items():
            row[f"cv_allocation_error_{level}"] = allocation_error(out_of_fold, observed, fit_table[column])
        row["cv_mean_poisson_deviance"] = mean_poisson_deviance(observed, out_of_fold)
        rows.append(row)
    return pd.DataFrame(rows)


def tune_boosting(fit_table: pd.DataFrame, verbose: bool = VERBOSE) -> tuple[pd.DataFrame, dict]:
    """Choose the learned surface's settings on the fit period only, by the lowest pooled out-of-fold allocation error
    at CV_SELECTION_LEVEL. Round 1 uses BOOSTING_GRID. If round 1 chooses a corner of the grid (an end in every
    dimension), round 2 extends each dimension by one step in the chosen direction (BOOSTING_GRID_NEXT_STEP) and the
    winner of the extended grid is used; there is no third round.

    Input:  fit_table (from period_table for FIT_YEARS).
    Output: (cv_scores, chosen): cv_scores DataFrame, one row per setting and round (columns as cross_validate_grid plus
            grid_round, grid, chosen); chosen = dict of the winning setting, e.g. {"max_depth": 5, ...}.

    Example:
        >>> scores, chosen = tune_boosting(fit_table, verbose=False); chosen      # {'max_depth': ..., ...}
    """
    metric = f"cv_allocation_error_{CV_SELECTION_LEVEL}"
    grid = {key: list(values) for key, values in BOOSTING_GRID.items()}
    rounds = [cross_validate_grid(fit_table, grid).assign(grid_round=1, grid=str(grid))]
    best = rounds[0].loc[rounds[0][metric].idxmin()]
    at_low = {key: best[key] == min(values) for key, values in grid.items()}
    at_high = {key: best[key] == max(values) for key, values in grid.items()}
    if all(at_low[key] or at_high[key] for key in grid):
        extended = {key: ([BOOSTING_GRID_NEXT_STEP[key][0]] if at_low[key] else []) + values
                    + ([BOOSTING_GRID_NEXT_STEP[key][1]] if at_high[key] and not at_low[key] else [])
                    for key, values in grid.items()}
        rounds.append(cross_validate_grid(fit_table, extended, known=rounds[0]).assign(grid_round=2, grid=str(extended)))
    scores = pd.concat(rounds, ignore_index=True)
    final = scores["grid_round"] == scores["grid_round"].max()
    best_index = scores.loc[final, metric].idxmin()
    scores["chosen"] = scores.index == best_index
    chosen = {key: scores.loc[best_index, key].item() for key in BOOSTING_GRID}
    for key in BOOSTING_GRID:                                      # integers stay integers for scikit-learn
        if isinstance(BOOSTING_GRID[key][0], int):
            chosen[key] = int(chosen[key])
    if verbose:
        print(f"tract cross-validation on {PERIOD_FIT}: {CV_FOLDS} folds of {fit_table['census_tract'].nunique()} tracts; "
              f"rounds {scores['grid_round'].max()}; chosen by pooled out-of-fold allocation error at "
              f"{CV_SELECTION_LEVEL} level: {chosen}")
        print(scores.drop(columns="grid").round(4).to_string(), "\n")
    return scores, chosen


def fit_models(fit_table: pd.DataFrame, chosen: dict, verbose: bool = VERBOSE) -> dict:
    """Fit the simple model and the learned surface on the fit period (features at 2010, outcome 2011-2018).

    Input:  fit_table (from period_table), chosen (settings from tune_boosting).
    Output: dict {METHOD_POISSON: fitted pipeline, METHOD_BOOSTING: fitted regressor}.

    Example:
        >>> models = fit_models(fit_table, chosen, verbose=False)
    """
    observed = fit_table["new_dwellings"].to_numpy(dtype=float)
    models = {METHOD_POISSON: make_poisson_model().fit(fit_table[FEATURES], observed),
              METHOD_BOOSTING: make_boosting_model(chosen).fit(fit_table[FEATURES], observed)}
    if verbose:
        coefficients = pd.Series(models[METHOD_POISSON][-1].coef_, index=FEATURES).round(3)
        print(f"Poisson regression (standardised log features), iterations {models[METHOD_POISSON][-1].n_iter_}; "
              f"coefficients:\n{coefficients.to_string()}\n")
    return models


def method_shares(table: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Every method's share for one period table (models predict from the table's start-of-period features).

    Input:  table (from period_table), models (from fit_models).
    Output: DataFrame, same rows, columns census_block + the five SHARE_COLUMN values (each sums to 1).

    Example:
        >>> shares = method_shares(test_table, models); shares.iloc[:, 1:].sum()   # 1.0 each
    """
    shares = naive_shares(table)
    for method, model in models.items():
        shares[SHARE_COLUMN[method]] = to_shares(model.predict(table[FEATURES]))
    shares.insert(0, "census_block", table["census_block"].to_numpy())
    return shares


# =============================================================================================
# Scoring on the test period
# =============================================================================================
def validation_row(test_name: str, unit_level: str, method: str, metric: str, value: float, n: int,
                   ci_low: float = np.nan, ci_high: float = np.nan, note: str = "", land_rule: str = LAND_RULE_MAIN) -> dict:
    """One row of landing_validation.csv.

    Input:  the column values; test_id is always TEST_ID; land_rule names the rule of "undeveloped acres" used.
    Output: dict with keys test_id, test_name, land_rule, unit_level, method, metric, value, ci_low, ci_high, n, note.

    Example:
        >>> validation_row("hindcast", "block", METHOD_NAIVE_A, "allocation_error", 0.73, 5897)["test_id"]   # 'V1'
    """
    return {"test_id": TEST_ID, "test_name": test_name, "land_rule": land_rule, "unit_level": unit_level, "method": method,
            "metric": metric, "value": value, "ci_low": ci_low, "ci_high": ci_high, "n": n, "note": note}


def top_block_capture(predicted_share: np.ndarray, observed: np.ndarray, top_share: float = TOP_BLOCK_SHARE) -> float:
    """Share of the observed new dwellings in the top_share of blocks a method ranks highest.

    Blocks tied at the cut-off value enter with the fraction of the remaining places (expected value under random
    tie-breaking).

    Input:  predicted_share (n numbers), observed (n counts), top_share (e.g. 0.10).
    Output: float in [0, 1].

    Example:
        >>> top_block_capture(np.array([.9, .1, 0, 0, 0, 0, 0, 0, 0, 0]), np.array([5, 5, 0, 0, 0, 0, 0, 0, 0, 0]))  # 0.5
    """
    predicted, observed = np.asarray(predicted_share, float), np.asarray(observed, float)
    places = int(round(top_share * len(predicted)))
    cut_value = np.sort(predicted)[::-1][places - 1]
    above, tied = predicted > cut_value, predicted == cut_value
    captured = observed[above].sum() + (places - above.sum()) / tied.sum() * observed[tied].sum()
    return float(captured / observed.sum())


def score_hindcast(test_table: pd.DataFrame, shares: pd.DataFrame, test_name_prefix: str = "hindcast 2019-2025",
                   methods: list[str] = METHODS, land_rule: str = LAND_RULE_MAIN) -> list[dict]:
    """Allocation error at three levels, top-10% capture and "new places" for every method and both outcome variants.

    Input:  test_table (from period_table for TEST_YEARS), shares (from method_shares, same rows), test_name_prefix
            (str), methods (labels to score), land_rule (the rule the table was built with, written on every row).
    Output: list of validation rows (dicts).

    Example:
        >>> rows = score_hindcast(test_table, test_shares); len(rows)
    """
    rows = []
    no_new_before = test_table["new_dwellings_prior_block"].to_numpy() == 0    # blocks without new dwellings 2011-2018
    for outcome_label, outcome_column in [(OUTCOME_ALL, "new_dwellings"), (OUTCOME_NO_ESTIMATES, "new_dwellings_no_estimates")]:
        test_name = f"{test_name_prefix}, {outcome_label}"
        observed = test_table[outcome_column].to_numpy(dtype=float)
        rows.append(validation_row(test_name, "block", "observed", "new_places_share", float(to_shares(observed)[no_new_before].sum()),
                                   int(no_new_before.sum()), note="share of observed dwellings in blocks with no new dwelling 2011-2018"))
        for method in methods:
            predicted = shares[SHARE_COLUMN[method]].to_numpy()
            for level, column in UNIT_LEVELS.items():
                rows.append(validation_row(test_name, level, method, "allocation_error",
                                           allocation_error(predicted, observed, test_table[column]),
                                           int(test_table[column].nunique())))
            rows.append(validation_row(test_name, "block", method, "top10pct_capture",
                                       top_block_capture(predicted, observed), int(round(TOP_BLOCK_SHARE * len(predicted))),
                                       note="share of observed dwellings in the 10% of blocks ranked highest"))
            rows.append(validation_row(test_name, "block", method, "new_places_share", float(predicted[no_new_before].sum()),
                                       int(no_new_before.sum()), note="share the method assigns to blocks with no new dwelling 2011-2018"))
    return [{**row, "land_rule": land_rule} for row in rows]


def tract_resample_weights(n_tracts: int, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = RANDOM_SEED) -> np.ndarray:
    """How often each tract is drawn in each bootstrap resample of tracts (with replacement).

    Input:  n_tracts (int, e.g. 58), resamples (int), seed (int).
    Output: ndarray (resamples x n_tracts) of draw counts; each row sums to n_tracts.

    Example:
        >>> tract_resample_weights(3, 2, 1).sum(axis=1)      # [3, 3]
    """
    draws = np.random.default_rng(seed).integers(0, n_tracts, size=(resamples, n_tracts))
    return np.stack([np.bincount(row, minlength=n_tracts) for row in draws])


def bootstrap_allocation_errors(test_table: pd.DataFrame, shares: pd.DataFrame, outcome_column: str, level: str,
                                weights: np.ndarray, tract_order: np.ndarray) -> dict[str, np.ndarray]:
    """Allocation error of every method in every tract resample, shares recomputed within the resample.

    A tract drawn twice enters twice (its units count as separate units).

    Input:  test_table, shares (as in score_hindcast), outcome_column ("new_dwellings" or "new_dwellings_no_estimates"),
            level ("block_group" or "tract"), weights (from tract_resample_weights), tract_order (tract ids, the
            columns of weights).
    Output: dict method -> ndarray of BOOTSTRAP_RESAMPLES allocation errors.

    Example:
        >>> errors = bootstrap_allocation_errors(test_table, shares, "new_dwellings", "tract", weights, tracts)
    """
    unit_column = UNIT_LEVELS[level]
    units = pd.DataFrame({"unit": test_table[unit_column], "tract": test_table["census_tract"],
                          "observed": test_table[outcome_column].astype(float)})
    for method in METHODS:
        units[method] = shares[SHARE_COLUMN[method]].to_numpy()
    per_unit = units.groupby("unit").agg({"tract": "first", "observed": "sum", **{m: "sum" for m in METHODS}})
    unit_weights = weights[:, pd.Index(tract_order).get_indexer(per_unit["tract"])]          # resamples x units
    observed = per_unit["observed"].to_numpy()
    observed_shares = unit_weights * observed / (unit_weights @ observed)[:, None]
    errors = {}
    for method in METHODS:
        predicted = per_unit[method].to_numpy()
        predicted_shares = unit_weights * predicted / (unit_weights @ predicted)[:, None]
        errors[method] = 0.5 * np.abs(predicted_shares - observed_shares).sum(axis=1)
    return errors


def compare_methods(test_table: pd.DataFrame, shares: pd.DataFrame, test_name_prefix: str = "comparison 2019-2025",
                    land_rule: str = LAND_RULE_MAIN, verbose: bool = VERBOSE) -> list[dict]:
    """Difference in allocation error (model minus naive; negative = model better) at block-group and tract level with
    a 95% percentile interval from tract resamples, for both outcome variants. A model beats a naive method when the
    interval excludes 0. The learned surface is also compared with the simple model.

    Input:  test_table, shares (as in score_hindcast), test_name_prefix (str), land_rule (written on every row).
    Output: list of validation rows (metric "difference_in_allocation_error", method "A minus B").

    Example:
        >>> rows = compare_methods(test_table, test_shares, verbose=False)
    """
    tract_order = np.sort(test_table["census_tract"].unique())
    weights = tract_resample_weights(len(tract_order))
    pairs = [(model, naive) for model in MODEL_METHODS for naive in NAIVE_METHODS] + [(METHOD_BOOSTING, METHOD_POISSON)]
    tail = (1 - CONFIDENCE_LEVEL) / 2
    rows = []
    for outcome_label, outcome_column in [(OUTCOME_ALL, "new_dwellings"), (OUTCOME_NO_ESTIMATES, "new_dwellings_no_estimates")]:
        for level in ["block_group", "tract"]:
            resampled = bootstrap_allocation_errors(test_table, shares, outcome_column, level, weights, tract_order)
            for first, second in pairs:
                point = (allocation_error(shares[SHARE_COLUMN[first]].to_numpy(), test_table[outcome_column].to_numpy(), test_table[UNIT_LEVELS[level]])
                         - allocation_error(shares[SHARE_COLUMN[second]].to_numpy(), test_table[outcome_column].to_numpy(), test_table[UNIT_LEVELS[level]]))
                low, high = np.quantile(resampled[first] - resampled[second], [tail, 1 - tail])
                verdict = "beats" if high < 0 else ("loses" if low > 0 else "interval includes 0")
                rows.append(validation_row(f"{test_name_prefix}, {outcome_label}", level, f"{first} minus {second}",
                                           "difference_in_allocation_error", point, int(test_table[UNIT_LEVELS[level]].nunique()),
                                           low, high, f"{first.split(':')[0]} {verdict} {second.split(':')[0]}; "
                                           f"{BOOTSTRAP_RESAMPLES} tract resamples, seed {RANDOM_SEED}"))
    if verbose:
        print(pd.DataFrame(rows)[["test_name", "unit_level", "method", "value", "ci_low", "ci_high", "note"]].round(3).to_string(), "\n")
    return [{**row, "land_rule": land_rule} for row in rows]


def permit_counts(blocks: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """City permits for new residential buildings issued in PERMIT_YEARS, counted by block, with the city flag.

    City blocks: centroid inside the city limits at the end of the last permit year. Permits without a point are dropped.

    Input:  blocks (from read_blocks).
    Output: DataFrame, one row per block, columns census_block, permits (count), is_city_block (bool).

    Example:
        >>> permit_counts(blocks, verbose=False)["permits"].sum()
    """
    raw = gpd.read_file(PERMITS_GPKG)
    show_table("city new-residential permits (input)", raw.drop(columns="geometry"), verbose)
    issued_year = pd.to_datetime(raw["issue"]).dt.year
    permits = raw[issued_year.between(*PERMIT_YEARS) & raw.geometry.notna()].to_crs(METRIC_CRS)
    located = gpd.sjoin(permits[["geometry"]], blocks[["census_block", "geometry"]], predicate="within", how="left")
    counts = located["census_block"].value_counts()
    city = city_limit_features(blocks, PERMIT_YEARS[1], verbose)
    table = pd.DataFrame({"census_block": blocks["census_block"].to_numpy(),
                          "permits": blocks["census_block"].map(counts).fillna(0).astype(int).to_numpy(),
                          "is_city_block": city["inside_city_limits"].astype(bool).to_numpy()})
    if verbose:
        print(f"permits issued {PERMIT_YEARS[0]}-{PERMIT_YEARS[1]} with a point: {len(permits):,} (no point: "
              f"{int((issued_year.between(*PERMIT_YEARS) & raw.geometry.isna()).sum())}); outside every block "
              f"{int(located['census_block'].isna().sum())}; in non-city blocks {table.loc[~table['is_city_block'], 'permits'].sum()}")
        show_table("permits by block", table[table["permits"] > 0], verbose)
    return table


def permit_cross_check(test_table: pd.DataFrame, shares: pd.DataFrame, permits: pd.DataFrame) -> list[dict]:
    """Allocation error of every method restricted to city blocks (shares renormalised) against permit counts; one
    permit is one building, so this checks location, not units. The observed 2019-2025 dwellings are scored the same
    way as a reference (how far units and buildings differ).

    Input:  test_table, shares (as in score_hindcast), permits (from permit_counts, same block order).
    Output: list of validation rows.

    Example:
        >>> rows = permit_cross_check(test_table, test_shares, permits)
    """
    city = permits["is_city_block"].to_numpy()
    observed = permits["permits"].to_numpy(dtype=float)[city]
    candidates = {method: shares[SHARE_COLUMN[method]].to_numpy()[city] for method in METHODS}
    candidates["reference: observed new dwellings 2019-2025"] = test_table["new_dwellings"].to_numpy(dtype=float)[city]
    rows = []
    for method, predicted in candidates.items():
        for level, column in UNIT_LEVELS.items():
            rows.append(validation_row(f"city permits {PERMIT_YEARS[0]}-{PERMIT_YEARS[1]}", level, method, "allocation_error",
                                       allocation_error(predicted, observed, test_table[column][city]),
                                       int(test_table[column][city].nunique()),
                                       note=f"city blocks only (limits at end of {PERMIT_YEARS[1]}); {int(observed.sum())} permits"))
    return rows


def permutation_importances(model: HistGradientBoostingRegressor, test_table: pd.DataFrame,
                            verbose: bool = VERBOSE) -> pd.DataFrame:
    """Permutation importance of the learned surface's features on the test period: the rise in block-level allocation
    error when one feature's column is shuffled (PERMUTATION_REPEATS shuffles, seeded).

    Input:  model (fitted learned surface), test_table (from period_table for TEST_YEARS).
    Output: DataFrame, one row per feature, columns feature, rise_in_allocation_error_mean, rise_in_allocation_error_sd,
            rank (1 = most important).

    Example:
        >>> permutation_importances(models[METHOD_BOOSTING], test_table, verbose=False).head(3)
    """
    block_ids = test_table["census_block"]

    def negative_allocation_error(estimator, features, observed):
        return -allocation_error(estimator.predict(features), np.asarray(observed), block_ids)

    result = permutation_importance(model, test_table[FEATURES], test_table["new_dwellings"].to_numpy(dtype=float),
                                    scoring=negative_allocation_error, n_repeats=PERMUTATION_REPEATS,
                                    random_state=RANDOM_SEED)
    table = pd.DataFrame({"feature": FEATURES, "rise_in_allocation_error_mean": result.importances_mean,
                          "rise_in_allocation_error_sd": result.importances_std})
    table = table.sort_values("rise_in_allocation_error_mean", ascending=False).reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    show_table("permutation importance (test period, block allocation error)", table, verbose, rows=len(table))
    return table


def redevelopment_condition(blocks: pd.DataFrame, stock: pd.DataFrame, state_year: int) -> pd.DataFrame:
    """The blocks where the replaced-building flag applies at a state: no undeveloped land other than land built later
    (no land of the groups without a building today) and a dwelling density at that state (dwellings / census land
    acres) above the REDEVELOPMENT_DENSITY_QUANTILE of the blocks with dwellings at that state.

    Input:  blocks (from read_blocks), stock (from read_housing_stock), state_year (e.g. 2018).
    Output: DataFrame indexed by census_block (block order), columns dwellings_at_start, no_other_land (bool), dense
            (bool), applies (bool), threshold (dwellings per acre, the same on every row).

    Example:
        >>> redevelopment_condition(blocks, stock, 2018)["applies"].sum()
    """
    land = blocks.set_index("census_block")["land_acres"]
    per_block = parcel_state(stock, state_year, LAND_RULE_ROBUST).groupby("census_block")[   # rule-independent columns
        ["dwellings", "no_building_today_acres"]].sum().reindex(land.index).fillna(0)
    density = np.divide(per_block["dwellings"].to_numpy(dtype=float), land.to_numpy(), out=np.zeros(len(land)),
                        where=land.to_numpy() > 0)
    threshold = float(np.quantile(density[per_block["dwellings"].to_numpy() > 0], REDEVELOPMENT_DENSITY_QUANTILE))
    condition = pd.DataFrame({"dwellings_at_start": per_block["dwellings"].to_numpy(),
                              "no_other_land": per_block["no_building_today_acres"].to_numpy() == 0,
                              "dense": density > threshold}, index=land.index)
    condition["applies"] = condition["no_other_land"] & condition["dense"]
    condition["threshold"] = threshold
    return condition


def flag_redevelopment(blocks: pd.DataFrame, stock: pd.DataFrame, verbose: bool = VERBOSE) -> tuple[pd.DataFrame, list[dict]]:
    """Flag likely replaced buildings separately for each state of FLAG_STATE_YEARS: a parcel built after the state year
    in a block where redevelopment_condition applies at that state. The main land rule does not count their land as
    undeveloped at that state. The flag is rough: it also catches infill on a lot that was vacant but sits in a dense
    block.

    Input:  blocks (from read_blocks), stock (from read_housing_stock).
    Output: (stock with one bool column flagged_replaced_<state year> per state, validation rows: per state the number of
            flagged parcels; per period the share of its new dwellings flagged at its start and the share in blocks
            whose undeveloped land is all land built later).

    Example:
        >>> stock, rows = flag_redevelopment(blocks, stock, verbose=False); stock["flagged_replaced_2010"].sum()
    """
    stock = stock.copy()
    rows, conditions = [], {}
    for state_year in FLAG_STATE_YEARS:
        condition = redevelopment_condition(blocks, stock, state_year)
        conditions[state_year] = condition
        built_after = (stock["dating_year"] > state_year).fillna(False).to_numpy(dtype=bool)
        flagged = built_after & stock["census_block"].map(condition["applies"]).to_numpy(dtype=bool)
        stock[f"flagged_replaced_{state_year}"] = flagged
        rows.append(validation_row("replaced-building flag", "parcel", f"state {state_year}", "flagged_parcels_built_later",
                                   int(flagged.sum()), int(built_after.sum()),
                                   note=f"n = parcels built after {state_year}; density threshold "
                                        f"{condition['threshold'].iloc[0]:.2f} dwellings per acre"))
        if verbose:
            print(f"state {state_year}: {int(condition['applies'].sum()):,} blocks where the flag applies (density above "
                  f"{condition['threshold'].iloc[0]:.2f} per acre, no vacant or farm land); {int(flagged.sum()):,} of "
                  f"{int(built_after.sum()):,} parcels built later flagged")
    for label, period_years in [(PERIOD_FIT, FIT_YEARS), (PERIOD_TEST, TEST_YEARS)]:
        start = period_start_year(period_years)
        built_in_period = stock["dating_year"].between(*period_years).fillna(False).to_numpy(dtype=bool)
        in_only_later = stock["census_block"].map(conditions[start]["no_other_land"]).to_numpy(dtype=bool)
        flagged = built_in_period & stock[f"flagged_replaced_{start}"].to_numpy(dtype=bool)
        new_units = stock["dwelling_units"].to_numpy() * built_in_period
        share_flagged = float(new_units[flagged].sum() / new_units.sum())
        share_only_later = float(new_units[in_only_later].sum() / new_units.sum())
        rows.append(validation_row("replaced-building flag", "parcel", label, "share_of_new_dwellings_on_flagged_parcels",
                                   share_flagged, int(flagged.sum()), note=f"n = flagged parcels built in the period (flag of state {start})"))
        rows.append(validation_row("replaced-building flag", "parcel", label,
                                   "share_of_new_dwellings_in_blocks_whose_undeveloped_land_is_all_built_later",
                                   share_only_later, int((built_in_period & in_only_later).sum()), note="n = such parcels"))
        if verbose:
            print(f"{label}: {share_only_later:.1%} of new dwellings in blocks whose only undeveloped land is land built later; "
                  f"{share_flagged:.1%} on {int(flagged.sum()):,} parcels flagged at {start}")
    return stock, rows


def rebuilding_rates(blocks: pd.DataFrame, stock: pd.DataFrame, min_dwellings: int, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Yearly rate of new dwellings on flagged (likely replaced) parcels per existing dwelling, 2011-2025, per block.

    For each block, over the periods in which the flag applies to it: units on flagged parcels / (dwellings at the
    period's start x years of the period). Blocks qualify when their mean dwellings at those starts is at least
    min_dwellings. The county-wide mean (flagged units / all dwelling-years of all blocks) is printed beside it.

    Input:  blocks, stock (with the flags of flag_redevelopment), min_dwellings (int, e.g. 20).
    Output: DataFrame, one row per qualifying block, columns census_block, flagged_units, dwelling_years, rate (per year).

    Example:
        >>> rates = rebuilding_rates(blocks, stock, 20, verbose=False); rates["rate"].quantile(0.9)
    """
    totals = pd.DataFrame(0.0, index=blocks["census_block"], columns=["flagged_units", "dwelling_years", "periods"])
    county_units, county_years = 0.0, 0.0
    for period_years in [FIT_YEARS, TEST_YEARS]:
        start = period_start_year(period_years)
        condition = redevelopment_condition(blocks, stock, start)
        years = period_years[1] - period_years[0] + 1
        built = stock["dating_year"].between(*period_years).fillna(False).to_numpy(dtype=bool) & \
            stock[f"flagged_replaced_{start}"].to_numpy(dtype=bool)
        units = stock.loc[built].groupby("census_block")["dwelling_units"].sum().reindex(condition.index).fillna(0)
        applies = condition["applies"]
        totals["flagged_units"] += units.where(applies, 0)
        totals["dwelling_years"] += (condition["dwellings_at_start"] * years).where(applies, 0)
        totals["periods"] += applies.astype(float) * years
        county_units += units.sum()
        county_years += condition["dwellings_at_start"].sum() * years
    qualifying = totals[(totals["periods"] > 0) & (totals["dwelling_years"] / totals["periods"].where(totals["periods"] > 0, 1) >= min_dwellings)]
    rates = qualifying.assign(rate=qualifying["flagged_units"] / qualifying["dwelling_years"]).drop(columns="periods").reset_index()
    if verbose:
        rebuilt = rates[rates["flagged_units"] > 0]["rate"]
        print(f"rebuilding rate per existing dwelling and year, blocks where the flag applies with >= {min_dwellings} dwellings "
              f"({len(rates)} blocks, {int((rates['flagged_units'] > 0).sum())} rebuilt): median {rates['rate'].median():.5f}, "
              f"q0.90 {rates['rate'].quantile(0.9):.5f}; among the blocks that rebuilt: median {rebuilt.median():.5f}, "
              f"q0.90 {rebuilt.quantile(0.9):.5f}; county-wide mean {county_units / county_years:.5f}")
    return rates


def rerun_under_land_rule(blocks: pd.DataFrame, stock: pd.DataFrame, geometry: pd.DataFrame, chosen: dict, land_rule: str,
                          with_comparisons: bool = True, verbose: bool = VERBOSE) -> dict:
    """Every method rerun with another land rule (LAND_RULE_ROBUST, LAND_RULE_NO_LATER, or LAND_RULE_PLAIN for the note
    row); the models are refitted
    with the settings chosen under the main rule (not re-tuned).

    Input:  blocks, stock (with the redevelopment flag), geometry (as above), chosen (settings from tune_boosting),
            land_rule (str), with_comparisons (bool: also the tract-bootstrap comparisons).
    Output: dict with "rows" (validation rows: allocation error at three levels, and the comparisons if asked),
            "fit_table", "test_table" (period tables under this rule), "test_shares" (method_shares output).

    Example:
        >>> robust = rerun_under_land_rule(blocks, stock, geometry, chosen, LAND_RULE_ROBUST, verbose=False)
    """
    fit_table = period_table(blocks, stock, geometry, FIT_YEARS, PERIOD_FIT, land_rule, verbose=False)
    test_table = period_table(blocks, stock, geometry, TEST_YEARS, PERIOD_TEST, land_rule, verbose=False)
    shares = method_shares(test_table, fit_models(fit_table, chosen, verbose=False))
    rows = [row for row in score_hindcast(test_table, shares, land_rule=land_rule) if row["metric"] == "allocation_error"]
    if with_comparisons:
        rows += compare_methods(test_table, shares, land_rule=land_rule, verbose=False)
    if verbose:
        print(f"land rule: {land_rule}")
        print(pd.DataFrame(rows)[["test_name", "unit_level", "method", "value", "ci_low", "ci_high"]].round(3).to_string(), "\n")
    return {"rows": rows, "fit_table": fit_table, "test_table": test_table, "test_shares": shares}


def reconstruction_note() -> list[dict]:
    """One note row saying what the land rules cannot isolate (RECONSTRUCTION_LIMITS).

    Input:  none.
    Output: list with one validation row (value empty).

    Example:
        >>> reconstruction_note()[0]["note"][:20]
    """
    return [validation_row("limits of the reconstruction (note)", "all", "all methods", "not isolated", np.nan, 0,
                           land_rule="every rule", note=RECONSTRUCTION_LIMITS)]


def superseded_rule_note(plain: dict) -> list[dict]:
    """One note row with the learned surface's three allocation errors under the superseded symmetric rule.

    Input:  plain (rerun_under_land_rule with LAND_RULE_PLAIN, with_comparisons=False).
    Output: list with one validation row (value = block level; all three levels in the note).

    Example:
        >>> superseded_rule_note(plain)[0]["note"]
    """
    rows = [row for row in plain["rows"] if row["method"] == METHOD_BOOSTING and OUTCOME_ALL in row["test_name"]]
    errors = {row["unit_level"]: row["value"] for row in rows}
    return [validation_row("superseded land rule (note)", "block", METHOD_BOOSTING, "allocation_error", errors["block"],
                           rows[0]["n"], land_rule=LAND_RULE_PLAIN,
                           note=f"symmetric rule, all new dwellings, learned surface block / block group / tract: "
                                f"{errors['block']:.3f} / {errors['block_group']:.3f} / {errors['tract']:.3f}")]


def add_robust_prediction(potential: pd.DataFrame, robust: dict, blocks: pd.DataFrame, stock: pd.DataFrame,
                          geometry: pd.DataFrame, chosen: dict, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Add the surface fitted and predicted under the robustness rule (developable land today only) as a labelled column
    next to the main prediction.

    Input:  potential (from landing_potential), robust (rerun_under_land_rule with LAND_RULE_ROBUST), blocks, stock,
            geometry, chosen (as above).
    Output: potential with one more column, ROBUST_PREDICTION_COLUMN.

    Example:
        >>> potential = add_robust_prediction(potential, robust, blocks, stock, geometry, chosen)
    """
    surface = fit_surface(robust["fit_table"], robust["test_table"], chosen, verbose)
    features_end = block_state_features(blocks, stock, geometry, SURFACE_STATE_YEAR, LAND_RULE_ROBUST, verbose=False)
    predicted = pd.Series(surface.predict(features_end[FEATURES]), index=features_end["census_block"])
    potential = potential.copy()
    potential[ROBUST_PREDICTION_COLUMN] = potential["census_block"].map(predicted).to_numpy()
    if verbose:
        print(f"robustness surface, county per {SURFACE_HORIZON_YEARS} years: {predicted.sum():,.0f}; correlation of block "
              f"predictions with the main surface "
              f"{np.corrcoef(potential[ROBUST_PREDICTION_COLUMN], potential['predicted_new_dwellings_per_7_years'])[0, 1]:.3f}")
    return potential


# =============================================================================================
# Supporting piece A: dwellings and residents, 2010-2020
# =============================================================================================
def dwellings_vs_residents(blocks: gpd.GeoDataFrame, stock: pd.DataFrame, verbose: bool = VERBOSE) -> tuple[pd.DataFrame, list[dict]]:
    """Change in residents of each 2020 tract 2010 -> 2020 against dwellings built 2010-2019 x the tract's persons per
    dwelling in 2020 (POP100 / HU100 over its blocks). 2010 block points are placed in the 2020 tract polygons.

    Input:  blocks (from read_blocks), stock (from read_housing_stock).
    Residents of blocks with no housing unit live in group quarters (dormitories, prisons, nursing homes); their sum
    per tract is listed as a pointer to institutions.

    Output: (per-tract DataFrame: census_tract, pop_2010, pop_2020, housing_units_2010, housing_units_2020,
            pop_2010_in_blocks_without_housing_units, pop_2020_in_blocks_without_housing_units, persons_per_dwelling_2020, dwellings_built_2010_2019, observed_change, predicted_change, difference,
            disagreement_rank (1 = largest |difference|); validation rows with county totals, slope, intercept, R2).

    Example:
        >>> tracts, rows = dwellings_vs_residents(blocks, stock, verbose=False)
    """
    tracts = blocks.dissolve(by="census_tract", aggfunc={"pop_2020": "sum", "housing_units_2020": "sum"}).reset_index()
    raw_2010 = pd.read_csv(BLOCKS_2010_CSV, dtype={"GEOID": str})
    show_table("2010 census blocks (input)", raw_2010, verbose)
    points_2010 = gpd.GeoDataFrame(raw_2010[["POP100", "HU100"]], crs=GEOGRAPHIC_CRS,
                                   geometry=gpd.points_from_xy(raw_2010["INTPTLON"].astype(float),
                                                               raw_2010["INTPTLAT"].astype(float))).to_crs(METRIC_CRS)
    placed = gpd.sjoin_nearest(points_2010, tracts[["census_tract", "geometry"]], how="left", distance_col="distance_m")
    placed = placed[~placed.index.duplicated()]
    by_tract_2010 = placed.groupby("census_tract")[["POP100", "HU100"]].sum()
    built = stock["dating_year"].between(*RESIDENT_CHECK_YEARS).fillna(False).to_numpy(dtype=bool)
    built_by_tract = stock.loc[built].groupby("census_tract")["dwelling_units"].sum()
    table = pd.DataFrame({"census_tract": tracts["census_tract"],
                          "pop_2010": tracts["census_tract"].map(by_tract_2010["POP100"]).fillna(0).astype(int),
                          "pop_2020": tracts["pop_2020"],
                          "housing_units_2010": tracts["census_tract"].map(by_tract_2010["HU100"]).fillna(0).astype(int),
                          "housing_units_2020": tracts["housing_units_2020"]})
    group_quarters_2010 = placed[(placed["HU100"] == 0)].groupby("census_tract")["POP100"].sum()
    group_quarters_2020 = blocks[blocks["housing_units_2020"] == 0].groupby("census_tract")["pop_2020"].sum()
    table["pop_2010_in_blocks_without_housing_units"] = table["census_tract"].map(group_quarters_2010).fillna(0).astype(int)
    table["pop_2020_in_blocks_without_housing_units"] = table["census_tract"].map(group_quarters_2020).fillna(0).astype(int)
    table["persons_per_dwelling_2020"] = table["pop_2020"] / table["housing_units_2020"]
    table["dwellings_built_2010_2019"] = table["census_tract"].map(built_by_tract).fillna(0).astype(int)
    table["observed_change"] = table["pop_2020"] - table["pop_2010"]
    table["predicted_change"] = table["dwellings_built_2010_2019"] * table["persons_per_dwelling_2020"]
    table["difference"] = table["observed_change"] - table["predicted_change"]
    table["disagreement_rank"] = table["difference"].abs().rank(ascending=False, method="first").astype(int)
    line = LinearRegression().fit(table[["predicted_change"]], table["observed_change"])
    r_squared = line.score(table[["predicted_change"]], table["observed_change"])
    land_rule = NOT_A_LAND_RULE
    name = f"supporting A: dwellings built {RESIDENT_CHECK_YEARS[0]}-{RESIDENT_CHECK_YEARS[1]} x persons per dwelling vs residents 2010-2020"
    method = "dwellings x tract persons per dwelling 2020"
    n_tracts = len(table)
    rows = [validation_row(name, "county", method, "observed_change_in_residents", float(table["observed_change"].sum()), n_tracts, land_rule=land_rule),
            validation_row(name, "county", method, "predicted_change_in_residents", float(table["predicted_change"].sum()), n_tracts, land_rule=land_rule),
            validation_row(name, "county", method, "dwellings_built", float(table["dwellings_built_2010_2019"].sum()), n_tracts, land_rule=land_rule),
            validation_row(name, "county", method, "census_housing_unit_change", float((table["housing_units_2020"] - table["housing_units_2010"]).sum()), n_tracts, land_rule=land_rule),
            validation_row(name, "tract", method, "slope_observed_on_predicted", float(line.coef_[0]), n_tracts, land_rule=land_rule),
            validation_row(name, "tract", method, "intercept", float(line.intercept_), n_tracts, land_rule=land_rule),
            validation_row(name, "tract", method, "r_squared", float(r_squared), n_tracts, land_rule=land_rule)]
    if verbose:
        print(f"2010 block points {len(points_2010):,}; placed outside every 2020 tract (nearest used) "
              f"{int((placed['distance_m'] > 0).sum())}")
        print(pd.DataFrame(rows)[["unit_level", "metric", "value"]].round(3).to_string(), "\n")
        show_table("tracts where the two disagree most", table.sort_values("disagreement_rank"), verbose,
                   rows=DISAGREEING_TRACTS_SHOWN)
    return table, rows


# =============================================================================================
# Supporting piece B: the generator's surface and three zones
# =============================================================================================
def zone_flags(zones: pd.DataFrame, features_end: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """The three zone flags of every block from the zone geometry and the undeveloped share at the end of 2025.

    zone_core: inside the Gainesville urban area and undeveloped share < CORE_MAX_UNDEVELOPED_SHARE; zone_edge: outside
    the Gainesville urban area (small towns and rural county), whatever its undeveloped share; zone_west_corridor:
    centroid west of I-75 and within WEST_CORRIDOR_BAND_M of SR 26 or SR 24. Core and edge never overlap.

    Input:  zones (from zone_geometry), features_end (from block_state_features for SURFACE_STATE_YEAR).
    Output: DataFrame, one row per block, columns census_block, zone_core, zone_edge, zone_west_corridor (bool),
            zone_group (str, e.g. "core + west corridor", "none").

    Example:
        >>> zone_flags(zones, features_2025, verbose=False)["zone_group"].value_counts()
    """
    joined = zones.merge(features_end[["census_block", "undeveloped_share"]], on="census_block")
    flags = pd.DataFrame({
        "census_block": joined["census_block"],
        "zone_core": joined["inside_urban_area"] & (joined["undeveloped_share"] < CORE_MAX_UNDEVELOPED_SHARE),
        "zone_edge": ~joined["inside_urban_area"],
        "zone_west_corridor": joined["west_of_interstate"] & (joined["distance_sr26_sr24_m"] <= WEST_CORRIDOR_BAND_M)})
    names = {"zone_core": "core", "zone_edge": "edge", "zone_west_corridor": "west corridor"}
    flags["zone_group"] = flags[list(names)].apply(lambda row: " + ".join(names[c] for c in names if row[c]) or "none", axis=1)
    if verbose:
        print(f"zones at end of {SURFACE_STATE_YEAR}: {flags['zone_group'].value_counts().to_dict()}")
    return flags


def choose_example_blocks(flags: pd.DataFrame, zones: pd.DataFrame, test_table: pd.DataFrame) -> dict[str, str]:
    """Three example blocks followed through the notebook (rule in EXAMPLE_BLOCK_RULE).

    Input:  flags (from zone_flags), zones (from zone_geometry), test_table (from period_table for TEST_YEARS).
    Output: dict {"core": block id, "edge": block id, "rural": block id}.

    Example:
        >>> choose_example_blocks(flags, zones, test_table)      # {'core': '1200100...', ...}
    """
    joined = flags.merge(zones, on="census_block").merge(test_table[["census_block", "new_dwellings"]], on="census_block")
    edge = joined[joined["zone_edge"] & (joined["distance_urban_boundary_m"] <= EDGE_EXAMPLE_MAX_DISTANCE_M)]
    rural = joined[joined["zone_edge"] & (joined["distance_urban_boundary_m"] >= RURAL_MIN_DISTANCE_M)]
    pick = lambda rows: rows.sort_values(["new_dwellings", "census_block"], ascending=[False, True])["census_block"].iloc[0]
    return {"core": pick(joined[joined["zone_core"]]), "edge": pick(edge), "rural": pick(rural)}


def fit_surface(fit_table: pd.DataFrame, test_table: pd.DataFrame, chosen: dict, verbose: bool = VERBOSE) -> HistGradientBoostingRegressor:
    """The learned surface fitted once more on both periods stacked (each row with its own start-of-period features).

    Outcomes are put on a SURFACE_HORIZON_YEARS basis (count x 7 / period length) with weight period length / 7, the
    Poisson form of an exposure offset, so predictions are new dwellings per 7 years.

    Input:  fit_table, test_table (from period_table), chosen (settings from tune_boosting).
    Output: fitted HistGradientBoostingRegressor.

    Example:
        >>> surface = fit_surface(fit_table, test_table, chosen, verbose=False)
    """
    stacked = pd.concat([fit_table, test_table], ignore_index=True)
    lengths = np.where(stacked["period"] == PERIOD_FIT, FIT_YEARS[1] - FIT_YEARS[0] + 1, TEST_YEARS[1] - TEST_YEARS[0] + 1)
    target = stacked["new_dwellings"].to_numpy(dtype=float) * SURFACE_HORIZON_YEARS / lengths
    surface = make_boosting_model(chosen).fit(stacked[FEATURES], target, sample_weight=lengths / SURFACE_HORIZON_YEARS)
    if verbose:
        print(f"surface fitted on {len(stacked):,} block-periods with {chosen}; mean target per {SURFACE_HORIZON_YEARS} years "
              f"{np.average(target, weights=lengths):.2f} per block")
    return surface


def landing_potential(surface: HistGradientBoostingRegressor, features_end: pd.DataFrame, flags: pd.DataFrame,
                      test_table: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """The surface the generator will use: predicted new dwellings per 7 years from the state at the end of 2025.

    Input:  surface (from fit_surface), features_end (block_state_features for SURFACE_STATE_YEAR), flags (from
            zone_flags), test_table (for the observed 2019-2025 dwellings).
    Output: DataFrame, one row per block, columns census_block, census_block_group, census_tract,
            predicted_new_dwellings_per_7_years, undeveloped_acres_2025, undeveloped_share_2025, dwellings_2025,
            new_dwellings_2019_2025, zone_core, zone_edge, zone_west_corridor, zone_group.

    Example:
        >>> potential = landing_potential(surface, features_2025, flags, test_table, verbose=False)
    """
    potential = features_end[["census_block", "census_block_group", "census_tract"]].copy()
    potential["predicted_new_dwellings_per_7_years"] = surface.predict(features_end[FEATURES])
    potential["undeveloped_acres_2025"] = features_end["undeveloped_acres"].to_numpy()
    potential["undeveloped_share_2025"] = features_end["undeveloped_share"].to_numpy()
    potential["dwellings_2025"] = features_end["dwellings"].to_numpy()
    potential = potential.merge(test_table[["census_block", "new_dwellings"]].rename(
        columns={"new_dwellings": "new_dwellings_2019_2025"}), on="census_block").merge(flags, on="census_block")
    if verbose:
        print(f"predicted new dwellings per {SURFACE_HORIZON_YEARS} years, county: "
              f"{potential['predicted_new_dwellings_per_7_years'].sum():,.0f} (2019-2025 observed "
              f"{potential['new_dwellings_2019_2025'].sum():,})")
        show_table("landing potential", potential, verbose)
    return potential


def zones_summary(potential: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Blocks, undeveloped acres, dwellings, 2019-2025 new dwellings and predicted new dwellings per zone (any overlap)
    and per overlap group of zones.

    Input:  potential (from landing_potential).
    Output: DataFrame, one row per zone and per zone group, columns grouping ("zone" or "overlap group"), zone, blocks,
            undeveloped_acres_2025, dwellings_2025, new_dwellings_2019_2025, share_of_new_dwellings_2019_2025,
            predicted_new_dwellings_per_7_years, share_of_predicted.

    Example:
        >>> zones_summary(potential, verbose=False)
    """
    sums = {"blocks": ("census_block", "size"), "undeveloped_acres_2025": ("undeveloped_acres_2025", "sum"),
            "dwellings_2025": ("dwellings_2025", "sum"), "new_dwellings_2019_2025": ("new_dwellings_2019_2025", "sum"),
            "predicted_new_dwellings_per_7_years": ("predicted_new_dwellings_per_7_years", "sum"),
            **({ROBUST_PREDICTION_COLUMN: (ROBUST_PREDICTION_COLUMN, "sum")} if ROBUST_PREDICTION_COLUMN in potential else {})}
    per_zone = pd.concat([potential[potential[flag]].assign(zone=flag).groupby("zone").agg(**sums)
                          for flag in ["zone_core", "zone_edge", "zone_west_corridor"]]).reset_index()
    per_zone.insert(0, "grouping", "zone (any overlap)")
    per_group = potential.groupby("zone_group").agg(**sums).reset_index().rename(columns={"zone_group": "zone"})
    per_group.insert(0, "grouping", "overlap group")
    county = potential.assign(zone="county").groupby("zone").agg(**sums).reset_index()
    county.insert(0, "grouping", "county")
    summary = pd.concat([per_zone, per_group, county], ignore_index=True)
    summary["share_of_new_dwellings_2019_2025"] = summary["new_dwellings_2019_2025"] / potential["new_dwellings_2019_2025"].sum()
    summary["share_of_predicted"] = summary["predicted_new_dwellings_per_7_years"] / potential["predicted_new_dwellings_per_7_years"].sum()
    if ROBUST_PREDICTION_COLUMN in potential:
        summary["share_of_predicted_developable_today_only"] = summary[ROBUST_PREDICTION_COLUMN] / potential[ROBUST_PREDICTION_COLUMN].sum()
    if verbose:
        print(summary.round(3).to_string(), "\n")
    return summary


# =============================================================================================
# Outputs
# =============================================================================================
FILE_ROW_MEANING = {                          # [DESIGN] what one row of each output is
    "blocks": "one 2020 block in one period (fit 2011-2018, test 2019-2025): start-of-period features (main land rule), "
              "outcome and every method's share (model shares in the fit period are in-sample)",
    "validation": "one method, unit level, metric and land rule of test V1 (or one comparison with its tract-bootstrap "
                  "interval), plus the replaced-building flag, the superseded-rule note and supporting piece A",
    "settings": "one setting of the boosting grid in one round with its tract cross-validation scores on 2011-2018; "
                "`chosen` marks the setting used",
    "importance": "one feature of the learned surface with its permutation importance on 2019-2025",
    "potential": "one 2020 block: predicted new dwellings per 7 years from the state at the end of 2025 (main land rule; "
                 "the developable_today_only column is the robustness variant), land and zone flags",
    "residents": "one 2020 tract: residents 2010 and 2020, dwellings built 2010-2019 x persons per dwelling",
    "zones": "one zone (any overlap), one overlap group of zones, or the county",
    "block_zones": "one 2020 block: tract, the three zone flags, inside the 2026 Gainesville city limits, representative "
                   "point (longitude, latitude)",
    "files": "one output file of the landing, scenario-table and population-housing scripts"}


def blocks_output(tables: dict[str, pd.DataFrame], shares: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """landing_blocks.parquet: both period tables with every method's share.

    Input:  tables {PERIOD_FIT: fit_table, PERIOD_TEST: test_table}, shares {same keys: method_shares output}.
    Output: DataFrame, one row per block and period (2 x 5,897).

    Example:
        >>> blocks_output({PERIOD_FIT: fit_table, PERIOD_TEST: test_table}, {PERIOD_FIT: fit_shares, PERIOD_TEST: test_shares})
    """
    return pd.concat([tables[label].merge(shares[label], on="census_block") for label in [PERIOD_FIT, PERIOD_TEST]],
                     ignore_index=True)


def settings_output(cv_scores: pd.DataFrame) -> pd.DataFrame:
    """landing_settings.csv: the grid rounds with their cross-validation scores and the fixed settings around them.

    Input:  cv_scores (from tune_boosting).
    Output: DataFrame, one row per grid setting and round, plus columns loss, early_stopping, cv_folds, cv_groups,
            cv_period, selection_metric, land_rule, seed, poisson_regression_alpha (same on every row).

    Example:
        >>> settings_output(cv_scores).columns.tolist()
    """
    return cv_scores.assign(loss="poisson", early_stopping=False, cv_folds=CV_FOLDS, cv_groups="census tract",
                            cv_period=PERIOD_FIT, selection_metric=f"pooled out-of-fold allocation error, {CV_SELECTION_LEVEL}",
                            land_rule=LAND_RULE_MAIN, seed=RANDOM_SEED, poisson_regression_alpha=POISSON_ALPHA)


def block_zones_table(blocks: gpd.GeoDataFrame, flags: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """block_zones.csv for the other layers: zone flags, the 2026 city-limits flag and the representative point.

    The city flag and the coordinates both use the block's representative point (always inside the block).

    Input:  blocks (from read_blocks), flags (from zone_flags).
    Output: DataFrame, one row per block, columns census_block, census_tract, zone_core, zone_west_corridor, zone_edge,
            inside_gainesville_city_limits_2026 (bool), longitude, latitude (degrees, WGS 84).

    Example:
        >>> block_zones_table(blocks, flags, verbose=False).head()
    """
    points = blocks.geometry.representative_point()
    inside = points.within(city_limits_at(CITY_LIMITS_YEAR, verbose).iloc[0])
    points_geographic = points.to_crs(GEOGRAPHIC_CRS)
    table = pd.DataFrame({"census_block": blocks["census_block"].to_numpy(), "census_tract": blocks["census_tract"].to_numpy(),
                          "inside_gainesville_city_limits_2026": inside.to_numpy(),
                          "longitude": points_geographic.x.to_numpy(), "latitude": points_geographic.y.to_numpy()})
    table = table.merge(flags[["census_block", "zone_core", "zone_west_corridor", "zone_edge"]], on="census_block")
    table = table[["census_block", "census_tract", "zone_core", "zone_west_corridor", "zone_edge",
                   "inside_gainesville_city_limits_2026", "longitude", "latitude"]]
    show_table("block zones", table, verbose)
    return table


def update_files_table(rows: list[dict], verbose: bool = VERBOSE) -> pd.DataFrame:
    """Merge rows into landing_files.csv (shared by landing.py, scenario_table.py and population_housing.py): rows for
    the same file replace the old ones, other files stay.

    Input:  rows (list of dicts with file, one_row_is, rows, columns).
    Output: the files table after the update (DataFrame), also written.

    Example:
        >>> update_files_table([{"file": "x.csv", "one_row_is": "...", "rows": 3, "columns": "a, b"}])
    """
    new = pd.DataFrame(rows)
    path = OUTPUT_FILES["files"]
    old = pd.read_csv(path) if path.exists() else new.iloc[:0]
    files = pd.concat([old[~old["file"].isin(new["file"]) & (old["file"] != path.name)], new], ignore_index=True)
    files = pd.concat([files, pd.DataFrame([{"file": path.name, "one_row_is": FILE_ROW_MEANING["files"],
                                             "rows": len(files) + 1, "columns": "file, one_row_is, rows, columns"}])],
                      ignore_index=True)
    files.to_csv(path, index=False)
    show_table(f"written {path.name}", files, verbose, rows=len(files))
    return files


def write_outputs(outputs: dict[str, pd.DataFrame], verbose: bool = VERBOSE) -> pd.DataFrame:
    """Write every output table (parquet or CSV by OUTPUT_FILES) and update landing_files.csv.

    Input:  outputs (dict name -> DataFrame, names as in OUTPUT_FILES without "files").
    Output: the files table (DataFrame: file, one_row_is, rows, columns).

    Example:
        >>> write_outputs({"blocks": blocks_table, ...})
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, table in outputs.items():
        path = OUTPUT_FILES[name]
        table.to_parquet(path, index=False) if path.suffix == ".parquet" else table.to_csv(path, index=False)
        show_table(f"written {path.name}", table, verbose)
        rows.append({"file": path.name, "one_row_is": FILE_ROW_MEANING[name], "rows": len(table),
                     "columns": ", ".join(table.columns)})
    return update_files_table(rows, verbose)


def run_self_checks() -> None:
    """Assert that the scoring and resampling helpers do what their docstrings say; called first by the notebook.

    Input:  none.  Output: none (raises AssertionError on a failure).

    Example:
        >>> run_self_checks()
    """
    assert np.allclose(to_shares(np.array([2, 0, 6])), [0.25, 0, 0.75])
    assert allocation_error(np.array([.5, .5]), np.array([1, 0]), pd.Series(["a", "b"])) == 0.5
    assert allocation_error(np.array([.5, .5]), np.array([1, 0]), pd.Series(["a", "a"])) == 0.0
    assert top_block_capture(np.array([.9, .1] + [0] * 8), np.array([5, 5] + [0] * 8)) == 0.5
    assert top_block_capture(np.array([.5, .5] + [0] * 8), np.array([5, 5] + [0] * 8)) == 0.5   # tie at the cut-off
    toy = pd.DataFrame({"census_block": list("abcd"), "census_block_group": ["g1", "g1", "g2", "g2"],
                        "census_tract": ["t1", "t1", "t2", "t2"], "new_dwellings_prior_block": [4, 0, 0, 0],
                        "undeveloped_acres": [1.0, 3.0, 0.0, 0.0], "land_acres": [1.0, 1.0, 1.0, 1.0],
                        "new_dwellings": [0, 2, 2, 0], "new_dwellings_no_estimates": [0, 2, 2, 0]})
    naive = naive_shares(toy)
    assert np.allclose(naive["share_naive_b"], [0.25, 0.75, 0, 0]) and np.allclose(naive["share_naive_c"], [.25, .75, 0, 0])
    toy_shares = naive.assign(**{SHARE_COLUMN[m]: naive["share_naive_c"] for m in MODEL_METHODS})
    unit_weights = np.ones((1, 2), dtype=int)       # every tract drawn once reproduces the plain allocation error
    resampled = bootstrap_allocation_errors(toy, toy_shares, "new_dwellings", "tract", unit_weights, np.array(["t1", "t2"]))
    assert np.isclose(resampled[METHOD_NAIVE_C][0], allocation_error(naive["share_naive_c"], toy["new_dwellings"], toy["census_tract"]))
    points = pd.DataFrame({"x": [0.0, 500.0, 2000.0], "y": [0.0, 0.0, 0.0]})
    sums = neighbourhood_sums(pd.DataFrame({"centroid_x": [0.0], "centroid_y": [0.0]}), points,
                              pd.DataFrame({"w": [1, 2, 4]}), 1000)
    assert sums["w"].iloc[0] == 3


def run_all(verbose: bool = VERBOSE) -> dict:
    """Run every step in order and write all outputs (the notebook calls the same functions one by one).

    Input:  verbose (bool).
    Output: dict of the intermediate tables and fitted models, keys as the variable names below.

    Example:
        >>> results = run_all(verbose=False); results["validation"].head()
    """
    assert housing_stock_is_final(), "waiting for the housing stock (no dwelling_kind column yet)"
    blocks = read_blocks(verbose)
    edges = read_drive_edges(verbose)
    geometry = geometry_features(blocks, edges, verbose)
    zones = zone_geometry(blocks, edges, verbose)
    stock = read_housing_stock(blocks, verbose)
    stock, redevelopment_rows = flag_redevelopment(blocks, stock, verbose)
    fit_table = period_table(blocks, stock, geometry, FIT_YEARS, PERIOD_FIT, verbose=verbose)
    test_table = period_table(blocks, stock, geometry, TEST_YEARS, PERIOD_TEST, verbose=verbose)
    features_end = block_state_features(blocks, stock, geometry, SURFACE_STATE_YEAR, verbose=verbose)
    flags = zone_flags(zones, features_end, verbose)
    cv_scores, chosen = tune_boosting(fit_table, verbose)
    models = fit_models(fit_table, chosen, verbose)
    shares = {PERIOD_FIT: method_shares(fit_table, models), PERIOD_TEST: method_shares(test_table, models)}
    permits = permit_counts(blocks, verbose)
    robust = rerun_under_land_rule(blocks, stock, geometry, chosen, LAND_RULE_ROBUST, verbose=verbose)
    no_later = rerun_under_land_rule(blocks, stock, geometry, chosen, LAND_RULE_NO_LATER, verbose=verbose)
    plain = rerun_under_land_rule(blocks, stock, geometry, chosen, LAND_RULE_PLAIN, with_comparisons=False, verbose=verbose)
    residents, resident_rows = dwellings_vs_residents(blocks, stock, verbose)
    validation = pd.DataFrame(score_hindcast(test_table, shares[PERIOD_TEST])
                              + compare_methods(test_table, shares[PERIOD_TEST], verbose=verbose)
                              + permit_cross_check(test_table, shares[PERIOD_TEST], permits)
                              + redevelopment_rows + robust["rows"] + no_later["rows"] + superseded_rule_note(plain)
                              + reconstruction_note() + resident_rows)
    importance = permutation_importances(models[METHOD_BOOSTING], test_table, verbose)
    surface = fit_surface(fit_table, test_table, chosen, verbose)
    potential = landing_potential(surface, features_end, flags, test_table, verbose)
    potential = add_robust_prediction(potential, robust, blocks, stock, geometry, chosen, verbose)
    outputs = {"blocks": blocks_output({PERIOD_FIT: fit_table, PERIOD_TEST: test_table}, shares),
               "validation": validation, "settings": settings_output(cv_scores), "importance": importance,
               "potential": potential, "residents": residents, "zones": zones_summary(potential, verbose),
               "block_zones": block_zones_table(blocks, flags, verbose)}
    files = write_outputs(outputs, verbose)
    return {**outputs, "files": files, "chosen": chosen, "models": models, "surface": surface}


if __name__ == "__main__":
    run_all()
