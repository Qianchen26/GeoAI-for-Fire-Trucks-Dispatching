"""Housing stock of Alachua County from the parcel roll: one row per parcel, the shared input of the landing and
fire-rate experiments of the scenario generator.

A self-contained script. It reads the state parcel tax roll (assessment year 2026) with its land area, the parcel code
labels, the 2020 census blocks, the Census Building Permits Survey for the county and the generalized land use of
2024, and writes to research_v3/data/scenarios:

    housing_stock.parquet          one row per parcel: location, census geography, use and stock group, year built,
                                   dwelling units with their source, living and land area, developable land flag
    housing_stock_checks.csv       every check as (check, group, value)
    housing_stock_columns.csv      meaning, unit, source and an example of every column

"Dwelling", "stock group" and "year built" are defined here once, so both experiments use the same picture.
No address field is read or printed. Run this file with Python; the notebook research_v3/notebooks/W3_housing_stock.ipynb
imports its functions instead.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]                    # [DESIGN] this file lives in research_v3/code/scenarios/
PARCEL_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "alachua_parcels"    # [SOURCE] state parcel tax roll, read only
PARCELS_CSV = PARCEL_RAW_DIR / "parcels.csv"                          # [SOURCE] roll attributes and centroid, one row per polygon
PARCEL_LAND_AREA_CSV = PARCEL_RAW_DIR / "parcel_land_area.csv"        # [SOURCE] LND_SQFOOT, one row per polygon
PARCEL_CODE_LABELS_CSV = PROJECT_ROOT / "research_v3" / "data" / "parcel_code_labels.csv"   # [SOURCE] labels parsed from the roll's field guide
CENSUS_BLOCKS_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "census2020_blocks_alachua.gpkg"  # [SOURCE] 2020 census blocks with HU100, AREALAND
BUILDING_PERMITS_CSV = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "census_bps_alachua_county_annual.csv"  # [SOURCE] Census Building Permits Survey
LAND_USE_GPKG = PROJECT_ROOT / "data" / "raw" / "fgdl_geoplan" / "lu_gen_2024_alachua.gpkg"  # [SOURCE] FGDL generalized land use 2024
OUTPUT_DIR = PROJECT_ROOT / "research_v3" / "data" / "scenarios"      # [DESIGN]
HOUSING_STOCK_PARQUET = OUTPUT_DIR / "housing_stock.parquet"          # [DESIGN]
HOUSING_STOCK_CHECKS_CSV = OUTPUT_DIR / "housing_stock_checks.csv"    # [DESIGN]
HOUSING_STOCK_COLUMNS_CSV = OUTPUT_DIR / "housing_stock_columns.csv"  # [DESIGN]

# --- Roll fields ---------------------------------------------------------------------------------------
ROLL_COLUMNS = ["OBJECTID", "PARCEL_ID", "DOR_UC", "ACT_YR_BLT", "IMP_QUAL", "TOT_LVG_AR", "NO_BULDNG", "NO_RES_UNT",
                "CENSUS_BK", "centroid_longitude", "centroid_latitude"]  # [DESIGN] no address field is read
BLANK_NUMERIC_CODE = 0             # [SOURCE] the layer returns 0 where the roll leaves a numeric field blank
PLACEHOLDER_YEAR_BUILT = 1900      # [DESIGN] the roll's 1900 is a stand-in for "old, year unknown" (a spike in every group)

# --- Stock groups ----------------------------------------------------------------------------------------
# Department of Revenue land use code (field guide, printed pages 5-7) -> stock group; codes not listed are "other"
# (009 common elements, 090-098 leaseholds, utilities, mining, rights-of-way, water, centrally assessed, ...).
STOCK_GROUP_BY_USE_CODE = {        # [DESIGN]
    "001": "single_family", "002": "mobile_home", "003": "multi_family_large", "004": "condominium",
    "008": "multi_family_small", "005": "other_residential", "006": "other_residential", "007": "other_residential",
    "000": "vacant_residential",
    **{f"{code:03d}": "commercial" for code in range(11, 40)},
    **{f"{code:03d}": "industrial" for code in range(41, 50)},
    **{f"{code:03d}": "agricultural" for code in range(50, 70)},
    **{f"{code:03d}": "institutional" for code in range(71, 80)},
    **{f"{code:03d}": "governmental" for code in range(80, 90)},
    "099": "acreage_not_agricultural",
    "010": "vacant_non_residential", "040": "vacant_non_residential", "070": "vacant_non_residential"}
OTHER_STOCK_GROUP = "other"        # [DESIGN] every use code not in the mapping
STOCK_GROUP_ORDER = ["single_family", "mobile_home", "multi_family_large", "condominium", "multi_family_small",
                     "other_residential", "vacant_residential", "commercial", "industrial", "agricultural",
                     "institutional", "governmental", "acreage_not_agricultural", "vacant_non_residential", "other"]  # [DESIGN]

# --- Dwelling units (rule in order: no building -> implausible roll count -> roll -> one per parcel -> from living
# area; every other parcel 0) [DESIGN] ---------------------------------------------------------------------------
DWELLING_GROUPS = ["single_family", "mobile_home", "multi_family_large", "condominium", "multi_family_small",
                   "other_residential"]  # [DESIGN] residential groups; parcels of other groups hold dwellings only by roll count
ONE_UNIT_GROUPS = ["single_family", "mobile_home", "condominium"]  # [DESIGN] without a roll count, 1 unit per parcel
LIVING_AREA_GROUPS = ["multi_family_small", "multi_family_large", "other_residential"]  # [DESIGN] without a roll count, units from living area
MINIMUM_UNITS_FROM_LIVING_AREA = {"multi_family_small": 2, "multi_family_large": 10, "other_residential": 1}  # [DESIGN] 008 means fewer than 10 units (so at least 2), 003 means 10 or more; other residential holds at least one
IMPLAUSIBLE_ROLL_COUNT_MINIMUM = 10  # [DESIGN] a roll count of at least this many units ...
IMPLAUSIBLE_AREA_PER_UNIT_SQFT = 300  # [DESIGN] ... with less living area per unit than this appears to count beds or lots, not dwellings
FALLBACK_AREA_GROUP = "multi_family_large"  # [DESIGN] median area per unit used for an implausible count outside the living-area groups
MINIMUM_UNITS_OUTSIDE_LIVING_AREA_GROUPS = 1  # [DESIGN] such a parcel still holds at least one dwelling
UNIT_SOURCE_ROLL = "roll"          # [DESIGN] labels of dwelling_units_source
UNIT_SOURCE_ONE_PER_PARCEL = "one per parcel"
UNIT_SOURCE_LIVING_AREA = "from living area"
UNIT_SOURCE_IMPLAUSIBLE_ROLL = "from living area (roll count implausible)"
UNIT_SOURCE_NO_BUILDING = "no building"            # residential group, but no year built and no living area
UNIT_SOURCE_NOT_DWELLING = "not a dwelling group"  # non-residential group without a roll count
DWELLING_ON_OTHER_LAND = "dwelling_on_other_land"  # [DESIGN] dwelling_kind of dwellings on non-residential parcels (farm homes and the like)
DEVELOPABLE_GROUPS = ["vacant_residential", "agricultural", "acreage_not_agricultural"]  # [DESIGN]

# --- Units and comparisons -----------------------------------------------------------------------------------
SQUARE_FEET_PER_ACRE = 43_560      # [STANDARD]
SQUARE_METRES_PER_ACRE = 4046.8564224  # [STANDARD]
METRIC_CRS = "EPSG:3087"           # [STANDARD] Florida GDL Albers, metres, for the nearest-block search
TRACT_DIGITS, BLOCK_GROUP_DIGITS, BLOCK_DIGITS = 11, 12, 15  # [STANDARD] census GEOID lengths
PERMIT_UNIT_COLUMNS = ["units_1_unit", "units_2_units", "units_3_4_units", "units_5plus"]  # [SOURCE] Building Permits Survey, units authorised (with imputation)
COMPARISON_YEARS = list(range(2000, 2026))  # [DESIGN] years of the permit comparison
PERMIT_LAG_YEARS = 1               # [DESIGN] permits lead completions by about a year
CENSUS_YEAR_BUILT_LAST = 2019      # [DESIGN] units built up to this year are compared with the 2020 census housing units
LAND_USE_CLASS_BY_GROUP = {"vacant_residential": "VACANT RESIDENTIAL", "agricultural": "AGRICULTURAL",
                           "acreage_not_agricultural": "ACREAGE NOT ZONED FOR AGRICULTURE"}  # [SOURCE] lu_gen_2024 DESCRIPT
EXAMPLE_LABELS_PER_GROUP = 3       # [DESIGN] use labels printed per stock group
VERBOSE = True                     # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Helpers
# =============================================================================================
def show_table(name: str, table: pd.DataFrame, verbose: bool = VERBOSE, rows: int = 5) -> None:
    """Print a table's name, shape and first rows.

    Input:  name (str), table (DataFrame), rows (int).
    Output: none (prints).

    Example:
        >>> show_table("parcels", parcels)       # --- parcels (108929, 12) + five rows
    """
    if verbose:
        print(f"--- {name} {table.shape}")
        print(table.head(rows).to_string(), "\n")


def blank_to_missing(values: pd.Series) -> pd.Series:
    """Turn the roll's 0 for "blank" into a missing value.

    Input:  values (Series of numbers, e.g. [1987, 0, NaN]).
    Output: Series of Int64, e.g. [1987, <NA>, <NA>].

    Example:
        >>> blank_to_missing(pd.Series([1987, 0])).tolist()    # [1987, <NA>]
    """
    numbers = pd.to_numeric(values, errors="coerce").astype("Int64")
    return numbers.where(numbers != BLANK_NUMERIC_CODE)


def checks_frame(rows: list[tuple]) -> pd.DataFrame:
    """Make a check table from (check, group, value) tuples.

    Input:  rows (list of 3-tuples, e.g. [("permits", "total", 1234)]).
    Output: DataFrame, columns check, group, value.

    Example:
        >>> checks_frame([("a", "b", 1)]).shape                   # (1, 3)
    """
    return pd.DataFrame(rows, columns=["check", "group", "value"])


# =============================================================================================
# Inputs
# =============================================================================================
def read_parcel_roll(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the roll (no address fields) and its land area, one row per parcel.

    The layer has one row per polygon; a parcel drawn as several polygons repeats with identical roll attributes and
    its own centroid. One row per parcel is kept: the polygon with the smallest OBJECTID gives the centroid.

    Input:  none (reads parcels.csv and parcel_land_area.csv).
    Output: DataFrame, one row per parcel (108,929), columns PARCEL_ID ("07702-000-000"), DOR_UC ("052"), ACT_YR_BLT,
            IMP_QUAL, TOT_LVG_AR (sq ft), NO_BULDNG, NO_RES_UNT, CENSUS_BK ("120010019081"), centroid_longitude,
            centroid_latitude (WGS 84), LND_SQFOOT (sq ft), polygons (int, polygons of the parcel).

    Example:
        >>> roll = read_parcel_roll(verbose=False)
        >>> len(roll), roll["PARCEL_ID"].is_unique                 # (108929, True)
    """
    raw = pd.read_csv(PARCELS_CSV, usecols=ROLL_COLUMNS, dtype={"PARCEL_ID": str, "DOR_UC": str, "IMP_QUAL": str,
                                                                "CENSUS_BK": str})
    land = pd.read_csv(PARCEL_LAND_AREA_CSV, dtype={"PARCEL_ID": str})
    show_table("parcel roll (input, one row per polygon, address fields not read)", raw, verbose)
    show_table("parcel land area (input, one row per polygon)", land, verbose)
    assert land.groupby("PARCEL_ID")["LND_SQFOOT"].nunique(dropna=False).max() == 1, "a parcel has two land areas"
    roll = raw.sort_values("OBJECTID").assign(polygons=raw.groupby("PARCEL_ID")["OBJECTID"].transform("size"))
    roll = roll.drop_duplicates("PARCEL_ID").drop(columns="OBJECTID")
    roll = roll.merge(land.drop_duplicates("PARCEL_ID"), on="PARCEL_ID", how="left").reset_index(drop=True)
    if verbose:
        print(f"polygons {len(raw):,} -> parcels {len(roll):,} | parcels drawn as several polygons "
              f"{int((roll['polygons'] > 1).sum()):,} (centroid of the first polygon kept)")
        show_table("parcel roll (one row per parcel)", roll, verbose)
    return roll


def read_code_labels(verbose: bool = VERBOSE) -> dict[str, pd.Series]:
    """Read the labels of the land use codes and improvement quality codes (parsed from the roll's field guide).

    Input:  none.
    Output: dict with "use" (Series, code "001" -> "Single Family") and "quality" (Series, "3" -> "Average").

    Example:
        >>> read_code_labels(verbose=False)["use"]["002"]           # 'Mobile Homes'
    """
    labels = pd.read_csv(PARCEL_CODE_LABELS_CSV, dtype=str)
    show_table("parcel code labels (input)", labels, verbose)
    return {"use": labels[labels["field"] == "DOR_UC"].set_index("code")["label"],
            "quality": labels[labels["field"] == "IMP_QUAL"].set_index("code")["label"]}


# =============================================================================================
# Stock groups and dwelling units
# =============================================================================================
def assign_stock_group(use_code: pd.Series) -> pd.Series:
    """Map each land use code to its stock group.

    Input:  use_code (Series of 3-digit str codes, e.g. ["001", "003", "052", "094"]).
    Output: Series of str, e.g. ["single_family", "multi_family_large", "agricultural", "other"].

    Example:
        >>> assign_stock_group(pd.Series(["001", "010", "099", "009"])).tolist()
        ... # ['single_family', 'vacant_non_residential', 'acreage_not_agricultural', 'other']
    """
    return use_code.map(STOCK_GROUP_BY_USE_CODE).fillna(OTHER_STOCK_GROUP)


def estimate_dwelling_units(stock: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Count the dwelling units of each parcel, say where the count comes from and what kind of dwelling it is.

    Rule, first that applies: a residential-group parcel with no year built and no living area holds no building, 0
    ("no building"); a roll count of 10 or more with less than 300 sq ft of living area per unit appears to count beds
    or lots and is replaced by the living-area estimate below ("from living area (roll count implausible)"); the
    roll's unit count when above 0, in every stock group ("roll"); a non-residential parcel without a roll count has 0
    ("not a dwelling group"); 1 for single family, mobile home and condominium ("one per parcel"); for the
    multi-family and other residential groups, living area divided by the median living area per unit of the parcels
    of the same group with a plausible roll count, rounded, at least 2 (small multi-family), 10 (large multi-family)
    or 1 (other residential) ("from living area"). An implausible count outside those groups uses the large
    multi-family median and at least 1 unit. dwelling_kind is the stock group for a residential group, else
    "dwelling_on_other_land", and empty for a parcel without dwellings.

    Input:  stock (DataFrame, one row per parcel, columns stock_group, NO_RES_UNT, actual_year_built (Int64),
            living_area_sqft (Int64)).
    Output: DataFrame, same index, columns dwelling_units (Int64), dwelling_units_source (str), dwelling_kind (str or
            <NA>), roll_unit_count (Int64, the roll's own number), e.g. (75, "roll", "multi_family_large", 75),
            (1, "roll", "dwelling_on_other_land", 1) for a farm home, (230, "from living area (roll count implausible)",
            "multi_family_large", 2277), (0, "not a dwelling group", <NA>, 0).

    Example:
        >>> units = estimate_dwelling_units(stock, verbose=False)
        >>> units.groupby("dwelling_units_source")["dwelling_units"].sum()
    """
    group = stock["stock_group"]
    roll_units = pd.to_numeric(stock["NO_RES_UNT"], errors="coerce").fillna(0)
    area = stock["living_area_sqft"].astype("Float64").fillna(0).astype(float)
    dwelling = group.isin(DWELLING_GROUPS)
    no_building = dwelling & stock["actual_year_built"].isna() & (area <= 0)
    # a parcel without living area cannot be tested and keeps its roll count
    implausible = (roll_units >= IMPLAUSIBLE_ROLL_COUNT_MINIMUM) & (area > 0) & (area / roll_units.where(roll_units > 0) < IMPLAUSIBLE_AREA_PER_UNIT_SQFT)
    with_count = (roll_units > 0) & (area > 0) & ~implausible
    area_per_unit = (area / roll_units)[with_count].groupby(group[with_count]).median()
    estimate_group = group.where(group.isin(LIVING_AREA_GROUPS), FALLBACK_AREA_GROUP)
    minimum = group.map(MINIMUM_UNITS_FROM_LIVING_AREA).astype(float).fillna(MINIMUM_UNITS_OUTSIDE_LIVING_AREA_GROUPS)
    from_area = np.maximum((area / estimate_group.map(area_per_unit).astype(float)).round().fillna(0), minimum)
    source = np.select([no_building, implausible, roll_units > 0, ~dwelling, group.isin(ONE_UNIT_GROUPS), group.isin(LIVING_AREA_GROUPS)],
                       [UNIT_SOURCE_NO_BUILDING, UNIT_SOURCE_IMPLAUSIBLE_ROLL, UNIT_SOURCE_ROLL, UNIT_SOURCE_NOT_DWELLING,
                        UNIT_SOURCE_ONE_PER_PARCEL, UNIT_SOURCE_LIVING_AREA], UNIT_SOURCE_NOT_DWELLING)
    units = np.select([source == UNIT_SOURCE_ROLL, source == UNIT_SOURCE_ONE_PER_PARCEL,
                       (source == UNIT_SOURCE_LIVING_AREA) | (source == UNIT_SOURCE_IMPLAUSIBLE_ROLL)],
                      [roll_units, 1, from_area], 0)
    units = pd.array(units, dtype="float").astype("Int64")
    kind = pd.Series(np.where(dwelling, group, DWELLING_ON_OTHER_LAND), index=stock.index).where(units > 0).astype("string")
    result = pd.DataFrame({"dwelling_units": units, "dwelling_units_source": source, "dwelling_kind": kind,
                           "roll_unit_count": roll_units.astype("Int64")}, index=stock.index)
    if verbose:
        print("median living area per unit (sq ft), parcels with a plausible roll count:",
              area_per_unit.reindex(LIVING_AREA_GROUPS).round(0).to_dict())
        print(result.groupby("dwelling_units_source")["dwelling_units"].agg(["size", "sum"]).to_string())
        print(result.groupby("dwelling_kind")["dwelling_units"].agg(["size", "sum"]).to_string())
        replaced = result[implausible]
        print(f"implausible roll counts replaced: {len(replaced)} parcels, roll {int(roll_units[implausible].sum()):,} -> "
              f"{int(replaced['dwelling_units'].sum()):,} units")
        print(f"roll units on residential parcels without year built and living area (counted as 0): "
              f"{int(roll_units[no_building].sum()):,}\n")
    return result


# =============================================================================================
# Census geography
# =============================================================================================
def read_census_blocks(verbose: bool = VERBOSE) -> gpd.GeoDataFrame:
    """Read the 2020 census blocks of the county with their housing units and land area.

    Input:  none.
    Output: GeoDataFrame, one row per block (5,897), columns census_block (15-digit GEOID), housing_units_2020 (HU100),
            land_area_m2 (AREALAND), water_area_m2 (AREAWATER), geometry (WGS 84).

    Example:
        >>> blocks = read_census_blocks(verbose=False)
        >>> blocks["housing_units_2020"].sum()
    """
    raw = gpd.read_file(CENSUS_BLOCKS_GPKG)
    show_table("2020 census blocks (input, attributes)", pd.DataFrame(raw.drop(columns="geometry")), verbose)
    blocks = gpd.GeoDataFrame({"census_block": raw["GEOID"].astype(str), "housing_units_2020": raw["HU100"].astype(int),
                               "land_area_m2": raw["AREALAND"].astype(float), "water_area_m2": raw["AREAWATER"].astype(float)},
                              geometry=raw.geometry, crs=raw.crs)
    assert blocks["census_block"].str.len().eq(BLOCK_DIGITS).all() and blocks["census_block"].is_unique
    return blocks


def locate_census_blocks(longitude: pd.Series, latitude: pd.Series, blocks: gpd.GeoDataFrame,
                         verbose: bool = VERBOSE) -> pd.DataFrame:
    """Find the 2020 census block containing each point; the nearest block when the point lies in none.

    Input:  longitude, latitude (Series of WGS 84 degrees, same index), blocks (from read_census_blocks).
    Output: DataFrame, same index, columns census_tract (11 digits), census_block_group (12), census_block (15),
            block_found_by ("within" or "nearest").

    Example:
        >>> located = locate_census_blocks(roll["centroid_longitude"], roll["centroid_latitude"], blocks, verbose=False)
        >>> located["block_found_by"].value_counts().to_dict()
    """
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(longitude, latitude), index=longitude.index, crs=4326)
    within = gpd.sjoin(points, blocks[["census_block", "geometry"]], predicate="within", how="left")
    within = within[~within.index.duplicated(keep="first")]["census_block"]
    outside = within.isna()
    nearest = gpd.sjoin_nearest(points[outside].to_crs(METRIC_CRS), blocks[["census_block", "geometry"]].to_crs(METRIC_CRS))
    nearest = nearest[~nearest.index.duplicated(keep="first")]["census_block"]
    block = within.fillna(nearest).astype(str)
    located = pd.DataFrame({"census_tract": block.str[:TRACT_DIGITS], "census_block_group": block.str[:BLOCK_GROUP_DIGITS],
                            "census_block": block, "block_found_by": np.where(outside, "nearest", "within")}, index=longitude.index)
    if verbose:
        print(f"points {len(points):,} | inside a block {int((~outside).sum()):,} | nearest block {int(outside.sum()):,}")
        show_table("census geography (output)", located, verbose)
    return located


# =============================================================================================
# Assembly
# =============================================================================================
OUTPUT_COLUMNS = ["parcel_id", "longitude", "latitude", "census_tract", "census_block_group", "census_block",
                  "parcel_use_code", "parcel_use", "stock_group", "actual_year_built", "year_built_is_placeholder",
                  "dwelling_units", "dwelling_units_source", "dwelling_kind", "roll_unit_count", "living_area_sqft",
                  "building_count", "land_area_acres",
                  "improvement_quality", "is_developable_land"]  # [DESIGN] column order of the output table


def build_housing_stock(roll: pd.DataFrame, labels: dict[str, pd.Series], blocks: gpd.GeoDataFrame,
                        verbose: bool = VERBOSE) -> pd.DataFrame:
    """Assemble the housing stock table, one row per parcel.

    Input:  roll (from read_parcel_roll), labels (from read_code_labels), blocks (from read_census_blocks).
    Output: DataFrame, one row per parcel (108,929), columns OUTPUT_COLUMNS, e.g. a single-family parcel:
            ("07702-000-000", -82.29, 29.80, "12001001908", "120010019081", "120010019081002", "001",
             "Single Family", "single_family", 2000, False, 1, "roll", "single_family", 1, 825, 1, 33.0, "Below Average",
             False).

    Example:
        >>> stock = build_housing_stock(roll, labels, blocks, verbose=False)
        >>> stock.groupby("stock_group")["dwelling_units"].sum()
    """
    use_code = roll["DOR_UC"].str.strip().str.zfill(3)
    stock = pd.DataFrame({
        "parcel_id": roll["PARCEL_ID"].str.strip(), "longitude": roll["centroid_longitude"], "latitude": roll["centroid_latitude"],
        "parcel_use_code": use_code, "parcel_use": use_code.map(labels["use"]), "stock_group": assign_stock_group(use_code),
        "actual_year_built": blank_to_missing(roll["ACT_YR_BLT"]),
        "living_area_sqft": pd.to_numeric(roll["TOT_LVG_AR"], errors="coerce").astype("Int64"),
        "building_count": pd.to_numeric(roll["NO_BULDNG"], errors="coerce").astype("Int64"),
        "land_area_acres": (blank_to_missing(roll["LND_SQFOOT"]).astype("Float64") / SQUARE_FEET_PER_ACRE),
        "improvement_quality": roll["IMP_QUAL"].str.strip().map(labels["quality"]),
        "NO_RES_UNT": roll["NO_RES_UNT"]})
    stock["year_built_is_placeholder"] = (stock["actual_year_built"] == PLACEHOLDER_YEAR_BUILT).astype("boolean")
    stock = pd.concat([stock, estimate_dwelling_units(stock, verbose)], axis=1)
    stock = pd.concat([stock, locate_census_blocks(stock["longitude"], stock["latitude"], blocks, verbose)
                       .drop(columns="block_found_by")], axis=1)
    stock["is_developable_land"] = stock["stock_group"].isin(DEVELOPABLE_GROUPS)
    stock = stock[OUTPUT_COLUMNS]
    if verbose:
        show_table("housing stock (output)", stock, verbose)
        print(stock.dtypes.to_string(), "\n")
    return stock


# =============================================================================================
# Checks
# =============================================================================================
def check_stock_groups(stock: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Parcels and dwelling units by stock group (with three example use labels), by source and by dwelling kind.

    Input:  stock (housing stock table).
    Output: DataFrame, columns check, group, value.

    Example:
        >>> check_stock_groups(stock, verbose=False).query("check == 'parcels by stock group'")
    """
    summary = stock.groupby("stock_group").agg(parcels=("parcel_id", "size"), dwelling_units=("dwelling_units", "sum"),
                                               use_codes=("parcel_use_code", lambda codes: ",".join(sorted(codes.unique()))))
    summary = summary.reindex(STOCK_GROUP_ORDER).dropna(subset=["parcels"])
    examples = stock.groupby("stock_group")["parcel_use"].agg(
        lambda uses: " | ".join(uses.value_counts().index[:EXAMPLE_LABELS_PER_GROUP].str[:45]))
    by_source = stock.groupby("dwelling_units_source").agg(parcels=("parcel_id", "size"), dwelling_units=("dwelling_units", "sum"))
    by_kind = stock.groupby("dwelling_kind").agg(parcels=("parcel_id", "size"), dwelling_units=("dwelling_units", "sum"))
    rows = [("parcels by stock group", group, int(values["parcels"])) for group, values in summary.iterrows()]
    rows += [("dwelling units by stock group", group, int(values["dwelling_units"])) for group, values in summary.iterrows()]
    rows += [("use codes by stock group", group, values["use_codes"]) for group, values in summary.iterrows()]
    rows += [("dwelling units by source", source, int(values["dwelling_units"])) for source, values in by_source.iterrows()]
    rows += [("parcels by unit source", source, int(values["parcels"])) for source, values in by_source.iterrows()]
    rows += [("dwelling units by dwelling kind", kind, int(values["dwelling_units"])) for kind, values in by_kind.iterrows()]
    rows += [("parcels by dwelling kind", kind, int(values["parcels"])) for kind, values in by_kind.iterrows()]
    rows += [("placeholder year built 1900", "parcels", int(stock["year_built_is_placeholder"].fillna(False).sum())),
             ("year built", "parcels with a year built", int(stock["actual_year_built"].notna().sum()))]
    if verbose:
        print(summary.assign(most_common_use_labels=examples).to_string(), "\n")
        print(by_source.to_string(), "\n")
        print(by_kind.to_string(), "\n")
    return checks_frame(rows)


def read_permitted_units(verbose: bool = VERBOSE) -> pd.Series:
    """Units authorised by building permits in the county per year (sum of the four unit columns).

    Input:  none.
    Output: Series, index year (int), value units (int), e.g. 2000 -> 1973.

    Example:
        >>> read_permitted_units(verbose=False).loc[2024]
    """
    permits = pd.read_csv(BUILDING_PERMITS_CSV)
    show_table("Building Permits Survey, Alachua County (input)", permits[["year", "name"] + PERMIT_UNIT_COLUMNS], verbose)
    return permits.set_index("year")[PERMIT_UNIT_COLUMNS].sum(axis=1).astype(int)


def check_units_against_permits(stock: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Dwelling units by year built 2000-2025 against units authorised by permits, same year and one year earlier.

    Input:  stock (housing stock table).
    Output: DataFrame, columns check, group, value: units per year (roll and permits), correlation, lagged
            correlation, ratio of totals.

    Example:
        >>> check_units_against_permits(stock, verbose=False).query("group == 'correlation'")
    """
    built = stock.groupby("actual_year_built")["dwelling_units"].sum().reindex(COMPARISON_YEARS, fill_value=0).astype(int)
    permits = read_permitted_units(verbose)
    years = pd.DataFrame({"units_by_year_built": built, "units_permitted": permits.reindex(COMPARISON_YEARS),
                          "units_permitted_year_before": permits.reindex([year - PERMIT_LAG_YEARS for year in COMPARISON_YEARS]).values},
                         index=pd.Index(COMPARISON_YEARS, name="year"))
    lagged = years.dropna(subset=["units_permitted_year_before"])
    rows = [("units by year built vs permits", f"{year} | units by year built", int(values["units_by_year_built"])) for year, values in years.iterrows()]
    rows += [("units by year built vs permits", f"{year} | units permitted", int(values["units_permitted"])) for year, values in years.iterrows()]
    rows += [("units by year built vs permits", "correlation, same year", round(float(years["units_by_year_built"].corr(years["units_permitted"])), 3)),
             ("units by year built vs permits", f"correlation, permits {PERMIT_LAG_YEARS} year earlier",
              round(float(lagged["units_by_year_built"].corr(lagged["units_permitted_year_before"])), 3)),
             ("units by year built vs permits", "ratio of totals (roll / permits)",
              round(float(years["units_by_year_built"].sum() / years["units_permitted"].sum()), 3)),
             ("units by year built vs permits", "total units by year built", int(years["units_by_year_built"].sum())),
             ("units by year built vs permits", "total units permitted", int(years["units_permitted"].sum()))]
    if verbose:
        print(years.to_string(), "\n")
        print(checks_frame(rows).tail(5).to_string(index=False), "\n")
    return checks_frame(rows)


def compare_counts(ours: pd.Series, census: pd.Series) -> dict[str, float]:
    """Compare two counts per area: total ratio, correlation, median absolute difference.

    Input:  ours, census (Series indexed by area id, e.g. block group -> units); areas missing on one side count as 0.
    Output: dict with areas, total_ours, total_census, total_ratio, correlation, median_absolute_difference.

    Example:
        >>> compare_counts(pd.Series({"a": 10, "b": 5}), pd.Series({"a": 12, "b": 4}))["total_ratio"]   # 0.9375
    """
    both = pd.concat([ours.rename("ours"), census.rename("census")], axis=1).fillna(0)
    return {"areas": len(both), "total_ours": int(both["ours"].sum()), "total_census": int(both["census"].sum()),
            "total_ratio": round(float(both["ours"].sum() / both["census"].sum()), 3),
            "correlation": round(float(both["ours"].corr(both["census"])), 3),
            "median_absolute_difference": float((both["ours"] - both["census"]).abs().median())}


def check_units_against_census(stock: pd.DataFrame, blocks: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Dwelling units built up to 2019 against the 2020 census housing units, by block group and by tract.

    Input:  stock (housing stock table), blocks (from read_census_blocks).
    Output: DataFrame, columns check, group, value (areas, totals, total ratio, correlation, median absolute difference).

    Example:
        >>> check_units_against_census(stock, blocks, verbose=False)
    """
    built = stock[stock["actual_year_built"] <= CENSUS_YEAR_BUILT_LAST]
    rows = [("units vs 2020 census housing units", "units with year built up to 2019", int(built["dwelling_units"].sum())),
            ("units vs 2020 census housing units", "units without a year built (left out)",
             int(stock.loc[stock["actual_year_built"].isna(), "dwelling_units"].sum()))]
    for level, digits in [("block group", BLOCK_GROUP_DIGITS), ("tract", TRACT_DIGITS)]:
        ours = built.groupby(built["census_block"].str[:digits])["dwelling_units"].sum()
        census = blocks.groupby(blocks["census_block"].str[:digits])["housing_units_2020"].sum()
        result = compare_counts(ours, census)
        rows += [("units vs 2020 census housing units", f"{level} | {name}", value) for name, value in result.items()]
        if verbose:
            print(f"{level}: {result}")
    if verbose:
        print()
    return checks_frame(rows)


def check_block_group_agreement(stock: pd.DataFrame, roll: pd.DataFrame, located_by: pd.Series, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Agreement of the block group found from the centroid with the roll's own CENSUS_BK, and blocks found by nearest.

    Input:  stock (housing stock table), roll (from read_parcel_roll, same row order), located_by (Series of
            "within"/"nearest", same row order).
    Output: DataFrame, columns check, group, value.

    Example:
        >>> check_block_group_agreement(stock, roll, located_by, verbose=False)
    """
    roll_block_group = roll["CENSUS_BK"].astype("string").str.strip()
    filled = roll_block_group.str.len() == BLOCK_GROUP_DIGITS
    agree = (roll_block_group == stock["census_block_group"])[filled]
    rows = [("census geography", "parcels located by nearest block (centroid in no block)", int((located_by == "nearest").sum())),
            ("census geography", "parcels with a 12-digit CENSUS_BK in the roll", int(filled.sum())),
            ("census geography", "block group equals the roll's CENSUS_BK (share)", round(float(agree.mean()), 4)),
            ("census geography", "tract equals the roll's CENSUS_BK tract (share)",
             round(float((roll_block_group.str[:TRACT_DIGITS] == stock["census_tract"])[filled].mean()), 4))]
    if verbose:
        print(checks_frame(rows).to_string(index=False), "\n")
    return checks_frame(rows)


def check_land_area(stock: pd.DataFrame, blocks: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Land area: share of parcels with a value, acres by stock group, and the county total against the 2020 blocks
    (land only, and land plus water, since parcels can include lakes).

    Input:  stock (housing stock table), blocks (from read_census_blocks).
    Output: DataFrame, columns check, group, value.

    Example:
        >>> check_land_area(stock, blocks, verbose=False).query("group == 'ratio parcels / census land'")
    """
    acres = stock.groupby("stock_group")["land_area_acres"].sum().reindex(STOCK_GROUP_ORDER).dropna()
    census_acres = float(blocks["land_area_m2"].sum() / SQUARE_METRES_PER_ACRE)
    total = float(stock["land_area_acres"].sum())
    rows = [("land area", "share of parcels with a land area", round(float(stock["land_area_acres"].notna().mean()), 4))]
    rows += [("land area acres by stock group", group, round(float(value), 1)) for group, value in acres.items()]
    census_with_water = census_acres + float(blocks["water_area_m2"].sum() / SQUARE_METRES_PER_ACRE)
    rows += [("land area", "parcels total (acres)", round(total, 1)), ("land area", "2020 census blocks AREALAND (acres)", round(census_acres, 1)),
             ("land area", "ratio parcels / census land", round(total / census_acres, 3)),
             ("land area", "2020 census blocks AREALAND + AREAWATER (acres)", round(census_with_water, 1)),
             ("land area", "ratio parcels / census land and water", round(total / census_with_water, 3))]
    if verbose:
        print(checks_frame(rows).to_string(index=False), "\n")
    return checks_frame(rows)


def check_developable_land(stock: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Developable land in acres by stock group, beside the matching classes of the 2024 generalized land use.

    Input:  stock (housing stock table).
    Output: DataFrame, columns check, group, value.

    Example:
        >>> check_developable_land(stock, verbose=False)
    """
    land_use = gpd.read_file(LAND_USE_GPKG, ignore_geometry=True)
    show_table("generalized land use 2024 (input, attributes)", land_use, verbose)
    land_use_acres = land_use.groupby("DESCRIPT")["ACRES"].sum()
    rows = []
    for group, land_use_class in LAND_USE_CLASS_BY_GROUP.items():
        ours = float(stock.loc[stock["stock_group"] == group, "land_area_acres"].sum())
        theirs = float(land_use_acres.get(land_use_class, np.nan))
        rows += [("developable land acres", f"{group} | housing stock", round(ours, 1)),
                 ("developable land acres", f"{group} | land use 2024 ({land_use_class})", round(theirs, 1)),
                 ("developable land acres", f"{group} | ratio", round(ours / theirs, 3))]
    if verbose:
        print(checks_frame(rows).to_string(index=False), "\n")
    return checks_frame(rows)


# =============================================================================================
# Column dictionary, self checks, main
# =============================================================================================
COLUMN_MEANINGS = {  # [DESIGN] column -> (meaning, unit, source)
    "parcel_id": ("Parcel identifier of the tax roll", "", "roll PARCEL_ID"),
    "longitude": ("Longitude of the parcel centroid (first polygon for a parcel drawn as several)", "degrees (WGS 84)", "roll layer centroid"),
    "latitude": ("Latitude of the parcel centroid (first polygon for a parcel drawn as several)", "degrees (WGS 84)", "roll layer centroid"),
    "census_tract": ("2020 census tract containing the centroid", "11-digit GEOID", "2020 census blocks"),
    "census_block_group": ("2020 census block group containing the centroid", "12-digit GEOID", "2020 census blocks"),
    "census_block": ("2020 census block containing the centroid (nearest block when in none)", "15-digit GEOID", "2020 census blocks"),
    "parcel_use_code": ("Department of Revenue land use code", "code", "roll DOR_UC"),
    "parcel_use": ("Label of the land use code", "", "roll field guide pp. 5-7"),
    "stock_group": ("Housing stock group of the use code (see STOCK_GROUP_BY_USE_CODE)", "", "derived"),
    "actual_year_built": ("Year the primary structure was built; missing when the roll has 0 or blank", "year", "roll ACT_YR_BLT"),
    "year_built_is_placeholder": ("True when the year built is 1900, the roll's stand-in for an unknown old year", "", "derived"),
    "dwelling_units": ("Dwelling units on the parcel (rule in dwelling_units_source)", "count", "roll NO_RES_UNT or derived"),
    "dwelling_units_source": ("roll / one per parcel / from living area / from living area (roll count implausible: 10 or more units with under 300 sq ft each) / no building / not a dwelling group", "", "derived"),
    "dwelling_kind": ("Stock group of a residential parcel with dwellings, dwelling_on_other_land for dwellings on other land (farm homes and the like), empty without dwellings", "", "derived"),
    "roll_unit_count": ("The roll's own number of residential units (0 = blank)", "count", "roll NO_RES_UNT"),
    "living_area_sqft": ("Total living or usable area of all improvements", "square feet", "roll TOT_LVG_AR"),
    "building_count": ("Number of buildings on the parcel", "count", "roll NO_BULDNG"),
    "land_area_acres": ("Land area of the site; missing where the roll has none", "acres", "roll LND_SQFOOT / 43,560"),
    "improvement_quality": ("Label of the improvement quality code", "", "roll IMP_QUAL, field guide p. 15"),
    "is_developable_land": ("True for vacant residential, agricultural and acreage not zoned agricultural", "", "derived"),
}


def describe_columns(stock: pd.DataFrame) -> pd.DataFrame:
    """Build the column dictionary: meaning, unit, source and one example value per column.

    Input:  stock (housing stock table).
    Output: DataFrame, one row per column, columns column, meaning, unit, source, example.

    Example:
        >>> describe_columns(stock).set_index("column").loc["stock_group", "example"]
    """
    rows = []
    for column in OUTPUT_COLUMNS:
        meaning, unit, source = COLUMN_MEANINGS[column]
        present = stock[column].dropna()
        rows.append(dict(column=column, meaning=meaning, unit=unit, source=source, example=str(present.iloc[0]) if len(present) else ""))
    return pd.DataFrame(rows)


def run_self_checks() -> None:
    """Assert the stock-group mapping and the dwelling-unit rule on hand-made parcels.

    Input:  none.
    Output: none; raises AssertionError if a rule is broken.

    Example:
        >>> run_self_checks()
    """
    assert assign_stock_group(pd.Series(["000", "001", "003", "005", "009", "010", "039", "040", "070", "071", "089", "093", "099"])).tolist() == [
        "vacant_residential", "single_family", "multi_family_large", "other_residential", "other", "vacant_non_residential",
        "commercial", "vacant_non_residential", "vacant_non_residential", "institutional", "governmental", "other",
        "acreage_not_agricultural"]
    sample = pd.DataFrame({"stock_group": ["single_family", "single_family", "multi_family_large", "multi_family_large",
                                           "multi_family_large", "multi_family_small", "commercial", "condominium",
                                           "multi_family_large", "agricultural"],
                           "NO_RES_UNT": [2, 0, 100, 0, 0, 0, 5, 0, 2000, 0],
                           "actual_year_built": pd.array([1990, 1990, 2000, 2001, pd.NA, 1980, 1970, pd.NA, 2020, 1980], dtype="Int64"),
                           "living_area_sqft": pd.array([2000, 1500, 100000, 50000, 0, 900, 3000, 0, 280000, 2000], dtype="Int64")})
    units = estimate_dwelling_units(sample, verbose=False)
    # median area per unit of plausible multi_family_large counts = 100000 / 100 = 1000 -> 50000 sq ft = 50 units;
    # 2000 units on 280000 sq ft (140 sq ft each) is implausible -> 280000 / 1000 = 280 units
    assert units["dwelling_units"].tolist() == [2, 1, 100, 50, 0, 2, 5, 0, 280, 0], units["dwelling_units"].tolist()
    assert units["dwelling_units_source"].tolist() == ["roll", "one per parcel", "roll", "from living area", "no building",
                                                       "from living area", "roll", "no building",
                                                       "from living area (roll count implausible)", "not a dwelling group"]
    assert units["dwelling_kind"].fillna("").tolist() == ["single_family", "single_family", "multi_family_large", "multi_family_large",
                                                          "", "multi_family_small", "dwelling_on_other_land", "", "multi_family_large", ""]


def build_and_write(verbose: bool = VERBOSE) -> dict:
    """Run every step, write the table, its checks and its column dictionary, and return the intermediate tables.

    Input:  none.
    Output: dict with roll, labels, blocks, stock, checks (DataFrames).

    Example:
        >>> stages = build_and_write(verbose=False)
        >>> len(stages["stock"])                                       # 108929
    """
    run_self_checks()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stages = {"roll": read_parcel_roll(verbose), "labels": read_code_labels(verbose), "blocks": read_census_blocks(verbose)}
    stages["stock"] = build_housing_stock(stages["roll"], stages["labels"], stages["blocks"], verbose)
    stages["checks"] = run_checks(stages, verbose)
    write_outputs(stages, verbose)
    return stages


def write_outputs(stages: dict, verbose: bool = VERBOSE) -> None:
    """Write the housing stock table, its checks and its column dictionary.

    Input:  stages (dict with stock and checks).
    Output: none (three files in the output folder).

    Example:
        >>> write_outputs(stages)
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stages["stock"].to_parquet(HOUSING_STOCK_PARQUET, index=False)
    stages["checks"].to_csv(HOUSING_STOCK_CHECKS_CSV, index=False)
    describe_columns(stages["stock"]).to_csv(HOUSING_STOCK_COLUMNS_CSV, index=False)
    if verbose:
        print(f"wrote {len(stages['stock']):,} rows to {HOUSING_STOCK_PARQUET.name}, {len(stages['checks']):,} checks, "
              f"{len(OUTPUT_COLUMNS)} column descriptions")


def run_checks(stages: dict, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Run every check and return one long table (check, group, value as text).

    Input:  stages (dict with roll, blocks, stock).
    Output: DataFrame, columns check, group, value (str).

    Example:
        >>> run_checks(stages, verbose=False)["check"].unique()
    """
    stock, roll, blocks = stages["stock"], stages["roll"], stages["blocks"]
    located_by = locate_census_blocks(stock["longitude"], stock["latitude"], blocks, verbose=False)["block_found_by"]
    checks = pd.concat([check_stock_groups(stock, verbose), check_units_against_permits(stock, verbose),
                        check_units_against_census(stock, blocks, verbose), check_block_group_agreement(stock, roll, located_by, verbose),
                        check_land_area(stock, blocks, verbose), check_developable_land(stock, verbose)], ignore_index=True)
    checks["value"] = [str(int(value)) if isinstance(value, float) and value.is_integer() else str(value) for value in checks["value"]]
    return checks


if __name__ == "__main__":
    build_and_write()
