"""Structure-fire rates by building kind and age, and the tract hindcast that tests them (validation test V2 of the
scenario generator).

A self-contained script. It reads the structure fires of 2012-2025 (one row per fire, located on parcels), the housing
stock (one row per parcel), the raw federal incident files (for reporting coverage), the 2020 census blocks (tracts and
their neighbours) and, for the link to the dispatch record, the fiscal-year-2025 structure-fire calls with their
locations. Parts:
  A  definitions: rate group, exposure (dwelling-unit-years or building-years), age and construction-era classes,
     reporting coverage of each tract and year;
  B  hindcast: fit 2012-2018, predict the tract counts of 2019-2025 with seven methods, score them against the record,
     against persistence (bootstrap over tracts) and against the noise floor (Poisson draws);
  C  tables for the generator, fitted on all of 2012-2025: rates with exact Poisson intervals, the rate of the newest
     dwellings relative to all, tract factors, and a check whether the age gradient behaves as ageing or as era;
  D  link to the dispatch record: calls placed on parcels, calls by age class, tract shares against the model.
Outputs go to research_v3/data/scenarios. No street address is read or printed. Run this file with Python; the
notebook research_v3/notebooks/W3_fire_rates.ipynb imports its functions instead.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]                    # [DESIGN] this file lives in research_v3/code/scenarios/
DATA_DIR = PROJECT_ROOT / "research_v3" / "data"                       # [DESIGN]
BUILDING_FIRES_PARQUET = DATA_DIR / "building_fires.parquet"           # [SOURCE] one row per structure fire, 2012-2025
HOUSING_STOCK_PARQUET = DATA_DIR / "scenarios" / "housing_stock.parquet"  # [SOURCE] one row per parcel
NFIRS_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "nfirs_alachua"        # [SOURCE] county rows of the federal incident file
CENSUS_BLOCKS_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "census2020_blocks_alachua.gpkg"  # [SOURCE] 2020 blocks
ASSEMBLY_PER_FIRE_CSV = DATA_DIR / "calibration" / "assembly_per_fire.csv"  # [SOURCE] FY2025 structure-fire calls with line 1/2
UNIT_RESPONSES_PARQUET = DATA_DIR / "unit_responses.parquet"           # [SOURCE] FY2025 unit responses with incident coordinates
OUTPUT_DIR = DATA_DIR / "scenarios_v4"                                 # [DESIGN] outputs of the reworked generator
OUTPUT_FILES = {                   # [DESIGN] output name -> (file, what one row is)
    "rates": ("fire_rates.csv", "reading x outcome definition x rate group x class, fitted on 2012-2025"),
    "new_housing": ("fire_new_housing_ratio.csv", "outcome definition x dwelling subset: rate of age 0-9 over all classes"),
    "tract_factors": ("fire_tract_factors.csv", "tract x outcome definition x reading, fitted on 2012-2025"),
    "predictions": ("fire_tract_predictions.parquet", "tract x outcome definition x method, test period 2019-2025"),
    "coverage": ("fire_reporting_coverage.csv", "department x year (months covered) or tract x period x weighting (coverage share)"),
    "reading_check": ("fire_age_reading_check.csv", "subset x construction decade, or one summary row per subset and variant"),
    "dispatch": ("fire_dispatch_link.csv", "line x rate group x age class of the FY2025 structure-fire calls"),
    "validation": ("fire_validation.csv", "test x method x outcome definition x subset x metric"),
    "defaults": ("fire_defaults_used.csv", "missing value x place where a stand-in value was used"),
    "files": ("fire_files.csv", "output file")}

# --- Periods and outcome definitions -------------------------------------------------------------
ALL_YEARS = list(range(2012, 2026))   # [DESIGN] record years
FIT_YEARS = list(range(2012, 2019))   # [DESIGN] hindcast fit period
TEST_YEARS = list(range(2019, 2026))  # [DESIGN] hindcast test period
OUTCOMES = {"building fires": ["building fire"],  # [DESIGN] outcome definition -> fire classes
            "all structure fires": ["building fire", "confined fire", "other structure fire"]}
FIRST_EXPOSURE = 0                 # [SOURCE] exposure 0 is the original fire

# --- Rate groups -------------------------------------------------------------------------------------
RATE_GROUP_BY_DWELLING_KIND = {    # [DESIGN] dwelling kind of the housing stock -> rate group
    "single_family": "house", "dwelling_on_other_land": "house", "mobile_home": "mobile_home",
    "multi_family_small": "multi_family", "multi_family_large": "multi_family", "condominium": "multi_family",
    "other_residential": "multi_family"}
NON_RESIDENTIAL_STOCK_GROUPS = ["commercial", "industrial", "institutional", "governmental"]  # [DESIGN] with a year built or living area -> non_residential_building
DWELLING_RATE_GROUPS = ["house", "mobile_home", "multi_family"]  # [DESIGN] exposure in dwelling-unit-years
NON_RESIDENTIAL_GROUP = "non_residential_building"  # [DESIGN] exposure in building(parcel)-years
NO_BUILDING_GROUP = "no_building"  # [DESIGN] no exposure; carried at the tract's fit-period count
EXPOSURE_GROUPS = DWELLING_RATE_GROUPS + [NON_RESIDENTIAL_GROUP]
MINIMUM_FIT_FIRES_PER_GROUP = 30   # [DESIGN] a group with fewer fit-period fires is merged into its neighbour
MERGE_NEIGHBOUR = {"mobile_home": "house", "multi_family": "house", "house": "multi_family",
                   NON_RESIDENTIAL_GROUP: "multi_family"}  # [DESIGN] nearest neighbour of each group

# --- Classes -------------------------------------------------------------------------------------------
AGE_CLASSES = [(0, 9, "0-9"), (10, 29, "10-29"), (30, 49, "30-49"), (50, 10_000, "50+")]  # [DESIGN] age in years
ERA_CLASSES = [(2006, 10_000, "built 2006+"), (1986, 2005, "built 1986-2005"), (1966, 1985, "built 1966-1985"),
               (0, 1965, "built 1965 or earlier")]  # [DESIGN] the buildings the age classes hold in 2015
UNKNOWN_CLASS = "unknown"          # [DESIGN] year built missing or placeholder, or the building stands on the parcel since after the fire
CLASS_COLUMN = {"ageing": "age_class", "construction era": "era_class"}  # [DESIGN] reading -> class column
SINGLE_STOCK_READING = "single stock rate"   # [DESIGN] the generator's reading: one pooled rate per rate group, no age
                                             # or era classes (unknown-age buildings take their group's rate)
GENERATOR_READINGS = {**CLASS_COLUMN, SINGLE_STOCK_READING: None}   # [DESIGN] readings written to the rate tables
NEW_HOUSING_CLASS = "0-9"          # [DESIGN] the newest dwellings

# --- Tract factor and scores ------------------------------------------------------------------------------
PRIOR_STRENGTH_GRID = [2, 5, 10, 20, 50]  # [DESIGN] k, prior strength in expected fires
GROWING_TRACT_SHARE = 0.25         # [DESIGN] the quarter of tracts with the largest dwelling-unit growth
GROWTH_START_YEAR, GROWTH_END_YEAR = 2011, 2025  # [DESIGN]
BOOTSTRAP_RESAMPLES = 1000         # [DESIGN]
NOISE_FLOOR_DRAWS = 1000           # [DESIGN]
RANDOM_SEED = 20261125             # [DESIGN]
CONFIDENCE = 0.95                  # [STANDARD]
RATE_PER_EXPOSURE = 1000           # [DESIGN] rates per 1,000 exposure units per year
MONTHS_PER_YEAR = 12               # [STANDARD]
MAX_SHARE_UNDER_DEFAULT = 0.01     # [DESIGN] stop when a stand-in value touches more than 1% of the fires (or, for a prediction, of the exposure)
METRIC_CRS = "EPSG:3087"           # [STANDARD] Florida GDL Albers, metres
TRACT_DIGITS = 11                  # [STANDARD]

# --- Age-reading check ------------------------------------------------------------------------------------
READING_CHECK_DECADES = list(range(1940, 2020, 10))  # [DESIGN] construction decades 1940s-2010s
EARLY_REFERENCE_YEAR, LATE_REFERENCE_YEAR = 2015, 2022  # [DESIGN] middle years of the fit and test periods
AGE_CURVE_BIN_YEARS = 10           # [DESIGN] age curve in 10-year bins
AGE_CURVE_LAST_BIN_START = 80      # [DESIGN] ages 80 and over share the last bin
DECADE_MIDPOINT_OFFSET = 5         # [DESIGN] a decade's buildings are taken as built in its middle year (1940s -> 1945)

# --- Dispatch link -----------------------------------------------------------------------------------------
DISPATCH_MATCH_MAX_DISTANCE_M = 75.0  # [DESIGN] a call is placed on the nearest parcel centroid with a building within this
DISPATCH_YEAR = 2025               # [DESIGN] exposure year of fiscal year 2025 (Oct 2024 - Sep 2025)
DISPATCH_MODEL_FIT_YEARS = list(range(2012, 2025))  # [DESIGN] the model compared with the calls is fitted on 2012-2024
DISPATCH_OUTCOME = "all structure fires"  # [DESIGN] the dispatch calls are structure-fire calls of every kind
EXAMPLE_MINIMUM_UNITS = 1000       # [DESIGN] the old-core example needs at least this many dwelling units
RURAL_EXAMPLE_MINIMUM_UNITS = 500  # [DESIGN] the rural example needs settled land, not a park or campus tract with a handful of units
VERBOSE = True                     # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Helpers
# =============================================================================================
def show_table(name: str, table: pd.DataFrame, verbose: bool = VERBOSE, rows: int = 5) -> None:
    """Print a table's name, shape and first rows.

    Input:  name (str), table (DataFrame), rows (int).
    Output: none (prints).

    Example:
        >>> show_table("fires", fires)
    """
    if verbose:
        print(f"--- {name} {table.shape}")
        print(table.head(rows).to_string(), "\n")


# ponytail: one module-level log of stand-in values, emptied by run_fire_rates; pass a log object instead if these
# functions are ever run in parallel.
DEFAULTS_USED: list[dict] = []


def record_default(what: str, where: str, unit: str, count: int, used_instead: str, touched: float, total: float) -> None:
    """Log one check for a missing value that is replaced by a stand-in, and stop if the stand-in touches too much.

    Every check is logged, also when nothing was missing (count 0), so the defaults file shows what was checked.

    Input:  what (str, the missing value), where (str, function and step), unit (str, what count counts), count (int,
            how many were missing), used_instead (str), touched (fires, or exposure for a prediction, under the
            stand-in), total (the fires or exposure of the same fit or prediction).
    Output: none; appends to DEFAULTS_USED and raises ValueError when touched / total > MAX_SHARE_UNDER_DEFAULT.

    Example:
        >>> record_default("tract coverage", "attach_coverage", "tract-years", 0, "1.0", 0, 2799)
    """
    share = float(touched / total) if total else 0.0
    DEFAULTS_USED.append(dict(what_was_missing=what, where=where, unit=unit, count=int(count), used_instead=used_instead,
                              touched=float(touched), share_touched=share))
    if share > MAX_SHARE_UNDER_DEFAULT:
        raise ValueError(f"{what} in {where}: stand-in '{used_instead}' touches {share:.1%} (> {MAX_SHARE_UNDER_DEFAULT:.0%})")


def defaults_table() -> pd.DataFrame:
    """Summarise the stand-in log: one row per missing value and place.

    Input:  none (reads DEFAULTS_USED).
    Output: DataFrame, columns what_was_missing, where, unit, checks (how often checked), checks_with_replacement,
            largest_count, largest_share_touched, used_instead.

    Example:
        >>> defaults_table()
    """
    log = pd.DataFrame(DEFAULTS_USED)
    return (log.groupby(["what_was_missing", "where", "unit", "used_instead"], sort=False)
            .agg(checks=("count", "size"), checks_with_replacement=("count", lambda counts: int((counts > 0).sum())),
                 largest_count=("count", "max"), largest_share_touched=("share_touched", "max"))
            .reset_index()[["what_was_missing", "where", "unit", "checks", "checks_with_replacement", "largest_count",
                            "largest_share_touched", "used_instead"]])


def poisson_interval(count: np.ndarray | float, confidence: float = CONFIDENCE) -> tuple[np.ndarray, np.ndarray]:
    """Exact (Garwood) confidence interval of a Poisson count.

    Input:  count (number or array of non-negative integers, e.g. 12), confidence (float, 0.95).
    Output: (low, high) counts, e.g. (6.20, 20.96) for 12.

    Example:
        >>> [round(float(v), 2) for v in poisson_interval(12)]                 # [6.2, 20.96]
    """
    count = np.asarray(count, dtype=float)
    alpha = 1 - confidence
    low = np.where(count > 0, stats.chi2.ppf(alpha / 2, 2 * count) / 2, 0.0)
    high = stats.chi2.ppf(1 - alpha / 2, 2 * count + 2) / 2
    return low, high


def rate_ratio_of_subset(subset_fires: int, all_fires: int, subset_exposure: float, all_exposure: float,
                         confidence: float = CONFIDENCE) -> tuple[float, float, float]:
    """Rate of a subset relative to the rate of the whole it belongs to, with an exact interval.

    Given the total, the subset's fires are binomial with p = subset share of fires; the ratio is
    p x (all exposure / subset exposure), so the Clopper-Pearson interval of p scales to the ratio.

    Input:  subset_fires (int), all_fires (int), subset_exposure, all_exposure (float, same units).
    Output: (ratio, low, high), e.g. 12 fires on 10% of the exposure out of 100 fires -> (1.2, 0.62, 2.07).

    Example:
        >>> [round(v, 2) for v in rate_ratio_of_subset(12, 100, 10.0, 100.0)]
    """
    if all_fires == 0 or subset_exposure <= 0:
        return np.nan, np.nan, np.nan
    alpha = 1 - confidence
    scale = all_exposure / subset_exposure
    low = stats.beta.ppf(alpha / 2, subset_fires, all_fires - subset_fires + 1) if subset_fires > 0 else 0.0
    high = stats.beta.ppf(1 - alpha / 2, subset_fires + 1, all_fires - subset_fires) if subset_fires < all_fires else 1.0
    return subset_fires / all_fires * scale, low * scale, high * scale


def mean_absolute_error(predicted: pd.Series, observed: pd.Series) -> float:
    """Mean absolute error over areas.

    Input:  predicted, observed (Series indexed by tract, counts).
    Output: float, e.g. 2.4.

    Example:
        >>> mean_absolute_error(pd.Series([1.0, 3.0]), pd.Series([2, 3]))        # 0.5
    """
    return float((predicted - observed).abs().mean())


def allocation_error(predicted: pd.Series, observed: pd.Series, subset: pd.Index | None = None) -> float:
    """Half the summed absolute difference of county shares, 0 (same shares) to 1 (disjoint).

    Shares are relative to the county totals; with a subset of tracts the sum runs over that subset only, so the
    subsets add up to the county value.

    Input:  predicted, observed (Series indexed by tract), subset (Index of tracts or None).
    Output: float, e.g. 0.18.

    Example:
        >>> allocation_error(pd.Series([1.0, 1.0]), pd.Series([2, 0]))           # 0.5
    """
    difference = (predicted / predicted.sum() - observed / observed.sum()).abs()
    if subset is not None:
        difference = difference.loc[subset]
    return float(0.5 * difference.sum())


# =============================================================================================
# A. Definitions
# =============================================================================================
def read_housing_stock(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the housing stock and give every parcel its rate group.

    Rate group: house (dwelling kind single family or dwelling on other land), mobile_home, multi_family (small and
    large multi-family, condominium, other residential), non_residential_building (commercial, industrial,
    institutional or governmental parcel with a year built or living area above 0), no_building (everything else).

    Input:  none.
    Output: DataFrame, one row per parcel (108,929), columns of the housing stock plus rate_group and known_year_built
            (Int64, missing for no year or the 1900 placeholder), e.g. ("07702-000-000", ..., "house", 2000).

    Example:
        >>> stock = read_housing_stock(verbose=False)
        >>> stock["rate_group"].value_counts().to_dict()
    """
    stock = pd.read_parquet(HOUSING_STOCK_PARQUET)
    show_table("housing stock (input)", stock, verbose)
    non_residential = stock["stock_group"].isin(NON_RESIDENTIAL_STOCK_GROUPS) & (
        stock["actual_year_built"].notna() | (stock["living_area_sqft"].fillna(0) > 0))
    group = stock["dwelling_kind"].map(RATE_GROUP_BY_DWELLING_KIND)
    group = group.where(group.notna(), np.where(non_residential, NON_RESIDENTIAL_GROUP, NO_BUILDING_GROUP))
    stock["rate_group"] = group.astype(str)
    stock["known_year_built"] = stock["actual_year_built"].where(~stock["year_built_is_placeholder"].fillna(False))
    if verbose:
        print(stock.groupby("rate_group").agg(parcels=("parcel_id", "size"), dwelling_units=("dwelling_units", "sum")).to_string(), "\n")
    return stock


def age_class(age: pd.Series) -> pd.Series:
    """Age class of a building-year ("0-9", "10-29", "30-49", "50+", "unknown").

    Input:  age (Series of numbers in years, missing when unknown).
    Output: Series of str, e.g. [3, 45, NaN] -> ["0-9", "30-49", "unknown"].

    Example:
        >>> age_class(pd.Series([3, 45, None])).tolist()                     # ['0-9', '30-49', 'unknown']
    """
    labels = pd.Series(UNKNOWN_CLASS, index=age.index, dtype=object)
    for low, high, label in AGE_CLASSES:
        labels[((age >= low) & (age <= high)).fillna(False).astype(bool)] = label
    return labels


def era_class(year_built: pd.Series) -> pd.Series:
    """Construction-era class of a building ("built 2006+", ..., "built 1965 or earlier", "unknown").

    Input:  year_built (Series of years, missing when unknown).
    Output: Series of str, e.g. [2019, 1990, NaN] -> ["built 2006+", "built 1986-2005", "unknown"].

    Example:
        >>> era_class(pd.Series([2019, 1990, None])).tolist()
    """
    labels = pd.Series(UNKNOWN_CLASS, index=year_built.index, dtype=object)
    for low, high, label in ERA_CLASSES:
        labels[((year_built >= low) & (year_built <= high)).fillna(False).astype(bool)] = label
    return labels


def build_building_years(stock: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per building and calendar year 2012-2025 in which the building stands, with its exposure and classes.

    Exposure is dwelling units for the dwelling groups and 1 for a non-residential building. A building stands in a year
    when it was built up to that year; a missing or placeholder year built counts as standing throughout.

    Input:  stock (from read_housing_stock).
    Output: DataFrame, one row per parcel-year of the exposure groups, columns parcel_id, census_tract, rate_group,
            year, exposure (units), known_year_built, age (years or <NA>), age_class, era_class,
            e.g. ("07702-000-000", "12001001908", "house", 2015, 1, 2000, 15, "10-29", "built 1986-2005").

    Example:
        >>> building_years = build_building_years(stock, verbose=False)
        >>> building_years.groupby("year")["exposure"].sum().loc[2025]
    """
    buildings = stock[stock["rate_group"].isin(EXPOSURE_GROUPS)]
    exposure = np.where(buildings["rate_group"] == NON_RESIDENTIAL_GROUP, 1, buildings["dwelling_units"].fillna(0))
    repeated = buildings.loc[buildings.index.repeat(len(ALL_YEARS)), ["parcel_id", "census_tract", "rate_group", "known_year_built"]]
    repeated["exposure"] = np.repeat(exposure, len(ALL_YEARS)).astype(float)
    repeated["year"] = np.tile(ALL_YEARS, len(buildings))
    built = repeated["known_year_built"]
    repeated = repeated[(built.isna() | (built <= repeated["year"])).fillna(True).astype(bool)].reset_index(drop=True)
    repeated["age"] = (repeated["year"] - repeated["known_year_built"]).astype("Float64")
    repeated["age_class"] = age_class(repeated["age"])
    repeated["era_class"] = era_class(repeated["known_year_built"])
    if verbose:
        show_table("building-years (output)", repeated, verbose)
        print("exposure per year (dwelling-unit-years / building-years):")
        print(repeated.pivot_table(index="year", columns="rate_group", values="exposure", aggfunc="sum").round(0).to_string(), "\n")
    return repeated


def read_fires(stock: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the structure fires (exposure 0) located on a housing-stock parcel, with their rate group and classes.

    A fire on a parcel whose building was built after the fire goes to the unknown class of its group. "Built after the
    fire" is the housing stock's year built (placeholder excluded) later than the incident year; where the year is
    unknown it cannot be later, and the fire is in the unknown class anyway. It equals the fire table's flag wherever
    that flag is filled (checked).

    Input:  stock (from read_housing_stock).
    Output: DataFrame, one row per fire, columns incident_key, incident_year, department_id, fire_class, parcel_id,
            census_tract, rate_group, known_year_built, built_after_fire (bool), age, age_class, era_class.

    Example:
        >>> fires = read_fires(stock, verbose=False)
        >>> fires.groupby("fire_class").size().to_dict()
    """
    raw = pd.read_parquet(BUILDING_FIRES_PARQUET, columns=["incident_key", "incident_year", "department_id", "fire_class",
                                                            "exposure_number", "parcel_id", "built_after_fire"])
    show_table("structure fires (input, selected columns)", raw, verbose)
    fires = raw[(raw["exposure_number"] == FIRST_EXPOSURE) & raw["parcel_id"].isin(stock["parcel_id"])]
    fires = fires.merge(stock[["parcel_id", "census_tract", "rate_group", "known_year_built"]], on="parcel_id")
    year_known = fires["known_year_built"].notna()
    after = pd.Series(False, index=fires.index)
    after[year_known] = (fires.loc[year_known, "known_year_built"] > fires.loc[year_known, "incident_year"]).astype(bool)
    flagged = fires["built_after_fire"].notna()
    assert (fires.loc[flagged, "built_after_fire"].astype(bool) == after[flagged]).all(), "built-after test differs from the fire table"
    fires["built_after_fire"] = after
    fires["age"] = (fires["incident_year"] - fires["known_year_built"]).astype("Float64").where(~after)
    fires["age_class"] = age_class(fires["age"])
    fires["era_class"] = era_class(fires["known_year_built"].where(~after))
    fires = fires.drop(columns="exposure_number").reset_index(drop=True)
    if verbose:
        print(f"fires with exposure 0: {int((raw['exposure_number'] == FIRST_EXPOSURE).sum()):,} | on a housing-stock parcel: "
              f"{len(fires):,} | built after the fire (unknown class): {int(after.sum())}")
        print(fires.pivot_table(index="rate_group", columns="fire_class", values="incident_key", aggfunc="size", fill_value=0).to_string())
        show_table("fires (output)", fires, verbose)
    return fires


def read_department_months(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Months covered by each department in each year: months with at least one record of any incident type.

    Input:  none (reads the county basicincident files 2012-2025).
    Output: DataFrame, one row per department and year, columns department_id ("11012"), year, months_covered (0-12).

    Example:
        >>> months = read_department_months(verbose=False)
        >>> months.query("department_id == '11062' and year == 2023")["months_covered"].item()      # 5
    """
    parts = []
    for year in ALL_YEARS:
        records = pd.read_csv(NFIRS_RAW_DIR / f"{year}_basicincident.csv", usecols=["FDID", "INC_DATE"], dtype=str)
        dates = records["INC_DATE"].str.strip().str.zfill(8)
        parts.append(pd.DataFrame({"department_id": records["FDID"].str.strip(), "year": year, "month": dates.str[:2]}))
    months = (pd.concat(parts).groupby(["department_id", "year"])["month"].nunique().rename("months_covered").reset_index())
    full = pd.MultiIndex.from_product([sorted(months["department_id"].unique()), ALL_YEARS], names=["department_id", "year"])
    months = months.set_index(["department_id", "year"]).reindex(full, fill_value=0).reset_index()
    if verbose:
        show_table("months covered per department and year (output)", months, verbose)
        print(months.pivot(index="department_id", columns="year", values="months_covered").to_string(), "\n")
    return months


def tract_year_coverage(fires: pd.DataFrame, months: pd.DataFrame, tracts: gpd.GeoDataFrame, weight_years: list[int],
                        verbose: bool = VERBOSE) -> pd.DataFrame:
    """Reporting coverage of each tract and year: months covered / 12, averaged over the departments that report fires
    in the tract, weighted by their share of the tract's fires (all structure fires) in the weight years. The hindcast
    uses the fit years only, so no test-period fire shapes the fit; the generator tables use all years. A tract
    without a fire in the weight years takes the weights of the nearest tract (centroid distance) that has some.

    Input:  fires (from read_fires), months (from read_department_months), tracts (from read_tracts),
            weight_years (list of int, FIT_YEARS for the hindcast or ALL_YEARS).
    Output: DataFrame, one row per tract and year 2012-2025, columns census_tract, year, coverage (0-1), e.g. a tract
            served by ACFR has about 5/12 in 2023.

    Example:
        >>> coverage = tract_year_coverage(fires, months, tracts, FIT_YEARS, verbose=False)
        >>> coverage.query("year == 2023")["coverage"].min()
    """
    weighting = fires[fires["incident_year"].isin(weight_years)]
    shares = (weighting.groupby(["census_tract", "department_id"]).size() / weighting.groupby("census_tract").size()).rename("weight")
    with_fires = set(shares.index.get_level_values(0))
    centroids = tracts.to_crs(METRIC_CRS).set_index("census_tract").geometry.centroid
    lacking = [tract for tract in tracts["census_tract"] if tract not in with_fires]
    donors = {}
    for tract in lacking:
        distances = centroids.loc[sorted(with_fires)].distance(centroids.loc[tract])
        donors[tract] = distances.idxmin()
    weights = shares.reset_index()
    weights = pd.concat([weights] + [weights[weights["census_tract"] == donor].assign(census_tract=tract)
                                     for tract, donor in donors.items()], ignore_index=True)
    record_default("department weights of a tract (no fire in the weight years)", f"tract_year_coverage, weights {weight_years[0]}-{weight_years[-1]}",
                   "tracts", len(lacking), "weights of the nearest tract with fires",
                   len(fires[fires["census_tract"].isin(lacking)]), len(fires))
    covered = weights.merge(months, on="department_id")
    covered["weighted"] = covered["weight"] * covered["months_covered"] / MONTHS_PER_YEAR
    coverage = covered.groupby(["census_tract", "year"])["weighted"].sum().rename("coverage").reset_index()
    if verbose:
        print(f"weights from fires of {weight_years[0]}-{weight_years[-1]} | tracts without such a fire: {len(lacking)} "
              f"{donors if donors else ''}")
        show_table("tract-year coverage (output)", coverage, verbose)
        print("tracts with coverage below 0.9, by year:", coverage[coverage["coverage"] < 0.9].groupby("year").size().to_dict(), "\n")
    return coverage


def period_coverage(coverage: pd.DataFrame, years: list[int]) -> pd.Series:
    """Coverage of each tract over a period: the mean of its yearly coverage.

    Input:  coverage (from tract_year_coverage), years (list of int).
    Output: Series indexed by tract, values 0-1.

    Example:
        >>> period_coverage(coverage, FIT_YEARS).describe()
    """
    return coverage[coverage["year"].isin(years)].groupby("census_tract")["coverage"].mean()


def attach_coverage(building_years: pd.DataFrame, coverage: pd.DataFrame, label: str) -> pd.DataFrame:
    """Add each building-year's tract coverage and its coverage-weighted exposure.

    A building-year whose tract and year have no coverage value is counted and given coverage 1 (logged).

    Input:  building_years (from build_building_years), coverage (from tract_year_coverage), label (str, which
            coverage, for the log, e.g. "weights 2012-2018").
    Output: DataFrame, same rows, plus coverage and exposure_covered (exposure x coverage).

    Example:
        >>> building_years = attach_coverage(building_years, coverage, "weights 2012-2018")
    """
    merged = building_years.merge(coverage, on=["census_tract", "year"], how="left")
    missing = merged["coverage"].isna()
    record_default("coverage of a tract-year", f"attach_coverage, {label}", "building-years", int(missing.sum()), "1.0",
                   float(merged.loc[missing, "exposure"].sum()), float(merged["exposure"].sum()))
    merged["coverage"] = merged["coverage"].fillna(1.0)
    merged["exposure_covered"] = merged["exposure"] * merged["coverage"]
    return merged


# =============================================================================================
# Rates and expected counts
# =============================================================================================
def outcome_fires(fires: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """The fires of one outcome definition.

    Input:  fires (from read_fires), outcome (str, a key of OUTCOMES).
    Output: DataFrame, the rows whose fire_class belongs to the outcome.

    Example:
        >>> len(outcome_fires(fires, "building fires"))
    """
    return fires[fires["fire_class"].isin(OUTCOMES[outcome])]


def group_merges(fires: pd.DataFrame, years: list[int], verbose: bool = VERBOSE) -> dict[str, str]:
    """Merge every exposure group with fewer than 30 fires in the given years into its nearest neighbour.

    Input:  fires (of one outcome definition), years (fit years).
    Output: dict, rate group -> model group, e.g. {"house": "house", "mobile_home": "house", ...}.

    Example:
        >>> group_merges(outcome_fires(fires, "building fires"), FIT_YEARS)
    """
    counts = fires[fires["incident_year"].isin(years)]["rate_group"].value_counts()
    merges = {group: (MERGE_NEIGHBOUR[group] if counts.get(group, 0) < MINIMUM_FIT_FIRES_PER_GROUP else group)
              for group in EXPOSURE_GROUPS}
    if verbose:
        merged = {group: target for group, target in merges.items() if group != target}
        print(f"fit-period fires per group: {counts.reindex(EXPOSURE_GROUPS + [NO_BUILDING_GROUP]).fillna(0).astype(int).to_dict()}"
              f" | merged: {merged if merged else 'none'}")
    return merges


def fit_rates(building_years: pd.DataFrame, fires: pd.DataFrame, years: list[int], class_column: str,
              merges: dict[str, str]) -> pd.DataFrame:
    """Fire rates by model group and class over the given years: fires / coverage-weighted exposure.

    A group and class with exposure but no fire has rate 0 (a true zero). A group and class with fires but no exposure
    cannot have a rate: it is counted, given rate 0 (its fires drop out of the rates), and logged.

    Input:  building_years (with exposure_covered), fires (of one outcome definition), years (list of int),
            class_column ("age_class", "era_class" or None for one pooled rate per group), merges (from group_merges).
    Output: DataFrame, one row per model group (and class), columns model_group, [class,] fires, exposure, rate
            (fires per exposure unit-year).

    Example:
        >>> fit_rates(building_years, outcome_fires(fires, "building fires"), FIT_YEARS, "age_class", merges)
    """
    keys = ["model_group"] + ([class_column] if class_column else [])
    exposure = building_years[building_years["year"].isin(years)].assign(model_group=lambda frame: frame["rate_group"].map(merges))
    exposure = exposure.groupby(keys)["exposure_covered"].sum().rename("exposure")
    counted = fires[fires["incident_year"].isin(years) & fires["rate_group"].isin(EXPOSURE_GROUPS)]
    counted = counted.assign(model_group=counted["rate_group"].map(merges)).groupby(keys).size().rename("fires")
    rates = pd.concat([counted, exposure], axis=1)
    no_exposure = rates["exposure"].isna() | (rates["exposure"] <= 0)
    record_default("exposure of a group and class that has fires", f"fit_rates, {class_column or 'pooled'}", "groups x classes",
                   int((no_exposure & (rates["fires"].fillna(0) > 0)).sum()), "rate 0 (fires drop out)",
                   float(rates.loc[no_exposure, "fires"].fillna(0).sum()), float(rates["fires"].fillna(0).sum()))
    rates = rates.fillna(0).reset_index()
    rates["rate"] = np.where(rates["exposure"] > 0, rates["fires"] / rates["exposure"].where(rates["exposure"] > 0), 0.0)
    if class_column:
        rates = rates.rename(columns={class_column: "class"})
    return rates


def expected_by_tract(building_years: pd.DataFrame, rates: pd.DataFrame, years: list[int], class_column: str | None,
                      merges: dict[str, str], tracts: pd.Index, with_coverage: bool = True) -> pd.Series:
    """Expected fires of each tract over the given years: rate x exposure (x coverage), summed over building-years.

    A building-year whose group and class got no rate in the fit (no exposure there) is counted, expects 0 fires, and
    is logged with its share of the exposure. A tract without buildings expects 0 (a true zero).

    Input:  building_years, rates (from fit_rates, same class_column), years, class_column, merges, tracts (Index of
            all tracts), with_coverage (bool; False for a complete record such as the dispatch calls).
    Output: Series indexed by tract, expected fires.

    Example:
        >>> expected_by_tract(building_years, rates, TEST_YEARS, "age_class", merges, tracts).sum()
    """
    selected = building_years[building_years["year"].isin(years)].assign(model_group=lambda frame: frame["rate_group"].map(merges))
    keys = ["model_group"] + ([class_column] if class_column else [])
    lookup = rates.rename(columns={"class": class_column}) if class_column else rates
    selected = selected.merge(lookup[keys + ["rate"]], on=keys, how="left")
    weight = selected["exposure_covered"] if with_coverage else selected["exposure"]
    no_rate = selected["rate"].isna()
    record_default("rate of a group and class (no fit exposure)", f"expected_by_tract, {class_column or 'pooled'}", "building-years",
                   int(no_rate.sum()), "rate 0", float(weight[no_rate].sum()), float(weight.sum()))
    return (selected["rate"].fillna(0) * weight).groupby(selected["census_tract"]).sum().reindex(tracts, fill_value=0.0)


def observed_by_tract(fires: pd.DataFrame, years: list[int], tracts: pd.Index, groups: list[str]) -> pd.Series:
    """Observed fires of each tract over the given years, for the given rate groups.

    Input:  fires (of one outcome definition), years, tracts (Index), groups (list of rate groups).
    Output: Series indexed by tract, counts.

    Example:
        >>> observed_by_tract(fires, FIT_YEARS, tracts, EXPOSURE_GROUPS).sum()
    """
    selected = fires[fires["incident_year"].isin(years) & fires["rate_group"].isin(groups)]
    return selected.groupby("census_tract").size().reindex(tracts, fill_value=0).astype(float)


# =============================================================================================
# Tract neighbours and tract factor
# =============================================================================================
def read_tracts(verbose: bool = VERBOSE) -> gpd.GeoDataFrame:
    """Dissolve the 2020 census blocks into tracts, with land area and housing units.

    Input:  none.
    Output: GeoDataFrame, one row per tract (58), columns census_tract, land_area_acres, housing_units_2020, geometry.

    Example:
        >>> tracts = read_tracts(verbose=False)
        >>> len(tracts)                                                       # 58
    """
    blocks = gpd.read_file(CENSUS_BLOCKS_GPKG)[["GEOID", "AREALAND", "HU100", "geometry"]]
    blocks["census_tract"] = blocks["GEOID"].astype(str).str[:TRACT_DIGITS]
    tracts = blocks.dissolve(by="census_tract", aggfunc={"AREALAND": "sum", "HU100": "sum"}).reset_index()
    tracts = tracts.rename(columns={"AREALAND": "land_area_m2", "HU100": "housing_units_2020"})
    tracts["land_area_acres"] = tracts["land_area_m2"] / 4046.8564224
    tracts = tracts[["census_tract", "land_area_acres", "housing_units_2020", "geometry"]]
    if verbose:
        show_table("tracts (dissolved from 2020 blocks)", pd.DataFrame(tracts.drop(columns="geometry")), verbose)
    return tracts


def queen_neighbours(tracts: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> dict[str, list[str]]:
    """Tracts that share at least one boundary point with each tract (queen adjacency).

    Input:  tracts (from read_tracts).
    Output: dict, tract -> sorted list of neighbouring tracts.

    Example:
        >>> neighbours = queen_neighbours(tracts, verbose=False)
        >>> min(len(value) for value in neighbours.values()) > 0              # True
    """
    pairs = gpd.sjoin(tracts[["census_tract", "geometry"]], tracts[["census_tract", "geometry"]], predicate="intersects")
    pairs = pairs[pairs["census_tract_left"] != pairs["census_tract_right"]]
    neighbours = pairs.groupby("census_tract_left")["census_tract_right"].apply(lambda values: sorted(set(values))).to_dict()
    neighbours = {tract: neighbours.get(tract, []) for tract in tracts["census_tract"]}
    if verbose:
        counts = pd.Series({tract: len(value) for tract, value in neighbours.items()})
        print(f"queen neighbours per tract: min {counts.min()}, median {counts.median():.0f}, max {counts.max()}\n")
    return neighbours


def tract_factors(observed: pd.Series, expected: pd.Series, neighbours: dict[str, list[str]], prior_strength: float) -> pd.DataFrame:
    """Tract factor (O + k m) / (E + k), m = pooled O/E of the tract's queen neighbours.

    A tract whose neighbours expect no fire (or that has no neighbour) cannot have m: it is counted, gets m = 1, and
    is logged with its observed fires.

    Input:  observed, expected (Series indexed by tract, fit-period counts under the rates), neighbours (dict),
            prior_strength (k, in expected fires).
    Output: DataFrame indexed by tract, columns observed, expected, neighbour_ratio, factor, e.g. a tract with
            O = 12, E = 8, m = 1.1 and k = 10 -> factor (12 + 11) / 18 = 1.28.

    Example:
        >>> tract_factors(pd.Series({"a": 12.0, "b": 4.0}), pd.Series({"a": 8.0, "b": 6.0}), {"a": ["b"], "b": ["a"]}, 10)
    """
    ratio = {}
    for tract in observed.index:
        nearby = [other for other in neighbours.get(tract, []) if other in observed.index]
        expected_nearby = expected.loc[nearby].sum()
        ratio[tract] = observed.loc[nearby].sum() / expected_nearby if expected_nearby > 0 else np.nan
    neighbour_ratio = pd.Series(ratio)
    missing = neighbour_ratio.isna()
    record_default("neighbours' observed / expected ratio", "tract_factors", "tracts", int(missing.sum()), "1.0",
                   float(observed[missing].sum()), float(observed.sum()))
    neighbour_ratio = neighbour_ratio.fillna(1.0)
    factor = (observed + prior_strength * neighbour_ratio) / (expected + prior_strength)
    return pd.DataFrame({"observed": observed, "expected": expected, "neighbour_ratio": neighbour_ratio, "factor": factor})


def choose_prior_strength(building_years: pd.DataFrame, fires: pd.DataFrame, years: list[int], class_column: str,
                          merges: dict[str, str], neighbours: dict[str, list[str]], tracts: pd.Index,
                          verbose: bool = VERBOSE) -> tuple[int, pd.DataFrame]:
    """Choose k from the grid by leave-one-year-out prediction inside the given years.

    For each held-out year: rates and tract factors from the other years, predicted tract counts of the held-out year
    (exposure groups only, rescaled to that year's observed total), mean absolute error over tracts. The k with the
    smallest error summed over held-out years wins.

    Input:  building_years, fires (one outcome definition), years (fit years), class_column, merges, neighbours, tracts.
    Output: (k, table) with table one row per k: prior_strength, mean_absolute_error (summed over held-out years).

    Example:
        >>> k, table = choose_prior_strength(building_years, building_fires, FIT_YEARS, "age_class", merges, neighbours, tracts)
    """
    errors = {k: 0.0 for k in PRIOR_STRENGTH_GRID}
    for held_out in years:
        others = [year for year in years if year != held_out]
        rates = fit_rates(building_years, fires, others, class_column, merges)
        expected_others = expected_by_tract(building_years, rates, others, class_column, merges, tracts)
        observed_others = observed_by_tract(fires, others, tracts, EXPOSURE_GROUPS)
        expected_held = expected_by_tract(building_years, rates, [held_out], class_column, merges, tracts)
        observed_held = observed_by_tract(fires, [held_out], tracts, EXPOSURE_GROUPS)
        for k in PRIOR_STRENGTH_GRID:
            predicted = expected_held * tract_factors(observed_others, expected_others, neighbours, k)["factor"]
            predicted = predicted * observed_held.sum() / predicted.sum()
            errors[k] += mean_absolute_error(predicted, observed_held)
    table = pd.DataFrame({"prior_strength": list(errors), "mean_absolute_error": list(errors.values())})
    best = int(table.loc[table["mean_absolute_error"].idxmin(), "prior_strength"])
    if verbose:
        print(f"leave-one-year-out over {years[0]}-{years[-1]}, {class_column}: "
              f"{dict(zip(table['prior_strength'], table['mean_absolute_error'].round(3)))} -> k = {best}")
    return best, table


# =============================================================================================
# B. Hindcast
# =============================================================================================
METHODS = ["persistence", "persistence, coverage-adjusted", "housing only", "rates, ageing", "rates, construction era",
           "full model, ageing", "full model, construction era"]  # [DESIGN] method names, in order; differences are taken to the first


def growing_tracts(stock: pd.DataFrame, tracts: pd.Index, verbose: bool = VERBOSE) -> pd.Index:
    """The quarter of tracts with the largest growth in dwelling units from 2011 to 2025.

    A dwelling counts in a year when its year built is up to that year (missing or placeholder: always).

    Input:  stock (from read_housing_stock), tracts (Index).
    Output: Index of tract ids (15 of 58).

    Example:
        >>> growing = growing_tracts(stock, tracts, verbose=False)
    """
    built = stock["known_year_built"]
    units_start = stock["dwelling_units"].where(built.isna() | (built <= GROWTH_START_YEAR), 0)
    units_end = stock["dwelling_units"].where(built.isna() | (built <= GROWTH_END_YEAR), 0)
    growth = (units_end - units_start).groupby(stock["census_tract"]).sum().reindex(tracts, fill_value=0)
    count = int(np.ceil(GROWING_TRACT_SHARE * len(tracts)))
    chosen = growth.sort_values(ascending=False).index[:count]
    if verbose:
        print(f"growing tracts ({count}): dwelling-unit growth {GROWTH_START_YEAR}-{GROWTH_END_YEAR} from "
              f"{int(growth.loc[chosen].min()):,} to {int(growth.loc[chosen].max()):,}; county {int(growth.sum()):,}\n")
    return pd.Index(chosen)


def hindcast_predictions(building_years: pd.DataFrame, fires: pd.DataFrame, coverage: pd.DataFrame,
                         neighbours: dict[str, list[str]], tracts: pd.Index, outcome: str,
                         verbose: bool = VERBOSE) -> tuple[pd.DataFrame, dict]:
    """Fit on 2012-2018 and predict the tract counts of 2019-2025 with the seven methods, rescaled to the observed total.

    Persistence repeats the tract's fit-period count; "persistence, coverage-adjusted" multiplies it by the ratio of
    test to fit coverage. No-building fires have no exposure: the rate methods carry them at the tract's fit-period
    count times that coverage ratio. The tract factor multiplies the rate-based part only. The coverage must have been
    built with department weights from the fit years only.

    Input:  building_years (with the fit-weighted coverage), fires (one outcome definition), coverage (fit-weighted),
            neighbours, tracts, outcome (str).
    Output: (predictions, info): predictions DataFrame, one row per tract and method, columns census_tract,
            outcome_definition, method, observed, predicted; info dict with merges, k per reading, totals.

    Example:
        >>> predictions, info = hindcast_predictions(building_years, building_fires, coverage, neighbours, tracts, "building fires")
    """
    merges = group_merges(fires, FIT_YEARS, verbose)
    coverage_fit, coverage_test = period_coverage(coverage, FIT_YEARS), period_coverage(coverage, TEST_YEARS)
    coverage_ratio = (coverage_test / coverage_fit).reindex(tracts)
    all_fit = observed_by_tract(fires, FIT_YEARS, tracts, EXPOSURE_GROUPS + [NO_BUILDING_GROUP])
    missing = coverage_ratio.isna()
    record_default("test / fit coverage ratio of a tract", "hindcast_predictions", "tracts", int(missing.sum()), "1.0",
                   float(all_fit[missing].sum()), float(all_fit.sum()))
    coverage_ratio = coverage_ratio.fillna(1.0)
    observed_test = observed_by_tract(fires, TEST_YEARS, tracts, EXPOSURE_GROUPS + [NO_BUILDING_GROUP])
    no_building = observed_by_tract(fires, FIT_YEARS, tracts, [NO_BUILDING_GROUP]) * coverage_ratio
    observed_fit = observed_by_tract(fires, FIT_YEARS, tracts, EXPOSURE_GROUPS)
    raw = {"persistence": all_fit, "persistence, coverage-adjusted": all_fit * coverage_ratio}
    pooled_groups = {group: ("dwelling" if group in DWELLING_RATE_GROUPS else group) for group in EXPOSURE_GROUPS}
    pooled = fit_rates(building_years, fires, FIT_YEARS, None, pooled_groups)
    raw["housing only"] = expected_by_tract(building_years, pooled, TEST_YEARS, None, pooled_groups, tracts) + no_building
    info = {"merges": merges, "prior_strength": {}, "factors": {}}
    for reading, class_column in CLASS_COLUMN.items():
        rates = fit_rates(building_years, fires, FIT_YEARS, class_column, merges)
        expected_test = expected_by_tract(building_years, rates, TEST_YEARS, class_column, merges, tracts)
        expected_fit = expected_by_tract(building_years, rates, FIT_YEARS, class_column, merges, tracts)
        k, _ = choose_prior_strength(building_years, fires, FIT_YEARS, class_column, merges, neighbours, tracts, verbose)
        factors = tract_factors(observed_fit, expected_fit, neighbours, k)
        raw[f"rates, {reading}"] = expected_test + no_building
        raw[f"full model, {reading}"] = expected_test * factors["factor"] + no_building
        info["prior_strength"][reading], info["factors"][reading] = k, factors
    rows = []
    for method in METHODS:
        predicted = raw[method] * observed_test.sum() / raw[method].sum()
        rows.append(pd.DataFrame({"census_tract": tracts, "outcome_definition": outcome, "method": method,
                                  "observed": observed_test.values, "predicted": predicted.values}))
    predictions = pd.concat(rows, ignore_index=True)
    info.update(fit_fires=int(all_fit.sum()), test_fires=int(observed_test.sum()), tracts=len(tracts))
    if verbose:
        print(f"{outcome}: tracts {len(tracts)}, fit fires {info['fit_fires']:,}, test fires {info['test_fires']:,}, "
              f"k = {info['prior_strength']}")
        show_table(f"tract predictions, {outcome} (output)", predictions, verbose)
    return predictions, info


def score_hindcast(predictions: pd.DataFrame, growing: pd.Index, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Mean absolute error and allocation error of every method, for all tracts, the growing tracts and the rest.

    Input:  predictions (from hindcast_predictions, one outcome definition), growing (Index of growing tracts).
    Output: DataFrame, one row per method and subset, columns outcome_definition, method, subset, tracts,
            mean_absolute_error, allocation_error.

    Example:
        >>> score_hindcast(predictions, growing, verbose=False)
    """
    rows = []
    for method, part in predictions.groupby("method", sort=False):
        part = part.set_index("census_tract")
        rest = part.index.difference(growing)
        for subset, members in [("all tracts", part.index), ("growing tracts", growing), ("other tracts", rest)]:
            rows.append(dict(outcome_definition=part["outcome_definition"].iloc[0], method=method, subset=subset,
                             tracts=len(members),
                             mean_absolute_error=mean_absolute_error(part.loc[members, "predicted"], part.loc[members, "observed"]),
                             allocation_error=allocation_error(part["predicted"], part["observed"],
                                                               None if subset == "all tracts" else members)))
    scores = pd.DataFrame(rows)
    if verbose:
        print(scores.pivot_table(index="method", columns="subset", values=["mean_absolute_error", "allocation_error"], sort=False)
              .round(3).to_string(), "\n")
    return scores


def compare_with_persistence(predictions: pd.DataFrame, rng: np.random.Generator, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Difference in mean absolute error of each method minus persistence, with a bootstrap interval over tracts.

    Input:  predictions (one outcome definition), rng (seeded numpy Generator).
    Output: DataFrame, one row per method other than persistence, columns outcome_definition, method,
            mae_difference, ci_low, ci_high, excludes_zero (bool).

    Example:
        >>> compare_with_persistence(predictions, np.random.default_rng(RANDOM_SEED), verbose=False)
    """
    wide = predictions.pivot(index="census_tract", columns="method", values="predicted")
    observed = predictions.drop_duplicates("census_tract").set_index("census_tract")["observed"].reindex(wide.index)
    errors = wide.sub(observed, axis=0).abs()
    samples = rng.integers(0, len(wide), size=(BOOTSTRAP_RESAMPLES, len(wide)))
    rows = []
    for method in METHODS[1:]:
        difference = (errors[method] - errors["persistence"]).to_numpy()
        boot = difference[samples].mean(axis=1)
        low, high = np.percentile(boot, [100 * (1 - CONFIDENCE) / 2, 100 * (1 + CONFIDENCE) / 2])
        rows.append(dict(outcome_definition=predictions["outcome_definition"].iloc[0], method=method,
                         mae_difference=float(difference.mean()), ci_low=float(low), ci_high=float(high),
                         excludes_zero=bool(high < 0 or low > 0)))
    table = pd.DataFrame(rows)
    if verbose:
        print(table.round(3).to_string(index=False), "\n")
    return table


def noise_floor(predictions: pd.DataFrame, rng: np.random.Generator, method: str = "full model, ageing",
                verbose: bool = VERBOSE) -> dict[str, float]:
    """Scores a model would get if its expected counts were exactly right: Poisson draws around method 5's counts.

    Input:  predictions (one outcome definition), rng (seeded), method (str).
    Output: dict with mean_absolute_error and allocation_error (means over draws) and their 2.5 and 97.5 percentiles.

    Example:
        >>> noise_floor(predictions, np.random.default_rng(RANDOM_SEED), verbose=False)
    """
    expected = predictions[predictions["method"] == method].set_index("census_tract")["predicted"]
    draws = rng.poisson(expected.to_numpy(), size=(NOISE_FLOOR_DRAWS, len(expected)))
    mae = np.abs(draws - expected.to_numpy()).mean(axis=1)
    shares = expected.to_numpy() / expected.sum()
    allocation = 0.5 * np.abs(draws / draws.sum(axis=1, keepdims=True) - shares).sum(axis=1)
    result = {"mean_absolute_error": float(mae.mean()), "mae_low": float(np.percentile(mae, 2.5)),
              "mae_high": float(np.percentile(mae, 97.5)), "allocation_error": float(allocation.mean()),
              "allocation_low": float(np.percentile(allocation, 2.5)), "allocation_high": float(np.percentile(allocation, 97.5))}
    if verbose:
        print(f"noise floor ({method}): " + ", ".join(f"{name} {value:.3f}" for name, value in result.items()), "\n")
    return result


# =============================================================================================
# C. Tables for the generator
# =============================================================================================
def standing_stock_fires(fires: pd.DataFrame) -> pd.DataFrame:
    """The fires of the generator's tables (rates and tract factors of the 2025 stock on all of 2012-2025): fires on a
    parcel whose building was built after the fire (a rebuilt parcel: the building that burned is gone) are left out;
    the standing building did not burn, and counting them in the unknown class inflated it. The backtests keep them:
    whether a parcel is rebuilt later is not known at their forecast origin.

    Input: fires (of one outcome definition, with built_after_fire). Output: the kept rows (DataFrame).
    """
    return fires[~fires["built_after_fire"]]


def rates_table(building_years: pd.DataFrame, fires: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Rates on all of 2012-2025 by reading, outcome definition, rate group and class, with exact Poisson intervals; the
    single-stock-rate reading (class "all") is the one the generator uses.

    Input:  building_years (with coverage), fires (both outcome definitions).
    Output: DataFrame, columns reading, outcome_definition, rate_group, class, fires, exposure (coverage-weighted
            unit-years), rate_per_1000, ci_low, ci_high (per 1,000 unit-years).

    Example:
        >>> rates_table(building_years, fires, verbose=False).head()
    """
    rows = []
    for outcome in OUTCOMES:
        chosen = standing_stock_fires(outcome_fires(fires, outcome))
        merges = group_merges(chosen, ALL_YEARS, verbose=False)
        for reading, class_column in GENERATOR_READINGS.items():
            rates = fit_rates(building_years, chosen, ALL_YEARS, class_column, merges)
            if class_column is None:
                rates["class"] = "all"
            low, high = poisson_interval(rates["fires"].to_numpy())
            exposure = rates["exposure"].where(rates["exposure"] > 0)
            rows.append(pd.DataFrame({"reading": reading, "outcome_definition": outcome, "rate_group": rates["model_group"],
                                      "class": rates["class"], "fires": rates["fires"].astype(int), "exposure": rates["exposure"],
                                      "rate_per_1000": RATE_PER_EXPOSURE * rates["fires"] / exposure,
                                      "ci_low": RATE_PER_EXPOSURE * low / exposure, "ci_high": RATE_PER_EXPOSURE * high / exposure}))
    table = pd.concat(rows, ignore_index=True)
    if verbose:
        show_table("fire rates (output)", table, verbose, rows=10)
        print(table[table["reading"] == "ageing"].pivot_table(index=["outcome_definition", "rate_group"], columns="class",
                                                              values="rate_per_1000").round(2).to_string(), "\n")
    return table


def new_housing_ratio(building_years: pd.DataFrame, fires: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Rate of the newest dwellings (age 0-9) relative to all dwellings, 2012-2025, with an exact interval.

    Input:  building_years (with coverage), fires.
    Output: DataFrame, one row per outcome definition and subset ("all dwellings", "houses"), columns
            outcome_definition, subset, new_fires, all_fires, new_exposure, all_exposure, ratio, ci_low, ci_high.

    Example:
        >>> new_housing_ratio(building_years, fires, verbose=False)
    """
    rows = []
    for outcome in OUTCOMES:
        chosen = outcome_fires(fires, outcome)
        for subset, groups in [("all dwellings", DWELLING_RATE_GROUPS), ("houses", ["house"])]:
            years = building_years[building_years["rate_group"].isin(groups)]
            counted = chosen[chosen["rate_group"].isin(groups)]
            new_fires = int((counted["age_class"] == NEW_HOUSING_CLASS).sum())
            new_exposure = float(years.loc[years["age_class"] == NEW_HOUSING_CLASS, "exposure_covered"].sum())
            ratio, low, high = rate_ratio_of_subset(new_fires, len(counted), new_exposure, float(years["exposure_covered"].sum()))
            rows.append(dict(outcome_definition=outcome, subset=subset, new_fires=new_fires, all_fires=len(counted),
                             new_exposure=new_exposure, all_exposure=float(years["exposure_covered"].sum()),
                             ratio=ratio, ci_low=low, ci_high=high))
    table = pd.DataFrame(rows)
    if verbose:
        print(table.round(3).to_string(index=False), "\n")
    return table


def tract_factor_table(building_years: pd.DataFrame, fires: pd.DataFrame, neighbours: dict[str, list[str]],
                       tracts: pd.Index, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Tract factors fitted on all of 2012-2025, k chosen by leave-one-year-out over the same years.

    Input:  building_years (with coverage), fires, neighbours, tracts.
    Output: DataFrame, one row per tract, outcome definition and reading, columns census_tract, outcome_definition,
            reading, prior_strength, observed, expected, neighbour_ratio, factor.

    Example:
        >>> tract_factor_table(building_years, fires, neighbours, tracts, verbose=False)
    """
    rows = []
    for outcome in OUTCOMES:
        chosen = standing_stock_fires(outcome_fires(fires, outcome))
        merges = group_merges(chosen, ALL_YEARS, verbose=False)
        for reading, class_column in GENERATOR_READINGS.items():
            k, _ = choose_prior_strength(building_years, chosen, ALL_YEARS, class_column, merges, neighbours, tracts, verbose)
            rates = fit_rates(building_years, chosen, ALL_YEARS, class_column, merges)
            factors = tract_factors(observed_by_tract(chosen, ALL_YEARS, tracts, EXPOSURE_GROUPS),
                                    expected_by_tract(building_years, rates, ALL_YEARS, class_column, merges, tracts), neighbours, k)
            rows.append(factors.rename_axis("census_tract").reset_index().assign(outcome_definition=outcome, reading=reading, prior_strength=k))
    table = pd.concat(rows, ignore_index=True)[["census_tract", "outcome_definition", "reading", "prior_strength", "observed",
                                                "expected", "neighbour_ratio", "factor"]]
    if verbose:
        show_table("tract factors (output)", table, verbose)
        print(table.groupby(["outcome_definition", "reading"])["factor"].describe().round(2).to_string(), "\n")
    return table


def age_curve(building_years: pd.DataFrame, fires: pd.DataFrame) -> pd.Series:
    """Fire rate by 10-year age bin on all of 2012-2025 (ages 80 and over in one bin).

    Input:  building_years, fires (already restricted to one outcome definition and subset of groups).
    Output: Series indexed by bin start (0, 10, ..., 80), rate per exposure unit-year.

    Example:
        >>> age_curve(house_years, house_fires).round(5)
    """
    def bin_start(age: pd.Series) -> pd.Series:
        return (np.minimum(age // AGE_CURVE_BIN_YEARS * AGE_CURVE_BIN_YEARS, AGE_CURVE_LAST_BIN_START))

    exposure = building_years.dropna(subset=["age"]).groupby(bin_start(building_years["age"].dropna()))["exposure_covered"].sum()
    counted = fires.dropna(subset=["age"])
    counted = counted.groupby(bin_start(counted["age"])).size()
    return (counted.reindex(exposure.index, fill_value=0) / exposure).rename("rate")


def curve_at_age(curve: pd.Series, age: float) -> float:
    """Age-curve rate at an age, interpolating the log rate linearly between bin centres (constant beyond the ends).

    Input:  curve (from age_curve), age (years).
    Output: float rate, e.g. the rate at age 77 lies between the centres of bins 70-79 (75) and 80+ (85).

    Example:
        >>> curve_at_age(pd.Series({0: 0.001, 10: 0.002}), 10.0)               # geometric mean of the two rates
    """
    centres = curve.index.to_numpy(dtype=float) + AGE_CURVE_BIN_YEARS / 2
    log_rates = np.log(curve.clip(lower=1e-12).to_numpy())
    return float(np.exp(np.interp(age, centres, log_rates)))


def weighted_slope(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    """Weighted least-squares line y = a + b x with known inverse-variance weights.

    Input:  x, y, weights (arrays of equal length; weights = 1 / variance of y).
    Output: dict with slope, slope_se, slope_ci_low, slope_ci_high (normal 95%), intercept, intercept_se, points.

    Example:
        >>> round(weighted_slope(np.array([0., 1., 2.]), np.array([0., 1., 2.]), np.ones(3))["slope"], 6)   # 1.0
    """
    design = np.column_stack([np.ones_like(x), x])
    information = design.T @ (design * weights[:, None])
    covariance = np.linalg.inv(information)
    coefficients = covariance @ design.T @ (weights * y)
    z = stats.norm.ppf((1 + CONFIDENCE) / 2)
    slope_se = float(np.sqrt(covariance[1, 1]))
    return {"slope": float(coefficients[1]), "slope_se": slope_se, "slope_ci_low": float(coefficients[1] - z * slope_se),
            "slope_ci_high": float(coefficients[1] + z * slope_se), "intercept": float(coefficients[0]),
            "intercept_se": float(np.sqrt(covariance[0, 0])), "points": len(x)}


def age_reading_check(building_years: pd.DataFrame, fires: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Does the age gradient behave as ageing or as construction era? Decade by decade, the change of the fire rate
    from 2012-2018 to 2019-2025 against the change the ageing reading predicts.

    For each construction decade 1940s-2010s: coverage-adjusted rates in both periods and the log of their ratio
    (observed change); the ageing prediction is log(curve at the decade's age in 2022 / curve at its age in 2015) with
    the decade's buildings taken at the decade's middle year and the 10-year age curve of all 14 years interpolated
    between bin centres. Alternative prediction: the exposure-weighted curve rate of the decade's actual building-years
    in each period. The weighted slope (weights 1 / (1/n_early + 1/n_late)) of observed on predicted is the share of
    the gradient that behaves as ageing (1 = ageing, 0 = era).

    Input:  building_years (with coverage), fires.
    Output: DataFrame: per subset and decade rows (rows="decade") with fires, rates, observed and predicted changes, and
            per subset and variant one summary row (rows="slope") with slope, se, interval, intercept, points.

    Example:
        >>> check = age_reading_check(building_years, fires, verbose=False)
        >>> check.query("rows == 'slope'")[["subset", "variant", "slope", "slope_ci_low", "slope_ci_high"]]
    """
    subsets = [("houses, building fires", ["house"], "building fires"), ("houses, all structure fires", ["house"], "all structure fires"),
               ("all dwellings, all structure fires", DWELLING_RATE_GROUPS, "all structure fires")]
    rows = []
    for name, groups, outcome in subsets:
        years = building_years[building_years["rate_group"].isin(groups)]
        counted = outcome_fires(fires, outcome)
        counted = counted[counted["rate_group"].isin(groups)]
        curve = age_curve(years, counted)
        record_default("age-curve rate of a bin without fires (log of 0)", f"age_reading_check, {name}", "age bins",
                       int((curve <= 0).sum()), "1e-12 before taking the log", 0.0, float(len(counted)))
        decade_rows = []
        for decade in READING_CHECK_DECADES:
            in_decade_years = years[(years["known_year_built"] >= decade) & (years["known_year_built"] < decade + 10)]
            in_decade_fires = counted[(counted["known_year_built"] >= decade) & (counted["known_year_built"] < decade + 10)
                                      & counted["age"].notna()]
            entry = {"rows": "decade", "subset": name, "decade": f"{decade}s"}
            for label, period in [("early", FIT_YEARS), ("late", TEST_YEARS)]:
                period_years = in_decade_years[in_decade_years["year"].isin(period)]
                entry[f"fires_{label}"] = int(in_decade_fires["incident_year"].isin(period).sum())
                entry[f"exposure_{label}"] = float(period_years["exposure_covered"].sum())
                entry[f"rate_{label}"] = entry[f"fires_{label}"] / entry[f"exposure_{label}"] if entry[f"exposure_{label}"] > 0 else np.nan
                weights = period_years["exposure_covered"]
                bins = np.minimum(period_years["age"] // AGE_CURVE_BIN_YEARS * AGE_CURVE_BIN_YEARS, AGE_CURVE_LAST_BIN_START)
                curve_rate = bins.map(curve)
                record_default("age-curve rate of a building-year's bin", f"age_reading_check, {name}", "building-years",
                               int(curve_rate.isna().sum()), "0", float(weights[curve_rate.isna()].sum()), float(weights.sum()))
                entry[f"curve_rate_{label}"] = float((curve_rate.fillna(0) * weights).sum() / weights.sum()) if weights.sum() > 0 else np.nan
            midpoint = decade + DECADE_MIDPOINT_OFFSET
            entry["observed_log_change"] = np.log(entry["rate_late"] / entry["rate_early"]) if entry["fires_early"] and entry["fires_late"] else np.nan
            entry["predicted_log_change"] = np.log(curve_at_age(curve, max(LATE_REFERENCE_YEAR - midpoint, 0))
                                                   / curve_at_age(curve, max(EARLY_REFERENCE_YEAR - midpoint, 0)))
            entry["predicted_log_change_building_years"] = np.log(entry["curve_rate_late"] / entry["curve_rate_early"])
            entry["weight"] = 1 / (1 / entry["fires_early"] + 1 / entry["fires_late"]) if entry["fires_early"] and entry["fires_late"] else 0.0
            decade_rows.append(entry)
        decades = pd.DataFrame(decade_rows)
        usable = decades[decades["weight"] > 0]
        rows += decade_rows
        for variant, column in [("decade midpoint, interpolated curve", "predicted_log_change"),
                                ("actual building-years, binned curve", "predicted_log_change_building_years")]:
            fit = weighted_slope(usable[column].to_numpy(), usable["observed_log_change"].to_numpy(), usable["weight"].to_numpy())
            rows.append({"rows": "slope", "subset": name, "variant": variant, **fit})
    check = pd.DataFrame(rows)
    if verbose:
        print(check[check["rows"] == "decade"][["subset", "decade", "fires_early", "fires_late", "observed_log_change",
                                                "predicted_log_change", "predicted_log_change_building_years", "weight"]].round(3).to_string(index=False))
        print(check[check["rows"] == "slope"][["subset", "variant", "slope", "slope_se", "slope_ci_low", "slope_ci_high",
                                               "intercept", "points"]].round(3).to_string(index=False), "\n")
    return check


# =============================================================================================
# D. Link to the dispatch record
# =============================================================================================
def place_dispatch_calls(stock: pd.DataFrame, tracts: gpd.GeoDataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Give each FY2025 structure-fire call its location, tract, and the nearest parcel centroid with a building
    within 75 m (rate group other than no_building).

    Input:  stock (from read_housing_stock), tracts (from read_tracts).
    Output: DataFrame, one row per call (385), columns incident_id, line, census_tract (from the call's point),
            nearest_distance_m (to the nearest parcel centroid with a building, any distance), matched (bool),
            parcel_id, rate_group, known_year_built, age_class (age in 2025).

    Example:
        >>> calls = place_dispatch_calls(stock, tracts, verbose=False)
        >>> calls["matched"].mean()
    """
    assembly = pd.read_csv(ASSEMBLY_PER_FIRE_CSV, usecols=["incident_id", "line", "problem_text"])
    responses = pd.read_parquet(UNIT_RESPONSES_PARQUET, columns=["incident_id", "incident_lon", "incident_lat"])
    show_table("FY2025 structure-fire calls (input)", assembly, verbose)
    located = responses.dropna().drop_duplicates("incident_id")
    calls = assembly.merge(located, on="incident_id", how="left")
    points = gpd.GeoDataFrame(calls[["incident_id"]], geometry=gpd.points_from_xy(calls["incident_lon"], calls["incident_lat"]), crs=4326)
    points = points[calls["incident_lon"].notna().values]
    in_tract = gpd.sjoin(points, tracts[["census_tract", "geometry"]], predicate="within", how="left").drop_duplicates("incident_id")
    calls = calls.merge(in_tract[["incident_id", "census_tract"]], on="incident_id", how="left")
    buildings = stock[stock["rate_group"] != NO_BUILDING_GROUP]
    centroids = gpd.GeoDataFrame(buildings[["parcel_id", "rate_group", "known_year_built"]],
                                 geometry=gpd.points_from_xy(buildings["longitude"], buildings["latitude"]), crs=4326).to_crs(METRIC_CRS)
    nearest = gpd.sjoin_nearest(points.to_crs(METRIC_CRS), centroids, distance_col="nearest_distance_m").drop_duplicates("incident_id")
    calls = calls.merge(nearest[["incident_id", "parcel_id", "rate_group", "known_year_built", "nearest_distance_m"]], on="incident_id", how="left")
    calls["matched"] = calls["nearest_distance_m"] <= DISPATCH_MATCH_MAX_DISTANCE_M
    for column in ["parcel_id", "rate_group", "known_year_built"]:
        calls[column] = calls[column].where(calls["matched"])
    age = pd.to_numeric(DISPATCH_YEAR - calls["known_year_built"], errors="coerce").astype("Float64")
    calls["age_class"] = age_class(age.where((age >= 0).fillna(False).astype(bool))).where(calls["matched"])
    calls = calls.drop(columns=["incident_lon", "incident_lat", "problem_text"])
    if verbose:
        distance = calls["nearest_distance_m"]
        print(f"calls {len(calls)} | with a location {int(distance.notna().sum())} | matched within "
              f"{DISPATCH_MATCH_MAX_DISTANCE_M:.0f} m {int(calls['matched'].sum())} ({calls['matched'].mean():.1%}) | distance "
              f"median {distance.median():.0f} m, 75th percentile {distance.quantile(0.75):.0f} m, 90th {distance.quantile(0.9):.0f} m")
        show_table("calls placed on parcels (output)", calls, verbose)
    return calls


def dispatch_link_table(calls: pd.DataFrame, building_years: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Calls by line, rate group and age class beside the 2025 exposure, with the rate of each age class relative to
    all classes of the same group (and of all dwellings together), with exact intervals.

    Input:  calls (from place_dispatch_calls), building_years.
    Output: DataFrame, one row per line ("line 1", "line 2", "both") x group (rate groups and "all dwellings") x age class,
            columns line, rate_group, age_class, calls, group_calls, exposure_2025, group_exposure_2025,
            relative_rate, ci_low, ci_high.

    Example:
        >>> dispatch_link_table(calls, building_years, verbose=False)
    """
    exposure = building_years[building_years["year"] == DISPATCH_YEAR]
    matched = calls[calls["matched"]]
    rows = []
    for line_name, line_calls in [("line 1", matched[matched["line"] == 1]), ("line 2", matched[matched["line"] == 2]), ("both", matched)]:
        for group_name, groups in [(group, [group]) for group in EXPOSURE_GROUPS] + [("all dwellings", DWELLING_RATE_GROUPS)]:
            group_calls = line_calls[line_calls["rate_group"].isin(groups)]
            group_exposure = exposure[exposure["rate_group"].isin(groups)]
            for _, _, label in AGE_CLASSES + [(None, None, UNKNOWN_CLASS)]:
                count = int((group_calls["age_class"] == label).sum())
                class_exposure = float(group_exposure.loc[group_exposure["age_class"] == label, "exposure"].sum())
                ratio, low, high = rate_ratio_of_subset(count, len(group_calls), class_exposure, float(group_exposure["exposure"].sum()))
                rows.append(dict(line=line_name, rate_group=group_name, age_class=label, calls=count, group_calls=len(group_calls),
                                 exposure_2025=class_exposure, group_exposure_2025=float(group_exposure["exposure"].sum()),
                                 relative_rate=ratio, ci_low=low, ci_high=high))
    table = pd.DataFrame(rows)
    if verbose:
        dwellings = table[table["rate_group"] == "all dwellings"]
        print(dwellings[["line", "age_class", "calls", "group_calls", "exposure_2025", "relative_rate", "ci_low", "ci_high"]].round(2).to_string(index=False))
        print("calls by line and rate group:", matched.groupby(["line", "rate_group"]).size().to_dict(), "\n")
    return table


def dispatch_tract_shares(calls: pd.DataFrame, building_years: pd.DataFrame, fires: pd.DataFrame, coverage: pd.DataFrame,
                          neighbours: dict[str, list[str]], tracts: pd.Index, rng: np.random.Generator,
                          verbose: bool = VERBOSE) -> pd.DataFrame:
    """Tract shares of the FY2025 calls against the full model (ageing, all structure fires, fitted on 2012-2024,
    expected 2025 without coverage loss) and against the persistence shares of 2012-2024 (coverage-adjusted).

    Input:  calls, building_years (with coverage), fires, coverage, neighbours, tracts, rng (seeded).
    Output: DataFrame, one row per comparison: comparison, allocation_error, calls, note; plus the allocation error a
            correct model would get with this many calls (multinomial draws around the model shares).

    Example:
        >>> dispatch_tract_shares(calls, building_years, fires, coverage, neighbours, tracts, np.random.default_rng(1), verbose=False)
    """
    chosen = outcome_fires(fires, DISPATCH_OUTCOME)
    merges = group_merges(chosen, DISPATCH_MODEL_FIT_YEARS, verbose=False)
    k, _ = choose_prior_strength(building_years, chosen, DISPATCH_MODEL_FIT_YEARS, "age_class", merges, neighbours, tracts, verbose)
    rates = fit_rates(building_years, chosen, DISPATCH_MODEL_FIT_YEARS, "age_class", merges)
    factors = tract_factors(observed_by_tract(chosen, DISPATCH_MODEL_FIT_YEARS, tracts, EXPOSURE_GROUPS),
                            expected_by_tract(building_years, rates, DISPATCH_MODEL_FIT_YEARS, "age_class", merges, tracts), neighbours, k)
    coverage_fit = period_coverage(coverage, DISPATCH_MODEL_FIT_YEARS).reindex(tracts)
    tract_fires = observed_by_tract(chosen, DISPATCH_MODEL_FIT_YEARS, tracts, EXPOSURE_GROUPS + [NO_BUILDING_GROUP])
    record_default("2012-2024 coverage of a tract", "dispatch_tract_shares", "tracts", int(coverage_fit.isna().sum()), "1.0",
                   float(tract_fires[coverage_fit.isna()].sum()), float(tract_fires.sum()))
    coverage_fit = coverage_fit.fillna(1.0)
    no_building = observed_by_tract(chosen, DISPATCH_MODEL_FIT_YEARS, tracts, [NO_BUILDING_GROUP]) / coverage_fit / len(DISPATCH_MODEL_FIT_YEARS)
    model = expected_by_tract(building_years, rates, [DISPATCH_YEAR], "age_class", merges, tracts, with_coverage=False) * factors["factor"] + no_building
    persistence = observed_by_tract(chosen, DISPATCH_MODEL_FIT_YEARS, tracts, EXPOSURE_GROUPS + [NO_BUILDING_GROUP]) / coverage_fit
    observed = calls.dropna(subset=["census_tract"]).groupby("census_tract").size().reindex(tracts, fill_value=0).astype(float)
    shares = model / model.sum()
    draws = rng.multinomial(int(observed.sum()), shares.to_numpy(), size=NOISE_FLOOR_DRAWS)
    floor = 0.5 * np.abs(draws / observed.sum() - shares.to_numpy()).sum(axis=1)
    rows = [dict(comparison="full model, ageing (fit 2012-2024) vs FY2025 calls", allocation_error=allocation_error(model, observed),
                 calls=int(observed.sum()), note=f"k = {k}"),
            dict(comparison="persistence 2012-2024 vs FY2025 calls", allocation_error=allocation_error(persistence, observed),
                 calls=int(observed.sum()), note="coverage-adjusted tract counts"),
            dict(comparison="noise floor: correct model shares, this many calls", allocation_error=float(floor.mean()),
                 calls=int(observed.sum()), note=f"95% range {np.percentile(floor, 2.5):.3f}-{np.percentile(floor, 97.5):.3f}")]
    table = pd.DataFrame(rows)
    if verbose:
        print(table.round(3).to_string(index=False), "\n")
    return table


# =============================================================================================
# Examples, validation table, main
# =============================================================================================
def pick_example_tracts(stock: pd.DataFrame, tracts: gpd.GeoDataFrame, growing: pd.Index, verbose: bool = VERBOSE) -> dict[str, str]:
    """Pick three example tracts: old core (largest share of dwelling units built before 1950 among tracts with at
    least 1,000 units), growing at the edge (largest dwelling-unit growth), rural (fewest dwelling units per acre among
    tracts with at least 500 units).

    Input:  stock, tracts (from read_tracts), growing (from growing_tracts, ordered by growth).
    Output: dict, role -> tract id.

    Example:
        >>> pick_example_tracts(stock, tracts, growing, verbose=False)
    """
    units = stock.groupby("census_tract")["dwelling_units"].sum()
    old = stock[stock["known_year_built"] < 1950].groupby("census_tract")["dwelling_units"].sum().reindex(units.index, fill_value=0)
    old_share = (old / units)[units >= EXAMPLE_MINIMUM_UNITS]
    density = units / tracts.set_index("census_tract")["land_area_acres"]
    examples = {"old core": old_share.idxmax(), "growing at the edge": growing[0],
                "rural": density[units.reindex(density.index).fillna(0) >= RURAL_EXAMPLE_MINIMUM_UNITS].idxmin()}
    if verbose:
        for role, tract in examples.items():
            print(f"{role}: tract {tract} | dwelling units {int(units.get(tract, 0)):,} | built before 1950 "
                  f"{old.get(tract, 0) / units.get(tract, 1):.0%} | units per acre {density.get(tract, np.nan):.3f}")
        print()
    return examples


def example_rows(table: pd.DataFrame, examples: dict[str, str], column: str = "census_tract") -> pd.DataFrame:
    """The rows of a table that belong to the example tracts, with the role in front.

    Input:  table (DataFrame with a tract column or tract index), examples (role -> tract), column (str).
    Output: DataFrame of the matching rows with a column role.

    Example:
        >>> example_rows(coverage, examples)
    """
    frame = table.reset_index() if column not in table.columns else table
    role = {tract: name for name, tract in examples.items()}
    selected = frame[frame[column].isin(role)]
    return selected.assign(role=selected[column].map(role))[["role"] + list(frame.columns)]


def validation_table(scores: pd.DataFrame, comparisons: pd.DataFrame, floors: dict, infos: dict, ratios: pd.DataFrame,
                     check: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Gather the results in the tidy validation format (one row per method, outcome definition, subset and metric,
    plus one per comparison).

    Input:  scores, comparisons (both outcome definitions), floors (outcome -> noise floor dict), infos (outcome -> info),
            ratios (new housing ratio), check (age reading check), shares (dispatch tract shares).
    Output: DataFrame, columns test_id, test_name, unit_level, method, metric, value, ci_low, ci_high, n, note.

    Example:
        >>> validation_table(scores, comparisons, floors, infos, ratios, check, shares).head()
    """
    rows = []
    base = dict(test_id="V2", test_name="fire hindcast 2019-2025 from rates fitted on 2012-2018", unit_level="2020 census tract")
    for _, row in scores.iterrows():
        for metric in ["mean_absolute_error", "allocation_error"]:
            rows.append({**base, "method": row["method"], "metric": metric, "value": row[metric], "ci_low": np.nan, "ci_high": np.nan,
                         "n": row["tracts"], "note": f"{row['outcome_definition']} | {row['subset']} | test fires "
                                                     f"{infos[row['outcome_definition']]['test_fires']}"})
    for _, row in comparisons.iterrows():
        rows.append({**base, "method": row["method"], "metric": "mae difference vs persistence", "value": row["mae_difference"],
                     "ci_low": row["ci_low"], "ci_high": row["ci_high"], "n": infos[row["outcome_definition"]]["tracts"],
                     "note": f"{row['outcome_definition']} | bootstrap over tracts, {BOOTSTRAP_RESAMPLES} resamples"})
    for outcome, floor in floors.items():
        rows.append({**base, "method": "noise floor (full model, ageing)", "metric": "mean_absolute_error", "value": floor["mean_absolute_error"],
                     "ci_low": floor["mae_low"], "ci_high": floor["mae_high"], "n": infos[outcome]["tracts"], "note": f"{outcome} | Poisson draws"})
        rows.append({**base, "method": "noise floor (full model, ageing)", "metric": "allocation_error", "value": floor["allocation_error"],
                     "ci_low": floor["allocation_low"], "ci_high": floor["allocation_high"], "n": infos[outcome]["tracts"],
                     "note": f"{outcome} | Poisson draws"})
        for reading, k in infos[outcome]["prior_strength"].items():
            rows.append({**base, "method": f"full model, {reading}", "metric": "prior strength k (leave-one-year-out 2012-2018)",
                         "value": k, "ci_low": np.nan, "ci_high": np.nan, "n": len(FIT_YEARS), "note": outcome})
    generator = dict(test_id="V2", test_name="generator parameters fitted on 2012-2025", unit_level="county")
    for _, row in ratios.iterrows():
        rows.append({**generator, "method": "rate of age 0-9 over all classes", "metric": "new_housing_fire_rate_ratio",
                     "value": row["ratio"], "ci_low": row["ci_low"], "ci_high": row["ci_high"], "n": row["all_fires"],
                     "note": f"{row['outcome_definition']} | {row['subset']}"})
    for _, row in check[check["rows"] == "slope"].iterrows():
        rows.append({**generator, "method": f"age reading check, {row['variant']}", "metric": "share of the age gradient behaving as ageing",
                     "value": row["slope"], "ci_low": row["slope_ci_low"], "ci_high": row["slope_ci_high"], "n": row["points"],
                     "note": row["subset"]})
    dispatch = dict(test_id="V2", test_name="FY2025 dispatch calls against the federal-record model", unit_level="2020 census tract")
    for _, row in shares.iterrows():
        rows.append({**dispatch, "method": row["comparison"], "metric": "allocation_error", "value": row["allocation_error"],
                     "ci_low": np.nan, "ci_high": np.nan, "n": row["calls"], "note": row["note"]})
    return pd.DataFrame(rows)


def files_table() -> pd.DataFrame:
    """Describe the output files: file, what one row is, rows, columns.

    Input:  none (reads the written files).
    Output: DataFrame, one row per output file.

    Example:
        >>> files_table()
    """
    rows = []
    for name, (file, row_meaning) in OUTPUT_FILES.items():
        path = OUTPUT_DIR / file
        if name == "files":
            rows.append(dict(file=file, one_row_is=row_meaning, rows=len(OUTPUT_FILES), columns=4))
            continue
        frame = pd.read_parquet(path) if file.endswith(".parquet") else pd.read_csv(path)
        rows.append(dict(file=file, one_row_is=row_meaning, rows=len(frame), columns=frame.shape[1]))
    return pd.DataFrame(rows)


def run_self_checks() -> None:
    """Assert the classes, intervals, scores and tract factor on hand-made cases.

    Input:  none.
    Output: none; raises AssertionError if something is broken.

    Example:
        >>> run_self_checks()
    """
    assert age_class(pd.Series([0, 9, 10, 29, 30, 49, 50, None], dtype="Float64")).tolist() == [
        "0-9", "0-9", "10-29", "10-29", "30-49", "30-49", "50+", "unknown"]
    assert era_class(pd.Series([2016, 2006, 2005, 1986, 1985, 1966, 1965, None], dtype="Float64")).tolist() == [
        "built 2006+", "built 2006+", "built 1986-2005", "built 1986-2005", "built 1966-1985", "built 1966-1985",
        "built 1965 or earlier", "unknown"]
    low, high = poisson_interval(np.array([12]))
    assert abs(low[0] - 6.2006) < 1e-3 and abs(high[0] - 20.9616) < 1e-3
    assert allocation_error(pd.Series([1.0, 1.0]), pd.Series([2.0, 0.0])) == 0.5
    factors = tract_factors(pd.Series({"a": 12.0, "b": 4.0}), pd.Series({"a": 8.0, "b": 6.0}), {"a": ["b"], "b": ["a"]}, 10)
    assert abs(factors.loc["a", "factor"] - (12 + 10 * 4 / 6) / 18) < 1e-12
    ratio, low_ratio, high_ratio = rate_ratio_of_subset(12, 100, 10.0, 100.0)
    assert abs(ratio - 1.2) < 1e-12 and low_ratio < 1.2 < high_ratio
    assert abs(weighted_slope(np.array([0.0, 1.0, 2.0]), np.array([1.0, 3.0, 5.0]), np.ones(3))["slope"] - 2.0) < 1e-9


def run_fire_rates(verbose: bool = VERBOSE) -> dict:
    """Run parts A-D, write every output, and return the intermediate tables.

    The hindcast uses coverage with department weights from the fit years (2012-2018) only; the generator tables, the
    age-reading check and the dispatch link use weights from all years.

    Input:  none.
    Output: dict with stock, building_years (all-year weights), building_years_hindcast (fit-year weights), fires,
            months, coverage, coverage_hindcast, tracts, neighbours, growing, examples, predictions, scores,
            comparisons, floors, infos, rates, ratios, factors, check, calls, link, shares, validation, defaults, files.

    Example:
        >>> stages = run_fire_rates(verbose=False)
    """
    run_self_checks()
    DEFAULTS_USED.clear()
    rng = np.random.default_rng(RANDOM_SEED)
    s = {"stock": read_housing_stock(verbose)}
    base_years = build_building_years(s["stock"], verbose)
    s["fires"] = read_fires(s["stock"], verbose)
    s["tracts"] = read_tracts(verbose)
    tract_ids = pd.Index(sorted(s["tracts"]["census_tract"]), name="census_tract")
    s["neighbours"] = queen_neighbours(s["tracts"], verbose)
    s["months"] = read_department_months(verbose)
    s["coverage"] = tract_year_coverage(s["fires"], s["months"], s["tracts"], ALL_YEARS, verbose)
    s["coverage_hindcast"] = tract_year_coverage(s["fires"], s["months"], s["tracts"], FIT_YEARS, verbose)
    s["building_years"] = attach_coverage(base_years, s["coverage"], "weights 2012-2025")
    s["building_years_hindcast"] = attach_coverage(base_years, s["coverage_hindcast"], "weights 2012-2018")
    s["growing"] = growing_tracts(s["stock"], tract_ids, verbose)
    s["examples"] = pick_example_tracts(s["stock"], s["tracts"], s["growing"], verbose)
    predictions, scores, comparisons, s["floors"], s["infos"] = [], [], [], {}, {}
    for outcome in OUTCOMES:
        chosen = outcome_fires(s["fires"], outcome)
        prediction, s["infos"][outcome] = hindcast_predictions(s["building_years_hindcast"], chosen, s["coverage_hindcast"],
                                                               s["neighbours"], tract_ids, outcome, verbose)
        predictions.append(prediction)
        scores.append(score_hindcast(prediction, s["growing"], verbose))
        comparisons.append(compare_with_persistence(prediction, rng, verbose))
        s["floors"][outcome] = noise_floor(prediction, rng, verbose=verbose)
    s["predictions"], s["scores"], s["comparisons"] = (pd.concat(predictions, ignore_index=True), pd.concat(scores, ignore_index=True),
                                                       pd.concat(comparisons, ignore_index=True))
    s["rates"] = rates_table(s["building_years"], s["fires"], verbose)
    s["ratios"] = new_housing_ratio(s["building_years"], s["fires"], verbose)
    s["factors"] = tract_factor_table(s["building_years"], s["fires"], s["neighbours"], tract_ids, verbose)
    s["check"] = age_reading_check(s["building_years"], s["fires"], verbose)
    s["calls"] = place_dispatch_calls(s["stock"], s["tracts"], verbose)
    s["link"] = dispatch_link_table(s["calls"], s["building_years"], verbose)
    s["shares"] = dispatch_tract_shares(s["calls"], s["building_years"], s["fires"], s["coverage"], s["neighbours"], tract_ids, rng, verbose)
    s["validation"] = validation_table(s["scores"], s["comparisons"], s["floors"], s["infos"], s["ratios"], s["check"], s["shares"])
    s["defaults"] = defaults_table()
    write_outputs(s, verbose)
    return s


def coverage_table(months: pd.DataFrame, coverage: pd.DataFrame, coverage_hindcast: pd.DataFrame) -> pd.DataFrame:
    """Reporting coverage in one long table: months covered per department and year, coverage per tract and period,
    for both weightings (department weights from all years, and from the fit years used by the hindcast).

    Input:  months (from read_department_months), coverage (all-year weights), coverage_hindcast (fit-year weights).
    Output: DataFrame, columns unit ("department" or "tract"), weights_from ("" for departments, "2012-2025" or
            "2012-2018"), id, period ("2012" ... or "2012-2018" ...), value (months covered, or coverage share 0-1).

    Example:
        >>> coverage_table(months, coverage, coverage_hindcast).head()
    """
    rows = [pd.DataFrame({"unit": "department", "weights_from": "", "id": months["department_id"], "period": months["year"].astype(str),
                          "value": months["months_covered"].astype(float)})]
    for weights_from, table in [("2012-2025", coverage), ("2012-2018", coverage_hindcast)]:
        rows.append(pd.DataFrame({"unit": "tract", "weights_from": weights_from, "id": table["census_tract"],
                                  "period": table["year"].astype(str), "value": table["coverage"]}))
        for label, years in [("2012-2018", FIT_YEARS), ("2019-2025", TEST_YEARS), ("2012-2024", DISPATCH_MODEL_FIT_YEARS), ("2012-2025", ALL_YEARS)]:
            values = period_coverage(table, years)
            rows.append(pd.DataFrame({"unit": "tract", "weights_from": weights_from, "id": values.index, "period": label, "value": values.values}))
    return pd.concat(rows, ignore_index=True)


def write_outputs(stages: dict, verbose: bool = VERBOSE) -> None:
    """Write every output file of OUTPUT_FILES.

    Input:  stages (dict from run_fire_rates).
    Output: none (files in research_v3/data/scenarios).

    Example:
        >>> write_outputs(stages)
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = {name: OUTPUT_DIR / file for name, (file, _) in OUTPUT_FILES.items()}
    stages["rates"].to_csv(path["rates"], index=False)
    stages["ratios"].to_csv(path["new_housing"], index=False)
    stages["factors"].to_csv(path["tract_factors"], index=False)
    stages["predictions"].to_parquet(path["predictions"], index=False)
    coverage_table(stages["months"], stages["coverage"], stages["coverage_hindcast"]).to_csv(path["coverage"], index=False)
    stages["check"].to_csv(path["reading_check"], index=False)
    stages["link"].to_csv(path["dispatch"], index=False)
    stages["validation"].to_csv(path["validation"], index=False)
    stages["defaults"].to_csv(path["defaults"], index=False)
    stages["files"] = files_table()
    stages["files"].to_csv(path["files"], index=False)
    if verbose:
        print(stages["files"].to_string(index=False))


if __name__ == "__main__":
    run_fire_rates()
