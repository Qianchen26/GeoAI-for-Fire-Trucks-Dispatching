"""Hindcast checks for calls that are not structure fires (validation test V3 of the scenario generator).

A self-contained script in four parts:
  Part 1  medical calls of Gainesville Fire Rescue (GFR) 2012-2022: city-wide rate per resident and its trend, and a
          tract hindcast (fit 2012-2014, predict 2019-2022) of "calls = residents x calls per resident" against a naive
          method that keeps each tract's 2012-2014 count;
  Part 2  fiscal year 2025, both agencies: hour-of-week profile check, ranges of the hourly peak and of the day-to-day
          dispersion, share of structure fires without cancelled units (line 1), scene times of structure fires;
  Part 3  fiscal year 2025 calls by call group with the suppression-unit time they take;
  Part 4  a list of changes of suppression units in the records (fiscal year 2025 and GFR 2011-2023), no simulation.
It reads only local raw and step-W1/W2 tables and writes CSV files to research_v3/data/scenarios. Run this file with
Python; the notebook research_v3/notebooks/W3_call_rates.ipynb imports its functions instead.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS   # statsmodels.api fails to import with this pandas
from statsmodels.stats.proportion import proportion_confint

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]                    # [DESIGN] this file lives in research_v3/code/scenarios/
RAW_DIR = PROJECT_ROOT / "data" / "raw"                               # [DESIGN] raw downloads, read only
GFR_RESPONSES_PARQUET = RAW_DIR / "growth" / "gainesville_fire_rescue_responses.parquet"     # [SOURCE] GFR open data, Oct 2011 - Apr 2023
POPULATION_CSV = RAW_DIR / "gnv_alachua" / "alachua_population_pep_2010_2024.csv"            # [SOURCE] Census PEP by place and year
BLOCKS_2010_CSV = RAW_DIR / "gnv_alachua" / "census2010_blocks_alachua.csv"                  # [SOURCE] 2010 block points
BLOCKS_2020_GPKG = RAW_DIR / "gnv_alachua" / "census2020_blocks_alachua.gpkg"                # [SOURCE] 2020 block polygons
CITY_LIMITS_GPKG = RAW_DIR / "gnv_alachua" / "gainesville_city_limits_2026.gpkg"             # [SOURCE] city limits 2026
DATA_DIR = PROJECT_ROOT / "research_v3" / "data"                      # [DESIGN] step-W1/W2 tables, read only
UNIT_RESPONSES_PARQUET = DATA_DIR / "unit_responses.parquet"          # [SOURCE] FY2025, every unit sent to every incident
UNITS_CSV = DATA_DIR / "units.csv"                                    # [SOURCE] W1 unit table (category, home station)
CALL_CODES_CSV = DATA_DIR / "call_codes.csv"                          # [SOURCE] ACFR audit Appendix E codes
ASSEMBLY_PER_FIRE_CSV = DATA_DIR / "calibration" / "assembly_per_fire.csv"        # [SOURCE] W2: one row per FY2025 structure fire
FIT_ROSTER_CSV = DATA_DIR / "calibration" / "fit_roster.csv"                      # [SOURCE] W2: limited service windows
FIT_DAYS_IN_SERVICE_CSV = DATA_DIR / "calibration" / "fit_days_in_service.csv"    # [SOURCE] W2: days and hours each unit may serve
OUTPUT_DIR = DATA_DIR / "scenarios"                                   # [DESIGN] all outputs of this script

# --- Coordinate systems ------------------------------------------------------------------------
GEOGRAPHIC_CRS = "EPSG:4326"                      # [STANDARD] longitude / latitude
METRIC_CRS = "EPSG:26917"                         # [STANDARD] NAD83 / UTM zone 17N, metres

# --- Part 1: medical calls 2012-2022 (GFR) ------------------------------------------------------
GFR_MEDICAL_PROBLEM = "EMS"                       # [SOURCE] GFR coarse problem class used for trends (FIRE breaks in 2017)
TREND_FIRST_YEAR = 2012                           # [DESIGN] first full calendar year in the GFR file
TREND_LAST_YEAR = 2022                            # [DESIGN] last full calendar year in the GFR file
TREND_SHORT_LAST_YEAR = 2018                      # [DESIGN] trend used by the third hindcast line ends here
CITY_POPULATION_NAME = "Gainesville city"         # [SOURCE] PEP geography of the city
CENSUS_YEAR_EARLY = 2010                          # [SOURCE] decennial census years used for tract populations
CENSUS_YEAR_LATE = 2020                           # [SOURCE]
TRACT_ID_LENGTH = 11                              # [SOURCE] state(2) + county(3) + tract(6) digits of a block GEOID
FIT_YEARS = [2012, 2013, 2014]                    # [DESIGN] years the per-resident rate is fitted on
PREDICT_YEARS = [2019, 2021, 2022]                # [DESIGN] hindcast years
PANDEMIC_YEAR = 2020                              # [DESIGN] reported separately
MONTHS_PER_YEAR = 12                              # [STANDARD]
PLACEHOLDER_POINT_SHARE = 0.5                     # [DESIGN] a month where one point holds this share of incidents has placeholder locations
FIT_AS_DESIGNED = "as designed: all months 2012-2014"                 # [DESIGN] fit variant labels
FIT_WITHOUT_PLACEHOLDER = "alternative: 2012-2014 without placeholder months"   # [DESIGN]
MIN_TRACT_POPULATION_2010 = 100                   # [DESIGN] tracts with fewer residents in 2010 are left out of tract metrics
MIN_TRACT_FIT_INCIDENTS = 30                      # [DESIGN] tracts with fewer EMS incidents in 2012-2014 are left out
BOOTSTRAP_RESAMPLES = 1000                        # [DESIGN] resamples of tracts (Part 1) and of days (Part 2)
BOOTSTRAP_SEED = 20261124                         # [DESIGN] seed of every bootstrap
CONFIDENCE_LEVEL = 0.95                           # [DESIGN] all intervals
BREAK_ROBUST_Z = 3.0                              # [DESIGN] a year-to-year change with |robust z| above this is flagged
MAD_TO_SD = 1.4826                                # [STANDARD] median absolute deviation to standard deviation (normal)
PER_THOUSAND = 1000                               # [STANDARD]
PERCENT = 100                                     # [STANDARD]
METHOD_RATE = "rate x population"                 # [DESIGN] method labels used in every output
METHOD_NAIVE = "naive: 2012-2014 mean count"      # [DESIGN]
METHOD_RATE_TREND = "rate x population x trend 2012-2018"   # [DESIGN]

# --- Part 2: fiscal year 2025 time profile and ranges -------------------------------------------
STUDY_PERIOD_START = pd.Timestamp("2024-10-01")   # [SOURCE] fiscal year 2025 starts 1 October 2024
CHECK_PERIOD_START = pd.Timestamp("2025-04-01")   # [SOURCE] W2 split: October-March fit, April-September check
STUDY_PERIOD_END = pd.Timestamp("2025-10-01")     # [SOURCE] fiscal year ends 30 September 2025
MEDICAL_PROTOCOL_PREFIX = "E"                     # [SOURCE] medical protocols start with E
HOURS_PER_DAY = 24                                # [STANDARD]
DAYS_PER_WEEK = 7                                 # [STANDARD]
HOURS_PER_WEEK = HOURS_PER_DAY * DAYS_PER_WEEK    # [STANDARD]
SECONDS_PER_MINUTE = 60                           # [STANDARD]
SECONDS_PER_HOUR = 3600                           # [STANDARD]
FITTING_MONTHS_LABEL = "fitting months"           # [SOURCE] W2 period labels in assembly_per_fire.csv
CHECK_MONTHS_LABEL = "check months"               # [SOURCE]
GFR_LABEL = "GFR"                                 # [SOURCE] jurisdiction value of the city
REST_LABEL = "outside GFR"                        # [SOURCE] W2 label of the other side (jurisdiction ACFR)
LINE_ALL_STAYED = 1                               # [SOURCE] W2: line 1 = no unit was cancelled
FIRE_SUPPRESSION = "fire_suppression"             # [SOURCE] W1 category of engines, quints, trucks, towers, ladders
SCENE_QUANTILES = (0.25, 0.5, 0.75)               # [DESIGN] reported quantiles of scene minutes

# --- Part 3: call groups ------------------------------------------------------------------------
COUNTY_RESIDENTS_2025 = 298_485                   # [SOURCE] official estimate of county residents in 2025
GROUP_MEDICAL = "medical"                         # [DESIGN] group labels
GROUP_STRUCTURE_FIRE = "structure fire"           # [DESIGN] the incidents of assembly_per_fire.csv
GROUP_OTHER_FIRE_CODES = "other fire-service codes"          # [DESIGN] remaining F families
GROUP_NO_PROTOCOL = "no protocol code"            # [DESIGN] transfers, details, test calls
# Protocol families (first three characters) folded into readable groups. [DESIGN] family names come from the
# "Fnn - Name" rows of call_codes.csv; F78-F83 are not in call_codes.csv and are named here from the problem text.
FAMILY_GROUPS = {
    "F52": "alarms",
    "F77": "vehicle accidents",
    "F53": "citizen assist",
    "F67": "outside and brush fires", "F82": "outside and brush fires",
    "F71": "vehicle fires",
    "F59": "gas, fuel, hazmat, odor, smoke", "F60": "gas, fuel, hazmat, odor, smoke",
    "F61": "gas, fuel, hazmat, odor, smoke", "F66": "gas, fuel, hazmat, odor, smoke",
    "F68": "gas, fuel, hazmat, odor, smoke",
    "F69": "structure-fire code, not a structure fire",
}
FAMILIES_NOT_IN_CALL_CODES = {"F78": "Backcountry (problem text)", "F80": "Lg Storage (problem text)",
                              "F81": "Veh in Floodwater (problem text)", "F82": "Brush Fire (problem text)",
                              "F83": "Weather/MCI (problem text)"}   # [SOURCE] problem texts of FY2025
GROUP_ORDER = [GROUP_MEDICAL, GROUP_STRUCTURE_FIRE, "alarms", "vehicle accidents", "citizen assist",
               "outside and brush fires", "vehicle fires", "gas, fuel, hazmat, odor, smoke",
               "structure-fire code, not a structure fire", GROUP_OTHER_FIRE_CODES, GROUP_NO_PROTOCOL]  # [DESIGN]

# --- Part 4: service changes --------------------------------------------------------------------
GAP_MIN_DAYS = 7                                  # [DESIGN] a run of this many days without a response is a gap
GAP_MIN_RESPONSES_PER_DAY = 1.0                   # [DESIGN] gaps are listed only for units averaging this many a day
EDGE_TOLERANCE_DAYS = 7                           # [DESIGN] first/last response this far from the year edge = appears/disappears
GFR_SERIES_START_MONTH = pd.Period("2011-10", "M")   # [SOURCE] first month of the GFR file
GFR_SERIES_END_MONTH = pd.Period("2023-04", "M")     # [SOURCE] last month of the GFR file
SERIES_EDGE_TOLERANCE_MONTHS = 3                  # [DESIGN] first/last month this far inside the series = starts/stops
FIRST_YEAR_MONTHS = 12                            # [DESIGN] window for the centroid of a flagged unit's first responses
INFERRED = "inferred"                             # [DESIGN] tag of every interpretation not verified in a document


# =============================================================================================
# Small helpers
# =============================================================================================
def show(label: str, table: pd.DataFrame, rows: int = 5) -> None:
    """Print a table's name, shape and first rows.

    Used after every read and every write so the run log shows inputs and outputs.
    Input: label (str, e.g. "EMS per year"), table (any DataFrame), rows (int, default 5).
    Output: None; prints e.g. "[EMS per year] shape (11, 7)" followed by table.head(5).
    """
    print(f"\n[{label}] shape {table.shape}")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(table.head(rows).to_string())


def write_output(table: pd.DataFrame, file_name: str) -> Path:
    """Write one output table as CSV into OUTPUT_DIR and print it.

    Used by every part for its result file.
    Input: table (DataFrame, any shape), file_name (str, e.g. "medical_rate_trend.csv").
    Output: the written Path, e.g. research_v3/data/scenarios/medical_rate_trend.csv.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / file_name
    table.to_csv(path, index=False)
    show(f"wrote {file_name}", table)
    return path


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    """Two-sided percentile interval of bootstrap values at CONFIDENCE_LEVEL.

    Used for every bootstrap interval in Parts 1 and 2.
    Input: values (1-D array of resampled statistics, e.g. 1,000 MAE differences).
    Output: (low, high) floats, e.g. (-12.4, -3.1).
    """
    tail = (1 - CONFIDENCE_LEVEL) / 2 * PERCENT
    low, high = np.nanpercentile(values, [tail, PERCENT - tail])
    return float(low), float(high)


# =============================================================================================
# Part 1. Medical calls over eleven years (GFR)
# =============================================================================================
def read_gfr_responses() -> gpd.GeoDataFrame:
    """Read the GFR response file and add time and point columns.

    Used by Part 1 (EMS series and tract hindcast) and Part 4 (GFR unit history).
    Input: GFR_RESPONSES_PARQUET, 200,338 rows, one unit per incident; response_date like "2020-06-15T18:34:00.000",
           geo_reference like "POINT(-82.383479 29.732887)".
    Output: GeoDataFrame, one row per incident with the original columns plus response_time (Timestamp), year (int),
            month (Period "2020-06"), lon, lat (float degrees) and point geometry in EPSG:4326.
    """
    responses = pd.read_parquet(GFR_RESPONSES_PARQUET)
    show("read GFR responses", responses)
    responses["response_time"] = pd.to_datetime(responses["response_date"])
    responses["year"] = responses["response_time"].dt.year
    responses["month"] = responses["response_time"].dt.to_period("M")
    coordinates = responses["geo_reference"].str.extract(r"POINT\((?P<lon>\S+) (?P<lat>\S+)\)").astype(float)
    responses[["lon", "lat"]] = coordinates
    print(f"  rows without a parsable point: {coordinates.isna().any(axis=1).sum()}")
    return gpd.GeoDataFrame(responses, geometry=gpd.points_from_xy(responses["lon"], responses["lat"]),
                            crs=GEOGRAPHIC_CRS)


def flag_inside_city_limits(points: gpd.GeoDataFrame) -> pd.Series:
    """Mark points that fall inside the 2026 Gainesville city limits.

    Used by Part 1 for the EMS count inside the city.
    Input: points (GeoDataFrame in EPSG:4326, n rows), CITY_LIMITS_GPKG (one polygon).
    Output: boolean Series of n values aligned with points.index, e.g. [True, False, ...].
    """
    city_limits = gpd.read_file(CITY_LIMITS_GPKG).to_crs(GEOGRAPHIC_CRS)
    show("read city limits", city_limits.drop(columns="geometry"))
    return points.within(city_limits.union_all())


def read_city_population() -> pd.DataFrame:
    """Yearly population of Gainesville city from the Census PEP file.

    Used by Part 1 as the denominator of the city-wide EMS rate.
    Input: POPULATION_CSV with columns geography, sumlev, place_fips, year, population, vintage.
    Output: DataFrame, one row per year 2010-2024: year (int), city_population (int), population_vintage (str),
            e.g. 2012, 127409, "2010-2020 intercensal".
    """
    population = pd.read_csv(POPULATION_CSV)
    show("read PEP population", population)
    city = population[population["geography"] == CITY_POPULATION_NAME]
    return city.rename(columns={"population": "city_population", "vintage": "population_vintage"})[
        ["year", "city_population", "population_vintage"]].reset_index(drop=True)


def log_linear_trend(years: pd.Series, rates: pd.Series) -> dict:
    """Fit ln(rate) = a + b * year by ordinary least squares and report the yearly change.

    Used by Part 1 for the city-wide trend (2012-2022 and 2012-2018).
    Input: years (n ints, e.g. 2012..2022), rates (n positive floats, e.g. EMS per 1,000 residents).
    Output: dict with percent_per_year, ci_low, ci_high (percent per year, 95% t interval), n_years,
            e.g. {"percent_per_year": 1.2, "ci_low": 0.3, "ci_high": 2.1, "n_years": 11}.
    """
    design = np.column_stack([np.ones(len(years)), years.astype(float).to_numpy()])
    fit = OLS(np.log(rates.to_numpy()), design).fit()
    slope = fit.params[1]
    low, high = fit.conf_int(alpha=1 - CONFIDENCE_LEVEL)[1]
    return {"percent_per_year": (np.exp(slope) - 1) * PERCENT, "ci_low": (np.exp(low) - 1) * PERCENT,
            "ci_high": (np.exp(high) - 1) * PERCENT, "n_years": len(years)}


def medical_rate_trend(gfr: gpd.GeoDataFrame, city_population: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """EMS incidents per calendar year, per 1,000 city residents, year-to-year change and break flags.

    Used by Part 1, step 1; writes medical_rate_trend.csv.
    Input: gfr (output of read_gfr_responses with an inside_city column), city_population (read_city_population).
    Output: (table, trends). table has one row per year 2012-2022: year, ems_total, ems_inside_city_2026,
            city_population, population_vintage, ems_per_1000_inside (inside count / city population x 1,000),
            ems_per_1000_total, yoy_change_percent (of ems_per_1000_inside), robust_z, break_flag.
            trends maps "2012-2022" and "2012-2018" to the dict of log_linear_trend.
    """
    ems = gfr[(gfr["problem"] == GFR_MEDICAL_PROBLEM) & gfr["year"].between(TREND_FIRST_YEAR, TREND_LAST_YEAR)]
    table = (ems.groupby("year").agg(ems_total=("problem", "size"), ems_inside_city_2026=("inside_city", "sum"))
             .reset_index().merge(city_population, on="year", how="left"))
    table["ems_per_1000_inside"] = table["ems_inside_city_2026"] / table["city_population"] * PER_THOUSAND
    table["ems_per_1000_total"] = table["ems_total"] / table["city_population"] * PER_THOUSAND
    log_change = np.log(table["ems_per_1000_inside"]).diff()
    table["yoy_change_percent"] = (np.exp(log_change) - 1) * PERCENT
    median = log_change.median()
    spread = MAD_TO_SD * (log_change - median).abs().median()
    table["robust_z"] = (log_change - median) / spread
    table["break_flag"] = table["robust_z"].abs() > BREAK_ROBUST_Z
    trends = {}
    for label, last_year in [(f"{TREND_FIRST_YEAR}-{TREND_LAST_YEAR}", TREND_LAST_YEAR),
                             (f"{TREND_FIRST_YEAR}-{TREND_SHORT_LAST_YEAR}", TREND_SHORT_LAST_YEAR)]:
        part = table[table["year"] <= last_year]
        trends[label] = log_linear_trend(part["year"], part["ems_per_1000_inside"])
        print(f"  trend {label}: {trends[label]['percent_per_year']:.2f}% per year "
              f"(95% CI {trends[label]['ci_low']:.2f} to {trends[label]['ci_high']:.2f})")
    return table, trends


def tract_populations() -> tuple[gpd.GeoDataFrame, dict]:
    """Population of each 2020 tract in 2010 and 2020 (2020 tract polygons).

    Used by Part 1, step 2. The 2020 blocks are dissolved by tract; the 2010 block points are assigned to the
    polygon that contains them, and points on no polygon to the nearest tract.
    Input: BLOCKS_2020_GPKG (5,897 blocks with GEOID, POP100, geometry), BLOCKS_2010_CSV (GEOID, POP100, INTPTLON,
           INTPTLAT).
    Output: (tracts, notes). tracts is a GeoDataFrame, one row per 2020 tract: tract (11-digit str, e.g.
            "12001000200"), population_2010, population_2020 (ints), geometry (EPSG:4326). notes holds the counts of
            2010 points and residents assigned by nearest tract.
    """
    blocks_2020 = gpd.read_file(BLOCKS_2020_GPKG)[["GEOID", "POP100", "geometry"]]
    show("read 2020 blocks", blocks_2020.drop(columns="geometry"))
    blocks_2020["tract"] = blocks_2020["GEOID"].str[:TRACT_ID_LENGTH]
    tracts = blocks_2020.dissolve(by="tract", aggfunc={"POP100": "sum"}).reset_index()
    tracts = tracts.rename(columns={"POP100": "population_2020"}).to_crs(GEOGRAPHIC_CRS)
    blocks_2010 = pd.read_csv(BLOCKS_2010_CSV, dtype={"GEOID": str})
    show("read 2010 blocks", blocks_2010)
    points_2010 = gpd.GeoDataFrame(blocks_2010[["GEOID", "POP100"]],
                                   geometry=gpd.points_from_xy(blocks_2010["INTPTLON"], blocks_2010["INTPTLAT"]),
                                   crs=GEOGRAPHIC_CRS)
    joined = gpd.sjoin(points_2010, tracts[["tract", "geometry"]], how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    unassigned = joined["tract"].isna()
    if unassigned.any():
        nearest = gpd.sjoin_nearest(points_2010.loc[unassigned].to_crs(METRIC_CRS),
                                    tracts[["tract", "geometry"]].to_crs(METRIC_CRS), how="left")
        nearest = nearest[~nearest.index.duplicated(keep="first")]
        joined.loc[unassigned, "tract"] = nearest["tract"]
    notes = {"blocks_2010": len(points_2010), "blocks_2010_by_nearest": int(unassigned.sum()),
             "residents_2010_by_nearest": int(points_2010.loc[unassigned, "POP100"].sum()),
             "residents_2010_total": int(points_2010["POP100"].sum())}
    print(f"  2010 block points assigned by nearest tract: {notes}")
    population_2010 = joined.groupby("tract")["POP100"].sum().rename("population_2010")
    tracts = tracts.merge(population_2010, on="tract", how="left").fillna({"population_2010": 0})
    tracts["population_2010"] = tracts["population_2010"].astype(int)
    return tracts[["tract", "population_2010", "population_2020", "geometry"]], notes


def tract_population_by_year(tracts: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Linear tract population between the 2010 and 2020 censuses, continued on the same line, never below zero.

    Used by Part 1, step 2, for the fit years and the hindcast years.
    Input: tracts (one row per tract with population_2010, population_2020), years (list of ints, e.g. [2012, 2019]).
    Output: DataFrame, one row per tract and year: tract, year, population (float residents), e.g.
            ("12001000200", 2019, 4521.3).
    """
    rows = []
    for year in years:
        share = (year - CENSUS_YEAR_EARLY) / (CENSUS_YEAR_LATE - CENSUS_YEAR_EARLY)
        population = tracts["population_2010"] + share * (tracts["population_2020"] - tracts["population_2010"])
        rows.append(pd.DataFrame({"tract": tracts["tract"], "year": year, "population": population.clip(lower=0)}))
    return pd.concat(rows, ignore_index=True)


def placeholder_months(gfr: pd.DataFrame) -> pd.DataFrame:
    """Months in which one point holds most of the GFR incidents (a placeholder location, not real places).

    Used by Part 1, step 2, for the alternative fit that leaves these months out. Found in the data: from July to
    November 2014 about 1,300 incidents a month sit on POINT(-82.325024 29.651958) while location_name varies.
    Input: gfr (read_gfr_responses; all problem classes), PLACEHOLDER_POINT_SHARE.
    Output: DataFrame, one row per flagged month: month (Period), geo_reference (str), incidents_at_point,
            incidents_in_month, share_at_point, e.g. (2014-07, "POINT(-82.325024 29.651958)", 1325, 1350, 0.98).
    """
    per_point = gfr.groupby(["month", "geo_reference"]).size().rename("incidents_at_point").reset_index()
    top_point = per_point.sort_values("incidents_at_point", ascending=False).drop_duplicates("month")
    top_point = top_point.merge(gfr.groupby("month").size().rename("incidents_in_month"), on="month")
    top_point["share_at_point"] = top_point["incidents_at_point"] / top_point["incidents_in_month"]
    flagged = top_point[top_point["share_at_point"] >= PLACEHOLDER_POINT_SHARE].sort_values("month")
    return flagged.reset_index(drop=True)


def assign_ems_tracts(gfr: gpd.GeoDataFrame, tracts: gpd.GeoDataFrame, years: list[int]) -> tuple[pd.DataFrame, dict]:
    """Attach the 2020 tract to every GFR EMS incident of the given years.

    Used by Part 1, step 2.
    Input: gfr (read_gfr_responses), tracts (tract_populations), years (list of ints, e.g. [2012, 2013, 2014, 2019]).
    Output: (incidents, notes). incidents has one row per EMS incident on a tract: tract (str), year (int),
            month (Period). notes holds the EMS incidents of those years and how many fell on no tract.
    """
    ems = gfr[(gfr["problem"] == GFR_MEDICAL_PROBLEM) & gfr["year"].isin(years)]
    joined = gpd.sjoin(ems[["year", "month", "geometry"]], tracts[["tract", "geometry"]], how="left",
                       predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")]
    notes = {"ems_incidents": len(ems), "ems_on_no_tract": int(joined["tract"].isna().sum())}
    print(f"  EMS incidents on tracts: {notes}")
    return pd.DataFrame(joined.dropna(subset=["tract"])[["tract", "year", "month"]]), notes


def count_by_tract_year(incidents: pd.DataFrame, tract_ids: pd.Series, years: list[int]) -> pd.DataFrame:
    """Incidents per tract and year with zeros for tracts and years without incidents.

    Used by Part 1, step 2, for the fit counts and the observed counts.
    Input: incidents (one row per incident with tract, year), tract_ids (all tract ids), years (list of ints).
    Output: DataFrame, one row per tract and year: tract, year, ems (int), e.g. ("12001000200", 2019, 512).
    """
    counts = incidents.groupby(["tract", "year"]).size().rename("ems")
    grid = pd.MultiIndex.from_product([tract_ids, years], names=["tract", "year"])
    return counts.reindex(grid, fill_value=0).reset_index()


def fit_tract_rates(fit_incidents: pd.DataFrame, population: pd.DataFrame, tract_ids: pd.Series,
                    months_used: dict) -> pd.DataFrame:
    """Each tract's EMS incidents per resident-year and mean yearly count over the fit months.

    Used by Part 1, step 2, once per fit variant.
    Input: fit_incidents (one row per EMS incident in the fit months: tract, year), population (tract_population_by_year),
           tract_ids (all tract ids), months_used ({year: months of that year in the fit}, e.g. {2012: 12, 2014: 7}).
    Output: DataFrame indexed by tract: fit_ems (int), fit_resident_years (float), rate_per_resident (incidents per
            resident-year), naive_count (incidents per year), e.g. ("12001000200", 1500, 12000.0, 0.125, 500.0).
    """
    years = list(months_used)
    counts = count_by_tract_year(fit_incidents, tract_ids, years)
    exposure = population[population["year"].isin(years)].copy()
    exposure["resident_years"] = exposure["population"] * exposure["year"].map(months_used) / MONTHS_PER_YEAR
    fit = counts.merge(exposure, on=["tract", "year"]).groupby("tract").agg(
        fit_ems=("ems", "sum"), fit_resident_years=("resident_years", "sum"))
    fit["rate_per_resident"] = fit["fit_ems"] / fit["fit_resident_years"]
    fit["naive_count"] = fit["fit_ems"] / (sum(months_used.values()) / MONTHS_PER_YEAR)
    return fit


def hindcast_metrics(predicted: np.ndarray, observed: np.ndarray) -> dict:
    """Error of the total, mean absolute error over tracts and allocation error of one prediction.

    Used by Part 1, step 2, for each method and year, and inside the bootstrap.
    Input: predicted, observed (arrays of n tract counts, same order), e.g. [10.2, 55.0], [12, 50].
    Output: dict total_error_percent ((sum pred - sum obs) / sum obs x 100), mean_absolute_error (incidents per tract),
            allocation_error (0.5 x sum |pred share - obs share|, 0-1).
    """
    return {"total_error_percent": (predicted.sum() - observed.sum()) / observed.sum() * PERCENT,
            "mean_absolute_error": np.abs(predicted - observed).mean(),
            "allocation_error": 0.5 * np.abs(predicted / predicted.sum() - observed / observed.sum()).sum()}


def score_hindcast(per_tract: pd.DataFrame) -> pd.DataFrame:
    """Metrics of the three methods per year with a bootstrap of tracts (seeded, same resamples for every variant).

    Used by medical_hindcast once per fit variant.
    Input: per_tract (one row per kept tract and year with columns year, tract, observed and one column per method).
    Output: DataFrame, one row per method, year and metric: method, year, metric, value, ci_low, ci_high, n_tracts;
            metric is total_error_percent, mean_absolute_error, allocation_error or mae_minus_naive (method MAE minus
            naive MAE; its interval comes from the paired bootstrap).
    """
    methods = [METHOD_RATE, METHOD_NAIVE, METHOD_RATE_TREND]
    random_generator = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for year in [PANDEMIC_YEAR] + PREDICT_YEARS:
        year_rows = per_tract[per_tract["year"] == year].sort_values("tract")
        observed = year_rows["observed"].to_numpy(dtype=float)
        predictions = {method: year_rows[method].to_numpy(dtype=float) for method in methods}
        resamples = random_generator.integers(0, len(observed), size=(BOOTSTRAP_RESAMPLES, len(observed)))
        boot = {method: pd.DataFrame([hindcast_metrics(predictions[method][index], observed[index])
                                      for index in resamples]) for method in methods}
        naive_point = hindcast_metrics(predictions[METHOD_NAIVE], observed)
        for method in methods:
            point = hindcast_metrics(predictions[method], observed)
            for metric, value in point.items():
                low, high = percentile_interval(boot[method][metric].to_numpy())
                rows.append({"method": method, "year": year, "metric": metric, "value": value,
                             "ci_low": low, "ci_high": high, "n_tracts": len(observed)})
            if method != METHOD_NAIVE:
                difference = boot[method]["mean_absolute_error"] - boot[METHOD_NAIVE]["mean_absolute_error"]
                low, high = percentile_interval(difference.to_numpy())
                rows.append({"method": method, "year": year, "metric": "mae_minus_naive",
                             "value": point["mean_absolute_error"] - naive_point["mean_absolute_error"],
                             "ci_low": low, "ci_high": high, "n_tracts": len(observed)})
    metrics = pd.DataFrame(rows)
    is_difference = metrics["metric"] == "mae_minus_naive"
    metrics["beats_naive"] = pd.Series(pd.NA, index=metrics.index, dtype="boolean")
    metrics.loc[is_difference, "beats_naive"] = metrics.loc[is_difference, "ci_high"] < 0
    return metrics


def medical_hindcast(gfr: gpd.GeoDataFrame, trend_short: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tract hindcast of EMS incidents: fit 2012-2014, predict 2019-2022, three methods, bootstrap of tracts.

    Used by Part 1, step 2; writes medical_hindcast.csv. Two fit variants: FIT_AS_DESIGNED (all months of 2012-2014)
    and FIT_WITHOUT_PLACEHOLDER (the months of placeholder_months left out; rate and naive count scaled to the months
    used). The tract set is the same for both (filters on the as-designed fit counts).
    Input: gfr (read_gfr_responses), trend_short (log_linear_trend dict for 2012-2018).
    Output: (metrics, per_tract, notes).
            metrics: score_hindcast rows plus fit_variant (str).
            per_tract: one row per fit variant, kept tract and year: fit_variant, tract, year, population, observed and
            the three predictions (incidents).
            notes: tract counts, shares of incidents kept, the placeholder months.
    """
    tracts, population_notes = tract_populations()
    show("tract populations", tracts.drop(columns="geometry"))
    all_years = FIT_YEARS + [PANDEMIC_YEAR] + PREDICT_YEARS
    incidents, count_notes = assign_ems_tracts(gfr, tracts, all_years)
    population = tract_population_by_year(tracts, all_years)
    flagged = placeholder_months(gfr)
    show("placeholder months (one point holds most incidents)", flagged)
    excluded_months = set(flagged.loc[flagged["month"].dt.year.isin(FIT_YEARS), "month"])
    observed = count_by_tract_year(incidents, tracts["tract"], [PANDEMIC_YEAR] + PREDICT_YEARS)
    observed = observed.merge(population, on=["tract", "year"]).rename(columns={"ems": "observed"})
    fit_incidents = incidents[incidents["year"].isin(FIT_YEARS)]
    variants = {FIT_AS_DESIGNED: fit_tract_rates(fit_incidents, population, tracts["tract"],
                                                 {year: MONTHS_PER_YEAR for year in FIT_YEARS}),
                FIT_WITHOUT_PLACEHOLDER: fit_tract_rates(
                    fit_incidents[~fit_incidents["month"].isin(excluded_months)], population, tracts["tract"],
                    {year: MONTHS_PER_YEAR - sum(month.year == year for month in excluded_months)
                     for year in FIT_YEARS})}
    designed = variants[FIT_AS_DESIGNED].join(tracts.set_index("tract")["population_2010"])
    kept = designed[(designed["population_2010"] >= MIN_TRACT_POPULATION_2010)
                    & (designed["fit_ems"] >= MIN_TRACT_FIT_INCIDENTS)].index
    fit_midpoint = float(np.mean(FIT_YEARS))
    trend_factor_per_year = 1 + trend_short["percent_per_year"] / PERCENT
    metric_tables, tract_tables = [], []
    for variant, fit in variants.items():
        per_tract = observed[observed["tract"].isin(kept)].merge(fit[["rate_per_resident", "naive_count"]],
                                                                 left_on="tract", right_index=True)
        per_tract[METHOD_RATE] = per_tract["rate_per_resident"] * per_tract["population"]
        per_tract[METHOD_NAIVE] = per_tract["naive_count"]
        per_tract[METHOD_RATE_TREND] = (per_tract[METHOD_RATE]
                                        * trend_factor_per_year ** (per_tract["year"] - fit_midpoint))
        per_tract.insert(0, "fit_variant", variant)
        tract_tables.append(per_tract.drop(columns=["rate_per_resident", "naive_count"]))
        metric_tables.append(score_hindcast(per_tract).assign(fit_variant=variant))
    metrics = pd.concat(metric_tables, ignore_index=True)
    metrics = metrics[["fit_variant"] + [column for column in metrics.columns if column != "fit_variant"]]
    notes = {**population_notes, **count_notes, "tracts_total": len(tracts), "tracts_kept": len(kept),
             "fit_incidents_all_tracts": int(designed["fit_ems"].sum()),
             "fit_incidents_kept": int(designed.loc[kept, "fit_ems"].sum()),
             "placeholder_months_in_fit": sorted(str(month) for month in excluded_months)}
    notes["share_fit_incidents_kept"] = notes["fit_incidents_kept"] / notes["fit_incidents_all_tracts"]
    for year in [PANDEMIC_YEAR] + PREDICT_YEARS:
        year_rows = observed[observed["year"] == year]
        notes[f"share_incidents_kept_{year}"] = (year_rows.loc[year_rows["tract"].isin(kept), "observed"].sum()
                                                 / year_rows["observed"].sum())
    print(f"  hindcast notes: {notes}")
    return metrics, pd.concat(tract_tables, ignore_index=True), notes


def run_part1() -> dict:
    """Part 1 end to end: EMS series, trend, tract hindcast; writes medical_rate_trend.csv and medical_hindcast.csv.

    Used by main() and the notebook.
    Input: none (reads the raw files named in the constants).
    Output: dict with "gfr" (GeoDataFrame of read_gfr_responses), "trend_table", "trends", "hindcast",
            "hindcast_per_tract", "hindcast_notes".
    """
    gfr = read_gfr_responses()
    gfr["inside_city"] = flag_inside_city_limits(gfr)
    city_population = read_city_population()
    show("city population", city_population)
    trend_table, trends = medical_rate_trend(gfr, city_population)
    write_output(trend_table, "medical_rate_trend.csv")
    hindcast, per_tract, notes = medical_hindcast(gfr, trends[f"{TREND_FIRST_YEAR}-{TREND_SHORT_LAST_YEAR}"])
    write_output(hindcast, "medical_hindcast.csv")
    return {"gfr": gfr, "trend_table": trend_table, "trends": trends, "hindcast": hindcast,
            "hindcast_per_tract": per_tract, "hindcast_notes": notes}


# =============================================================================================
# Part 2. Time profile and day-to-day variation (fiscal year 2025, both agencies)
# =============================================================================================
def read_fy2025_records() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the FY2025 unit responses and derive one row per incident.

    Used by Parts 2, 3 and 4.
    Input: UNIT_RESPONSES_PARQUET (105,484 rows, one per unit sent; incident_id, call_received_at, protocol,
           jurisdiction, dispatched_at, arrived_at, cleared_at, ...).
    Output: (unit_rows, incidents).
            unit_rows: the file as read, 105,484 rows.
            incidents: one row per incident_id (its first row by call_received_at), 55,038 rows, plus is_medical (bool,
            protocol starts with "E"), date (Timestamp at midnight), month (Period), hour (0-23), hour_of_week (0-167,
            Monday 0 h = 0), period ("fitting months" Oct-Mar / "check months" Apr-Sep), side ("GFR" / "outside GFR").
    """
    unit_rows = pd.read_parquet(UNIT_RESPONSES_PARQUET)
    show("read FY2025 unit responses", unit_rows)
    incidents = unit_rows.sort_values(["call_received_at", "incident_id"]).drop_duplicates("incident_id").copy()
    received = incidents["call_received_at"]
    incidents["is_medical"] = incidents["protocol"].fillna("").str.startswith(MEDICAL_PROTOCOL_PREFIX)
    incidents["date"] = received.dt.normalize()
    incidents["month"] = received.dt.to_period("M")
    incidents["hour"] = received.dt.hour
    incidents["hour_of_week"] = received.dt.dayofweek * HOURS_PER_DAY + received.dt.hour
    incidents["period"] = np.where(received < CHECK_PERIOD_START, FITTING_MONTHS_LABEL, CHECK_MONTHS_LABEL)
    incidents["side"] = np.where(incidents["jurisdiction"] == GFR_LABEL, GFR_LABEL, REST_LABEL)
    print(f"  incidents: {len(incidents)}, medical: {incidents['is_medical'].sum()}, "
          f"jurisdiction values: {incidents['jurisdiction'].value_counts().to_dict()}")
    return unit_rows, incidents.reset_index(drop=True)


def total_variation_distance(shares_a: np.ndarray, shares_b: np.ndarray) -> float:
    """Total variation distance 0.5 x sum |a - b| between two share vectors.

    Used by Part 2, step 1.
    Input: shares_a, shares_b (arrays of 168 shares summing to 1).
    Output: float in 0-1, e.g. 0.06 (6% of incidents would have to move to another hour).
    """
    return 0.5 * float(np.abs(shares_a - shares_b).sum())


def hour_of_week_shares(hours_of_week: pd.Series) -> np.ndarray:
    """Share of incidents in each of the 168 hours of the week.

    Used by Part 2, step 1, for fitted and observed profiles.
    Input: hours_of_week (Series of ints 0-167, one per incident).
    Output: array of 168 shares summing to 1, index = hour of week.
    """
    counts = np.bincount(hours_of_week.to_numpy(dtype=int), minlength=HOURS_PER_WEEK).astype(float)
    return counts / counts.sum()


def fitted_profiles(fit_counts: np.ndarray) -> dict:
    """The three candidate profiles fitted on hour-of-week counts.

    Used by call_profile_checks on the real fit months and inside the no-change simulation.
    Input: fit_counts (array of 168 incident counts, index = hour of week = day x 24 + hour).
    Output: dict profile name -> array of 168 shares: "flat" (1/168), "hour of day only" (hour-of-day share / 7 on
            every day), "hour of week" (the 168 fitted shares).
    """
    hour_of_day = fit_counts.reshape(DAYS_PER_WEEK, HOURS_PER_DAY).sum(axis=0)
    return {"flat": np.full(HOURS_PER_WEEK, 1 / HOURS_PER_WEEK),
            "hour of day only": np.tile(hour_of_day / hour_of_day.sum() / DAYS_PER_WEEK, DAYS_PER_WEEK),
            "hour of week": fit_counts / fit_counts.sum()}


def call_profile_checks(incidents: pd.DataFrame) -> pd.DataFrame:
    """Medical incidents: hour-of-week profile fitted on October-March, compared with April-September.

    Used by Part 2, step 1; writes call_profile_checks.csv. Profiles: flat, hour of day only, hour of week
    (fitted_profiles). Noise floor as designed: distance between the April-September days split by alternating dates.
    Added reference: the distance each profile would show if nothing changed between the half-years, simulated by
    drawing fit and check samples of the real sizes from the pooled hour-of-week shares (seeded); an observed
    distance inside that range is explained by sampling noise plus the profile's own simplification.
    Input: incidents (read_fy2025_records).
    Output: DataFrame, one row per profile, a difference row and a noise-floor row: profile, tvd, no_change_mean,
            no_change_low, no_change_high, n_fit_incidents, n_check_incidents, n_check_days, note,
            e.g. ("hour of week", 0.056, 0.053, 0.048, 0.059, 18410, 19178, 183, ...).
    """
    medical = incidents[incidents["is_medical"]]
    fit = medical[medical["period"] == FITTING_MONTHS_LABEL]
    check = medical[medical["period"] == CHECK_MONTHS_LABEL]
    fit_counts = np.bincount(fit["hour_of_week"].to_numpy(dtype=int), minlength=HOURS_PER_WEEK).astype(float)
    check_counts = np.bincount(check["hour_of_week"].to_numpy(dtype=int), minlength=HOURS_PER_WEEK).astype(float)
    observed = check_counts / check_counts.sum()
    profiles = fitted_profiles(fit_counts)
    pooled = (fit_counts + check_counts) / (fit_counts.sum() + check_counts.sum())
    random_generator = np.random.default_rng(BOOTSTRAP_SEED)
    simulated = {name: [] for name in profiles}
    for _ in range(BOOTSTRAP_RESAMPLES):
        simulated_fit = random_generator.multinomial(len(fit), pooled).astype(float)
        simulated_check = random_generator.multinomial(len(check), pooled).astype(float)
        for name, profile in fitted_profiles(simulated_fit).items():
            simulated[name].append(total_variation_distance(profile, simulated_check / simulated_check.sum()))
    simulated["hour of week minus hour of day only"] = (np.array(simulated["hour of week"])
                                                        - np.array(simulated["hour of day only"]))
    rows = []
    for name, profile in profiles.items():
        rows.append({"profile": name, "tvd": total_variation_distance(profile, observed),
                     "note": "distance to observed April-September shares"})
    rows.append({"profile": "hour of week minus hour of day only", "tvd": rows[2]["tvd"] - rows[1]["tvd"],
                 "note": "below 0 = hour of week closer to April-September"})
    for row in rows:
        values = np.array(simulated[row["profile"]])
        row["no_change_mean"] = values.mean()
        row["no_change_low"], row["no_change_high"] = percentile_interval(values)
    check_days = np.sort(check["date"].unique())
    even_dates = check["date"].isin(check_days[::2])
    half_a = np.bincount(check.loc[even_dates, "hour_of_week"].to_numpy(dtype=int), minlength=HOURS_PER_WEEK)
    half_b = np.bincount(check.loc[~even_dates, "hour_of_week"].to_numpy(dtype=int), minlength=HOURS_PER_WEEK)
    rows.append({"profile": "noise floor: alternating-day halves of April-September",
                 "tvd": total_variation_distance(half_a / half_a.sum(), half_b / half_b.sum()),
                 "note": f"halves of {half_a.sum()} and {half_b.sum()} incidents; each half has about half the "
                         "incidents of the check set, so this floor is higher than the noise of a fitted profile "
                         "against the full check set (see no_change columns)"})
    table = pd.DataFrame(rows)
    table["n_fit_incidents"] = len(fit)
    table["n_check_incidents"] = len(check)
    table["n_check_days"] = len(check_days)
    return table[["profile", "tvd", "no_change_mean", "no_change_low", "no_change_high", "n_fit_incidents",
                  "n_check_incidents", "n_check_days", "note"]]


def daily_dispersion_and_peak(selected: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """Busiest-to-quietest hour ratio of hourly means and variance-to-mean ratio of daily counts for one slice.

    Used by Part 2, step 2, for every call set and slice.
    Input: selected (incidents of one slice with date and hour), days (every calendar day of the slice, zero days kept).
    Output: dict days, incidents, mean_per_day, peak_hour, quiet_hour, peak_to_trough_ratio, daily_variance_to_mean,
            e.g. {"days": 365, "incidents": 30000, "mean_per_day": 82.2, "peak_to_trough_ratio": 3.4, ...}.
    """
    daily = selected.groupby("date").size().reindex(days, fill_value=0)
    hourly_mean = selected.groupby("hour").size().reindex(range(HOURS_PER_DAY), fill_value=0) / len(days)
    return {"days": len(days), "incidents": len(selected), "mean_per_day": daily.mean(),
            "peak_hour": int(hourly_mean.idxmax()), "quiet_hour": int(hourly_mean.idxmin()),
            "peak_to_trough_ratio": hourly_mean.max() / hourly_mean.min(),
            "daily_variance_to_mean": daily.var(ddof=1) / daily.mean()}


def demand_ranges(incidents: pd.DataFrame) -> pd.DataFrame:
    """Peak-to-trough ratio and daily dispersion for medical and all incidents, by year, month, half-year and side.

    Used by Part 2, step 2 (rows of parameter_ranges_fy2025.csv).
    Input: incidents (read_fy2025_records).
    Output: long DataFrame, two rows (one per parameter) per call set and slice: parameter, scope, slice_type, slice,
            value, ci_low, ci_high, n, unit, note.
    """
    all_days = pd.date_range(STUDY_PERIOD_START, STUDY_PERIOD_END - pd.Timedelta(days=1), freq="D")
    slices = [("year", "FY2025", incidents.index, all_days)]
    for month, part in incidents.groupby("month"):
        slices.append(("month", str(month), part.index, all_days[all_days.to_period("M") == month]))
    for period, part in incidents.groupby("period"):
        period_days = all_days[(all_days < CHECK_PERIOD_START) == (period == FITTING_MONTHS_LABEL)]
        slices.append(("half-year", period, part.index, period_days))
    for side, part in incidents.groupby("side"):
        slices.append(("side", side, part.index, all_days))
    rows = []
    for scope, mask in [("medical incidents", incidents["is_medical"]), ("all incidents", incidents["is_medical"] | True)]:
        for slice_type, slice_name, index, days in slices:
            selected = incidents.loc[index][mask.loc[index]]
            result = daily_dispersion_and_peak(selected, days)
            note = (f"{result['incidents']} incidents over {result['days']} days, {result['mean_per_day']:.1f} a day; "
                    f"peak hour {result['peak_hour']}, quiet hour {result['quiet_hour']}")
            rows.append({"parameter": "peak_to_trough_hour_ratio", "scope": scope, "slice_type": slice_type,
                         "slice": slice_name, "value": result["peak_to_trough_ratio"], "n": result["incidents"],
                         "unit": "ratio of hourly means", "note": note})
            rows.append({"parameter": "daily_variance_to_mean", "scope": scope, "slice_type": slice_type,
                         "slice": slice_name, "value": result["daily_variance_to_mean"], "n": result["days"],
                         "unit": "variance / mean of daily counts", "note": note})
    return pd.DataFrame(rows)


def read_assembly_per_fire() -> pd.DataFrame:
    """Read the W2 table of FY2025 structure fires.

    Used by Part 2, steps 3-4, and Part 3.
    Input: ASSEMBLY_PER_FIRE_CSV (385 rows: incident_id, jurisdiction_group, period, line, ...).
    Output: the table as read, one row per structure fire.
    """
    assembly = pd.read_csv(ASSEMBLY_PER_FIRE_CSV)
    show("read assembly per fire", assembly)
    return assembly


def line1_shares(assembly: pd.DataFrame) -> pd.DataFrame:
    """Share of structure fires with line 1 (no unit cancelled) with 95% Wilson intervals.

    Used by Part 2, step 3 (rows of parameter_ranges_fy2025.csv).
    Input: assembly (read_assembly_per_fire).
    Output: long DataFrame, one row per slice (year, two half-years, two jurisdiction groups): parameter, scope,
            slice_type, slice, value (share 0-1), ci_low, ci_high, n (fires), unit, note.
    """
    slices = [("year", "FY2025", assembly)]
    slices += [("half-year", period, part) for period, part in assembly.groupby("period")]
    slices += [("side", group, part) for group, part in assembly.groupby("jurisdiction_group")]
    rows = []
    for slice_type, slice_name, part in slices:
        line1 = int((part["line"] == LINE_ALL_STAYED).sum())
        low, high = proportion_confint(line1, len(part), alpha=1 - CONFIDENCE_LEVEL, method="wilson")
        rows.append({"parameter": "line1_share", "scope": "structure fires", "slice_type": slice_type,
                     "slice": slice_name, "value": line1 / len(part), "ci_low": low, "ci_high": high, "n": len(part),
                     "unit": "share of fires", "note": f"{line1} of {len(part)} fires with no unit cancelled; Wilson"})
    return pd.DataFrame(rows)


def read_suppression_units() -> pd.DataFrame:
    """Read the W1 unit table and keep the suppression units.

    Used by Parts 2-4.
    Input: UNITS_CSV (141 units; category, agency, home_station, possible_same_vehicle_as, ...).
    Output: DataFrame, one row per unit with category == FIRE_SUPPRESSION (35 units: E, Q, L, TR, TW).
    """
    units = pd.read_csv(UNITS_CSV)
    show("read units", units)
    print(f"  unit categories: {units['category'].value_counts().to_dict()}")
    return units[units["category"] == FIRE_SUPPRESSION].reset_index(drop=True)


def scene_times(assembly: pd.DataFrame, unit_rows: pd.DataFrame, suppression_ids: set) -> pd.DataFrame:
    """Minutes from arrival to available again (cleared_at) at structure fires, quartiles by line and period.

    Used by Part 2, step 4 (rows of parameter_ranges_fy2025.csv). Units without an arrival, or with a missing or
    negative scene time, are left out and counted in the note.
    Input: assembly (read_assembly_per_fire), unit_rows (read_fy2025_records), suppression_ids (unit ids).
    Output: long DataFrame, one row per unit scope ("first-arriving suppression unit" / "all units"), line (1, 2),
            slice (year, two half-years) and quantile: parameter (scene_minutes_p25 / _median / _p75), scope,
            slice_type, slice, value (minutes), n (units), unit, note.
    """
    rows_at_fires = unit_rows.merge(assembly[["incident_id", "line", "period"]], on="incident_id")
    scene = rows_at_fires.dropna(subset=["arrived_at"]).copy()
    scene["scene_minutes"] = (scene["cleared_at"] - scene["arrived_at"]).dt.total_seconds() / SECONDS_PER_MINUTE
    invalid = scene["scene_minutes"].isna() | (scene["scene_minutes"] < 0)
    print(f"  unit rows at structure fires: {len(rows_at_fires)}, arrived: {len(scene)}, "
          f"missing or negative scene time: {int(invalid.sum())}")
    scene = scene[~invalid]
    suppression = scene[scene["unit_id"].isin(suppression_ids)]
    first_suppression = suppression.sort_values("arrived_at").drop_duplicates("incident_id")
    scopes = {"first-arriving suppression unit": first_suppression, "all units": scene}
    quantile_names = {0.25: "scene_minutes_p25", 0.5: "scene_minutes_median", 0.75: "scene_minutes_p75"}
    rows = []
    for scope, table in scopes.items():
        for line, line_rows in table.groupby("line"):
            slices = [("year", "FY2025", line_rows)] + [("half-year", period, part)
                                                         for period, part in line_rows.groupby("period")]
            for slice_type, slice_name, part in slices:
                for quantile in SCENE_QUANTILES:
                    rows.append({"parameter": quantile_names[quantile], "scope": f"{scope}, line {line}",
                                 "slice_type": slice_type, "slice": slice_name,
                                 "value": part["scene_minutes"].quantile(quantile), "n": len(part),
                                 "unit": "minutes, arrived_at to cleared_at",
                                 "note": f"{part['incident_id'].nunique()} fires; cleared_at = available again"})
    return pd.DataFrame(rows)


def run_part2() -> dict:
    """Part 2 end to end; writes call_profile_checks.csv and parameter_ranges_fy2025.csv.

    Used by main() and the notebook.
    Input: none.
    Output: dict with "unit_rows", "incidents", "assembly", "suppression_units", "profile_checks", "ranges".
    """
    unit_rows, incidents = read_fy2025_records()
    show("FY2025 incidents", incidents[["incident_id", "call_received_at", "protocol", "is_medical", "hour_of_week",
                                        "period", "side"]])
    profile_checks = call_profile_checks(incidents)
    write_output(profile_checks, "call_profile_checks.csv")
    assembly = read_assembly_per_fire()
    suppression_units = read_suppression_units()
    ranges = pd.concat([demand_ranges(incidents), line1_shares(assembly),
                        scene_times(assembly, unit_rows, set(suppression_units["unit_id"]))], ignore_index=True)
    write_output(ranges, "parameter_ranges_fy2025.csv")
    return {"unit_rows": unit_rows, "incidents": incidents, "assembly": assembly,
            "suppression_units": suppression_units, "profile_checks": profile_checks, "ranges": ranges}


# =============================================================================================
# Part 3. Calls that are neither medical nor structure fires
# =============================================================================================
def protocol_family_names() -> dict:
    """Name of every protocol family ("F52" -> "Alarms") from the "Fnn - Name" rows of call_codes.csv.

    Used by Part 3 to label the families inside each call group.
    Input: CALL_CODES_CSV (642 codes; family header rows look like code "F52 - Alarms").
    Output: dict family -> name, e.g. {"F52": "Alarms", "F67": "Outside Fire", "F82": "Brush Fire (problem text)"};
            families missing from call_codes.csv take the names in FAMILIES_NOT_IN_CALL_CODES.
    """
    call_codes = pd.read_csv(CALL_CODES_CSV)
    show("read call codes", call_codes)
    headers = call_codes["code"].str.extract(r"^(?P<family>F\d{2}) - (?P<name>.+)$").dropna()
    return {**FAMILIES_NOT_IN_CALL_CODES, **dict(zip(headers["family"], headers["name"].str.strip()))}


def assign_call_groups(incidents: pd.DataFrame, structure_fire_ids: set) -> pd.DataFrame:
    """Give every FY2025 incident a call group and a protocol family.

    Used by Part 3.
    Input: incidents (read_fy2025_records), structure_fire_ids (the 385 incident ids of assembly_per_fire.csv).
    Output: incidents with family (first three protocol characters, e.g. "F52", or "none") and call_group (one of
            GROUP_ORDER). Order of rules: structure fire, medical (protocol E...), no protocol, FAMILY_GROUPS, other.
    """
    grouped = incidents.copy()
    grouped["family"] = grouped["protocol"].fillna("none").str[:3]
    grouped["call_group"] = grouped["family"].map(FAMILY_GROUPS).fillna(GROUP_OTHER_FIRE_CODES)
    grouped.loc[grouped["protocol"].isna(), "call_group"] = GROUP_NO_PROTOCOL
    grouped.loc[grouped["is_medical"], "call_group"] = GROUP_MEDICAL
    grouped.loc[grouped["incident_id"].isin(structure_fire_ids), "call_group"] = GROUP_STRUCTURE_FIRE
    return grouped


def suppression_fleet_hours(suppression_ids: set) -> float:
    """Hours the suppression fleet was in service in FY2025, from the W2 service windows.

    Used by Part 3 as the denominator of the share of fleet hours committed.
    Input: FIT_DAYS_IN_SERVICE_CSV (request_pool, unit_id, days_allowed, hour_from_median, hour_to_median; a unit
           repeats once per request pool with the same window), suppression_ids.
    Output: float unit-hours, sum over suppression units of days_allowed x (hour_to_median - hour_from_median),
            e.g. 260000.0.
    """
    service = pd.read_csv(FIT_DAYS_IN_SERVICE_CSV)
    show("read days in service", service)
    service = service[service["unit_id"].isin(suppression_ids)].drop_duplicates("unit_id")   # one row per request pool
    print(f"  suppression units with a service window: {len(service)} of {len(suppression_ids)}")
    return float((service["days_allowed"] * (service["hour_to_median"] - service["hour_from_median"])).sum())


def call_groups_table(incidents: pd.DataFrame, unit_rows: pd.DataFrame, assembly: pd.DataFrame,
                      suppression_ids: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    """FY2025 incidents, rate per 1,000 residents, suppression responses and committed hours by call group.

    Used by Part 3; writes call_groups_fy2025.csv. Committed time of a suppression unit = dispatched_at to cleared_at
    (available again); rows with a missing or negative time are left out of the hours and counted in the note.
    Input: incidents and unit_rows (read_fy2025_records), assembly (read_assembly_per_fire), suppression_ids.
    Output: (table, grouped). table has one row per call group in GROUP_ORDER plus a total row: call_group, families,
            incidents, incidents_per_1000_residents, suppression_responses, suppression_hours_committed,
            share_of_fleet_hours, share_of_committed_hours. grouped is incidents with call_group and family.
    """
    grouped = assign_call_groups(incidents, set(assembly["incident_id"]))
    family_names = protocol_family_names()
    suppression = unit_rows[unit_rows["unit_id"].isin(suppression_ids)].merge(
        grouped[["incident_id", "call_group"]], on="incident_id")
    hours = (suppression["cleared_at"] - suppression["dispatched_at"]).dt.total_seconds() / SECONDS_PER_HOUR
    invalid = hours.isna() | (hours < 0)
    print(f"  suppression unit rows: {len(suppression)}, missing or negative committed time: {int(invalid.sum())}")
    suppression["committed_hours"] = hours.where(~invalid, 0.0)
    fleet_hours = suppression_fleet_hours(suppression_ids)
    rows = []
    for group in GROUP_ORDER:
        members = grouped[grouped["call_group"] == group]
        group_rows = suppression[suppression["call_group"] == group]
        families = members["family"].value_counts()
        if group in (GROUP_MEDICAL, GROUP_NO_PROTOCOL):
            family_text = "E protocols" if group == GROUP_MEDICAL else "no protocol (transfers, details, tests)"
        else:
            family_text = "; ".join(f"{family} {family_names.get(family, '')} ({count})".replace("  ", " ")
                                    for family, count in families.items())
        rows.append({"call_group": group, "families": family_text, "incidents": len(members),
                     "suppression_responses": len(group_rows),
                     "suppression_hours_committed": group_rows["committed_hours"].sum()})
    table = pd.DataFrame(rows)
    total = table[["incidents", "suppression_responses", "suppression_hours_committed"]].sum()
    table = pd.concat([table, pd.DataFrame([{"call_group": "total", "families": "all", **total.to_dict()}])],
                      ignore_index=True)
    table[["incidents", "suppression_responses"]] = table[["incidents", "suppression_responses"]].astype(int)
    table["incidents_per_1000_residents"] = table["incidents"] / COUNTY_RESIDENTS_2025 * PER_THOUSAND
    table["share_of_fleet_hours"] = table["suppression_hours_committed"] / fleet_hours
    table["share_of_committed_hours"] = table["suppression_hours_committed"] / total["suppression_hours_committed"]
    table["note"] = (f"fleet hours {fleet_hours:.0f} = sum of days_allowed x service hours of "
                     f"{len(suppression_ids)} suppression units (fit_days_in_service.csv); residents "
                     f"{COUNTY_RESIDENTS_2025}; {int(invalid.sum())} unit rows without a valid committed time")
    columns = ["call_group", "incidents", "incidents_per_1000_residents", "suppression_responses",
               "suppression_hours_committed", "share_of_fleet_hours", "share_of_committed_hours", "families", "note"]
    return table[columns], grouped


def run_part3(part2: dict) -> dict:
    """Part 3 end to end; writes call_groups_fy2025.csv.

    Used by main() and the notebook.
    Input: part2 (output of run_part2: unit_rows, incidents, assembly, suppression_units).
    Output: dict with "call_groups" (table) and "grouped_incidents".
    """
    table, grouped = call_groups_table(part2["incidents"], part2["unit_rows"], part2["assembly"],
                                       set(part2["suppression_units"]["unit_id"]))
    write_output(table, "call_groups_fy2025.csv")
    return {"call_groups": table, "grouped_incidents": grouped}


# =============================================================================================
# Part 4. Changes of stations and vehicles in the record (a list, no simulation)
# =============================================================================================
EVENT_COLUMNS = ["record_source", "unit_id", "event_type", "start", "end", "length", "length_unit", "responses",
                 "responses_per_day", "centroid_lon", "centroid_lat", "detail", "interpretation"]   # [DESIGN]


def response_gaps(response_days: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Runs of GAP_MIN_DAYS or more consecutive days without a response between a unit's first and last response day.

    Used by fy2025_unit_events.
    Input: response_days (sorted unique Timestamps at midnight, e.g. 2024-10-01, 2024-10-02, 2024-10-15).
    Output: list of (first empty day, last empty day, empty days), e.g. [(2024-10-03, 2024-10-14, 12)].
    """
    gaps = []
    for previous_day, next_day in zip(response_days[:-1], response_days[1:]):
        empty_days = (next_day - previous_day).days - 1
        if empty_days >= GAP_MIN_DAYS:
            gaps.append((previous_day + pd.Timedelta(days=1), next_day - pd.Timedelta(days=1), empty_days))
    return gaps


def fy2025_unit_events(unit_rows: pd.DataFrame, suppression_units: pd.DataFrame) -> pd.DataFrame:
    """FY2025 suppression units: summary, appearance or disappearance inside the year, and long gaps.

    Used by Part 4. A response = one row of unit_responses (its dispatched_at day).
    Input: unit_rows (read_fy2025_records), suppression_units (read_suppression_units).
    Output: DataFrame with EVENT_COLUMNS; event_type is unit_summary (one per unit: first and last response day,
            days with a response, responses, responses per day between first and last day), appears_inside_year,
            disappears_inside_year, or response_gap (only for units with >= GAP_MIN_RESPONSES_PER_DAY a day).
    """
    rows = []
    year_last_day = STUDY_PERIOD_END - pd.Timedelta(days=1)
    for unit_id in suppression_units["unit_id"]:
        unit_days = unit_rows.loc[unit_rows["unit_id"] == unit_id, "dispatched_at"].dt.normalize()
        response_days = pd.Series(np.sort(unit_days.unique()))
        first_day, last_day = response_days.iloc[0], response_days.iloc[-1]
        span_days = (last_day - first_day).days + 1
        per_day = len(unit_days) / span_days
        base = {"record_source": "FY2025 unit_responses", "unit_id": unit_id, "responses": len(unit_days),
                "responses_per_day": per_day}
        rows.append({**base, "event_type": "unit_summary", "start": first_day.date(), "end": last_day.date(),
                     "length": len(response_days), "length_unit": "days with a response",
                     "detail": f"{span_days} days from first to last response"})
        if (first_day - STUDY_PERIOD_START).days > EDGE_TOLERANCE_DAYS:
            rows.append({**base, "event_type": "appears_inside_year", "start": first_day.date(),
                         "length": (first_day - STUDY_PERIOD_START).days, "length_unit": "days after 1 Oct 2024",
                         "detail": "first response more than the edge tolerance after the year start"})
        if (year_last_day - last_day).days > EDGE_TOLERANCE_DAYS:
            rows.append({**base, "event_type": "disappears_inside_year", "end": last_day.date(),
                         "length": (year_last_day - last_day).days, "length_unit": "days before 30 Sep 2025",
                         "detail": "last response more than the edge tolerance before the year end"})
        if per_day >= GAP_MIN_RESPONSES_PER_DAY:
            for gap_start, gap_end, empty_days in response_gaps(response_days):
                rows.append({**base, "event_type": "response_gap", "start": gap_start.date(), "end": gap_end.date(),
                             "length": empty_days, "length_unit": "days without a response",
                             "detail": f"unit averages {per_day:.1f} responses a day otherwise"})
    return pd.DataFrame(rows)


def unit_table_events(suppression_units: pd.DataFrame) -> pd.DataFrame:
    """What units.csv, fit_roster.csv and fit_days_in_service.csv say about service windows and home stations.

    Used by Part 4.
    Input: suppression_units (read_suppression_units), FIT_ROSTER_CSV (period, vehicle, days_seen, hours_limited,
           hour_from, hour_to, ...), FIT_DAYS_IN_SERVICE_CSV.
    Output: DataFrame with EVENT_COLUMNS; event_type is possible_same_vehicle (units.csv), no_home_station
            (units.csv gives none), limited_window_roster (a fit_roster row of a suppression unit) or
            limited_days_or_hours (days_allowed below a full year or a service window shorter than a day).
    """
    rows = []
    for unit in suppression_units.itertuples():
        if pd.notna(unit.possible_same_vehicle_as):
            rows.append({"record_source": "units.csv", "unit_id": unit.unit_id, "event_type": "possible_same_vehicle",
                         "start": unit.first_seen[:10], "end": unit.last_seen[:10],
                         "detail": f"possible_same_vehicle_as: {unit.possible_same_vehicle_as}; home {unit.home_station}",
                         "interpretation": f"{INFERRED} (units.csv): a label swap of one vehicle at the same station"})
        if pd.isna(unit.home_station):
            rows.append({"record_source": "units.csv", "unit_id": unit.unit_id, "event_type": "no_home_station",
                         "detail": f"home position {unit.home_lon:.5f}, {unit.home_lat:.5f} not matched to a station "
                                   f"({unit.home_station_source})"})
    roster = pd.read_csv(FIT_ROSTER_CSV)
    show("read fit roster", roster)
    for item in roster[roster["vehicle"].isin(suppression_units["unit_id"])].itertuples():
        rows.append({"record_source": "fit_roster.csv", "unit_id": item.vehicle, "event_type": "limited_window_roster",
                     "length": item.days_seen, "length_unit": f"days seen of {item.days_between} ({item.period})",
                     "responses": item.dispatches,
                     "detail": f"hours {item.hour_from:.1f}-{item.hour_to:.1f}, hours_limited={item.hours_limited}"})
    service = pd.read_csv(FIT_DAYS_IN_SERVICE_CSV).drop_duplicates("unit_id")
    service = service[service["unit_id"].isin(suppression_units["unit_id"])]
    short = service[(service["days_allowed"] < len(pd.date_range(STUDY_PERIOD_START, STUDY_PERIOD_END,
                                                                  inclusive="left")))
                    | ((service["hour_to_median"] - service["hour_from_median"]) < HOURS_PER_DAY)]
    for item in short.itertuples():
        rows.append({"record_source": "fit_days_in_service.csv", "unit_id": item.unit_id,
                     "event_type": "limited_days_or_hours", "length": item.days_allowed, "length_unit": "days allowed",
                     "detail": f"service hours {item.hour_from_median:.1f}-{item.hour_to_median:.1f} (median)"})
    rows.append({"record_source": "units.csv", "unit_id": "all", "event_type": "home_station_change",
                 "detail": "units.csv holds one home station per unit; no change of home station is recorded"})
    return pd.DataFrame(rows)


def gfr_unit_history(gfr: pd.DataFrame, excluded_months: set) -> pd.DataFrame:
    """GFR 2011-2023: first and last month and yearly responses of every unit id, with start/stop flags.

    Used by Part 4. The GFR file lists one unit per incident, so a unit's absence means it was not the listed unit,
    not that it was out of service.
    Input: gfr (read_gfr_responses: unit, month, year, lon, lat), excluded_months (Periods of placeholder_months;
           left out of the centroids because every location in them is the same placeholder point).
    Output: DataFrame with EVENT_COLUMNS; event_type is unit_summary (one per unit id; responses by year in detail),
            starts_inside_series or stops_inside_series (flagged units, with the centroid of the unit's responses in
            its first FIRST_YEAR_MONTHS months).
    """
    rows = []
    for unit_id, part in gfr.groupby("unit"):
        first_month, last_month = part["month"].min(), part["month"].max()
        by_year = part.groupby("year").size()
        base = {"record_source": "GFR 2011-2023", "unit_id": unit_id, "start": str(first_month),
                "end": str(last_month), "responses": len(part)}
        rows.append({**base, "event_type": "unit_summary", "length": (last_month - first_month).n + 1,
                     "length_unit": "months from first to last",
                     "detail": "responses by year: " + "; ".join(f"{year}: {count}" for year, count in by_year.items())})
        first_year = part[(part["month"] < first_month + FIRST_YEAR_MONTHS) & ~part["month"].isin(excluded_months)]
        flagged = {"starts_inside_series": (first_month - GFR_SERIES_START_MONTH).n > SERIES_EDGE_TOLERANCE_MONTHS,
                   "stops_inside_series": (GFR_SERIES_END_MONTH - last_month).n > SERIES_EDGE_TOLERANCE_MONTHS}
        for event_type, is_flagged in flagged.items():
            if is_flagged:
                rows.append({**base, "event_type": event_type, "centroid_lon": first_year["lon"].mean(),
                             "centroid_lat": first_year["lat"].mean(),
                             "detail": f"centroid of {len(first_year)} responses in its first {FIRST_YEAR_MONTHS} "
                                       f"months (placeholder months left out); series {GFR_SERIES_START_MONTH} to "
                                       f"{GFR_SERIES_END_MONTH}"})
    return pd.DataFrame(rows)


def run_part4(part1: dict, part2: dict) -> dict:
    """Part 4 end to end; writes service_change_events.csv.

    Used by main() and the notebook.
    Input: part1 (run_part1, for the GFR responses), part2 (run_part2, for FY2025 unit rows and suppression units).
    Output: dict with "events" (DataFrame with EVENT_COLUMNS, all sources stacked).
    """
    events = pd.concat([fy2025_unit_events(part2["unit_rows"], part2["suppression_units"]),
                        unit_table_events(part2["suppression_units"]),
                        gfr_unit_history(part1["gfr"], set(placeholder_months(part1["gfr"])["month"]))],
                       ignore_index=True).reindex(columns=EVENT_COLUMNS)
    write_output(events, "service_change_events.csv")
    print(f"  events by source and type:\n{events.groupby(['record_source', 'event_type']).size().to_string()}")
    return {"events": events}


# =============================================================================================
# Validation summary and file list
# =============================================================================================
FILE_ROW_MEANINGS = {   # [DESIGN] what one row of each output is
    "medical_rate_trend.csv": "one calendar year 2012-2022: GFR EMS incidents, city population, rate, change, break flag",
    "medical_hindcast.csv": "one fit variant x method x year x metric of the tract hindcast, with bootstrap interval",
    "call_profile_checks.csv": "one profile (or difference / noise floor): distance to April-September medical shares",
    "parameter_ranges_fy2025.csv": "one parameter x scope x slice (peak ratio, daily dispersion, line-1 share, scene minutes)",
    "call_groups_fy2025.csv": "one call group of FY2025 (plus total): incidents, rate, suppression responses and hours",
    "service_change_events.csv": "one unit summary or one event (appearance, gap, window, label swap, start/stop)",
    "call_rates_validation.csv": "one test x method x metric (headline comparisons of Parts 1 and 2)",
    "call_rates_files.csv": "one output file of call_rates.py",
}


def validation_table(part1: dict, part2: dict) -> pd.DataFrame:
    """The headline comparisons of Parts 1 and 2 in one tidy table (test V3).

    Used by main(); writes call_rates_validation.csv.
    Input: part1 (run_part1), part2 (run_part2).
    Output: DataFrame with columns test_id ("V3"), test_name, unit_level, method, metric, value, ci_low, ci_high, n,
            note; one row per test, method and metric, e.g. ("V3", "tract hindcast 2019, fit as designed", "2020 tract",
            "rate x population", "mae_minus_naive", -1.5, -11.1, 10.8, 37, "...").
    """
    rows = []
    for label, trend in part1["trends"].items():
        rows.append({"test_name": "city EMS rate trend", "unit_level": "city (EMS inside 2026 limits / PEP city)",
                     "method": f"log-linear trend {label}", "metric": "percent_per_year",
                     "value": trend["percent_per_year"], "ci_low": trend["ci_low"], "ci_high": trend["ci_high"],
                     "n": trend["n_years"], "note": "95% t interval of the OLS slope; n = years"})
    for item in part1["hindcast"].itertuples():
        year_label = f"{item.year} (pandemic)" if item.year == PANDEMIC_YEAR else str(item.year)
        fit_label = "fit as designed" if item.fit_variant == FIT_AS_DESIGNED else "fit without placeholder months"
        note = "95% bootstrap of tracts (1,000, seeded); n = tracts"
        if item.metric == "mae_minus_naive":
            note += f"; below 0 = better than naive; beats naive: {bool(item.beats_naive)}"
        rows.append({"test_name": f"tract hindcast {year_label}, {fit_label}", "unit_level": "2020 tract",
                     "method": item.method, "metric": item.metric, "value": item.value, "ci_low": item.ci_low,
                     "ci_high": item.ci_high, "n": item.n_tracts, "note": note})
    for item in part2["profile_checks"].itertuples():
        note = item.note if pd.isna(item.no_change_mean) else (
            f"if nothing changed: mean {item.no_change_mean:.4f}, 95% range {item.no_change_low:.4f}-"
            f"{item.no_change_high:.4f} (simulated)")
        rows.append({"test_name": "medical hour-of-week profile, Oct-Mar fit vs Apr-Sep", "unit_level": "hour of week",
                     "method": item.profile, "metric": "total_variation_distance", "value": item.tvd,
                     "ci_low": np.nan, "ci_high": np.nan, "n": item.n_check_incidents, "note": note})
    year_share = part2["ranges"].query("parameter == 'line1_share' and slice_type == 'year'").iloc[0]
    rows.append({"test_name": "structure fires with no unit cancelled", "unit_level": "fire",
                 "method": "record FY2025", "metric": "line1_share", "value": year_share["value"],
                 "ci_low": year_share["ci_low"], "ci_high": year_share["ci_high"], "n": year_share["n"],
                 "note": "Wilson 95% interval"})
    table = pd.DataFrame(rows)
    table.insert(0, "test_id", "V3")
    return table


def files_table() -> pd.DataFrame:
    """One row per output file with what a row is, its row count and its columns.

    Used by main(); writes call_rates_files.csv (its own row counts itself after writing).
    Input: the CSV files in OUTPUT_DIR named in FILE_ROW_MEANINGS.
    Output: DataFrame file, row_meaning, rows, columns (column names joined by "; ").
    """
    rows = []
    for file_name, meaning in FILE_ROW_MEANINGS.items():
        path = OUTPUT_DIR / file_name
        if path.exists():
            table = pd.read_csv(path)
            rows.append({"file": file_name, "row_meaning": meaning, "rows": len(table),
                         "columns": "; ".join(table.columns)})
        else:
            rows.append({"file": file_name, "row_meaning": meaning, "rows": len(FILE_ROW_MEANINGS),
                         "columns": "file; row_meaning; rows; columns"})
    return pd.DataFrame(rows)


def run_self_checks() -> None:
    """Small assert checks of the metric and gap helpers on hand-made inputs.

    Used at the top of the notebook and by main().
    Input: none. Output: None; raises AssertionError if a helper is wrong.
    """
    assert np.isclose(total_variation_distance(np.array([0.5, 0.5]), np.array([1.0, 0.0])), 0.5)
    metrics = hindcast_metrics(np.array([10.0, 30.0]), np.array([20.0, 20.0]))
    assert np.isclose(metrics["total_error_percent"], 0) and np.isclose(metrics["mean_absolute_error"], 10)
    assert np.isclose(metrics["allocation_error"], 0.25)
    days = pd.Series(pd.to_datetime(["2024-10-01", "2024-10-02", "2024-10-12", "2024-10-14"]))
    assert response_gaps(days) == [(pd.Timestamp("2024-10-03"), pd.Timestamp("2024-10-11"), 9)]
    population = tract_population_by_year(pd.DataFrame({"tract": ["a"], "population_2010": [100],
                                                        "population_2020": [0]}), [2015, 2022])
    assert population["population"].tolist() == [50.0, 0.0]
    print("self checks passed (distance, hindcast metrics, gaps, population line clipped at zero)")


def main() -> dict:
    """Run Parts 1-4 and write the validation table and the file list.

    Used when this file is run with Python.
    Input: none. Output: dict with the results of every part.
    """
    run_self_checks()
    part1 = run_part1()
    part2 = run_part2()
    part3 = run_part3(part2)
    part4 = run_part4(part1, part2)
    write_output(validation_table(part1, part2), "call_rates_validation.csv")
    write_output(files_table(), "call_rates_files.csv")
    return {"part1": part1, "part2": part2, "part3": part3, "part4": part4}


if __name__ == "__main__":
    main()
