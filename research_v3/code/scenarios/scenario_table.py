"""The scenario table of the generator: one row per scenario, four sets, written as scenario_params.parquet.

Run from research_v3/code with: python -m scenarios.scenario_table

Seven sampled coordinates (five axes): growth_20yr, growth_first_decade_share, the three landing shares (one simplex:
total push s = LANDING_TOTAL_MAX x u1, split uniformly on the triangle: core 1 - sqrt(u2), west sqrt(u2)(1 - u3), edge
sqrt(u2) u3), medical_rate_factor and new_housing_call_rate_ratio. Three frozen micro-parameters are columns too, at
their measured values in every set except the stress rows that move them: dwellings_per_added_resident,
peak_to_trough_ratio, new_housing_fire_rate_ratio. The 2025 present is the same for every scenario (no present
parameter).
Sets:
    train      500 rows (train_001 ... train_500), one Latin hypercube over the five unit coordinates of the axes and the
               two landing coordinates (seeded, random-cd optimised); every coordinate has 100 rows in each fifth
    val        100 rows (val_001 ... val_100), a second hypercube with its own seed; 20 rows in each fifth
    reference    9 rows: the official low, medium and high county series x {trend (no push), core (push 0.50 to
               zone_core), west (push 0.50 to zone_west_corridor)}; other coordinates at their baselines
    stress      12 rows, outside the training ranges on purpose, for the final evaluation only
Every row carries its own random seed (the seed of its sampled calls).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import qmc

from scenarios import landing

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECTIONS_CSV = landing.RAW_DIR / "bebr_alachua_projections_2026.csv"   # [SOURCE] official county projections (BEBR 2026)
SCENARIO_PARAMS_PARQUET = landing.V4_DIR / "scenario_params.parquet"    # [DESIGN] the table every later layer reads

# --- Projections ---------------------------------------------------------------------------------
BASE_YEAR, MIDDLE_YEAR, HORIZON_YEAR = 2025, 2035, 2045                # [DESIGN] present, end of first decade, horizon
ESTIMATE_SERIES = "estimate"                                           # [SOURCE] series label of the 2025 estimate
OFFICIAL_SERIES = {"low": "Low", "med": "Medium", "high": "High"}   # [SOURCE] series name (work plan S3 ids:
                                             # ref_{low,med,high}_...) -> label in the file

# --- Sampled coordinates ---------------------------------------------------------------------------
GROWTH_RANGE = (-0.17, 0.45)                 # [SOURCE] BEBR 2026 low/high band (-4.3%, +32.5%, about 75% coverage)
                                             # widened to 95% by normal quantiles: -17.2% to +45.4%
FIRST_DECADE_SHARE_RANGE = (0.25, 0.75)      # [SOURCE] official series 0.28 / 0.67 / 0.62, historical windows 0.45-0.61
MEDICAL_RATE_RANGE = (0.95, 1.60)            # [SOURCE] GFR medical calls per resident +1.25% a year 2012-2022, 20-year
                                             # upper bound 1.617
NEW_HOUSING_CALL_RATIO_RANGE = (0.38, 1.00)  # [SOURCE] FY2025 new-housing blocks: 0.576 of the county's rate, 95%
                                             # interval 0.381-0.863; up to 1 as new neighbourhoods mature
LANDING_TOTAL_MAX = 0.90                     # [DESIGN] at most 0.90 of an increase is pushed: at least a tenth follows
                                             # the corrected surface
LANDING_COLUMNS = ["landing_core", "landing_west", "landing_edge"]     # [DESIGN] shares pushed to each zone
HYPERCUBE_COORDINATES = ["growth_20yr", "growth_first_decade_share", "landing_u1", "landing_u2", "landing_u3",
                         "medical_rate_factor", "new_housing_call_rate_ratio"]   # [DESIGN] the 7 unit coordinates
RANGES = {"growth_20yr": GROWTH_RANGE, "growth_first_decade_share": FIRST_DECADE_SHARE_RANGE,
          "medical_rate_factor": MEDICAL_RATE_RANGE, "new_housing_call_rate_ratio": NEW_HOUSING_CALL_RATIO_RANGE}   # [DESIGN]

# --- Frozen micro-parameters (moved only in stress rows) --------------------------------------------
DWELLINGS_PER_ADDED_RESIDENT = 0.4797       # [SOURCE] dwellings built 2010-2025 / residents added 2010-2025 = 24,534 /
                                             # 51,149 = 0.47966, fixed at the work plan's four-decimal value
PEAK_TO_TROUGH_RATIO = 3.1126                # [SOURCE] busiest over quietest hour of the FY2025 templates
NEW_HOUSING_FIRE_RATE_RATIO = 0.448           # [SOURCE] work plan D13: the frozen ratio at the plan's three-decimal value
                                             # (measured 0.44811: fire rate of dwellings up to 9 years old over all
                                             # dwellings, building fires 2012-2025, 62 of 1,104 fires; interval 0.346-0.570)
FROZEN = {"dwellings_per_added_resident": DWELLINGS_PER_ADDED_RESIDENT, "peak_to_trough_ratio": PEAK_TO_TROUGH_RATIO,
          "new_housing_fire_rate_ratio": NEW_HOUSING_FIRE_RATE_RATIO}   # [DESIGN]

# --- Baselines of the reference and stress rows ------------------------------------------------------
BASELINE = {"medical_rate_factor": 1.00, "new_housing_call_rate_ratio": 0.576}   # [SOURCE] no medical trend; measured ratio
REFERENCE_PUSH = 0.50                        # [DESIGN] push of the core and west reference rows
REFERENCE_PATTERNS = {"trend": (0.0, 0.0, 0.0), "core": (REFERENCE_PUSH, 0.0, 0.0), "west": (0.0, REFERENCE_PUSH, 0.0)}   # [DESIGN]

# --- Sets ----------------------------------------------------------------------------------------------
SETS = {"train": {"rows": 500, "seed": 2026120601}, "val": {"rows": 100, "seed": 2026120602}}   # [DESIGN] hypercube sizes, seeds
HYPERCUBE_OPTIMIZATION = "random-cd"         # [DESIGN] scipy's centred-discrepancy optimisation of each hypercube
ROW_SEED_MASTER = 2026120603                 # [DESIGN] seed that draws every row's own seed
ROW_SEED_MAX = 2 ** 31 - 1                   # [DESIGN] row seeds are positive 32-bit integers
STRESS_GROWTH_HIGH = 0.60                    # [DESIGN] stress: growth above the training range
STRESS_GROWTH_LOW = -0.25                    # [DESIGN] stress: decline below the training range
STRESS_MEDICAL = 1.80                        # [DESIGN] stress: medical trend above the training range
STRESS_PEAK_TO_TROUGH = 4.2                  # [SOURCE] top of the observed spans of the busiest-over-quietest hour
STRESS_LANDING_WEST = 0.95                   # [DESIGN] stress: west push above the 0.90 cap of the total
STRESS_DWELLINGS_PER_RESIDENT = (0.323, 0.723)   # [SOURCE] the two recorded sub-periods (2010-2019: 0.3230, 2020-2025:
                                             # 0.7233), at the work plan's three-decimal values
STRESS_NEW_HOUSING_FIRE_RATIO = 1.00         # [DESIGN] stress: new dwellings burn like the stock
FIFTHS = 5                                   # [DESIGN] coverage is checked in fifths of each range
VERBOSE = True                               # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Steps
# =============================================================================================
def official_growth(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Growth of each official series: 20-year growth, share reached by 2035 and the county totals of the stage years.

    Input:  none (reads bebr_alachua_projections_2026.csv).
    Output: DataFrame, one row per series (low, med, high), columns growth_series, growth_20yr,
            growth_first_decade_share, population_2025, population_2030, ..., population_2045.

    Example:
        >>> official_growth(verbose=False).set_index("growth_series")["growth_20yr"].round(3).to_dict()
        {'low': -0.043, 'med': 0.141, 'high': 0.325}
    """
    projections = pd.read_csv(PROJECTIONS_CSV)
    landing.show_table("official projections (input)", projections, verbose)
    base = projections.loc[projections["series"] == ESTIMATE_SERIES, "population"].item()
    rows = []
    for name, label in OFFICIAL_SERIES.items():
        series = projections[projections["series"] == label].set_index("year")["population"]
        row = {"growth_series": name, "growth_20yr": series[HORIZON_YEAR] / base - 1,
               "growth_first_decade_share": (series[MIDDLE_YEAR] - base) / (series[HORIZON_YEAR] - base),
               f"population_{BASE_YEAR}": base}
        row.update({f"population_{year}": series[year] for year in series.index if year <= HORIZON_YEAR})
        rows.append(row)
    growth = pd.DataFrame(rows)
    landing.show_table("official growth by series", growth, verbose)
    return growth


def landing_shares(u1: np.ndarray, u2: np.ndarray, u3: np.ndarray, total_max: float = LANDING_TOTAL_MAX) -> np.ndarray:
    """The three landing shares from three uniform coordinates: total push s = total_max x u1, split uniformly on the
    triangle: core 1 - sqrt(u2), west corridor sqrt(u2) (1 - u3), edge sqrt(u2) u3.

    Input:  u1, u2, u3 (n numbers in [0, 1)), total_max (e.g. 0.90).
    Output: ndarray (n x 3) of shares in the order LANDING_COLUMNS; each row sums to total_max x u1.

    Example:
        >>> landing_shares(np.array([1.0]), np.array([0.25]), np.array([0.5]))    # [[0.45, 0.225, 0.225]]
    """
    total = total_max * u1
    root = np.sqrt(u2)
    return np.column_stack([total * (1 - root), total * root * (1 - u3), total * root * u3])


def hypercube_rows(rows: int, seed: int) -> pd.DataFrame:
    """A Latin hypercube over the seven unit coordinates, scaled to the ranges; the landing columns come from their
    coordinates through landing_shares (joint sampling), and the frozen micro-parameters are added at their values.

    Input:  rows (int), seed (int).
    Output: DataFrame, rows x (the four ranged parameters, landing_u1-u3, LANDING_COLUMNS, the FROZEN columns).

    Example:
        >>> hypercube_rows(5, 1)[["growth_20yr", "landing_core"]].shape          # (5, 2)
    """
    unit = qmc.LatinHypercube(d=len(HYPERCUBE_COORDINATES), optimization=HYPERCUBE_OPTIMIZATION, rng=seed).random(rows)
    table = pd.DataFrame(unit, columns=HYPERCUBE_COORDINATES)
    for name, (low, high) in RANGES.items():
        table[name] = low + table[name] * (high - low)
    table[LANDING_COLUMNS] = landing_shares(table["landing_u1"].to_numpy(), table["landing_u2"].to_numpy(),
                                            table["landing_u3"].to_numpy())
    return table.assign(**FROZEN)


def reference_rows(growth: pd.DataFrame) -> pd.DataFrame:
    """The nine reference rows: the three official series x three landing patterns, other coordinates at baseline.

    Input:  growth (from official_growth).
    Output: DataFrame, 9 rows, scenario_id ref_<series>_<pattern> (e.g. ref_high_west), growth_series, the parameters.

    Example:
        >>> reference_rows(growth)["scenario_id"].tolist()[:3]     # ['ref_low_trend', 'ref_low_core', 'ref_low_west']
    """
    rows = []
    for _, series in growth.iterrows():
        for pattern, shares in REFERENCE_PATTERNS.items():
            rows.append({"scenario_id": f"ref_{series['growth_series']}_{pattern}", "growth_series": series["growth_series"],
                         "growth_20yr": series["growth_20yr"], "growth_first_decade_share": series["growth_first_decade_share"],
                         **dict(zip(LANDING_COLUMNS, shares)), **BASELINE, **FROZEN})
    return pd.DataFrame(rows)


def stress_rows(growth: pd.DataFrame) -> pd.DataFrame:
    """The twelve stress rows, each outside the training ranges in one or more parameters (physical bounds kept):
    growth +0.60 with trend and with west push (2), growth -0.25 (1), medical 1.80 under the medium and the high series
    (2), new-housing fire ratio 1.00 with high growth and west push (2), busiest-over-quietest 4.2 (1), west push 0.95
    (1), dwellings per added resident 0.323 and 0.723 (2), and +0.60 growth with medical 1.80 and west push (1).
    Unmoved parameters are those of the medium series with trend, at baseline.

    Input:  growth (from official_growth).
    Output: DataFrame, 12 rows, scenario_id stress_01 ... stress_12, stress_moves (text naming what is moved).

    Example:
        >>> stress_rows(growth)["stress_moves"].tolist()[0]          # 'growth_20yr 0.60, trend'
    """
    official = growth.set_index("growth_series")
    medium, high = official.loc["med"], official.loc["high"]
    trend, west = REFERENCE_PATTERNS["trend"], REFERENCE_PATTERNS["west"]
    base = {"growth_20yr": medium["growth_20yr"], "growth_first_decade_share": medium["growth_first_decade_share"],
            **dict(zip(LANDING_COLUMNS, trend)), **BASELINE, **FROZEN}
    moves = [("growth_20yr 0.60, trend", {"growth_20yr": STRESS_GROWTH_HIGH}),
             ("growth_20yr 0.60, west push 0.50", {"growth_20yr": STRESS_GROWTH_HIGH, **dict(zip(LANDING_COLUMNS, west))}),
             ("growth_20yr -0.25", {"growth_20yr": STRESS_GROWTH_LOW}),
             ("medical_rate_factor 1.80, medium series", {"medical_rate_factor": STRESS_MEDICAL}),
             ("medical_rate_factor 1.80, high series", {"medical_rate_factor": STRESS_MEDICAL, "growth_20yr": high["growth_20yr"],
                                                       "growth_first_decade_share": high["growth_first_decade_share"]}),
             ("new_housing_fire_rate_ratio 1.00, high series, west push 0.50",
              {"new_housing_fire_rate_ratio": STRESS_NEW_HOUSING_FIRE_RATIO, "growth_20yr": high["growth_20yr"],
               "growth_first_decade_share": high["growth_first_decade_share"], **dict(zip(LANDING_COLUMNS, west))}),
             ("new_housing_fire_rate_ratio 1.00, growth 0.45, west push 0.50",
              {"new_housing_fire_rate_ratio": STRESS_NEW_HOUSING_FIRE_RATIO, "growth_20yr": GROWTH_RANGE[1],
               **dict(zip(LANDING_COLUMNS, west))}),
             ("peak_to_trough_ratio 4.2", {"peak_to_trough_ratio": STRESS_PEAK_TO_TROUGH}),
             ("landing_west 0.95", {"landing_west": STRESS_LANDING_WEST}),
             ("dwellings_per_added_resident 0.323", {"dwellings_per_added_resident": STRESS_DWELLINGS_PER_RESIDENT[0]}),
             ("dwellings_per_added_resident 0.723", {"dwellings_per_added_resident": STRESS_DWELLINGS_PER_RESIDENT[1]}),
             ("growth_20yr 0.60, medical 1.80, west push 0.50",
              {"growth_20yr": STRESS_GROWTH_HIGH, "medical_rate_factor": STRESS_MEDICAL, **dict(zip(LANDING_COLUMNS, west))})]
    rows = [{"scenario_id": f"stress_{number:02d}", "stress_moves": label, **base, **change}
            for number, (label, change) in enumerate(moves, start=1)]
    return pd.DataFrame(rows)


def build_scenario_table(growth: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """All four sets in one table with a seed per row.

    Input:  growth (from official_growth).
    Output: DataFrame, 621 rows, columns scenario_id, split, seed, growth_20yr, growth_first_decade_share, LANDING_COLUMNS,
            medical_rate_factor, new_housing_call_rate_ratio, the FROZEN columns, landing_u1-u3 (empty outside the
            hypercube sets), growth_series and stress_moves (empty where they do not apply).

    Example:
        >>> build_scenario_table(growth, verbose=False)["split"].value_counts().to_dict()
        {'train': 500, 'val': 100, 'stress': 12, 'reference': 9}
    """
    parts = []
    for split, spec in SETS.items():
        rows = hypercube_rows(spec["rows"], spec["seed"])
        rows.insert(0, "scenario_id", [f"{split}_{number:03d}" for number in range(1, spec["rows"] + 1)])
        parts.append(rows.assign(split=split))
    parts.append(reference_rows(growth).assign(split="reference"))
    parts.append(stress_rows(growth).assign(split="stress"))
    table = pd.concat(parts, ignore_index=True)
    table["seed"] = np.random.default_rng(ROW_SEED_MASTER).integers(1, ROW_SEED_MAX, size=len(table))
    for column in ["growth_series", "stress_moves"]:
        table[column] = table[column].fillna("")
    table = table[["scenario_id", "split", "seed", "growth_20yr", "growth_first_decade_share"] + LANDING_COLUMNS
                  + ["medical_rate_factor", "new_housing_call_rate_ratio"] + list(FROZEN)
                  + ["landing_u1", "landing_u2", "landing_u3", "growth_series", "stress_moves"]]
    assert table["scenario_id"].is_unique and table["seed"].is_unique
    if verbose:
        print(f"scenario table: {table['split'].value_counts().to_dict()}")
        landing.show_table("scenario table", table, verbose)
    return table


def read_scenario_params(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read scenario_params.parquet back as written; every later layer reads the table through this function.

    Input:  none.  Output: DataFrame, 621 rows, columns as build_scenario_table.

    Example:
        >>> read_scenario_params(verbose=False).shape        # (621, 18)
    """
    table = pd.read_parquet(SCENARIO_PARAMS_PARQUET)
    landing.show_table("scenario table (input)", table, verbose)
    return table


def run_all(verbose: bool = VERBOSE) -> dict:
    """Build and write the scenario table and record its seeds in provenance.json.

    Input:  verbose (bool).
    Output: dict with growth and table.

    Example:
        >>> results = run_all(verbose=False)
    """
    growth = official_growth(verbose)
    table = build_scenario_table(growth, verbose)
    landing.V4_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(SCENARIO_PARAMS_PARQUET, index=False)
    landing.update_provenance("scenario_table", {
        "output": {SCENARIO_PARAMS_PARQUET.name: landing.file_sha256(SCENARIO_PARAMS_PARQUET)},
        "seeds": {**{f"{split}_hypercube_seed": spec["seed"] for split, spec in SETS.items()}, "row_seed_master": ROW_SEED_MASTER}},
        verbose)
    landing.show_table(f"written {SCENARIO_PARAMS_PARQUET.name}", table, verbose)
    return {"growth": growth, "table": table}


if __name__ == "__main__":
    run_all()
