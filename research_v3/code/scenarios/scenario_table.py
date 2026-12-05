"""The scenario table of the generator: one row of 16 parameters per scenario, in four sets.

Run from research_v3/code with: python -m scenarios.scenario_table

Sets:
    training   200 rows (sce1 ... sce200), one Latin hypercube (random-cd optimised) over the 15 numeric parameters,
                age_reading 100 / 100
    held-out    50 rows (hold1 ... hold50), a second Latin hypercube, age_reading 25 / 25
    stress      30 rows (stress1 ... stress30), a third Latin hypercube, then one or two numeric parameters per row moved
                outside their range by 0.25 to 0.50 of the range width (clipped to what is physically possible)
    real         6 rows, every parameter at its real value; growth from the official low, medium and high series
The three landing shares are sampled jointly from their three hypercube coordinates (u1, u2, u3): total push
s = LANDING_TOTAL_MAX x u1, split uniformly on the triangle (core 1 - sqrt(u2), west sqrt(u2)(1 - u3), edge sqrt(u2) u3).
Outputs in research_v3/data/scenarios: scenario_table.csv, scenario_parameters.csv (the dictionary) and
scenario_table_checks.csv; the rows of landing_files.csv for these files are updated. The notebook
research_v3/notebooks/W3_population_housing.ipynb imports these functions.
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
OUTPUT_DIR = landing.OUTPUT_DIR                                        # [DESIGN] research_v3/data/scenarios
PROJECTIONS_CSV = landing.RAW_DIR / "bebr_alachua_projections_2026.csv"   # [SOURCE] official county projections (BEBR 2026)
SCENARIO_TABLE_CSV = OUTPUT_DIR / "scenario_table.csv"                 # [DESIGN]
SCENARIO_PARAMETERS_CSV = OUTPUT_DIR / "scenario_parameters.csv"       # [DESIGN]
SCENARIO_CHECKS_CSV = OUTPUT_DIR / "scenario_table_checks.csv"         # [DESIGN]

# --- Projections ---------------------------------------------------------------------------------
BASE_YEAR, MIDDLE_YEAR, HORIZON_YEAR = 2025, 2035, 2045                # [DESIGN] present, end of first decade, horizon
ESTIMATE_SERIES = "estimate"                                           # [SOURCE] series label of the 2025 estimate
OFFICIAL_SERIES = {"low": "Low", "medium": "Medium", "high": "High"}   # [SOURCE] growth_series -> series label in the file

# --- Parameters (order of the table) ---------------------------------------------------------------
LANDING_BASIS = "sampled jointly: the total push is uniform between 0 and 0.90 and its split over the three zones is " \
                "uniform; the real value is no push"   # [DESIGN]
NEW_HOUSING_RATIO_CSV = OUTPUT_DIR / "fire_new_housing_ratio.csv"     # [SOURCE] fire_rates.py output
NEW_HOUSING_RATIO_ROW = ("building fires", "all dwellings")            # [SOURCE] outcome_definition, subset of the row used
NEW_HOUSING_RATIO_REAL = 0.44811356064098473   # [SOURCE] fire_new_housing_ratio.csv, row "building fires, all dwellings",
                                               # column ratio (62 of 1,104 building fires 2012-2025; interval 0.346 to 0.570)
AGE_READINGS = ["ageing", "construction era"]                          # [DESIGN] the two readings of the age gradient
REAL_BY_SERIES = "official series"                                     # [DESIGN] real value given by the growth series
PARAMETERS = [                                                         # [DESIGN] / [SOURCE] as in each basis
    {"parameter": "population_2025_factor", "meaning": "residents of 2025 relative to the estimate", "unit": "factor",
     "real": 1.00, "low": 0.80, "high": 1.20, "physical": (0.1, None),
     "basis": "tract projections miss by 17 to 20% over ten years (Smith and Shahidullah 1995)"},
    {"parameter": "present_shift_to_west", "meaning": "share of the county's residents moved into zone_west_corridor",
     "unit": "share", "real": 0.0, "low": 0.0, "high": 0.10, "physical": (0.0, 1.0), "basis": "our choice"},
    {"parameter": "present_shift_to_edge", "meaning": "share of the county's residents moved into zone_edge",
     "unit": "share", "real": 0.0, "low": 0.0, "high": 0.10, "physical": (0.0, 1.0), "basis": "our choice"},
    {"parameter": "growth_20yr", "meaning": "county residents 2045 over 2025, minus 1", "unit": "fraction",
     "real": REAL_BY_SERIES, "low": -0.10, "high": 0.60, "physical": (-0.9, None),
     "basis": "official low, medium and high series (bebr_alachua_projections_2026.csv), 2045 against the 2025 estimate"},
    {"parameter": "growth_first_decade_share", "meaning": "share of the 20-year growth reached by 2035", "unit": "share",
     "real": REAL_BY_SERIES, "low": 0.25, "high": 0.75, "physical": (0.0, 1.0),
     "basis": "(2035 - 2025) / (2045 - 2025) of each official series"},
    {"parameter": "landing_core_infill", "meaning": "share of new dwellings placed in zone_core", "unit": "share",
     "real": 0.0, "low": 0.0, "high": 0.90, "physical": (0.0, 1.0), "basis": LANDING_BASIS},
    {"parameter": "landing_west_corridor", "meaning": "share of new dwellings placed in zone_west_corridor", "unit": "share",
     "real": 0.0, "low": 0.0, "high": 0.90, "physical": (0.0, 1.0), "basis": LANDING_BASIS},
    {"parameter": "landing_edge", "meaning": "share of new dwellings placed in zone_edge", "unit": "share",
     "real": 0.0, "low": 0.0, "high": 0.90, "physical": (0.0, 1.0), "basis": LANDING_BASIS},
    {"parameter": "medical_rate_factor", "meaning": "medical calls per resident in 2045 relative to 2025, reached linearly",
     "unit": "factor", "real": 1.00, "low": 0.95, "high": 1.60, "physical": (0.1, None),
     "basis": "GFR medical calls per resident +1.25% a year 2012-2022 (interval 0.08 to 2.43); Veser et al. 2015: -3% to +41% over 20 years"},
    {"parameter": "peak_to_trough_ratio",
     "meaning": "busiest over quietest hour of the day; acts on every call except the fires where every unit stays, which "
                "keep the time of day of their recorded call",
     "unit": "ratio", "real": 3.1126, "low": 2.7, "high": 4.2, "physical": (1.0, None),
     "basis": "fire-based calls of fiscal year 2025; spans over months, half-years and sides 2.7 to 4.0 for medical calls "
              "and 3.2 to 4.4 for all incidents"},
    {"parameter": "daily_count_dispersion",
     "meaning": "variance over mean of the daily count; acts on every call except the fires where every unit stays, whose "
                "daily count is a Poisson draw",
     "unit": "ratio", "real": 1.5058, "low": 1.0, "high": 2.2, "physical": (0.1, None),
     "basis": "fire-based calls of fiscal year 2025; observed spans 0.68 to 1.89 for medical calls and 1.17 to 2.42 for all incidents"},
    {"parameter": "structure_fire_rate_factor", "unit": "factor",
     "meaning": "multiplies the yearly number of structure fires where every unit stays (the fires placed on buildings)",
     "real": 1.00, "low": 0.70, "high": 1.30, "physical": (0.1, None),
     "basis": "county department's yearly structure-fire counts vary by a coefficient of 0.18, of which 0.11 is chance"},
    {"parameter": "age_reading", "meaning": "the age gradient of fire rates read as ageing or as construction era",
     "unit": "category", "real": "both", "low": None, "high": None, "physical": None,
     "basis": "the record cannot tell the two apart; half of each set takes each"},
    {"parameter": "new_housing_fire_rate_ratio",
     "meaning": "fire rate of dwellings built after 2025 relative to all dwellings; under the ageing reading while they are "
                "up to 9 years old, under the construction-era reading for good",
     "unit": "ratio", "real": NEW_HOUSING_RATIO_REAL, "low": 0.35, "high": 1.00, "physical": (0.1, None),
     "basis": "fire rate of dwellings up to 9 years old over all dwellings, building fires 2012 to 2025, interval 0.35 to 0.57"},
    {"parameter": "all_units_stay_share", "unit": "share",
     "meaning": "share of structure fires where no unit is cancelled; it moves calls between the two kinds of structure fire "
                "and leaves their sum unchanged at the real state",
     "real": 0.174, "low": 0.10, "high": 0.30, "physical": (0.0, 1.0), "basis": "interval 0.139 to 0.215"},
    {"parameter": "scene_duration_factor", "meaning": "multiplies the on-scene time of every run at a structure fire", "unit": "factor",
     "real": 1.00, "low": 0.80, "high": 1.30, "physical": (0.1, None), "basis": "our choice"}]
PARAMETER_NAMES = [p["parameter"] for p in PARAMETERS]                 # [DESIGN] the 16 columns in order
NUMERIC_PARAMETERS = [p["parameter"] for p in PARAMETERS if p["unit"] != "category"]   # [DESIGN] the 15 sampled ones
LANDING_PARAMETERS = ["landing_core_infill", "landing_west_corridor", "landing_edge"]  # [DESIGN]
LANDING_TOTAL_MAX = 0.90                                               # [DESIGN] at most 0.90 of an increase is pushed: at
                                                                       # least a tenth always follows the fitted surface
LANDING_TOTAL_PHYSICAL = 1.0                                           # [DESIGN] stress rows: at most everything is pushed
LANDING_TOTAL_NAME = "landing_total_push"                              # [DESIGN] name of a stress move of the total push
LANDING_TOTAL_RECORD_NOTE = " (to 1.00, split unchanged; single shares may stay inside 0-0.90)"   # [DESIGN] record text

# --- Sets ----------------------------------------------------------------------------------------------
SETS = {"training": {"rows": 200, "prefix": "sce", "seed": 2026112401},   # [DESIGN] size, id prefix, hypercube seed
        "held-out": {"rows": 50, "prefix": "hold", "seed": 2026112402},
        "stress": {"rows": 30, "prefix": "stress", "seed": 2026112403}}
AGE_SHUFFLE_SEED = 2026112404                # [DESIGN] seed of the age_reading shuffles (one stream for all sets)
STRESS_MOVE_SEED = 2026112405                # [DESIGN] seed of the stress moves (which parameters, side, size)
ROW_SEED_MASTER = 2026112406                 # [DESIGN] seed that draws every row's random_seed
STRESS_MOVED_PER_ROW = (1, 2)                # [DESIGN] one or two parameters moved per stress row
STRESS_MOVE_WIDTHS = (0.25, 0.50)            # [DESIGN] moved beyond a bound by this share of the range width
STRESS_UPWARD_ONLY = ["daily_count_dispersion"]   # [DESIGN] below 1 the generator is plain Poisson: a lower value tests nothing
HYPERCUBE_OPTIMIZATION = "random-cd"         # [DESIGN] scipy's centred-discrepancy optimisation of each hypercube (seeded)
FIFTHS = 5                                   # [DESIGN] the range is checked in fifths
ROW_SEED_MAX = 2 ** 31 - 1                   # [DESIGN] row seeds are positive 32-bit integers
VERBOSE = True                               # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Steps
# =============================================================================================
def official_growth(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Growth of each official series: 20-year growth and the share reached by 2035, plus totals at the stage years.

    Input:  none (reads bebr_alachua_projections_2026.csv).
    Output: DataFrame, one row per series (low, medium, high), columns growth_series, growth_20yr,
            growth_first_decade_share, population_2025, population_2030, ..., population_2045.

    Example:
        >>> official_growth(verbose=False).set_index("growth_series")["growth_20yr"].round(3).to_dict()
        {'low': -0.043, 'medium': 0.141, 'high': 0.325}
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


def parameter_dictionary(growth: pd.DataFrame) -> pd.DataFrame:
    """scenario_parameters.csv: parameter, meaning, unit, real value, range_low, range_high, basis.

    Input:  growth (from official_growth, for the real values of the two growth parameters).
    Output: DataFrame, one row per parameter (16), real_value as text (the three series values for the growth ones).

    Example:
        >>> parameter_dictionary(growth).loc[3, "real_value"]     # '-0.0428 (low), 0.1408 (medium), 0.3247 (high)'
    """
    rows = []
    for parameter in PARAMETERS:
        real = parameter["real"]
        if real == REAL_BY_SERIES:
            real = ", ".join(f"{value:.4f} ({name})" for name, value in growth.set_index("growth_series")[parameter["parameter"]].items())
        rows.append({"parameter": parameter["parameter"], "meaning": parameter["meaning"], "unit": parameter["unit"],
                     "real_value": str(real), "range_low": parameter["low"], "range_high": parameter["high"],
                     "basis": parameter["basis"]})
    return pd.DataFrame(rows)


def landing_shares(u1: np.ndarray, u2: np.ndarray, u3: np.ndarray, total_max: float = LANDING_TOTAL_MAX) -> np.ndarray:
    """The three landing shares from three uniform coordinates: total push s = total_max x u1, split uniformly on the
    triangle: core 1 - sqrt(u2), west corridor sqrt(u2) (1 - u3), edge sqrt(u2) u3.

    Input:  u1, u2, u3 (n numbers in [0, 1)), total_max (e.g. 0.90).
    Output: ndarray (n x 3) of shares in the order LANDING_PARAMETERS; each row sums to total_max x u1.

    Example:
        >>> landing_shares(np.array([1.0]), np.array([0.25]), np.array([0.5]))    # [[0.45, 0.225, 0.225]]
    """
    total = total_max * u1
    root = np.sqrt(u2)
    return np.column_stack([total * (1 - root), total * root * (1 - u3), total * root * u3])


def hypercube_rows(rows: int, seed: int, optimization: str | None = HYPERCUBE_OPTIMIZATION) -> pd.DataFrame:
    """A Latin hypercube over the 15 numeric parameters, scaled to their ranges; the three landing columns come from
    their coordinates through landing_shares (joint sampling).

    Input:  rows (int), seed (int), optimization (HYPERCUBE_OPTIMIZATION as used; None only for the comparison in the
            checks).
    Output: DataFrame, rows x NUMERIC_PARAMETERS.

    Example:
        >>> hypercube_rows(4, 1).shape                  # (4, 15)
    """
    unit = qmc.LatinHypercube(d=len(NUMERIC_PARAMETERS), optimization=optimization, rng=seed).random(rows)
    lows = np.array([p["low"] for p in PARAMETERS if p["parameter"] in NUMERIC_PARAMETERS])
    highs = np.array([p["high"] for p in PARAMETERS if p["parameter"] in NUMERIC_PARAMETERS])
    rows_table = pd.DataFrame(lows + unit * (highs - lows), columns=NUMERIC_PARAMETERS)
    coordinates = [unit[:, NUMERIC_PARAMETERS.index(name)] for name in LANDING_PARAMETERS]
    rows_table[LANDING_PARAMETERS] = landing_shares(*coordinates)
    return rows_table


def age_readings(rows: int, rng: np.random.Generator) -> list[str]:
    """Half the rows take each age reading, in a seeded random order.

    Input:  rows (even int), rng (numpy Generator).
    Output: list of rows strings from AGE_READINGS, each reading rows / 2 times.

    Example:
        >>> sorted(age_readings(4, np.random.default_rng(1)))    # ['ageing', 'ageing', 'construction era', 'construction era']
    """
    readings = np.array(AGE_READINGS * (rows // len(AGE_READINGS)))
    rng.shuffle(readings)
    return readings.tolist()


def stress_sides(parameter: dict) -> list[str]:
    """The sides a stress row may move a parameter to: "low" when the physical floor lies below the range (and the
    parameter is not in STRESS_UPWARD_ONLY), "high" when the physical ceiling lies above it.

    Input:  parameter (one entry of PARAMETERS).
    Output: list of "low" / "high", e.g. ["high"] for a share whose range starts at 0.

    Example:
        >>> stress_sides({"parameter": "landing_edge", "low": 0.0, "high": 0.6, "physical": (0.0, 1.0)})   # ['high']
    """
    floor, ceiling = parameter["physical"]
    low_room = (floor is None or floor < parameter["low"]) and parameter["parameter"] not in STRESS_UPWARD_ONLY
    high_room = ceiling is None or ceiling > parameter["high"]
    return [side for side, room in [("low", low_room), ("high", high_room)] if room]


def move_outside(table: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Stress rows: move one or two numeric parameters per row beyond a bound by 0.25 to 0.50 of the range width, then
    clip to the physical bounds.

    The side is drawn among the sides where the physical bound leaves room (a share whose range starts at 0 can only
    move up; STRESS_UPWARD_ONLY parameters only move up). A move drawn for a landing share moves the total push instead:
    beyond LANDING_TOTAL_MAX by the drawn share of its width, clipped to LANDING_TOTAL_PHYSICAL (every such move ends at
    a total push of 1.00), with the split unchanged, so a single landing share can stay inside 0 to 0.90; it is
    recorded once as LANDING_TOTAL_NAME with LANDING_TOTAL_RECORD_NOTE. The random draws are the same as for any
    other parameter. The two
    record columns give the parameters moved and the final distance beyond the nearest bound, in range widths
    (+ above the high bound, - below the low bound; 0 if clipping brought it back inside).

    Input:  table (from hypercube_rows), rng (numpy Generator).
    Output: copy of table with columns stress_moved_parameters (e.g. "growth_20yr;landing_total_push") and
            stress_moved_by (e.g. "+0.41;+0.11").

    Example:
        >>> move_outside(hypercube_rows(3, 1), np.random.default_rng(2))[["stress_moved_parameters", "stress_moved_by"]]
    """
    table = table.copy()
    spec = {p["parameter"]: p for p in PARAMETERS}
    moved_names, distances = [], []
    for index in table.index:
        count = rng.integers(STRESS_MOVED_PER_ROW[0], STRESS_MOVED_PER_ROW[1] + 1)
        names = list(rng.choice(NUMERIC_PARAMETERS, size=count, replace=False))
        recorded = {}
        for name in names:
            low, high = spec[name]["low"], spec[name]["high"]
            floor, ceiling = spec[name]["physical"]
            sides = stress_sides(spec[name])
            assert sides, f"{name} has no side to move to"
            side = rng.choice(sides)
            fraction = rng.uniform(*STRESS_MOVE_WIDTHS)
            if name in LANDING_PARAMETERS:
                if LANDING_TOTAL_NAME in recorded:                 # a second landing draw moves nothing more
                    continue
                shares = table.loc[index, LANDING_PARAMETERS].to_numpy(dtype=float)
                total = min(LANDING_TOTAL_MAX + fraction * LANDING_TOTAL_MAX, LANDING_TOTAL_PHYSICAL)
                table.loc[index, LANDING_PARAMETERS] = shares / shares.sum() * total
                recorded[LANDING_TOTAL_NAME] = (total - LANDING_TOTAL_MAX) / LANDING_TOTAL_MAX
                continue
            size = fraction * (high - low)
            value = low - size if side == "low" else high + size
            value = float(np.clip(value, floor if floor is not None else -np.inf, ceiling if ceiling is not None else np.inf))
            table.loc[index, name] = value
            recorded[name] = (value - high) / (high - low) if value > high else ((value - low) / (high - low) if value < low else 0.0)
        moved_names.append(";".join(name + (LANDING_TOTAL_RECORD_NOTE if name == LANDING_TOTAL_NAME else "") for name in recorded))
        distances.append(";".join(f"{beyond:+.2f}" + (" (total push)" if name == LANDING_TOTAL_NAME else "")
                                  for name, beyond in recorded.items()))
    table["stress_moved_parameters"] = moved_names
    table["stress_moved_by"] = distances
    return table


def real_rows(growth: pd.DataFrame) -> pd.DataFrame:
    """The six real rows: every parameter at its real value, growth from the official series, both age readings.

    Input:  growth (from official_growth).
    Output: DataFrame, 6 rows, columns scenario_id (real_low_ageing, real_low_era, ...), growth_series + parameters.

    Example:
        >>> real_rows(growth)["scenario_id"].tolist()[:2]        # ['real_low_ageing', 'real_low_era']
    """
    rows = []
    for _, series in growth.iterrows():
        for reading, suffix in zip(AGE_READINGS, ["ageing", "era"]):
            row = {p["parameter"]: p["real"] for p in PARAMETERS if p["real"] not in (REAL_BY_SERIES, "both")}
            row.update({"scenario_id": f"real_{series['growth_series']}_{suffix}", "growth_series": series["growth_series"],
                        "growth_20yr": series["growth_20yr"], "growth_first_decade_share": series["growth_first_decade_share"],
                        "age_reading": reading})
            rows.append(row)
    return pd.DataFrame(rows)


def build_scenario_table(growth: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """All four sets in one table, columns scenario_id, scenario_set, random_seed, the 16 parameters, growth_series,
    stress_moved_parameters, stress_moved_by.

    Input:  growth (from official_growth).
    Output: DataFrame, 286 rows.

    Example:
        >>> table = build_scenario_table(growth, verbose=False); table["scenario_set"].value_counts().to_dict()
        {'training': 200, 'held-out': 50, 'stress': 30, 'real': 6}
    """
    age_rng = np.random.default_rng(AGE_SHUFFLE_SEED)
    parts = []
    for name, spec in SETS.items():
        rows = hypercube_rows(spec["rows"], spec["seed"])
        if name == "stress":
            rows = move_outside(rows, np.random.default_rng(STRESS_MOVE_SEED))
        rows.insert(0, "scenario_id", [f"{spec['prefix']}{number}" for number in range(1, spec["rows"] + 1)])
        rows["age_reading"] = age_readings(spec["rows"], age_rng)
        rows["scenario_set"] = name
        parts.append(rows)
    parts.append(real_rows(growth).assign(scenario_set="real"))
    table = pd.concat(parts, ignore_index=True)
    table["random_seed"] = np.random.default_rng(ROW_SEED_MASTER).integers(1, ROW_SEED_MAX, size=len(table))
    for column in ["growth_series", "stress_moved_parameters", "stress_moved_by"]:
        table[column] = table[column].fillna("") if column in table else ""
    table = table[["scenario_id", "scenario_set", "random_seed"] + PARAMETER_NAMES
                  + ["growth_series", "stress_moved_parameters", "stress_moved_by"]]
    assert table["random_seed"].is_unique and table["scenario_id"].is_unique
    if verbose:
        print(f"scenario table: {table['scenario_set'].value_counts().to_dict()}")
        landing.show_table("scenario table", table, verbose)
    return table


def scenario_checks(table: pd.DataFrame, growth: pd.DataFrame, previous: pd.DataFrame | None = None,
                    verbose: bool = VERBOSE) -> pd.DataFrame:
    """Checks of the table: real values inside the ranges; per set and parameter the minimum, maximum, counts in each
    fifth of the range and outside it; per set the fifths, minimum and maximum of the total landing push (stress before
    and after its moves); the largest absolute pairwise correlation in the training set, the three landing pairs
    reported apart (also a plain hypercube for comparison); the age readings per set; and, when a previous table is
    given, the rows of each column that differ from it.

    Input:  table (from build_scenario_table), growth (from official_growth), previous (the table this one replaces, or
            None).
    Output: DataFrame, tidy, columns check, scenario_set, parameter, statistic, value.

    Example:
        >>> checks = scenario_checks(table, growth, verbose=False)
    """
    rows = []
    add = lambda check, scenario_set, parameter, statistic, value: rows.append(
        {"check": check, "scenario_set": scenario_set, "parameter": parameter, "statistic": statistic, "value": value})
    for p in PARAMETERS:
        if p["unit"] == "category":
            continue
        reals = growth[p["parameter"]].tolist() if p["real"] == REAL_BY_SERIES else [p["real"]]
        add("real value inside range", "real", p["parameter"], "all inside", bool(all(p["low"] <= r <= p["high"] for r in reals)))
    for scenario_set, rows_of_set in table.groupby("scenario_set", sort=False):
        for p in PARAMETERS:
            if p["unit"] == "category":
                for reading in AGE_READINGS:
                    add("age readings", scenario_set, p["parameter"], reading, int((rows_of_set[p["parameter"]] == reading).sum()))
                continue
            values = rows_of_set[p["parameter"]].astype(float)
            width = p["high"] - p["low"]
            add("spread", scenario_set, p["parameter"], "min", float(values.min()))
            add("spread", scenario_set, p["parameter"], "max", float(values.max()))
            add("spread", scenario_set, p["parameter"], "below range", int((values < p["low"]).sum()))
            add("spread", scenario_set, p["parameter"], "above range", int((values > p["high"]).sum()))
            fifth = np.floor((values - p["low"]) / width * FIFTHS).clip(upper=FIFTHS - 1)
            inside = values.between(p["low"], p["high"])
            for number in range(FIFTHS):
                add("spread", scenario_set, p["parameter"], f"fifth {number + 1}", int((inside & (fifth == number)).sum()))
        totals = {"": rows_of_set[LANDING_PARAMETERS].sum(axis=1)}
        if scenario_set in SETS:
            totals[" before stress moves" if scenario_set == "stress" else ""] = hypercube_rows(
                SETS[scenario_set]["rows"], SETS[scenario_set]["seed"])[LANDING_PARAMETERS].sum(axis=1)
        for suffix, total in totals.items():
            name = LANDING_TOTAL_NAME + suffix
            add("total landing push", scenario_set, name, "min", float(total.min()))
            add("total landing push", scenario_set, name, "max", float(total.max()))
            fifth = np.floor(total / LANDING_TOTAL_MAX * FIFTHS).clip(upper=FIFTHS - 1)
            for number in range(FIFTHS):
                add("total landing push", scenario_set, name, f"fifth {number + 1}",
                    int(((total <= LANDING_TOTAL_MAX) & (fifth == number)).sum()))
            add("total landing push", scenario_set, name, "above 0.90", int((total > LANDING_TOTAL_MAX + 1e-12).sum()))
        cap = LANDING_TOTAL_PHYSICAL if scenario_set == "stress" else LANDING_TOTAL_MAX
        add("landing sum rule", scenario_set, "+".join(LANDING_PARAMETERS), f"holds (cap {cap})",
            bool((totals[""] <= cap + 1e-12).all()))
    candidates = {"training": table.loc[table["scenario_set"] == "training", NUMERIC_PARAMETERS],
                  "training (comparison only: plain hypercube without optimisation, not used)":
                      hypercube_rows(SETS["training"]["rows"], SETS["training"]["seed"], optimization=None)}
    for label, values in candidates.items():
        correlations = values.astype(float).corr().abs()
        correlations = correlations.where(~np.eye(len(NUMERIC_PARAMETERS), dtype=bool), 0.0).stack()
        landing_pair = pd.Series([a in LANDING_PARAMETERS and b in LANDING_PARAMETERS for a, b in correlations.index],
                                 index=correlations.index)
        pair = correlations[~landing_pair].idxmax()
        add("largest absolute pairwise correlation", label, f"{pair[0]} x {pair[1]}", "abs correlation, pairs not both landing",
            float(correlations[~landing_pair].max()))
        signed = values.astype(float).corr()
        for first, second in [(LANDING_PARAMETERS[0], LANDING_PARAMETERS[1]), (LANDING_PARAMETERS[0], LANDING_PARAMETERS[2]),
                              (LANDING_PARAMETERS[1], LANDING_PARAMETERS[2])]:
            add("landing pair correlation", label, f"{first} x {second}", "correlation",
                float(signed.loc[first, second]))
    for p in PARAMETERS:
        if p["unit"] != "category":
            add("stress sides allowed", "stress", p["parameter"], "sides", "+".join(stress_sides(p)))
    ratios = pd.read_csv(NEW_HOUSING_RATIO_CSV, float_precision="round_trip").set_index(["outcome_definition", "subset"])
    source_value = float(ratios.loc[NEW_HOUSING_RATIO_ROW, "ratio"])
    if source_value != NEW_HOUSING_RATIO_REAL:
        raise ValueError(f"NEW_HOUSING_RATIO_REAL {NEW_HOUSING_RATIO_REAL!r} differs from {NEW_HOUSING_RATIO_CSV.name} "
                         f"{NEW_HOUSING_RATIO_ROW}: {source_value!r}")
    add("real value equals its source file", "real", "new_housing_fire_rate_ratio", NEW_HOUSING_RATIO_CSV.name, True)
    if previous is not None:
        aligned = previous.set_index("scenario_id").loc[table["scenario_id"]].reset_index()
        for column in table.columns:
            differ = (table[column].astype(str).to_numpy() != aligned[column].astype(str).to_numpy())
            add("difference from the replaced table", "all", column, "rows that differ", int(differ.sum()))
        record = ["stress_moved_parameters", "stress_moved_by"]
        others = [c for c in table.columns if c not in LANDING_PARAMETERS + record]
        identical = (table[others].astype(str).to_numpy() == aligned[others].astype(str).to_numpy()).all()
        landing_moved = table["stress_moved_parameters"].str.contains(LANDING_TOTAL_NAME, regex=False)
        record_ok = (table.loc[~landing_moved, record].astype(str).to_numpy()
                     == aligned.loc[~landing_moved, record].astype(str).to_numpy()).all()
        add("difference from the replaced table", "all", "every non-landing column of every row", "identical", bool(identical))
        add("difference from the replaced table", "stress", "stress record columns outside rows with a landing move",
            "identical", bool(record_ok))
    checks = pd.DataFrame(rows)
    if verbose:
        print(checks[checks["check"] != "spread"].to_string(), "\n")
        spread = checks[checks["check"] == "spread"].pivot_table(index=["scenario_set", "parameter"], columns="statistic",
                                                                 values="value", sort=False)
        print(spread.round(3).to_string(), "\n")
    return checks


def write_scenario_outputs(table: pd.DataFrame, dictionary: pd.DataFrame, checks: pd.DataFrame,
                           verbose: bool = VERBOSE) -> pd.DataFrame:
    """Write scenario_table.csv, scenario_parameters.csv and scenario_table_checks.csv and update landing_files.csv.

    Input:  table, dictionary, checks (from the steps above).
    Output: the files table (DataFrame).

    Example:
        >>> write_scenario_outputs(table, dictionary, checks)
    """
    meaning = {SCENARIO_TABLE_CSV: "one scenario: set, seed and the 16 parameters (training, held-out, stress, real)",
               SCENARIO_PARAMETERS_CSV: "one parameter of the scenario table: meaning, unit, real value, range, basis",
               SCENARIO_CHECKS_CSV: "one check of the scenario table (per set and parameter where it applies)"}
    rows = []
    for path, frame in [(SCENARIO_TABLE_CSV, table), (SCENARIO_PARAMETERS_CSV, dictionary), (SCENARIO_CHECKS_CSV, checks)]:
        frame.to_csv(path, index=False)
        landing.show_table(f"written {path.name}", frame, verbose)
        rows.append({"file": path.name, "one_row_is": meaning[path], "rows": len(frame), "columns": ", ".join(frame.columns)})
    return landing.update_files_table(rows, verbose)


def read_scenario_table(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read scenario_table.csv back exactly as written (round-trip float parsing, empty text stays empty); every later
    layer reads the table through this function.

    Input:  none (reads scenario_table.csv).
    Output: DataFrame, 286 rows, columns as build_scenario_table.

    Example:
        >>> read_scenario_table(verbose=False).shape        # (286, 22)
    """
    table = pd.read_csv(SCENARIO_TABLE_CSV, keep_default_na=False, float_precision="round_trip")
    landing.show_table("scenario table (input)", table, verbose)
    return table


def run_all(verbose: bool = VERBOSE) -> dict:
    """Build, check and write the scenario table.

    Input:  verbose (bool).
    Output: dict with growth, table, dictionary, checks.

    Example:
        >>> results = run_all(verbose=False)
    """
    growth = official_growth(verbose)
    dictionary = parameter_dictionary(growth)
    landing.show_table("parameter dictionary", dictionary, verbose, rows=len(dictionary))
    previous = read_scenario_table(verbose=False) if SCENARIO_TABLE_CSV.exists() else None
    table = build_scenario_table(growth, verbose)
    checks = scenario_checks(table, growth, previous, verbose)
    write_scenario_outputs(table, dictionary, checks, verbose)
    return {"growth": growth, "table": table, "dictionary": dictionary, "checks": checks}


if __name__ == "__main__":
    run_all()
