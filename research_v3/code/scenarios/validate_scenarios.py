"""Four-pillar plausibility validation of the scenario generator (work plan V1-V4).

Run from research_v3/code with: python -m scenarios.validate_scenarios [V1 V2 V3 V4]   (no argument: all four)
Outputs in research_v3/data/scenarios_v4/validation/ (one row per checked quantity; acceptance.py applies the plan's
thresholds to them):
  v1_anchor.csv                 V1: 20 sampled years of the 2025 baseline against the FY2025 record
  v2_hindcast.csv, v2_shap.csv  V2: D8's tract hindcast with paired 95% intervals; D9's SHAP ranking (map data stay in
                                landing_shap_blocks.parquet)
  v3_envelope.csv               V3: three historical layers (county windows, 2019-2025 landing, GFR medical calls)
  v4_sensitivity_parsimony.csv  V4: the 17 factors with group, effect and source
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, poisson

from scenarios import call_generator as cg
from scenarios import call_rates as cr
from scenarios import landing
from scenarios import population_housing as ph

# =============================================================================================
# Constants
# =============================================================================================
OUTPUT_DIR = landing.V4_DIR / "validation"                            # [DESIGN]
OUTPUT_FILES = {"V1": ["v1_anchor.csv"], "V2": ["v2_hindcast.csv", "v2_shap.csv"], "V3": ["v3_envelope.csv", "v3_widths.csv"],
                "V4": ["v4_sensitivity_parsimony.csv"]}                # [DESIGN]
INTERVAL = (2.5, 97.5)                         # [STANDARD] percentiles of a 95% interval
VERBOSE = True                                 # [DESIGN] print inputs and outputs

# --- V1 -----------------------------------------------------------------------------------------
BASELINE_STATE = ("ref_med_trend", 2025)       # [SOURCE] work plan V1 / D2: the 2025 baseline (every scenario shares it)
V1_SEEDS = range(1, 21)                        # [SOURCE] work plan V1: 20 sampled years
PERMUTATIONS = 10_000                          # [DESIGN] simulated samples of the structure-fire tract test
PERMUTATION_SEED = 2026120604                  # [DESIGN]

# --- V2 -----------------------------------------------------------------------------------------
HINDCAST_TEST = "hindcast 2019-2025, all new dwellings"               # [SOURCE] landing_validation.csv test names (D8)
COMPARISON_TEST = "comparison 2019-2025, all new dwellings"           # [SOURCE]
CORRECTED_METHOD = "corrected surface: boosted trees x group multipliers"   # [SOURCE] the generator's surface
BASELINE_METHODS = ["naive A: block persistence", "naive C: land only", "simple model: Poisson regression"]   # [SOURCE]
                                             # D8's three baselines (naive B equals naive A at tract level)
TARGET_COLUMNS = ["new_dwellings", "new_dwellings_no_estimates"]      # [DESIGN] outcome columns: a leak if used as feature

# --- V3 -----------------------------------------------------------------------------------------
CENSUS_COUNTS = {1980: 151_369, 1990: 181_596, 2000: 217_955, 2010: 247_336}   # [SOURCE] Alachua County, U.S. Census
                                             # Bureau 2010 CPH-2-11 (Florida, Population and Housing Unit Counts), p. 40
                                             # (1980 revised); copy in data/raw/census_county_history/cph-2-11_2010.pdf
WINDOWS = [(1980, 1990, 2000), (1990, 2000, 2010), (2000, 2010, 2020)]   # [SOURCE] work plan V3 (1): start, middle, end
HINDCAST_STATE_YEAR = 2018                     # [SOURCE] D8: the hindcast's state year (2019-2025 test period)
FIT_PERIOD = "fit 2011-2018"                   # [SOURCE] landing_blocks period of the persistence baseline
MEDICAL_FIT_MIDPOINT = float(np.mean(cr.FIT_YEARS))   # [SOURCE] call_rates: rates fitted on 2012-2014 (midpoint 2013)
MEDICAL_SPAN_YEARS = 20                        # [SOURCE] the generator's ramp reaches medical_rate_factor after 20 years
MEDICAL_RANGE = (0.95, 1.60)                   # [SOURCE] work plan D12: medical_rate_factor training range

# --- V4 -----------------------------------------------------------------------------------------
V6_SCREENING_CSV = landing.PROJECT_ROOT / "research_v3" / "data" / "scenarios" / "v6_screening.csv"   # [SOURCE] legacy
                                             # one-at-a-time screening (5 paired seeds per level), every outcome, read only
V6_TIME_OUTCOMES = ["fire_type_mean_min", "fire_type_restricted_mean_30_min", "fire_type_p90_min", "structure_fire_mean_min",
                    "structure_fire_median_min", "assembly_median_min_line_1", "assembly_median_min_line_2"]   # [SOURCE] V6's
                                             # main outcomes in minutes (V6_MAIN_OUTCOMES of the archived scenario_runs.py)
V6_COMMITTED_OUTCOMES = ["suppression_committed_share", "suppression_committed_share_max"]   # [SOURCE] V6's main workload
                                             # outcomes (shares of time committed; the plan's "pp", e.g. +5.4 for the busiest unit)
V6_COMPLETE = "complete"                       # [SOURCE] status of a V6 row with all seeds
GROUPS = {"training axis": ["growth_20yr", "growth_first_decade_share", "landing_core_infill", "landing_west_corridor",
                            "landing_edge", "medical_rate_factor", "new_housing_call_rate_ratio"],
          "frozen at empirical baseline": ["population_2025_factor", "present_shift_to_west", "present_shift_to_edge",
                                           "daily_count_dispersion", "scene_duration_factor", "structure_fire_rate_factor",
                                           "age_reading", "all_units_stay_share"],
          "moved to stress": ["peak_to_trough_ratio", "new_housing_fire_rate_ratio"]}   # [SOURCE] work plan D5-D13
SCREENING_STATE = ("ref_high_west", 2045)      # [DESIGN] new_housing_call_rate_ratio screened where new housing is largest
SCREENING_RATIOS = (0.38, 1.00)                # [SOURCE] work plan D12: the training range of the ratio
DISPATCH_DIR = landing.PROJECT_ROOT / "code" / "dispatch_simulator"   # [DESIGN] the planning model (downstream), run in
                                             # its own process by the V4 screening of the factor V6 never screened
SECONDS_PER_MINUTE, POINTS_PER_SHARE = 60, 100   # [STANDARD]
EVALUATOR_SCRIPT = """
import json, sys
import pandas as pd
import environment, planning, scenario_adapter, scenarios
rates = pd.read_parquet(sys.argv[1])
world = environment.build_world(verbose=False)
inputs, evaluator, _ = planning.prepare(world, scenarios.fit_generator(world, verbose=False))
start = planning.start_configuration(inputs)
out = {}
for ratio, group in rates.groupby("ratio"):
    other, fire = scenario_adapter.multipliers_from_rates(group, inputs["tracts"]["tract"])
    result = evaluator.evaluate(start, other[-1], fire[-1])
    out[str(ratio)] = {"M_F": result["M_F"], "busy_max": float(result["busy"].max())}
print(json.dumps(out))
"""                                          # [DESIGN] runs in code/dispatch_simulator (its own "scenarios" module)


def show(label: str, table: pd.DataFrame) -> None:
    """Print a table's shape and first rows. Input: label, table. Output: None."""
    landing.show_table(label, table, VERBOSE)


def tvd(a: np.ndarray, b: np.ndarray) -> float:
    """Total variation distance of two count or share vectors: half the summed absolute gap of their shares.

    Input: a, b (same length, non-negative). Output: float in [0, 1], e.g. 0.01.
    """
    return 0.5 * float(np.abs(a / a.sum() - b / b.sum()).sum())


# =============================================================================================
# V1: 2025 empirical anchor
# =============================================================================================
def v1_anchor() -> pd.DataFrame:
    """20 sampled years of the 2025 baseline against the 42,856 FY2025 templates: (1) each class total against the
    sampled 95% interval; (2) the 58-tract shares of ems_other and other_fire (Pearson r, TVD); (3) the 24-hour profile
    of all calls (TVD); (4) the structure-fire tract test: the TVD between the recorded fires' tract shares and the
    sampled ones (the 20 years pooled), against the TVDs of 10,000 samples of the same size drawn from the recorded
    shares (a Monte Carlo version of the plan's permutation test: the sampled fires re-draw the recorded ones, so
    pooled labels are not exchangeable and a plain permutation of them would overstate p).

    Input:  none (sample_calls, the generator's templates).
    Output: DataFrame, columns part, metric, call_class, value, low, high, note.
    """
    inputs = cg.load_demand_inputs()
    record = inputs["templates"]
    tracts = sorted(inputs["blocks"]["census_tract"].unique())
    years = [cg.sample_calls(*BASELINE_STATE, cg.DAYS_PER_YEAR, seed) for seed in V1_SEEDS]
    sampled = pd.concat(years, ignore_index=True)
    show("V1 sampled calls (20 years pooled)", sampled)
    rows = []
    for call_class in cg.CALL_CLASSES:
        totals = np.array([int((year["call_class"] == call_class).sum()) for year in years])
        low, high = np.percentile(totals, INTERVAL)
        rows.append({"part": 1, "metric": "observed class total", "call_class": call_class,
                     "value": int((record["call_class"] == call_class).sum()), "low": low, "high": high,
                     "note": f"sampled mean {totals.mean():.1f}"})
    for call_class in ["ems_other", "other_fire"]:
        observed = record[record["call_class"] == call_class]["census_tract"].value_counts().reindex(tracts, fill_value=0)
        drawn = sampled[sampled["call_class"] == call_class]["census_tract"].value_counts().reindex(tracts, fill_value=0)
        rows.append({"part": 2, "metric": "tract share Pearson r", "call_class": call_class,
                     "value": float(np.corrcoef(observed / observed.sum(), drawn / drawn.sum())[0, 1]), "low": np.nan,
                     "high": np.nan, "note": f"{len(tracts)} tracts"})
        rows.append({"part": 2, "metric": "tract share TVD", "call_class": call_class, "value": tvd(observed.to_numpy(),
                     drawn.to_numpy()), "low": np.nan, "high": np.nan, "note": f"{len(tracts)} tracts"})
    observed_hours = np.bincount(record["hour"], minlength=cg.HOURS_PER_DAY)
    drawn_hours = np.bincount(sampled["call_time"].dt.hour, minlength=cg.HOURS_PER_DAY)
    rows.append({"part": 3, "metric": "24-hour profile TVD", "call_class": "all", "value": tvd(observed_hours, drawn_hours),
                 "low": np.nan, "high": np.nan, "note": "all classes pooled"})
    fires_observed = record.loc[(record["call_class"] == "structure_fire") & record["census_tract"].isin(tracts), "census_tract"]
    fires_drawn = sampled.loc[(sampled["call_class"] == "structure_fire") & sampled["census_tract"].isin(tracts), "census_tract"]
    codes = pd.Index(tracts)
    recorded = np.bincount(codes.get_indexer(fires_observed), minlength=len(codes)) + 0.0
    generator = np.bincount(codes.get_indexer(fires_drawn), minlength=len(codes)) + 0.0
    statistic = tvd(recorded, generator)
    rng = np.random.default_rng(PERMUTATION_SEED)
    simulated = rng.multinomial(len(fires_drawn), recorded / recorded.sum(), size=PERMUTATIONS)
    exceed = sum(tvd(sample + 0.0, recorded) >= statistic for sample in simulated)
    rows.append({"part": 4, "metric": "structure-fire tract permutation p", "call_class": "structure_fire",
                 "value": (1 + exceed) / (1 + PERMUTATIONS), "low": np.nan, "high": np.nan,
                 "note": f"TVD {statistic:.4f}; {len(fires_observed)} recorded vs {len(fires_drawn)} sampled fires; "
                         f"{PERMUTATIONS} samples of {len(fires_drawn)} drawn from the recorded shares"})
    return pd.DataFrame(rows)


# =============================================================================================
# V2: out-of-sample hindcast and SHAP
# =============================================================================================
def v2_hindcast() -> tuple[pd.DataFrame, pd.DataFrame]:
    """D8's tract hindcast (state 2018, test 2019-2025): the corrected surface's tract allocation error and its paired
    95% intervals against the three baselines; D9's SHAP ranking with each feature's role.

    Input:  none (landing_validation.csv, landing_shap_summary.csv).
    Output: (hindcast rows: method, metric, value, ci_low, ci_high; SHAP rows: rank, feature, mean_abs_shap,
            start_state_feature, outcome_column).
    """
    validation = pd.read_csv(landing.OUTPUT_FILES["validation"])
    tract = validation[validation["unit_level"] == "tract"]
    error = tract[(tract["test_name"] == HINDCAST_TEST) & (tract["metric"] == "allocation_error")
                  & tract["method"].isin([CORRECTED_METHOD] + BASELINE_METHODS)]
    paired = tract[(tract["test_name"] == COMPARISON_TEST) & tract["method"].isin(
        [f"{CORRECTED_METHOD} minus {baseline}" for baseline in BASELINE_METHODS])]
    hindcast = pd.concat([error, paired])[["method", "metric", "value", "ci_low", "ci_high", "n"]].reset_index(drop=True)
    shap = pd.read_csv(landing.OUTPUT_FILES["shap_summary"]).sort_values("rank")
    shap["start_state_feature"] = shap["feature"].isin(landing.FEATURES)
    shap["outcome_column"] = shap["feature"].isin(TARGET_COLUMNS)
    return hindcast, shap[["rank", "feature", "mean_abs_shap", "start_state_feature", "outcome_column"]]


# =============================================================================================
# V3: historical envelopes
# =============================================================================================
def county_windows() -> list[dict]:
    """Layer 1: county growth and first-decade share of the three 20-year census windows against the training ranges.

    The static (no-change) baseline is growth 0 (width 0); its first-decade share is undefined (0 / 0, left empty).
    Input: none (CENSUS_COUNTS; 2020 from the 2020 tract populations of call_rates). Output: list of rows.
    """
    tracts, _ = cr.tract_populations()
    counts = {**CENSUS_COUNTS, 2020: int(tracts["population_2020"].sum())}
    if int(tracts["population_2010"].sum()) != CENSUS_COUNTS[2010]:
        raise ValueError("2010 tract populations do not add up to the census count")
    rows = []
    for start, middle, end in WINDOWS:
        growth = counts[end] / counts[start] - 1
        share = (counts[middle] - counts[start]) / (counts[end] - counts[start])
        for metric, value, (low, high), static in [("growth_20yr", growth, (-0.17, 0.45), 0.0),
                                                   ("growth_first_decade_share", share, (0.25, 0.75), np.nan)]:
            rows.append({"layer": 1, "unit": f"{start}-{end}", "metric": metric, "observed": value, "low": low, "high": high,
                         "static_low": static, "static_high": static,
                         "note": f"census {counts[start]:,} / {counts[middle]:,} / {counts[end]:,}"})
    return rows


def mixture_interval(cdf, lows: np.ndarray, highs: np.ndarray) -> tuple[float, float]:
    """Central 95% interval of an equal-weight mixture of count distributions (one per training row).

    Input: cdf (function k -> array of each component's CDF at count k, k an array), lows / highs (each component's
           0.1% / 99.9% points, bounding the search). Output: (low, high) counts: the smallest counts whose mixture CDF
           reaches 2.5% and 97.5%.
    Example: >>> mixture_interval(lambda k: poisson.cdf(k[:, None], [10.0, 20.0]), np.array([1.0]), np.array([40.0]))
    """
    grid = np.arange(np.floor(lows.min()), np.ceil(highs.max()) + 1)
    mixture = cdf(grid).mean(axis=1)
    return (float(grid[np.searchsorted(mixture, INTERVAL[0] / 100)]),
            float(grid[min(np.searchsorted(mixture, INTERVAL[1] / 100), len(grid) - 1)]))


def landing_envelope() -> list[dict]:
    """Layer 2: 2019-2025 new dwellings against the shares the hindcast surface (state 2018) gives under every train
    row's landing pushes (allocate_increment's order, unlimited capacity as in D8's scoring), each with binomial noise of
    the 2019-2025 total (each dwelling one draw): the central 95% interval of the equal-weight mixture of the 500 rows,
    for the three zones (2010 urban-area zones of the hindcast) and the 58 tracts. Static baseline: 2011-2018
    persistence with the same noise.

    Input: none (landing_blocks.parquet, scenario_params.parquet). Output: list of rows.
    """
    blocks = pd.read_parquet(landing.OUTPUT_FILES["blocks"])
    test = blocks[blocks["state_year"] == HINDCAST_STATE_YEAR].set_index("census_block")
    fit = blocks[blocks["period"] == FIT_PERIOD].set_index("census_block").reindex(test.index)
    masks = {zone: test[f"hindcast_group_{zone}"].to_numpy(dtype=bool) for zone in ph.ZONE_COLUMNS}
    potential = test["share_boosting_corrected"].to_numpy()
    total = float(test["new_dwellings"].sum())
    params = pd.read_parquet(landing.V4_DIR / "scenario_params.parquet")
    train = params[params["split"] == "train"]
    units = {**{zone: masks[zone] for zone in ph.ZONE_COLUMNS},
             **{tract: (test["census_tract"] == tract).to_numpy() for tract in sorted(test["census_tract"].unique())}}
    shares = []
    for row in train.itertuples(index=False):
        pushes = {part: float(getattr(row, column)) for part, (_, column) in ph.PARTS.items()}
        dwellings, _, _ = ph.allocate_increment(total, potential, np.full(len(potential), np.inf), pushes, masks,
                                                row.scenario_id, HINDCAST_STATE_YEAR)
        shares.append([dwellings[mask].sum() / total for mask in units.values()])
    shares = np.array(shares)
    rows = []
    count = round(total)
    for position, (unit, mask) in enumerate(units.items()):
        component = shares[:, position]
        low, high = mixture_interval(lambda k: binom.cdf(k[:, None], count, component[None, :]),
                                     binom.ppf(0.001, count, component), binom.ppf(0.999, count, component))
        persistence = float(fit["new_dwellings"].to_numpy()[mask].sum() / fit["new_dwellings"].sum())
        rows.append({"layer": 2, "unit": unit, "metric": "share of 2019-2025 new dwellings",
                     "observed": float(test["new_dwellings"].to_numpy()[mask].sum() / total), "low": low / count, "high": high / count,
                     "static_low": binom.ppf(INTERVAL[0] / 100, count, persistence) / count,
                     "static_high": binom.ppf(INTERVAL[1] / 100, count, persistence) / count,
                     "note": "zone" if unit in ph.ZONE_COLUMNS else "tract"})
    return rows


def medical_envelope() -> list[dict]:
    """Layer 3: GFR EMS incidents of 2019, 2021 and 2022 in the 37 kept tracts against rate x population (fitted on
    2012-2014 without the placeholder months) times the medical ramp 1 + (f - 1)(year - 2013) / 20 of each train row's
    medical_rate_factor, with Poisson noise: the central 95% interval of the equal-weight mixture of the 500 rows, for
    the 37-tract totals and every tract. Static baseline: the ramp at 1 with the same noise.

    Input: none (call_rates: GFR responses, tract populations). Output: list of rows.
    """
    gfr = cr.read_gfr_responses()
    _, per_tract, _ = cr.medical_hindcast(gfr, {"percent_per_year": 0.0})
    per_tract = per_tract[(per_tract["fit_variant"] == cr.FIT_WITHOUT_PLACEHOLDER) & per_tract["year"].isin(cr.PREDICT_YEARS)]
    params = pd.read_parquet(landing.V4_DIR / "scenario_params.parquet")
    factors = params.loc[params["split"] == "train", "medical_rate_factor"].to_numpy()
    rows = []
    for year, group in per_tract.groupby("year"):
        ramp = 1 + (factors - 1) * (year - MEDICAL_FIT_MIDPOINT) / MEDICAL_SPAN_YEARS
        units = [("37-tract total", group[cr.METHOD_RATE].sum(), group["observed"].sum())] + \
                list(zip(group["tract"], group[cr.METHOD_RATE], group["observed"]))
        for unit, predicted, observed in units:
            rates = predicted * ramp
            low, high = mixture_interval(lambda k: poisson.cdf(k[:, None], rates[None, :]),
                                         poisson.ppf(0.001, rates), poisson.ppf(0.999, rates))
            rows.append({"layer": 3, "unit": f"{year} {unit}", "metric": "EMS incidents", "observed": float(observed),
                         "low": low, "high": high,
                         "static_low": float(poisson.ppf(INTERVAL[0] / 100, predicted)),
                         "static_high": float(poisson.ppf(INTERVAL[1] / 100, predicted)),
                         "note": "total" if unit == "37-tract total" else "tract"})
    return rows


def v3_envelope() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The three layers in one table with an inside flag, and the mean width of the envelope beside the mean width of
    the static (no-change) baseline per layer and kind of unit.

    Input: none. Output: (envelope rows; widths: layer, note, units, inside, mean_width, mean_static_width).
    """
    table = pd.DataFrame(county_windows() + landing_envelope() + medical_envelope())
    table["inside"] = (table["observed"] >= table["low"]) & (table["observed"] <= table["high"])
    kind = table["note"].where(table["layer"] > 1, table["metric"])
    widths = table.assign(kind=kind, width=table["high"] - table["low"], static_width=table["static_high"] - table["static_low"]).groupby(
        ["layer", "kind"]).agg(units=("unit", "size"), inside=("inside", "sum"), mean_width=("width", "mean"),
                               mean_static_width=("static_width", "mean")).reset_index()
    return table, widths


# =============================================================================================
# V4: sensitivity-driven parsimony
# =============================================================================================
def v6_effects(screening: pd.DataFrame, factor: str) -> dict:
    """Largest V6 effects of one factor over its levels and outcomes, flagged or not: response time (V6's main outcomes in
    minutes, in seconds) and committed share (its main workload outcomes, in points), each with whether that largest
    estimate was flagged (V6's paired t rule over 5 seeds).

    Input: screening (v6_screening.csv), factor (str). Output: dict effect_seconds, seconds_evidence, effect_points,
           points_evidence (evidence: "flagged by V6" or "not flagged by V6 (within the noise of 5 seeds)").
    Example: >>> v6_effects(screening, "growth_20yr")["effect_points"]     # 3.2
    """
    rows = screening[(screening["parameter"] == factor) & (screening["status"] == V6_COMPLETE)]
    time = rows[rows["outcome"].isin(V6_TIME_OUTCOMES)]
    committed = rows[rows["outcome"].isin(V6_COMMITTED_OUTCOMES)]
    if time.empty or committed.empty:
        raise ValueError(f"V6 has no complete main outcomes for {factor}")
    def largest(rows: pd.DataFrame, scale: float) -> tuple[float, str]:
        row = rows.loc[rows["difference"].abs().idxmax()]
        flagged = str(row["flagged"]) == "True"
        return abs(float(row["difference"])) * scale, "flagged by V6" if flagged else "not flagged by V6 (within the noise of 5 seeds)"

    seconds, seconds_evidence = largest(time, SECONDS_PER_MINUTE)
    points, points_evidence = largest(committed, POINTS_PER_SHARE)
    return {"effect_seconds": seconds, "seconds_evidence": seconds_evidence, "effect_points": points, "points_evidence": points_evidence}


def screen_new_housing_ratio() -> dict:
    """One-at-a-time screening of new_housing_call_rate_ratio (V6 never screened it) on the planning model: the current
    stations at ref_high_west 2045 with the ratio at 0.38 and at 1.00, everything else as the scenario; the fast
    evaluator (frozen setup) gives the fire mean travel M_F and the busiest vehicle's busy probability.

    Input:  none (scenario tables; the planning model of code/dispatch_simulator runs in a separate process on the
            demand rows of both ratios, so no generator module imports it).
    Output: dict with effect_seconds (|change of M_F| in seconds), effect_points (|change of the largest busy
            probability| in points), calls (county expected calls at both ratios), m_f (minutes at both ratios).
    """
    demand_inputs = cg.load_demand_inputs()
    params = pd.read_parquet(cg.SCENARIO_PARAMS_PARQUET).set_index("scenario_id", drop=False)
    scenario_id, year = SCREENING_STATE
    states = {stage: pd.read_parquet(cg.URBAN_STATE_PARQUET, filters=[("scenario_id", "=", scenario_id), ("stage_year", "=", stage)])
              for stage in (cg.BASE_YEAR, year)}
    frames = []
    for ratio in SCREENING_RATIOS:
        row = params.loc[scenario_id].copy()
        row["new_housing_call_rate_ratio"] = ratio
        frames.append(pd.concat([cg.demand_rows(row, state, demand_inputs) for state in states.values()]).assign(ratio=ratio))
    rates = pd.concat(frames, ignore_index=True).astype({"scenario_id": str})
    calls = [float(rates.loc[(rates["ratio"] == ratio) & (rates["stage_year"] == year), "expected_annual_calls"].sum())
             for ratio in SCREENING_RATIOS]
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "screening_rates.parquet"
        rates.to_parquet(path, index=False)
        done = subprocess.run([sys.executable, "-c", EVALUATOR_SCRIPT, str(path)], cwd=DISPATCH_DIR, env=environment,
                              capture_output=True, text=True, check=True)
    evaluated = json.loads(done.stdout.strip().splitlines()[-1])
    m_f = [evaluated[str(ratio)]["M_F"] for ratio in SCREENING_RATIOS]
    busy = [evaluated[str(ratio)]["busy_max"] for ratio in SCREENING_RATIOS]
    return {"effect_seconds": abs(m_f[1] - m_f[0]) * SECONDS_PER_MINUTE, "effect_points": abs(busy[1] - busy[0]) * POINTS_PER_SHARE,
            "calls": calls, "m_f": m_f}


def v4_parsimony() -> pd.DataFrame:
    """The 17 factors: group, largest response-time effect (seconds) and committed-share effect (points) of the legacy
    one-at-a-time screening (v6_screening.csv, flagged or not, v6_effects); new_housing_call_rate_ratio, which V6 never
    screened, is screened on the planning model (screen_new_housing_ratio).

    Input: none. Output: DataFrame, columns factor, group, effect_seconds, seconds_evidence, effect_points,
           points_evidence, source.
    """
    v6 = pd.read_csv(V6_SCREENING_CSV)
    screening = screen_new_housing_ratio()
    rows = []
    for group, factors in GROUPS.items():
        for factor in factors:
            if factor in set(v6["parameter"]):
                effects = v6_effects(v6, factor)
                rows.append({"factor": factor, "group": group, **effects,
                             "source": f"research_v3/data/scenarios/v6_screening.csv, rows of {factor} (largest |difference| over "
                                       f"levels: main time outcomes x 60 s, committed-share outcomes x 100 points)"})
            elif factor == "new_housing_call_rate_ratio":
                calls, m_f = screening["calls"], screening["m_f"]
                rows.append({"factor": factor, "group": group, "effect_seconds": screening["effect_seconds"],
                             "seconds_evidence": "one evaluation of the fast evaluator (deterministic)",
                             "effect_points": screening["effect_points"],
                             "points_evidence": "one evaluation of the fast evaluator (deterministic)",
                             "source": f"validate_scenarios.screen_new_housing_ratio: planning fast evaluator (frozen setup), current "
                                       f"stations, {SCREENING_STATE[0]} {SCREENING_STATE[1]}, ratio {SCREENING_RATIOS[0]} -> "
                                       f"{SCREENING_RATIOS[1]}: county calls {calls[0]:,.0f} -> {calls[1]:,.0f}, M_F {m_f[0]:.3f} -> "
                                       f"{m_f[1]:.3f} min; points = largest busy probability"})
            else:
                raise ValueError(f"factor {factor} has neither a V6 screening nor a screening of its own")
    return pd.DataFrame(rows)


# =============================================================================================
# Run
# =============================================================================================
def run(items: list[str]) -> dict:
    """Build and write the tables of the given items.

    Input: items (subset of ["V1", "V2", "V3", "V4"]). Output: dict file name -> DataFrame.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    builders = {"V1": lambda: [v1_anchor()], "V2": lambda: list(v2_hindcast()), "V3": lambda: list(v3_envelope()),
                "V4": lambda: [v4_parsimony()]}
    written = {}
    for item in items:
        for name, table in zip(OUTPUT_FILES[item], builders[item]()):
            table.to_csv(OUTPUT_DIR / name, index=False)
            show(f"wrote {name}", table)
            written[name] = table
    landing.update_provenance("validate_scenarios", {"outputs": {name: landing.file_sha256(OUTPUT_DIR / name)
                                                                 for name in written}}, VERBOSE)
    return written


if __name__ == "__main__":
    run(sys.argv[1:] or list(OUTPUT_FILES))
