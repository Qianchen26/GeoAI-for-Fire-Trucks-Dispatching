"""Run generated calls through the calibrated simulator: the reproduction test (V4), the parameter screening (V6), every
scenario once under the current system, and the like-for-like Station 9 comparison.

Run from research_v3/code with: python -m scenarios.scenario_runs

One outcome function (outcome_scalars) describes every simulated set of calls: calls and runs by call group; the first
suppression arrival of fire-type calls and of structure fires (mean, median, 90th percentile, share within GFR's two
response-time targets over the calls reached and over all calls); by zone of the call's block; the first fire-based
arrival at calls that are not fire-type; "all units in place" at structure fires on lines 1 and 2; the share of
in-service time that suppression units are committed (all together, and the largest of any one unit); and suppression
units committed at once by hour of day. Each run also counts the requests dropped because no unit of their pool was in
service and the calls whose location lies on the other side than their template's.
Synthetic calls go through simulator_link.build_synthetic_scenario under its default rule (ambulance, community-health and
unknown-role runs left out, units already at the scene as on-view arrivals, template units not kept). An on-view unit
arrives at the dispatch of its run, not at the call's receipt.
- A, V4: the 20 generated years at the real 2025 values against the record and against the record replayed as
  synthetic calls under the same default rule.
- B, V6: one-at-a-time screening of the 16 parameters around real_medium_ageing at 2045.
- C: every scenario of scenario_table.csv at every stage year, on the 28 shared days.
- D: Station 9 with one company (simulator_link.refresh_station9).
Simulations run in parallel worker processes (WORKERS); each worker loads the calibrated world once, and every task
carries its own seed, so the numbers do not depend on the number of workers. A failed task never reads as a result:
V4 stops unless every task ran, a V6 variation with a lost seed is marked failed, and part C writes its failures.
Outputs go to research_v3/data/scenarios/.
"""
import concurrent.futures
import hashlib
import importlib
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))       # call_generator imports its sibling modules by their bare names
import call_generator                                          # noqa: E402  (the call layer, another agent's module)
from scenarios import simulator_link                           # noqa: E402
from simulator import measures, run_calibration                # noqa: E402
from simulator.environment import (DAY_ZERO, GFR_LABEL, PROJECT_ROOT, SECONDS_PER_DAY,  # noqa: E402
                                   SECONDS_PER_HOUR, STUDY_FIRE_PROTOCOLS, SUPPRESSION_CLASS, VERBOSE, YEAR_END, show_table)

# ----------------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------------
# --- Locations
OUTPUT_DIR = simulator_link.OUTPUT_DIR                                                # [DESIGN] research_v3/data/scenarios
SCENARIO_TABLE_CSV = OUTPUT_DIR / "scenario_table.csv"                                # [SOURCE] one row per scenario (other agent)
SCENARIO_PARAMETERS_CSV = OUTPUT_DIR / "scenario_parameters.csv"                      # [SOURCE] real value and range of each parameter (other agent)
POPULATION_HOUSING_PARQUET = OUTPUT_DIR / "population_housing.parquet"                # [SOURCE] block state per scenario and stage (other agent)
BLOCK_ZONES_CSV = OUTPUT_DIR / "block_zones.csv"                                      # [SOURCE] zone flags of every 2020 block (other agent)
TEMPLATES_PARQUET = OUTPUT_DIR / "call_generator_templates.parquet"                   # [SOURCE] the call layer's templates: call group and block of every FY2025 template
GENERATED_YEARS = [OUTPUT_DIR / "generated_calls" / f"real_2025_ageing_seed{seed}.parquet" for seed in range(1000, 1020)]  # [SOURCE] the 20 generated real-2025 years
GENERATED_PROVENANCE_JSON = OUTPUT_DIR / "generated_calls" / "provenance.json"         # [SOURCE] the call layer's record of the input fingerprint and code hashes of each saved year

# --- Outcomes
TARGET_GFR_S = 6 * 60 + 50                                                            # [SOURCE] research lead: GFR standards of cover, first suppression unit within 6:50 on GFR's side
TARGET_OTHER_SIDE_S = 12 * 60 + 50                                                    # [SOURCE] research lead: GFR standards of cover, 12:50 outside GFR's side
SECONDS_PER_MINUTE = 60                                                               # [STANDARD]
HOURS_PER_DAY = 24                                                                    # [STANDARD]
PERCENTILE_HIGH = 0.90                                                                # [DESIGN] the 90th percentile of the first suppression arrival
TAIL_CAP_MIN = 30                                                                     # [DESIGN] research lead: the restricted mean counts every arrival up to this many minutes; the tail share counts arrivals above it
LARGEST_SHARE_MIN_SERVICE = 0.25                                                      # [DESIGN] research lead: a unit takes the largest committed share only if in service for at least this share of the hours of the run's days
FIRE_PROTOCOL_LETTER = "F"                                                            # [SOURCE] fire-type calls: MPDS protocol starting with F
ARRIVAL_GROUPS = {"fire_type": "protocol starting with F", "structure_fire": "structure fires (the 385-fire list of the unit-table build)"}  # [DESIGN]
ZONES = ["zone_core", "zone_west_corridor", "zone_edge"]                              # [SOURCE] block_zones.csv; a block may be in two zones and then counts in both
NO_ZONE = "none"                                                                      # [DESIGN] a call whose block is in no zone (or has no block)
NOT_COUNTED_RUN_CLASSES = ["transport ambulance", "community health", "unknown"]      # [DESIGN] runs of these classes are not counted as runs (the default rule drops them)
ASSEMBLY_LINES = [1, 2]                                                               # [SOURCE] the two lines of "all units in place"
AMBULANCE_SLOTS = ["R", "RO", "rescue"]                                               # [DESIGN] ambulance slots of the line-1 requirement (printed roles inside GFR, plan class outside), left out: scenarios have no ambulance runs
HOUR_EDGE_TOLERANCE_S = 1e-9                                                          # [DESIGN] an interval ending exactly on the hour does not reach into the next hour

# --- Parallel runs
WORKERS = 6                                                                           # [DESIGN] worker processes; each loads the world once (2.3 GB measured, about 3 GB with the call layer)
TASK_CACHE_DIR = OUTPUT_DIR / "scenario_runs_cache"                                   # [DESIGN] one JSON per finished task with its fingerprint; reused while the fingerprint holds
CODE_DIR = PROJECT_ROOT / "research_v3" / "code"                                      # [DESIGN]
FINGERPRINT_CODE_DIRS = [CODE_DIR / "scenarios", CODE_DIR / "simulator"]              # [DESIGN] every .py file in these folders
FINGERPRINT_DATA_DIR = simulator_link.DATA_DIR                                        # [DESIGN] research_v3/data: every file in it and its subfolders, except the outputs of this module and of simulator_link
TASK_MODULES = ["simulator.environment", "simulator.measures", "simulator.policies", "simulator.run_calibration", "scenarios.simulator_link",
                "call_generator", "call_rates", "fire_rates"]                         # [DESIGN] the modules a task runs (and this one); every file named by one of their path constants is fingerprinted
FINGERPRINT_MUST_COVER = [call_generator.NEW_HOUSING_RATIO_CSV, call_generator.ADDRESS_POINTS_CSV, simulator_link.CITY_LIMITS_GPKG]  # [DESIGN] research lead: files a hand-made list once missed; fingerprint_inputs raises if one is absent
STAGE_YEARS = [2025, 2030, 2035, 2040, 2045]                                          # [SOURCE] population_housing stage years
DAYS_28_CSV = OUTPUT_DIR / "call_generator_days.csv"                                  # [SOURCE] the 28 days shared by every scenario and stage

# --- A, V4
V4_RMSE_LIMIT = 0.03                                                                  # [SOURCE] the calibration's limit of a curve RMSE
V4_CURVES = {"study fires": "study_fire", "structure fires": "structure_fire"}        # [DESIGN] the curves of the first suppression arrival compared with the record
V4_PERIODS = ["check months", "whole year"]                                           # [DESIGN]
SAMPLING_FLOOR_DRAWS = 200                                                            # [DESIGN] resamples of the record for the sampling floor of a curve RMSE
SAMPLING_FLOOR_SEED = 20251201                                                        # [DESIGN]
FIRST_VERSION_V4_SUMMARY_CSV = OUTPUT_DIR / "v4_summary_first_generator_version.csv"  # [SOURCE] frozen record of v4_summary.csv of the first version of the generator (25 Nov 2026: all structure-fire-code calls placed by the fire record, no on-view arrivals); not re-run
BEFORE_AFTER_MEASURES = ["structure_fire_median_min", "structure_fire_mean_min", "structure_fire_share_within_target_gfr",
                         "structure_fire_line_1_median_min", "structure_fire_line_1_share_within_target_gfr",
                         "structure_fire_line_2_median_min", "structure_fire_line_2_share_within_target_gfr",
                         "assembly_median_min_line_1", "assembly_median_min_line_2",
                         "structure_fire_closest_network_s_gfr", "structure_fire_closest_network_s_other_side",
                         "curve_rmse_study_fires_whole_year", "curve_rmse_study_fires_check_months",
                         "curve_rmse_structure_fires_whole_year", "curve_rmse_structure_fires_check_months",
                         "fire_type_mean_min", "fire_type_share_within_target_gfr", "fire_type_share_within_target_other_side",
                         "suppression_committed_share"]                                # [DESIGN] the measures of v4_before_after.csv
BEFORE_AFTER_REFERENCES = {"record": "record", "own days": "record_as_synthetic_default_rule", "random days": "record_calls_on_random_days",
                           "whole days permuted": "record_whole_days_permuted",
                           "generated mean": "generated_mean", "generated min": "generated_min", "generated max": "generated_max"}  # [DESIGN] reference label -> column of v4_summary
BEFORE_AFTER_NOTES = {"record": "record: unchanged by construction",
                      "own days": "units at the scene as on-view arrivals; on-scene scaling and midnight clipping fixed; a call that loses every request keeps its type",
                      "random days": "units at the scene as on-view arrivals; on-scene scaling and midnight clipping fixed; a call that loses every request keeps its type",
                      "whole days permuted": "",
                      "generated": "structure-fire-code calls placed in two populations (first version: all of them by the fire record); on-view arrivals; "
                                   "the small fixes; years regenerated after the landing refit"}  # [DESIGN] what changed since the first version of the generator, per reference
PREVIOUS_BATCH_V4_SUMMARY_CSV = OUTPUT_DIR / "v4_summary_previous_batch.csv"          # [SOURCE] frozen copy of v4_summary.csv of the batch before this one (27 Nov 2026, afternoon); read by the notebook only
DAY_PERMUTATION_SEED = 20251206                                                       # [DESIGN] diagnosis: seed of the permutation of the 365 days that moves whole recorded days
OVERLAP_MIN_CALLS = 300                                                               # [DESIGN] a pool with fewer calls gets no row of its own in v4_overlap_diagnosis.csv
SHUFFLE_SEED = 20251203                                                               # [DESIGN] diagnosis: seed of the random days the record's calls are moved to
SUPPRESSION_POOLS = ["engine", "aerial", "all-purpose unit"]                          # [SOURCE] request pools filled by suppression units (environment.REQUEST_POOL_BY_TYPE, ROLE_POOLS)

# --- B, V6
V6_BASELINE_SCENARIO = "real_medium_ageing"                                           # [DESIGN] the baseline row
V6_STAGE_YEAR = 2045                                                                  # [DESIGN]
V6_SEED_BASE = 20251202                                                               # [DESIGN] seeds V6_SEED_BASE + 0..4
V6_SEEDS = 5                                                                          # [DESIGN] the baseline and every variation run on the same seeds, so each seed gives one paired difference
V6_CONFIDENCE = 0.95                                                                  # [DESIGN] flag when |mean paired difference| exceeds the two-sided t value (V6_SEEDS - 1 df) x its standard error
V6_FLAG_RATIO = 2.0                                                                   # [DESIGN] the earlier rule, kept as a second column: |difference| / (baseline sd x sqrt(2 / seeds)) above this
V6_FAILED = "failed"                                                                  # [DESIGN] status of a variation with a lost seed (its own or the baseline's): no effect is reported
V6_COMPLETE = "complete"                                                              # [DESIGN]
V6_UNAVAILABLE = "outcome unavailable"                                                # [DESIGN] status of an outcome missing in one or more of the V6_SEEDS pairs: no effect is reported
V6_STATE_PARAMETERS = ["population_2025_factor", "present_shift_to_west", "present_shift_to_edge", "growth_20yr",
                       "growth_first_decade_share", "landing_core_infill", "landing_west_corridor", "landing_edge"]  # [SOURCE] parameters read by population_housing.run_scenario
V6_GROWTH_PARAMETERS = ["growth_20yr", "growth_first_decade_share"]                   # [SOURCE] rule 3 ignores these for a row of the real set (official series)
V6_SCREENING_SET = "screening"                                                        # [DESIGN] set label given to a varied row so that rule 3 reads its growth parameters
V6_ERA_READING = "construction era"                                                   # [SOURCE] the other age reading
V6_GROWTH_RULE = "growth rule"                                                        # [DESIGN] pseudo-variation: the baseline's own growth values read by rule 3 instead of the official series
V6_MAIN_OUTCOMES = ["fire_type_mean_min", f"fire_type_restricted_mean_{TAIL_CAP_MIN}_min", f"fire_type_share_above_{TAIL_CAP_MIN}_min",
                    "fire_type_p90_min", "fire_type_share_within_target_gfr", "fire_type_share_within_target_other_side",
                    "structure_fire_mean_min", "structure_fire_median_min", "assembly_median_min_line_1", "assembly_median_min_line_2",
                    "suppression_committed_share", "suppression_committed_share_max", "suppression_committed_peak_hour_mean"]   # [DESIGN] outcomes summarised per parameter

# --- C, every scenario
STAGE_SEED_RULE = "numpy SeedSequence([random_seed, stage_year]).generate_state(1)[0]"  # [DESIGN] the documented derivation of a stage's seed
NOISE_REPLICATES = 50                                                                 # [DESIGN] research lead: runs of real_medium_ageing at 2025 with other seeds
NOISE_TARGET_SHARE_OF_IQR = 0.25                                                      # [DESIGN] research lead: days needed = days of a run x (noise sd / (this x the 2025 training interquartile range))^2
NOISE_STAGE_YEAR = 2025                                                               # [DESIGN]
MAIN_OUTCOMES = V6_MAIN_OUTCOMES                                                      # [DESIGN] the outcomes summarised by set and stage
ILLUSTRATION_REAL_SCENARIO = "real_medium_ageing"                                     # [DESIGN] research lead: the official medium projection is one of the two page examples
ILLUSTRATION_TRAINING_RULE = "growth_20yr"                                            # [DESIGN] research lead: the other example is the training row with the largest value of this parameter
ILLUSTRATION_TRACT_STAGES = [2025, 2045]                                              # [DESIGN] stage years of the tract-level arrivals (from the full generated year of the stage)
MIN_TRACT_CALLS = 10                                                                  # [DESIGN] a tract with fewer fire-type calls gets no mean arrival (its count is kept)
QUANTILES = {"min": 0.0, "q25": 0.25, "median": 0.5, "q75": 0.75, "max": 1.0}         # [DESIGN] summary statistics by set and stage

OUTPUT_FILES = {                                                                      # [DESIGN] file -> what one row is
    "v4_reproduction.csv": "one measure of one generated real-2025 year or of a reference (record; record as synthetic calls, default rule); unit_id names the unit of suppression_committed_share_max",
    "v4_summary.csv": "one measure: the references, mean and range over the 20 generated years, whether the record lies inside",
    "v4_generated_years_check.csv": "one saved generated year: whether provenance.json and the file's own metadata say the present generator produced it",
    "v4_diagnosis.csv": "one reading of the V4 diagnosis: closest unit that may go at the new and the template's time, or runs left out, by source",
    "v4_record_tail.csv": "one reading of the record's tail at fire-type calls: the longest first suppression arrival (call group, side, hour) and counts of late templates",
    "v4_before_after.csv": "one measure and reference of V4: the value of the first version of the generator and of this batch, and what changed",
    "v4_summary_previous_batch.csv": "one measure of the V4 summary of the batch before this one (frozen copy; the notebook compares the two)",
    "v4_summary_first_generator_version.csv": "one measure of the V4 summary of the first version of the generator (frozen record; input of v4_before_after.csv)",
    "v4_overlap_diagnosis.csv": "one time (own, random day) and pool: share of the record's calls that are not fire-type whose closest unit of the requested pool was committed in the record at that moment",
    "v6_screening.csv": "one outcome of one variation (or the baseline): status, mean over seeds, mean paired difference, its standard error, paired flag, earlier ratio and flag",
    "v6_summary.csv": "one parameter: status, the outcomes it moves and by how much, flags under each rule",
    "scenario_outcomes_current_system.parquet": "one scenario at one stage year: the outcome scalars on the 28 shared days",
    "scenario_outcomes_failures.csv": "one failed task of part C (scenario or noise run): task id and the last line of its error; written even when empty",
    "unit_committed_shares.parquet": "one suppression unit in one run (V4 year or reference, V6, part C): in-service hours and share of the run's hours, committed hours, committed share, whether it may take the maximum",
    "scenario_outcomes_summary.csv": "one set x stage year x main outcome: minimum, quartiles, maximum",
    "scenario_outcomes_real_percentiles.csv": "one real scenario x stage year x main outcome: value and percentile in the training set",
    "scenario_outcomes_noise.csv": "one main outcome: mean and standard deviation over the noise seeds of real_medium_ageing at 2025 (28 days), days needed, the largest raise by one call",
    "scenario_outcomes_noise_runs.csv": "one noise run: fire-type calls reached, plain and restricted mean, the largest single arrival and how much it raises the mean",
    "scenario_runs_validation.csv": "one headline number of tests V4 and V6",
    "illustration_stages.csv": "one example scenario at one stage year: residents, new dwellings, expected calls a year by kind, outcomes of one full generated year",
    "illustration_tract_growth.csv": "one example scenario and 2020 tract: residents 2025 and 2045, new dwellings built by 2045",
    "illustration_tract_arrival.csv": "one example scenario, stage year (2025, 2045) and tract: fire-type calls and their mean first suppression arrival in one generated year",
    "scenario_runs_inputs.csv": "one file in the task fingerprint: path, bytes, SHA-256, why it is listed",
    "scenario_runs_files.csv": "one output file of this module",
}

WORKER = {}                                                                           # the objects one worker process loads once (init_worker)


# ----------------------------------------------------------------------------------------------------------------------
# Shared inputs
# ----------------------------------------------------------------------------------------------------------------------

def load_zones():
    """Read the zone flags of every 2020 block.

    Input
        none
    Output
        The flags (DataFrame indexed by census_block, columns ZONES, bool).
    Example
        load_zones().sum() -> zone_core 2,7xx, ...
    """
    zones = pd.read_csv(BLOCK_ZONES_CSV, dtype={"census_block": str, "census_tract": str}).set_index("census_block")
    return zones[ZONES].astype(bool)


def suppression_service_hours(world):
    """Hours each suppression unit is in service on each day of fiscal year 2025 (roster, service window, hours of day).

    outcome_scalars divides the committed time by these hours.

    Input
        world : the world from simulator_link.load_calibrated
    Output
        A table (DataFrame, one row per day from DAY_ZERO, one column per suppression unit, hours from 0 to 24).
    Example
        suppression_service_hours(world).loc[pd.Timestamp("2025-01-15"), "E1"] -> 24.0
    """
    units = world["units"][world["units"]["unit_class"] == SUPPRESSION_CLASS]
    days = pd.date_range(DAY_ZERO, periods=len(next(iter(world["service"].values()))["days"]), freq="D")
    day_start = (np.arange(len(days)) * SECONDS_PER_DAY)[:, None]
    columns = {}
    for unit_id, pool in zip(units["unit_id"], units["request_pool"]):
        arrays = world["service"][pool]
        position = arrays["unit_ids"].index(unit_id)
        start = np.maximum(day_start[:, 0] + arrays["hour_from"][:, position] * SECONDS_PER_HOUR, arrays["from_s"][position])
        end = np.minimum(day_start[:, 0] + arrays["hour_to"][:, position] * SECONDS_PER_HOUR, arrays["to_s"][position])
        columns[unit_id] = np.where(arrays["days"][:, position], np.clip(end - start, 0, None), 0.0) / SECONDS_PER_HOUR
    return pd.DataFrame(columns, index=days)


def call_attributes(calls, zones, call_types):
    """The per-call attributes outcome_scalars needs: call group, call type, period, side of the location and zones of
    the block. The call type (protocol, structure fire) is the template's, read from the record, so a call keeps it
    when the simulation drops every one of its requests (it then stays a call of its type that no unit reached).

    Input
        calls      : one row per call (DataFrame with call_id, template_incident_id, call_time, call_group, longitude,
                     latitude, census_block), e.g. a generated year
        zones      : the zone flags (from load_zones)
        call_types : the record's incident outcomes (measures.incident_outcomes of the record, indexed by incident id;
                     WORKER["record_outcomes"]): protocol and structure_fire of every template
    Output
        One row per call (DataFrame indexed by call id): call_group, protocol (str, e.g. "F52"), structure_fire (bool),
        period ("fitting months"/"check months", from call_time), side ("GFR"/"ACFR", simulator_link.side_of_locations),
        census_block, and one bool column per zone of ZONES.
    Example
        call_attributes(pd.read_parquet(GENERATED_YEARS[0]), zones, WORKER["record_outcomes"])["protocol"].str.startswith("F").sum() -> about 9,870
    """
    templates = pd.Series(calls["template_incident_id"].to_numpy())
    table = pd.DataFrame({"call_group": calls["call_group"].to_numpy(),
                          "protocol": templates.map(call_types["protocol"]).astype(str).to_numpy(),
                          "structure_fire": templates.map(call_types["structure_fire"]).fillna(False).astype(bool).to_numpy(),
                          "period": measures.assign_period(pd.Series(pd.to_datetime(calls["call_time"]).to_numpy())).to_numpy(),
                          "side": simulator_link.side_of_locations(calls["longitude"], calls["latitude"]),
                          "census_block": calls["census_block"].to_numpy(dtype=object)}, index=pd.Index(calls["call_id"].to_numpy(), name="call_id"))
    flags = zones.reindex(table["census_block"]).fillna(False).astype(bool).set_axis(table.index)
    return table.join(flags)


def hour_bins_committed(starts_s, ends_s, keys=None):
    """Spread committed intervals over clock hours: the committed seconds in each hour bin since DAY_ZERO.

    Input
        starts_s, ends_s : interval bounds, seconds since DAY_ZERO (arrays of equal length, end > start)
        keys             : optional label per interval (array, e.g. the unit id); the seconds are then kept apart by label
    Output
        A Series with the committed seconds, indexed by hour bin (int, hours since DAY_ZERO), or by (key, hour bin)
        when keys are given.
    Example
        hour_bins_committed(np.array([1800.0]), np.array([5400.0])).to_dict() -> {0: 1800.0, 1: 1800.0}
        hour_bins_committed(np.array([1800.0]), np.array([5400.0]), np.array(["E1"])).to_dict() -> {("E1", 0): 1800.0, ("E1", 1): 1800.0}
    """
    first, last = np.floor(starts_s / SECONDS_PER_HOUR).astype(int), np.floor((ends_s - HOUR_EDGE_TOLERANCE_S) / SECONDS_PER_HOUR).astype(int)
    counts = last - first + 1
    interval = np.repeat(np.arange(len(starts_s)), counts)
    bins = first[interval] + (np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts))
    covered = np.minimum(ends_s[interval], (bins + 1) * SECONDS_PER_HOUR) - np.maximum(starts_s[interval], bins * SECONDS_PER_HOUR)
    if keys is None:
        return pd.Series(covered).groupby(bins).sum()
    return pd.Series(covered).groupby([np.asarray(keys)[interval], bins]).sum()


def committed_in_days(starts_s, ends_s, days, keys=None):
    """Committed seconds per clock-hour bin, counting only the hours of the given calendar days: a commitment that
    crosses midnight out of a sampled day is cut at midnight.

    outcome_scalars sums it for the committed share (all units, and per unit with keys) and groups it by hour of day.

    Input
        starts_s, ends_s : committed intervals, seconds since DAY_ZERO (arrays)
        days             : the sampled calendar days (DatetimeIndex)
        keys             : optional label per interval (array, e.g. the unit id), as in hour_bins_committed
    Output
        A Series indexed by hour bin (hours since DAY_ZERO), or by (key, hour bin), with the committed seconds, sampled
        days only.
    Example
        one day sampled, a commitment 23:30 to 00:30 -> 1,800 s (in hour bin 23)
    """
    by_bin = hour_bins_committed(np.asarray(starts_s, dtype=float), np.asarray(ends_s, dtype=float), keys)
    day_numbers = set(((pd.DatetimeIndex(days).normalize() - DAY_ZERO).days).tolist())
    return by_bin[np.isin(by_bin.index.get_level_values(-1) // HOURS_PER_DAY, list(day_numbers))]


def first_arrival_stats(minutes, side, prefix, targets=True):
    """Counts, mean, median, 90th percentile and the shares within the two targets of a set of first arrivals.

    Input
        minutes : first arrival per call, minutes from the call (Series; NaN = not reached)
        side    : the side of each call ("GFR"/"ACFR", Series, same index)
        prefix  : the name prefix of the outcomes (str), e.g. "fire_type"
        targets : whether to add the side counts and the shares within the targets (bool)
    Output
        A dict: <prefix>_calls, _calls_with_arrival, _mean_min, _median_min, _p90_min, _max_min,
        _restricted_mean_30_min (mean of min(arrival, TAIL_CAP_MIN)), _share_above_30_min (share above TAIL_CAP_MIN), all
        over the calls reached (30 stands for TAIL_CAP_MIN); with targets also _restricted_mean_30_min_gfr and
        _other_side, _calls_gfr, _calls_with_arrival_gfr, _calls_other_side, _calls_with_arrival_other_side;
        _share_within_target_gfr (arrival within TARGET_GFR_S, calls on GFR's side), _share_within_target_other_side
        (within TARGET_OTHER_SIDE_S, other side), _share_within_target (each call against its side's target), all three
        over the calls reached; and the same three over all calls (_..._all_calls), where a call not reached counts as
        not within target.
    Example
        first_arrival_stats(pd.Series([5.0, 8.0, np.nan]), pd.Series(["GFR"] * 3), "x")
        -> x_share_within_target_gfr 0.5 (1 of 2 reached), x_share_within_target_gfr_all_calls 0.333 (1 of 3)
    """
    reached = minutes.notna()
    values = minutes[reached]
    capped = values.clip(upper=TAIL_CAP_MIN)
    out = {f"{prefix}_calls": int(len(minutes)), f"{prefix}_calls_with_arrival": int(reached.sum()),
           f"{prefix}_mean_min": values.mean(), f"{prefix}_median_min": values.median(), f"{prefix}_p90_min": values.quantile(PERCENTILE_HIGH),
           f"{prefix}_max_min": values.max(), f"{prefix}_restricted_mean_{TAIL_CAP_MIN}_min": capped.mean(),
           f"{prefix}_share_above_{TAIL_CAP_MIN}_min": float((values > TAIL_CAP_MIN).mean()) if len(values) else np.nan}
    if not targets:
        return out
    target_min = np.where(side == GFR_LABEL, TARGET_GFR_S, TARGET_OTHER_SIDE_S) / SECONDS_PER_MINUTE
    within = minutes <= target_min                               # NaN (not reached) compares False: not within target
    gfr = side == GFR_LABEL
    share = lambda rows: float(within[rows].mean()) if rows.any() else np.nan   # noqa: E731
    for label, on_side in [("gfr", gfr), ("other_side", ~gfr)]:
        out[f"{prefix}_calls_{label}"], out[f"{prefix}_calls_with_arrival_{label}"] = int(on_side.sum()), int((on_side & reached).sum())
        out[f"{prefix}_restricted_mean_{TAIL_CAP_MIN}_min_{label}"] = minutes[on_side & reached].clip(upper=TAIL_CAP_MIN).mean()
    out.update({f"{prefix}_share_within_target_gfr": share(gfr & reached), f"{prefix}_share_within_target_other_side": share(~gfr & reached),
                f"{prefix}_share_within_target": share(reached),
                f"{prefix}_share_within_target_gfr_all_calls": share(gfr), f"{prefix}_share_within_target_other_side_all_calls": share(~gfr),
                f"{prefix}_share_within_target_all_calls": share(pd.Series(True, index=minutes.index))})
    return out


def outcome_scalars(table, calls, assembly, days, service_hours, unit_service_hours):
    """The outcome function: describe one simulated (or recorded) set of calls by scalars.

    Every part of the study scores a set of calls with it, so the record, the generated years and the scenarios are
    measured the same way.

    Input
        table              : the dispatch table (DataFrame, one row per run: incident_id, unit_id, unit_class,
                             call_received_at, dispatched_at, arrived_at, cleared_at, protocol, problem_text, ... as
                             measures.incident_outcomes needs)
        calls              : the calls to describe (DataFrame from call_attributes, indexed like the table's incident_id);
                             runs of other incidents are ignored; the call type (protocol, structure fire) is read from
                             it, so a call left without any run still counts, as a call no unit reached
        assembly           : "all units in place" per structure fire (DataFrame with incident_id, line, minutes)
        days               : the calendar days of the set (DatetimeIndex); time measures count committed time on these
                             days only (a commitment crossing midnight into a day that is not in the set is cut there)
        service_hours      : the in-service hours per day and suppression unit of the calibration roster (from
                             suppression_service_hours(world)): the fixed yardstick of suppression_committed_share
        unit_service_hours : the same table for the roster the run used (the synthetic roster for synthetic calls, the
                             calibration roster for the record): the yardstick of each unit's own share
    Output
        Two objects.
        scalars (dict):
        - calls_<group>, runs_<group> per call group (runs: every request of the call except ambulance, community-health
          and unknown-role runs), calls_total, runs_total;
        - first suppression arrival (first_arrival_stats: counts by side, mean, median, P90, largest, restricted mean
          (arrivals counted up to TAIL_CAP_MIN), share above TAIL_CAP_MIN, shares within target over the calls reached
          and over all calls) for "fire_type" (protocol F), "structure_fire" and each line
          ("structure_fire_line_1" / "_line_2", the line of the assembly table: every recorded unit arrived or not), and
          for fire-type calls per zone: fire_type_<zone>_... for each zone of ZONES and "none";
        - not_fire_type_first_fire_based_calls, _calls_with_arrival, _mean_min, _median_min, _p90_min: the first
          fire-based unit at calls whose protocol does not start with F (medical calls, accidents, alarms, ...);
        - assembly_median_min_line_1 / _line_2 (median minutes until all required units except the ambulance are in
          place, fires where they were; assembly_without_ambulances) and assembly_fires_line_1 / _line_2,
          assembly_filled_line_1 / _line_2;
        - suppression_committed_share (union of each suppression unit's dispatch-to-clear time, clipped to the days, over
          its in-service hours (by design the calibration roster's hours: a fixed yardstick, the same for every run)
          on the days), suppression_committed_share_max (the largest share of one unit among the units that may take it,
          unit_shares),
          suppression_committed_hour_00 ... _23 (mean suppression units committed at once in each clock hour),
          suppression_committed_peak_hour_mean (the largest of those).
        unit_shares (DataFrame, one row per suppression unit in service on the days or committed on them): unit_id,
        hours_in_service (unit_service_hours on the days), service_share (hours_in_service over the hours of the days),
        committed_hours (its merged dispatch-to-clear time on the days), committed_share (committed over in service;
        NaN without in-service hours; it can pass 1 when a unit stays committed past the end of its service hours),
        can_take_maximum (service_share at least LARGEST_SHARE_MIN_SERVICE).
    Example
        scalars, unit_shares = outcome_scalars(table, calls, assembly, days, service_hours, service_hours)
        scalars["fire_type_median_min"] -> about 7.6; unit_shares.nlargest(1, "committed_share")
    """
    table = table[table["incident_id"].isin(calls.index)]
    out = {}
    counted = ~table["unit_class"].isin(NOT_COUNTED_RUN_CLASSES)
    run_group = table.loc[counted, "incident_id"].map(calls["call_group"])
    for group, count in calls["call_group"].value_counts().sort_index().items():
        out[f"calls_{group}"] = int(count)
        out[f"runs_{group}"] = int((run_group == group).sum())
    out["calls_total"], out["runs_total"] = int(len(calls)), int(counted.sum())
    outcomes = measures.incident_outcomes(table, verbose=False).reindex(calls.index)
    minutes, side = outcomes["first_suppression_min"], calls["side"]
    fire_type = calls["protocol"].str.startswith(FIRE_PROTOCOL_LETTER).to_numpy()  # the template's type: a call that lost every run keeps it
    structure = calls["structure_fire"].to_numpy()
    out.update(first_arrival_stats(minutes[fire_type], side[fire_type], "fire_type"))
    out.update(first_arrival_stats(minutes[structure], side[structure], "structure_fire"))
    out.update(first_arrival_stats(outcomes["first_fire_based_min"][~fire_type], side[~fire_type], "not_fire_type_first_fire_based", targets=False))
    line_of_fire = calls.index.map(assembly.drop_duplicates("incident_id").set_index("incident_id")["line"]).to_numpy()
    for line in ASSEMBLY_LINES:                                  # line 1 and line 2 fires come from different generator rules
        on_line = structure & (line_of_fire == line)
        out.update(first_arrival_stats(minutes[on_line], side[on_line], f"structure_fire_line_{line}"))
    for zone in ZONES + [NO_ZONE]:
        in_zone = (~calls[ZONES].any(axis=1) if zone == NO_ZONE else calls[zone]).to_numpy() & fire_type
        out.update(first_arrival_stats(minutes[in_zone], side[in_zone], f"fire_type_{zone}"))
    fires = assembly[assembly["incident_id"].isin(calls.index)]
    for line in ASSEMBLY_LINES:
        part = fires.loc[fires["line"] == line, "minutes"]
        out[f"assembly_fires_line_{line}"], out[f"assembly_filled_line_{line}"] = int(len(part)), int(part.notna().sum())
        out[f"assembly_median_min_line_{line}"] = part.median()
    suppression = table[(table["unit_class"] == SUPPRESSION_CLASS) & table["unit_id"].notna()]
    intervals = measures.committed_intervals(suppression)
    starts = (intervals["start"] - DAY_ZERO).dt.total_seconds().to_numpy()
    ends = (intervals["end"] - DAY_ZERO).dt.total_seconds().to_numpy()
    keep = ends > starts
    hours_in_service = float(service_hours.loc[pd.DatetimeIndex(days).normalize()].to_numpy().sum())
    by_bin = committed_in_days(starts[keep], ends[keep], days)
    out["suppression_committed_share"] = float(by_bin.sum() / SECONDS_PER_HOUR / hours_in_service)
    by_unit = committed_in_days(starts[keep], ends[keep], days, keys=intervals["unit_id"].to_numpy()[keep])
    committed_hours = by_unit.groupby(level=0).sum() / SECONDS_PER_HOUR
    unit_hours = unit_service_hours.loc[pd.DatetimeIndex(days).normalize()].sum()
    unit_ids = unit_hours[unit_hours > 0].index.union(committed_hours.index)
    unit_shares = pd.DataFrame({"unit_id": unit_ids, "hours_in_service": unit_hours.reindex(unit_ids, fill_value=0.0).to_numpy(),
                                "committed_hours": committed_hours.reindex(unit_ids, fill_value=0.0).to_numpy()})
    unit_shares.insert(2, "service_share", unit_shares["hours_in_service"] / (HOURS_PER_DAY * len(days)))
    unit_shares["committed_share"] = (unit_shares["committed_hours"] / unit_shares["hours_in_service"]).where(unit_shares["hours_in_service"] > 0)
    unit_shares["can_take_maximum"] = unit_shares["service_share"] >= LARGEST_SHARE_MIN_SERVICE
    out["suppression_committed_share_max"] = float(unit_shares.loc[unit_shares["can_take_maximum"], "committed_share"].max())
    by_hour = by_bin.groupby(by_bin.index % HOURS_PER_DAY).sum().reindex(range(HOURS_PER_DAY), fill_value=0.0) / (SECONDS_PER_HOUR * len(days))
    for hour, value in by_hour.items():
        out[f"suppression_committed_hour_{hour:02d}"] = float(value)
    out["suppression_committed_peak_hour_mean"] = float(by_hour.max())
    return out, unit_shares


def record_attributes(templates_table, zones, call_types):
    """The call attributes of the record's own calls: the call layer's templates (located FY2025 incidents with a
    fire-based unit), each its own template, with their call group, type and block.

    Input
        templates_table : call_generator_templates.parquet (DataFrame)
        zones           : the zone flags (from load_zones)
        call_types      : the record's incident outcomes (WORKER["record_outcomes"])
    Output
        The attributes (DataFrame from call_attributes, indexed by incident id).
    Example
        record_attributes(pd.read_parquet(TEMPLATES_PARQUET), zones, WORKER["record_outcomes"]).shape[0] -> 42856
    """
    calls = templates_table.rename(columns={"call_received_at": "call_time"}).assign(call_id=templates_table["template_incident_id"])
    return call_attributes(calls, zones, call_types)


def assembly_without_ambulances(record_table, simulated_table):
    """"All units in place" at every structure fire, as measures.assembly_per_fire computes it, but with the ambulance
    slots (AMBULANCE_SLOTS) left out of the requirement: synthetic scenarios have no ambulance runs, so the printed line-1
    rows (which ask for a rescue) could never be filled. The record and every simulation are measured with this rule.

    Input
        record_table    : the dispatch table that gives each fire's problem text, side and line (the record, or the
                          template's recorded rows moved to the synthetic call: scenario["template_record"])
        simulated_table : the dispatch table whose arrivals fill the slots (the same incidents)
    Output
        One row per structure fire (DataFrame): incident_id, line (1: every recorded unit arrived, 2: otherwise), slots,
        minutes (from the call until the arrived units fill the slots; NaN when they never do).
    Example
        assembly_without_ambulances(world["dispatches"], world["dispatches"]).groupby("line")["minutes"].median()
    """
    response_matrix = pd.read_csv(run_calibration.RESPONSE_MATRIX_CSV)
    fires = record_table[record_table["problem_text"].isin(measures.STRUCTURE_FIRE_TEXTS)]
    simulated = dict(tuple(simulated_table[simulated_table["incident_id"].isin(fires["incident_id"])].groupby("incident_id", sort=False)))
    rows = []
    for incident_id, record_rows in fires.groupby("incident_id", sort=False):
        group = "GFR" if record_rows["jurisdiction"].iloc[0] == GFR_LABEL else "outside GFR"
        line = 1 if record_rows["arrived_at"].notna().all() else 2
        slots, _ = measures.fire_requirement(record_rows["problem_text"].iloc[0], group, line, response_matrix)
        slots = [slot for slot in slots if slot not in AMBULANCE_SLOTS]
        fire_rows = simulated.get(incident_id, simulated_table.iloc[:0])
        rows.append({"incident_id": incident_id, "line": line, "slots": len(slots),
                     "minutes": measures.assembly_minutes(fire_rows, record_rows["call_received_at"].min(), slots, group)})
    return pd.DataFrame(rows, columns=["incident_id", "line", "slots", "minutes"])


def structure_fire_closest_network_s(world, scenario):
    """The mean free-flow network seconds from the home of the closest unit that may go (in service at the call's time,
    allowed by the agency line) to each structure fire, on each side: the quantity that the placement of structure
    fires moves. The closest unit is that of the call's first suppression run with a policy decision.

    Input
        world    : the world whose road network and homes are used (the calibrated or the synthetic world)
        scenario : the scenario whose travel matrix says which units may go (the calibration's templates, or a synthetic
                   scenario)
    Output
        A dict: structure_fire_closest_network_s_gfr, structure_fire_closest_network_s_other_side (seconds, means over
        the structure fires of each side; side = simulator_link.side_of_locations), structure_fire_closest_calls.
    Example
        structure_fire_closest_network_s(world, templates)["structure_fire_closest_network_s_gfr"] -> about 200
    """
    runs, dispatches = scenario["runs"], scenario["dispatches"]
    decided = (~scenario["keep_recorded"] & runs["request_pool"].isin(SUPPRESSION_POOLS)).to_numpy() \
        & dispatches["problem_text"].isin(measures.STRUCTURE_FIRE_TEXTS).to_numpy()
    first = runs[decided].reset_index().sort_values(["incident_id", "dispatched_at", "index"], kind="stable").groupby("incident_id").first()["index"]
    travel = scenario["travel"].loc[first]
    found = travel.notna().any(axis=1).to_numpy()
    rows, closest = first[found], travel[found].idxmin(axis=1)
    nodes = scenario["call_nodes"].loc[rows, "node"].astype("int64").to_numpy()
    seconds = np.array([world["seconds_from_node"](int(world["home_nodes"][unit_id]))[world["node_position"][node]]
                        for unit_id, node in zip(closest, nodes)])
    side = simulator_link.side_of_locations(dispatches.loc[rows, "incident_lon"], dispatches.loc[rows, "incident_lat"])
    return {"structure_fire_closest_network_s_gfr": float(seconds[side == GFR_LABEL].mean()) if (side == GFR_LABEL).any() else np.nan,
            "structure_fire_closest_network_s_other_side": float(seconds[side != GFR_LABEL].mean()) if (side != GFR_LABEL).any() else np.nan,
            "structure_fire_closest_calls": int(len(rows))}


def simulate_calls(world, templates, calls, verbose=False):
    """Simulate a set of synthetic calls under the default rule and return what the outcome function and V4 need.

    Input
        world            : the synthetic world (simulator_link.synthetic_world; WORKER["synthetic_world"]), whose
                           roster of synthetic days decides which rarely seen vehicles are in service
        templates        : from simulator_link.load_calibrated
        calls            : synthetic calls (DataFrame with simulator_link.SYNTHETIC_CALL_COLUMNS)
        verbose          : whether to print the scenario and the replay (bool)
    Output
        A dict: scenario, replay, report, seconds (run_calibration.replay_scenario), table (dispatch table), assembly
        (from assembly_without_ambulances, with the template's line and requirement).
    Example
        run = simulate_calls(world, templates, calls); run["table"].head()
    """
    world = simulator_link.with_on_view(world)
    scenario = simulator_link.build_synthetic_scenario(world, templates, calls, keep_recorded_from_template=False, verbose=verbose)
    run = run_calibration.replay_scenario(world, scenario, verbose)
    table = measures.simulated_dispatch_table(scenario["dispatches"], run["replay"], world["units"], verbose=False)
    return {**run, "table": table, "assembly": assembly_without_ambulances(scenario["template_record"], table)}


# ----------------------------------------------------------------------------------------------------------------------
# V4 measures that need the record
# ----------------------------------------------------------------------------------------------------------------------

def curve_shares(minutes):
    """The share of calls reached within each minute of the calibration's grid (denominator: every call given).

    Input
        minutes : first suppression arrival per call (Series; NaN = never)
    Output
        The shares on measures.RESPONSE_GRID_MINUTES (array).
    Example
        curve_shares(pd.Series([1.0, np.nan]))[measures.RESPONSE_GRID_MINUTES == 2.0] -> [0.5]
    """
    reached = np.sort(minutes.dropna().to_numpy())
    return np.searchsorted(reached, measures.RESPONSE_GRID_MINUTES, side="right") / max(len(minutes), 1)


def curve_groups(outcomes, period):
    """The calls of each V4 curve in a period.

    Input
        outcomes : incident outcomes (DataFrame from measures.incident_outcomes, with period, protocol, structure_fire)
        period   : "check months" or "whole year" (str)
    Output
        A dict curve name -> first suppression minutes of its calls (Series).
    Example
        curve_groups(outcomes, "whole year")["study fires"]
    """
    in_period = (outcomes["period"] == period) | (period == "whole year")
    study = outcomes["protocol"].isin(STUDY_FIRE_PROTOCOLS).fillna(False)
    structure = outcomes["structure_fire"].fillna(False).astype(bool)
    return {"study fires": outcomes.loc[in_period & study, "first_suppression_min"],
            "structure fires": outcomes.loc[in_period & structure, "first_suppression_min"]}


def v4_record_measures(table, calls, record_outcomes, units, record_table):
    """Curve RMSE of the first suppression arrival against the record (each set over its own calls) and the commitment
    RMSE of suppression units against the record, for one simulated set covering the whole fiscal year.

    Input
        table           : the simulated dispatch table (DataFrame)
        calls           : the simulated calls (DataFrame from call_attributes): the curves take their calls, type and
                          period from it, so a call left without any run counts as never reached
        record_outcomes : the record's incident outcomes (measures.incident_outcomes of the record)
        units           : the fleet (world["units"])
        record_table    : the record (world["dispatches"])
    Output
        A dict: curve_rmse_<study fires|structure fires>_<check months|whole year> and commitment_rmse_suppression_<period>
        (percentage points), spaces as "_".
    Example
        v4_record_measures(run["table"], attributes, record_outcomes, world["units"], world["dispatches"])
    """
    out = {}
    outcomes = measures.incident_outcomes(table, verbose=False).reindex(calls.index)
    outcomes[["protocol", "structure_fire", "period"]] = calls[["protocol", "structure_fire", "period"]]
    for period in V4_PERIODS:
        record_groups, simulated_groups = curve_groups(record_outcomes, period), curve_groups(outcomes, period)
        for curve in V4_CURVES:
            out[f"curve_rmse_{curve}_{period}".replace(" ", "_")] = measures.curve_rmse(curve_shares(record_groups[curve]),
                                                                                         curve_shares(simulated_groups[curve]))
    _, rmse = measures.compare_unit_commitment(record_table, table, units, verbose=False)
    for period in V4_PERIODS:
        out[f"commitment_rmse_suppression_{period}".replace(" ", "_")] = float(
            rmse[(rmse["period"] == period) & (rmse["unit_class"] == SUPPRESSION_CLASS)]["rmse_points"].iloc[0])
    return out


def sampling_floor(record_outcomes, counts, seed=SAMPLING_FLOOR_SEED):
    """The curve RMSE that sampling alone gives: a resample (with replacement) of the record's own calls of a curve,
    of the size a generated year has, against the record; mean and 95th percentile over SAMPLING_FLOOR_DRAWS draws.

    Input
        record_outcomes : the record's incident outcomes
        counts          : calls per curve and period in a generated year (dict (curve, period) -> int)
        seed            : the seed of the draws (int)
    Output
        A dict: sampling_floor_<curve>_<period>_mean and _p95.
    Example
        sampling_floor(record_outcomes, {("structure fires", "whole year"): 400})
    """
    rng = np.random.default_rng(seed)
    out = {}
    for (curve, period), size in counts.items():
        values = curve_groups(record_outcomes, period)[curve]
        reference = curve_shares(values)
        draws = [measures.curve_rmse(reference, curve_shares(pd.Series(rng.choice(values.to_numpy(), size=size)))) for _ in range(SAMPLING_FLOOR_DRAWS)]
        key = f"sampling_floor_{curve}_{period}".replace(" ", "_")
        out[f"{key}_mean"], out[f"{key}_p95"] = float(np.mean(draws)), float(np.quantile(draws, 0.95))
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Worker processes
# ----------------------------------------------------------------------------------------------------------------------

def init_worker(load_generator=False, inputs_digest=None):
    """Load once, in a worker process (or the main process), every object a task needs, tied to the input files: the
    objects are kept with the input fingerprint they were loaded under and are loaded again when it differs.

    Input
        load_generator : whether to load the call layer's inputs (needed by tasks that generate calls)
        inputs_digest  : the input fingerprint of the batch (str; run_tasks passes it to its workers), or None to
                         fingerprint the files here (about 2 s)
    Output
        None; WORKER holds world, templates, zones, service_hours (the calibration roster's in-service hours, the fixed
        yardstick of the committed share), record_outcomes, synthetic_world (simulator_link.synthetic_world: the roster
        of synthetic days, used for every synthetic simulation), synthetic_service_hours (its in-service hours, the
        yardstick of each unit's share in a synthetic run) and, when asked, generator_inputs.
    Example
        init_worker(load_generator=True)
    """
    digest = inputs_digest or input_fingerprint(fingerprint_inputs())
    if WORKER.get("inputs_digest") != digest:                    # first call, or an input file changed: drop every loaded object
        WORKER.clear()
        WORKER["inputs_digest"] = digest
    if "world" not in WORKER:
        world, templates = simulator_link.load_calibrated(verbose=False)
        synthetic_world = simulator_link.synthetic_world(world, templates, verbose=False)
        WORKER.update(world=world, templates=templates, zones=load_zones(), service_hours=suppression_service_hours(world),
                      record_outcomes=measures.incident_outcomes(world["dispatches"], verbose=False),
                      synthetic_world=synthetic_world, synthetic_service_hours=suppression_service_hours(synthetic_world))
    if load_generator and "generator_inputs" not in WORKER:
        WORKER["generator_inputs"] = call_generator.load_generator_inputs()


def read_block_state(scenario_id, stage_year):
    """Read one scenario's block state at one stage year from population_housing.parquet (one row group per scenario).

    Input
        scenario_id : e.g. "real_medium_ageing" (str)
        stage_year  : e.g. 2045 (int)
    Output
        The block state (DataFrame, one row per kept block, the parquet's columns).
    Example
        read_block_state("real_medium_ageing", 2045).shape -> (4695, 20)
    """
    table = pq.read_table(POPULATION_HOUSING_PARQUET, filters=[("scenario_id", "=", scenario_id), ("stage_year", "=", stage_year)])
    return table.to_pandas()


def stage_seed(random_seed, stage_year):
    """The seed of one scenario's stage year (STAGE_SEED_RULE).

    Input
        random_seed : the scenario's random_seed (int)
        stage_year  : 2025 to 2045 (int)
    Output
        The seed (int, 0 to 2**32 - 1).
    Example
        stage_seed(1442326805, 2025) -> a fixed int
    """
    return int(np.random.SeedSequence([int(random_seed), int(stage_year)]).generate_state(1)[0])


def task_calls(task):
    """The synthetic calls of a task and the days they cover.

    Kinds of task (task["calls_source"]):
    - "file": the calls saved in task["calls_file"] (a generated year; the whole fiscal year);
    - "record": the record's located calls as synthetic calls at their own time and place (simulator_link.record_calls);
    - "record on random days": the same calls moved to random days (shuffle_days, task["seed"]);
    - "record whole days permuted": the same calls, all calls of a recorded day moved together to another day
      (permute_days, task["seed"]);
    - "generate": call_generator.generate_calls for task["scenario"], its block state (task["block_state"], or
      task["block_state_key"] read from population_housing.parquet), task["stage_year"], task["days"] and task["seed"].

    Input
        task : a task dict (see run_task)
    Output
        Two objects: the calls (DataFrame with the synthetic-call columns) and the days (DatetimeIndex).
    Example
        calls, days = task_calls({"calls_source": "record"})
    """
    whole_year = pd.date_range(DAY_ZERO, periods=len(WORKER["service_hours"]), freq="D")
    if task["calls_source"] == "file":
        return pd.read_parquet(task["calls_file"]), whole_year
    if task["calls_source"] == "record":
        return simulator_link.record_calls(WORKER["world"], WORKER["templates"], verbose=False), whole_year
    if task["calls_source"] == "record on random days":
        return shuffle_days(simulator_link.record_calls(WORKER["world"], WORKER["templates"], verbose=False), task["seed"]), whole_year
    if task["calls_source"] == "record whole days permuted":
        return permute_days(simulator_link.record_calls(WORKER["world"], WORKER["templates"], verbose=False), task["seed"]), whole_year
    state = task["block_state"] if "block_state" in task else read_block_state(*task["block_state_key"])
    days = pd.DatetimeIndex(task["days"])
    return call_generator.generate_calls(task["scenario"], state, task["stage_year"], days, task["seed"], inputs=WORKER["generator_inputs"]), days


def run_task(task):
    """Run one task in a worker: get its calls (task_calls), simulate them under the default rule, and score them with
    the outcome function.

    Input
        task : a dict with task_id, calls_source ("file", "record", "record on random days" or "generate") and the keys
               that source needs (task_calls); v4 (bool) adds the V4 record measures; tract_arrivals (bool) adds the
               fire-type arrivals per tract (tract_arrivals) as result["tracts"].
    Output
        A dict: task_id, outcomes (dict of scalars from outcome_scalars, plus the V4 measures when asked, plus
        requests_dropped_no_unit_in_service (template runs left out because no unit of their pool was in service and
        allowed at the moved dispatch time), calls_side_differs_from_template (calls whose location lies on the other
        side than their template's; their requests stay the template's) and replay_seconds), unit_shares (the unit
        table of outcome_scalars as a list of dicts), seconds, calls (number), error (None, or the traceback text when
        the task failed).
    Example
        run_task({"task_id": "v4|seed1000", "calls_source": "file", "calls_file": str(GENERATED_YEARS[0]), "v4": True})
    """
    started = time.time()
    try:
        init_worker(load_generator=task["calls_source"] == "generate", inputs_digest=task.get("inputs_digest"))
        world, templates = WORKER["world"], WORKER["templates"]
        calls, days = task_calls(task)
        run = simulate_calls(WORKER["synthetic_world"], templates, calls)
        if task["calls_source"].startswith("record"):            # the record's calls: attributes of the templates (fire-based, located)
            attributes = record_attributes(pd.read_parquet(TEMPLATES_PARQUET), WORKER["zones"], WORKER["record_outcomes"])
            attributes = attributes.loc[attributes.index.intersection(calls["call_id"])]
        else:
            attributes = call_attributes(calls, WORKER["zones"], WORKER["record_outcomes"])
        outcomes, unit_shares = outcome_scalars(run["table"], attributes, run["assembly"], days, WORKER["service_hours"], WORKER["synthetic_service_hours"])
        outcomes.update(structure_fire_closest_network_s(WORKER["synthetic_world"], run["scenario"]))
        if task.get("v4"):
            outcomes.update(v4_record_measures(run["table"], attributes, WORKER["record_outcomes"], world["units"], world["dispatches"]))
        outcomes.update(closest_unit_committed(run, attributes))
        outcomes["requests_dropped_no_unit_in_service"] = int((run["scenario"]["dropped"]["reason"] == simulator_link.NO_UNIT_REASON).sum())
        outcomes["calls_side_differs_from_template"] = int(run["scenario"]["side_mismatches"])
        outcomes["replay_seconds"] = run["seconds"]
        result = {"task_id": task["task_id"], "outcomes": outcomes, "unit_shares": unit_shares.to_dict("records"),
                  "seconds": time.time() - started, "calls": len(calls), "error": None}
        if task.get("record_overlap"):
            result["overlap"] = record_overlap(run, attributes, calls, world).to_dict("records")
        if task.get("tract_arrivals"):
            result["tracts"] = tract_arrivals(run["table"], calls, attributes).to_dict("records")
        return result
    except Exception:                                            # a failed task is recorded and the batch goes on
        return {"task_id": task["task_id"], "outcomes": {}, "seconds": time.time() - started, "calls": np.nan, "error": traceback.format_exc()}


def fingerprint_inputs():
    """The files a task's result may depend on, by a rule rather than a hand list:
    1. code: every .py file of FINGERPRINT_CODE_DIRS (the scenario modules and the simulator package);
    2. data: every file of research_v3/data and its subfolders (the calibration tables, the scenario tables of the
       other agents, the generated years and their provenance.json), except the outputs of this module and of
       simulator_link and the task cache;
    3. raw and derived files: every existing file named by a path constant (a module-level Path) of TASK_MODULES or of
       this module, such as the road network, the city limits, the 2020 blocks and the address points;
    4. call_generator.input_files(), the call layer's own list (already inside 2 and 3; listed to be sure).
    Recording the files a dry task opens was not used: parquet and GeoPackage files are opened inside pyarrow and GDAL,
    which Python's audit hooks do not see. The rule lists more than a task reads (another agent's check table, say),
    so a change to such a file reruns the tasks: the safe direction.

    Input
        none
    Output
        One row per file (DataFrame, sorted by path): path (relative to the project root, str), bytes (int), sha256
        (hex str), listed_because (str: "code", "research_v3/data", "path constant <module>.<NAME>" or
        "call_generator.input_files").
    Example
        fingerprint_inputs().query("path.str.endswith('address_points.csv')")["listed_because"] -> "path constant call_generator.ADDRESS_POINTS_CSV"
    Raises
        RuntimeError when a file of FINGERPRINT_MUST_COVER is not listed.
    """
    own_outputs = {(OUTPUT_DIR / name).resolve() for name in list(OUTPUT_FILES) + list(simulator_link.OUTPUT_FILES)}
    listed = {}
    for folder in FINGERPRINT_CODE_DIRS:
        for path in sorted(folder.glob("*.py")):
            listed[path.resolve()] = "code"
    for path in sorted(FINGERPRINT_DATA_DIR.rglob("*")):
        if path.is_file() and not path.name.startswith(".") and TASK_CACHE_DIR not in path.parents:
            listed.setdefault(path.resolve(), "research_v3/data")
    modules = {name: importlib.import_module(name) for name in TASK_MODULES} | {__name__: sys.modules[__name__]}
    for name, module in modules.items():
        for constant, value in vars(module).items():
            if isinstance(value, Path) and value.is_file() and PROJECT_ROOT in value.resolve().parents:
                listed.setdefault(value.resolve(), f"path constant {name}.{constant}")
    for path in call_generator.input_files():
        listed.setdefault(Path(path).resolve(), "call_generator.input_files")
    listed = {path: because for path, because in listed.items() if path not in own_outputs}
    missing = [str(path) for path in FINGERPRINT_MUST_COVER if Path(path).resolve() not in listed]
    if missing:
        raise RuntimeError(f"the task fingerprint misses {missing}")
    rows = []
    for path, because in listed.items():
        with open(path, "rb") as handle:
            rows.append({"path": str(path.relative_to(PROJECT_ROOT)), "bytes": path.stat().st_size,
                         "sha256": hashlib.file_digest(handle, "sha256").hexdigest(), "listed_because": because})
    return pd.DataFrame(rows).sort_values("path", ignore_index=True)


def input_fingerprint(inputs):
    """One digest of every file a task's result may depend on: any change to one of them (or a file added or removed)
    changes the digest, so cached results made before the change are not reused.

    Input
        inputs : the file table from fingerprint_inputs
    Output
        The SHA-256 digest (str) over the (path, sha256) pairs in path order.
    Example
        input_fingerprint(fingerprint_inputs()) -> '3f9a...'
    """
    return hashlib.sha256("\n".join(inputs["path"] + " " + inputs["sha256"]).encode()).hexdigest()


def task_fingerprint(task, inputs_digest):
    """The digest of one task: the input files' digest, the task's own settings (seed, parameters, stage, days, source),
    and the content of a block state passed in the task.

    Input
        task          : a task dict
        inputs_digest : from input_fingerprint
    Output
        The SHA-256 digest (str).
    Example
        task_fingerprint(task, input_fingerprint(fingerprint_inputs()))
    """
    settings = {key: value for key, value in task.items() if key != "block_state"}
    digest = hashlib.sha256((inputs_digest + json.dumps(settings, sort_keys=True, default=str)).encode())
    if "block_state" in task:
        digest.update(pd.util.hash_pandas_object(task["block_state"], index=False).to_numpy().tobytes())
    return digest.hexdigest()


def cache_path(task_id):
    """The cache file of a task (one JSON per finished task in TASK_CACHE_DIR).

    Input
        task_id : e.g. "v6|growth_20yr=high|20251202" (str)
    Output
        The path (Path), e.g. TASK_CACHE_DIR / "v6_growth_20yr_high_20251202.json".
    Example
        cache_path("c|sce1|2025").name -> 'c_sce1_2025.json'
    """
    return TASK_CACHE_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", task_id) + ".json")


def run_tasks(tasks, workers=WORKERS, verbose=VERBOSE, use_cache=True):
    """Run tasks in parallel worker processes and return their results in the order of the tasks.

    A finished task is written to its cache file with its fingerprint; a task whose cache file holds the same
    fingerprint is not run again. So an interrupted batch restarts where it stopped, a repeated batch costs nothing,
    and any change to the code, the data or the task's settings reruns the task. Failed tasks are not cached. The input
    files are fingerprinted again when the tasks are done: when one changed meanwhile (another job rewrote it), the
    results cached by this call are removed and the call raises, because its tasks did not all see the same inputs.

    Input
        tasks     : the tasks (list of dicts for run_task)
        workers   : the number of worker processes (int); the results do not depend on it
        verbose   : whether to print progress and the failures (bool)
        use_cache : whether to reuse and write cached results (bool)
    Output
        A list of result dicts (from run_task), in the order of tasks; reused results carry cached=True.
    Example
        results = run_tasks(v4_tasks())
    """
    started = time.time()
    inputs = fingerprint_inputs()
    write_output(inputs, "scenario_runs_inputs.csv", verbose=False)
    inputs_digest = input_fingerprint(inputs)
    if WORKER.get("inputs_digest", inputs_digest) != inputs_digest:  # objects loaded in this process under other input files
        WORKER.clear()
        print("--- input files changed since this process loaded its world: the loaded objects were dropped (init_worker loads them again)")
    if verbose:
        print(f"--- task fingerprint over {len(inputs)} files ({inputs['bytes'].sum() / 1e6:,.0f} MB): "
              f"{inputs['listed_because'].str.split(' ').str[0].value_counts().to_dict()}; digest {inputs_digest[:12]}")
    results, pending = {}, []
    for task in tasks:
        fingerprint = task_fingerprint(task, inputs_digest)
        path = cache_path(task["task_id"])
        stored = json.loads(path.read_text()) if use_cache and path.exists() else None
        if stored is not None and stored.get("fingerprint") == fingerprint:
            results[task["task_id"]] = {**stored["result"], "cached": True}
        else:
            pending.append((task, fingerprint))
    if verbose:
        print(f"--- {len(tasks)} tasks: {len(tasks) - len(pending)} reused from the cache, {len(pending)} to run with {workers} workers")
    if pending:
        TASK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        written = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_task, {**task, "inputs_digest": inputs_digest}): fingerprint for task, fingerprint in pending}
            for number, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                result = future.result()
                results[result["task_id"]] = result
                if use_cache and not result["error"]:
                    path = cache_path(result["task_id"])
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps({"fingerprint": futures[future], "result": result}, default=float))
                    temporary.replace(path)
                    written.append(path)
                if verbose and (number % max(1, len(pending) // 10) == 0 or number == len(pending)):
                    print(f"  {number}/{len(pending)} tasks run, {time.time() - started:.0f} s")
        after = fingerprint_inputs()                             # a file rewritten while the tasks ran leaves them on mixed inputs
        if input_fingerprint(after) != inputs_digest:
            compared = inputs.merge(after, on="path", how="outer", suffixes=("_before", "_after"))
            changed = compared.loc[compared["sha256_before"] != compared["sha256_after"], "path"].tolist()
            for path in written:
                path.unlink(missing_ok=True)
            raise RuntimeError(f"input files changed while the tasks ran, so their results are not on one set of inputs; the {len(written)} "
                               f"results cached by this batch were removed. Changed: {changed}")
    failed = [result for result in results.values() if result["error"]]
    if verbose:
        print(f"--- done in {time.time() - started:.0f} s; failed: {len(failed)}")
        for result in failed:
            print(f"task {result['task_id']} failed:\n{result['error']}")
    return [results[task["task_id"]] for task in tasks]


def failed_tasks(results):
    """The failed tasks of a batch, one row each: the task id and the last line of its error.

    V4 and the illustration stop when it is not empty; part C writes it (scenario_outcomes_failures.csv), even empty.

    Input
        results : results of run_tasks (list of dicts with task_id and error)
    Output
        One row per failed task (DataFrame with columns task_id, error; no rows when none failed).
    Example
        failed_tasks([{"task_id": "a", "error": None}, {"task_id": "b", "error": "Traceback...\\nValueError: x"}]) -> one row: b, "ValueError: x"
    """
    return pd.DataFrame([{"task_id": result["task_id"], "error": result["error"].strip().splitlines()[-1]} for result in results if result["error"]],
                        columns=["task_id", "error"])


def stop_on_failures(results, what):
    """Raise when a task of a batch failed, so that a lost run never reads as a result.

    Input
        results : results of run_tasks
        what    : the batch, for the message (str), e.g. "V4"
    Output
        None.
    Raises
        RuntimeError naming the failed tasks and their errors.
    Example
        stop_on_failures(results, "V4")
    """
    failures = failed_tasks(results)
    if len(failures):
        raise RuntimeError(f"{what}: {len(failures)} of {len(results)} tasks failed, so no table is written:\n{failures.to_string(index=False)}")


# ----------------------------------------------------------------------------------------------------------------------
# A. V4, the reproduction test
# ----------------------------------------------------------------------------------------------------------------------

def check_generated_years(paths=GENERATED_YEARS, verbose=VERBOSE):
    """Check that the present call generator produced each saved year: the year's entry in provenance.json and the
    year's own parquet metadata (call_generator.verify_generated_file) must carry the present input fingerprint and code
    hashes of the call layer (call_generator.input_fingerprint, call_generator.code_hashes). run_part_a refuses to run
    V4 when one year fails.

    Input
        paths   : the saved years (list of Path)
        verbose : whether to print the table (bool)
    Output
        One row per year (DataFrame): file, produced_by_present_generator (bool), reason (empty, or why not: not listed,
        inputs changed, which code files changed, metadata does not match).
    Example
        check_generated_years()["produced_by_present_generator"].all() -> True
    """
    listed = {entry["file"]: entry for entry in json.loads(GENERATED_PROVENANCE_JSON.read_text())["files"]} if GENERATED_PROVENANCE_JSON.exists() else {}
    fingerprint, code = call_generator.input_fingerprint()[0], call_generator.code_hashes()
    rows = []
    for path in paths:
        entry, reasons = listed.get(Path(path).name), []
        if entry is None:
            reasons.append("not listed in provenance.json")
        else:
            if entry["inputs_fingerprint"] != fingerprint:
                reasons.append("the call layer's input files changed since")
            changed = sorted(name for name in set(code) | set(entry["code_sha256"]) if code.get(name) != entry["code_sha256"].get(name))
            if changed:
                reasons.append(f"code changed since: {', '.join(changed)}")
        if not Path(path).exists() or not call_generator.verify_generated_file(path):
            reasons.append("the file's own metadata does not match the present generator")
        rows.append({"file": Path(path).name, "produced_by_present_generator": not reasons, "reason": "; ".join(reasons)})
    table = pd.DataFrame(rows)
    show_table("V4: saved generated years against the present generator", table, verbose)
    return table


def v4_tasks():
    """The tasks of V4: the 20 saved generated real-2025 years (full fiscal year), the record as synthetic calls under
    the default rule (the second reference; it also measures the overlap check in the record, record_overlap), the
    record's calls on random days and with whole days permuted (the diagnosis), all with the V4 record measures.

    Input
        none
    Output
        A list of 23 task dicts (task_id "v4|seed1000" ..., "v4|record", "v4|record on random days",
        "v4|record whole days permuted").
    Example
        len(v4_tasks()) -> 23
    """
    tasks = [{"task_id": f"v4|seed{path.stem.split('seed')[-1]}", "calls_source": "file", "calls_file": str(path), "v4": True}
             for path in GENERATED_YEARS]
    tasks += [{"task_id": "v4|record", "calls_source": "record", "v4": True, "record_overlap": True},
              {"task_id": "v4|record on random days", "calls_source": "record on random days", "seed": SHUFFLE_SEED, "v4": True},
              {"task_id": "v4|record whole days permuted", "calls_source": "record whole days permuted", "seed": DAY_PERMUTATION_SEED, "v4": True}]
    return tasks


def v4_references(world, results, verbose=VERBOSE):
    """The references of V4, scored with the outcome function: the record itself (its located calls with a fire-based
    unit, as recorded), the record replayed as synthetic calls under the default rule (task "v4|record"), the record's
    calls on random days (task "v4|record on random days", for the diagnosis), and the sampling floor of the curve RMSE.

    Input
        world   : from simulator_link.load_calibrated (init_worker must have run in this process)
        results : the results of run_tasks(v4_tasks()), every one without error (stop_on_failures)
        verbose : whether to print the table (bool)
    Output
        Two dicts. references: name -> outcome dict for "record", "record as synthetic calls, default rule", "record
        calls on random days", "sampling floor" (from sampling_floor, sized like the record's own curves).
        reference_units: the same names except the sampling floor -> unit table of outcome_scalars (DataFrame; the
        record's units measured against the calibration roster).
    Example
        references, reference_units = v4_references(world, results)
    """
    zones, service_hours, record_outcomes = WORKER["zones"], WORKER["service_hours"], WORKER["record_outcomes"]
    attributes = record_attributes(pd.read_parquet(TEMPLATES_PARQUET), zones, record_outcomes)
    record = world["dispatches"]
    days = pd.date_range(DAY_ZERO, periods=len(service_hours), freq="D")
    by_id = {result["task_id"]: result for result in results}
    record_outcome, record_units = outcome_scalars(record, attributes, assembly_without_ambulances(record, record), days, service_hours, service_hours)
    record_outcome.update(structure_fire_closest_network_s(world, WORKER["templates"]))
    references = {"record": record_outcome,
                  "record as synthetic calls, default rule": by_id["v4|record"]["outcomes"],
                  "record calls on random days": by_id["v4|record on random days"]["outcomes"],
                  "record calls with whole days permuted": by_id["v4|record whole days permuted"]["outcomes"]}
    reference_units = {"record": record_units,
                       "record as synthetic calls, default rule": pd.DataFrame(by_id["v4|record"]["unit_shares"]),
                       "record calls on random days": pd.DataFrame(by_id["v4|record on random days"]["unit_shares"]),
                       "record calls with whole days permuted": pd.DataFrame(by_id["v4|record whole days permuted"]["unit_shares"])}
    counts = {(curve, period): int(len(values)) for period in V4_PERIODS for curve, values in curve_groups(record_outcomes, period).items()}
    references["sampling floor"] = sampling_floor(record_outcomes, counts)
    if verbose:
        show_table("V4 references: outcome scalars", pd.DataFrame(references).T, verbose)
        show_table("V4 references: the five units with the largest committed share", pd.concat(
            {name: units.nlargest(5, "committed_share") for name, units in reference_units.items()}), verbose)
    return references, reference_units


def largest_unit(unit_shares):
    """The unit with the largest committed share in one run, among the units that may take it (can_take_maximum).

    Input
        unit_shares : the unit table of outcome_scalars (DataFrame, or its list of dicts as a task result carries it)
    Output
        The unit id (str), "" when no unit has a share.
    Example
        largest_unit([{"unit_id": "E1", "committed_share": 0.2, "can_take_maximum": True},
                      {"unit_id": "TR1", "committed_share": 0.3, "can_take_maximum": False}]) -> "E1"
    """
    table = pd.DataFrame(unit_shares)
    shares = table.loc[table["can_take_maximum"].astype(bool), "committed_share"].dropna() if len(table) else pd.Series(dtype=float)
    return str(table.loc[shares.idxmax(), "unit_id"]) if len(shares) else ""


def v4_tables(results, references, reference_units, verbose=VERBOSE):
    """Build v4_reproduction (long) and v4_summary (one row per measure) from the generated years and the references.

    Input
        results         : the results of run_tasks(v4_tasks()), every one without error (stop_on_failures)
        references      : from v4_references
        reference_units : from v4_references
        verbose         : whether to print the summary (bool)
    Output
        Two tables. reproduction (DataFrame): source ("generated year", "record", "record as synthetic calls, default
        rule", "sampling floor"), seed (int or NaN), measure, value, unit_id (the unit with the largest committed share,
        on the rows of suppression_committed_share_max only). summary (DataFrame, one row per measure): measure,
        record, record_as_synthetic_default_rule, record_calls_on_random_days, record_whole_days_permuted, generated_mean,
        generated_min, generated_max, generated_sd,
        record_inside_range (bool; NaN for the RMSE measures, which have no record value), gap_to_range (record minus
        the nearer bound, 0 inside), synthetic_inside_range, below_rmse_limit (RMSE measures: generated max below
        V4_RMSE_LIMIT), sampling_floor_mean (RMSE measures), largest_unit (on the row of suppression_committed_share_max:
        the unit of the record, of the record as synthetic calls, and how often each unit is the largest over the years),
        note (a measure missing in some generated years: "available in k of n years", and the range is not judged).
    Example
        reproduction, summary = v4_tables(results, references, reference_units)
    """
    max_measure = "suppression_committed_share_max"
    year_units = {int(result["task_id"].split("seed")[-1]): largest_unit(result["unit_shares"]) for result in results if result["task_id"].startswith("v4|seed")}
    rows = [{"source": "generated year", "seed": seed, "measure": measure, "value": value, "unit_id": year_units[seed] if measure == max_measure else None}
            for result in results if result["task_id"].startswith("v4|seed") for seed in [int(result["task_id"].split("seed")[-1])]
            for measure, value in result["outcomes"].items()]
    for name, outcomes in references.items():
        unit = largest_unit(reference_units[name]) if name in reference_units else None
        rows += [{"source": name, "seed": np.nan, "measure": measure, "value": value, "unit_id": unit if measure == max_measure else None}
                 for measure, value in outcomes.items()]
    reproduction = pd.DataFrame(rows)
    generated = reproduction[reproduction["source"] == "generated year"].pivot_table(index="seed", columns="measure", values="value", aggfunc="first")
    record = references["record"]
    synthetic = references["record as synthetic calls, default rule"]
    floor = references["sampling floor"]
    years_run = len(generated)
    summary_rows = []
    for measure in generated.columns:
        values = generated[measure].dropna()
        complete = len(values) == years_run                      # a range over fewer years is not judged
        low, high = values.min(), values.max()
        record_value = record.get(measure, np.nan)
        is_rmse = measure.startswith(("curve_rmse", "commitment_rmse"))
        inside = bool(low <= record_value <= high) if pd.notna(record_value) and complete else np.nan
        gap = (0.0 if inside is True else (record_value - high if record_value > high else record_value - low)) if pd.notna(record_value) and complete else np.nan
        floor_key = measure.replace("curve_rmse", "sampling_floor") + "_mean"
        summary_rows.append({"measure": measure, "record": record_value, "record_as_synthetic_default_rule": synthetic.get(measure, np.nan),
                             "record_calls_on_random_days": references["record calls on random days"].get(measure, np.nan),
                             "record_whole_days_permuted": references["record calls with whole days permuted"].get(measure, np.nan),
                             "generated_mean": values.mean(), "generated_min": low, "generated_max": high, "generated_sd": values.std(ddof=1),
                             "years": len(values), "record_inside_range": inside, "gap_to_range": gap,
                             "synthetic_inside_range": bool(low <= synthetic[measure] <= high) if pd.notna(synthetic.get(measure, np.nan)) and complete else np.nan,
                             "below_rmse_limit": bool(high < V4_RMSE_LIMIT) if measure.startswith("curve_rmse") and complete else np.nan,
                             "sampling_floor_mean": floor.get(floor_key, np.nan) if is_rmse else np.nan,
                             "largest_unit": (f"record {largest_unit(reference_units['record'])}; record as synthetic calls "
                                              f"{largest_unit(reference_units['record as synthetic calls, default rule'])}; generated years "
                                              + ", ".join(f"{unit} x{count}" for unit, count in pd.Series(year_units).value_counts().items()))
                             if measure == max_measure else "",
                             "note": "" if complete else f"available in {len(values)} of {years_run} years; the range is not judged"})
    summary = pd.DataFrame(summary_rows)
    if verbose:
        show_table("V4 reproduction (long)", reproduction, verbose)
        print(f"--- V4 summary\n{summary.round(4).to_string(index=False)}\n")
    return reproduction, summary


def closest_travel_of_calls(scenario, templates):
    """Per call, the modelled travel of the closest unit that may go (in service and allowed by the agency line) for the
    call's first suppression run with a policy decision: at the call's own time and place, and at its template's
    recorded time and place. No simulation: it reads the travel matrices of the two scenarios.

    v4_diagnosis uses it to separate a change of place (structure-fire-code calls placed at buildings) from a change of
    day (the roster decides which units are in service).

    Input
        scenario  : a synthetic scenario (from simulator_link.build_synthetic_scenario)
        templates : the calibration's scenario
    Output
        One row per call with such a run (DataFrame indexed by call id): protocol, structure_fire (bool), side
        (simulator_link.side_of_locations), closest_now_s, closest_template_s (seconds; NaN when no unit may go).
    Example
        closest_travel_of_calls(run["scenario"], templates)["closest_now_s"].mean()
    """
    runs = scenario["runs"]
    decided = (~scenario["keep_recorded"] & runs["request_pool"].isin(SUPPRESSION_POOLS)).to_numpy()
    first = runs[decided].reset_index().sort_values(["incident_id", "dispatched_at", "index"], kind="stable").groupby("incident_id").first()
    rows = first["index"]
    dispatches = scenario["dispatches"].loc[rows]
    calls = scenario["calls"].set_index("call_id").loc[first.index]
    return pd.DataFrame({"protocol": dispatches["protocol"].astype(str).to_numpy(),
                         "structure_fire": dispatches["problem_text"].isin(measures.STRUCTURE_FIRE_TEXTS).to_numpy(),
                         "side": calls["side_of_location"].to_numpy(),
                         "closest_now_s": scenario["travel"].loc[rows].min(axis=1).to_numpy(),
                         "closest_template_s": templates["travel"].loc[scenario["template_row"].loc[rows]].min(axis=1).to_numpy()},
                        index=first.index)


def shuffle_days(calls, seed=SHUFFLE_SEED):
    """Move every call to a random day of fiscal year 2025 (same time of day, same place): the record's own calls
    with the generator's freedom of day and nothing else.

    Input
        calls : synthetic calls (DataFrame with call_time)
        seed  : the seed of the days (int)
    Output
        A copy with call_time on the drawn day (DataFrame).
    Example
        shuffle_days(simulator_link.record_calls(world, templates))
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range(DAY_ZERO, periods=365, freq="D")
    moved = calls.copy()
    moved["call_time"] = days[rng.integers(len(days), size=len(calls))] + (moved["call_time"] - moved["call_time"].dt.normalize()).to_numpy()
    return moved


def permute_days(calls, seed=DAY_PERMUTATION_SEED):
    """Move every recorded day as a whole to another day of fiscal year 2025 (a permutation of the 365 days): each call
    keeps its time of day and the calls of one day stay together. Against shuffle_days, it keeps everything that happens
    within a day and changes only which roster the day meets.

    Input
        calls : synthetic calls (DataFrame with call_time inside fiscal year 2025)
        seed  : the seed of the permutation (int)
    Output
        A copy with call_time moved (DataFrame).
    Example
        permute_days(simulator_link.record_calls(world, templates))["call_time"].dt.time equals the input's
    """
    order = np.random.default_rng(seed).permutation(len(pd.date_range(DAY_ZERO, YEAR_END, freq="D", inclusive="left")))
    day = ((calls["call_time"].dt.normalize() - DAY_ZERO).dt.days).to_numpy()
    moved = calls.copy()
    moved["call_time"] = DAY_ZERO + pd.to_timedelta(order[day], unit="D") + (calls["call_time"] - calls["call_time"].dt.normalize()).to_numpy()
    return moved


def first_fire_based_requests(run, attributes):
    """For every call that is not fire-type: its first fire-based request (the earliest requested run that gets a
    dispatch decision; under the default rule every request left is fire-based), the closest unit of that request's
    pool that may go (least modeled travel in the scenario's travel matrix: in service and allowed at the request) and
    the moment of the request.

    Input
        run        : a simulated run (from simulate_calls: scenario with runs, travel and keep_recorded)
        attributes : the calls' attributes (from call_attributes)
    Output
        One row per such call (DataFrame indexed by call id): row (run label), pool, closest_unit, request_s (seconds
        since DAY_ZERO); calls whose request has no unit that may go are left out.
    Example
        first_fire_based_requests(run, attributes)["closest_unit"].value_counts().head()
    """
    scenario = run["scenario"]
    runs = scenario["runs"]
    calls = attributes.index[~attributes["protocol"].str.startswith(FIRE_PROTOCOL_LETTER)]
    decided = runs[runs["incident_id"].isin(calls).to_numpy() & ~np.asarray(scenario["keep_recorded"], dtype=bool)]
    rows = decided.reset_index().sort_values(["incident_id", "dispatched_at", "index"], kind="stable").groupby("incident_id").first()["index"]
    travel = scenario["travel"].loc[rows.to_numpy()]
    known = travel.notna().any(axis=1).to_numpy()
    rows, travel = rows[known], travel[known]
    return pd.DataFrame({"row": rows.to_numpy(), "pool": runs.loc[rows.to_numpy(), "request_pool"].to_numpy(),
                         "closest_unit": travel.idxmin(axis=1).to_numpy(dtype=object), "request_s": runs.loc[rows.to_numpy(), "dispatched_at"].to_numpy()},
                        index=rows.index)


def commitments_by_unit(unit_ids, starts_s, ends_s, incidents):
    """Each unit's commitments (start, end, incident), for committed_elsewhere.

    Input
        unit_ids, starts_s, ends_s, incidents : one value per run (arrays); runs without a unit or a time are skipped
    Output
        A dict unit id -> (starts, ends, incidents) (three arrays).
    Example
        commitments_by_unit(np.array(["E1"]), np.array([0.0]), np.array([600.0]), np.array(["A"]))["E1"][2] -> array(['A'])
    """
    frame = pd.DataFrame({"unit": unit_ids, "start": starts_s, "end": ends_s, "incident": incidents}).dropna()
    return {unit: (part["start"].to_numpy(dtype=float), part["end"].to_numpy(dtype=float), part["incident"].to_numpy(dtype=object))
            for unit, part in frame.groupby("unit")}


def committed_elsewhere(by_unit, units, moments_s, call_ids):
    """Whether each unit is committed to another incident at a moment: a commitment that started before the moment
    (not in the same second), has not ended, and belongs to an incident other than the call's own.

    Input
        by_unit   : from commitments_by_unit
        units     : one unit per call (array)
        moments_s : one moment per call, seconds since DAY_ZERO (array)
        call_ids  : the calls (array); commitments to the same incident do not count
    Output
        One flag per call (array of bool).
    Example
        committed_elsewhere(commitments_by_unit(np.array(["E1"]), np.array([0.0]), np.array([600.0]), np.array(["A"])),
                            np.array(["E1", "E1"]), np.array([10.0, 10.0]), np.array(["A", "B"])) -> array([False, True])
    """
    empty = (np.array([]), np.array([]), np.array([], dtype=object))
    flags = np.zeros(len(units), dtype=bool)
    for position, (unit, moment, call_id) in enumerate(zip(units, moments_s, call_ids)):
        starts, ends, incidents = by_unit.get(unit, empty)
        flags[position] = bool(((starts < moment) & (moment < ends) & (incidents != call_id)).any())
    return flags


def closest_unit_committed(run, attributes):
    """Among calls that are not fire-type, how often the closest unit of the first fire-based request is committed to
    another call at the moment of that request (in the run's own replay; a commitment to the same call does not count):
    the overlap that copying a recorded request brings when the call is moved (the record's request is what dispatch
    could send at its own moment).

    Input
        run        : a simulated run (from simulate_calls)
        attributes : the calls' attributes (from call_attributes)
    Output
        A dict: not_fire_type_closest_known_calls (calls with a fire-based request and a unit that may go),
        not_fire_type_closest_committed_calls, not_fire_type_closest_committed_share.
    Example
        closest_unit_committed(run, attributes)["not_fire_type_closest_committed_share"] -> about 0.04 for the record's own days
    """
    requests = first_fire_based_requests(run, attributes)
    replay = run["replay"]
    by_unit = commitments_by_unit(replay["unit_id"].to_numpy(dtype=object), replay["dispatched_at"].to_numpy(), replay["cleared_at"].to_numpy(),
                                  run["scenario"]["runs"]["incident_id"].to_numpy(dtype=object))
    committed = committed_elsewhere(by_unit, requests["closest_unit"].to_numpy(dtype=object), requests["request_s"].to_numpy(),
                                    requests.index.to_numpy(dtype=object))
    return {"not_fire_type_closest_known_calls": int(len(requests)), "not_fire_type_closest_committed_calls": int(committed.sum()),
            "not_fire_type_closest_committed_share": float(committed.mean()) if len(requests) else np.nan}


def record_overlap(run, attributes, calls, world):
    """The overlap check in the record itself: for every call of the record that is not fire-type, the closest unit of
    the pool of its first fire-based request (first_fire_based_requests on the run of the record's own calls), and
    whether that unit was committed to another incident in the record at the call's own moment and at its moment on
    random days (shuffle_days). The same share at both moments would mean that a recorded request does not depend on
    what was free.

    Input
        run        : the run of the record's own calls (task "v4|record")
        attributes : their attributes (record_attributes)
        calls      : the record's synthetic calls (simulator_link.record_calls)
        world      : the calibrated world (its runs give the record's commitments, seconds since DAY_ZERO)
    Output
        One row per moment and pool (DataFrame): time ("own time", "random-day time"), pool ("all calls" and every pool
        with at least OVERLAP_MIN_CALLS calls), calls, closest_unit_committed_in_record, share. No incident id.
    Example
        record_overlap(run, attributes, calls, world).query("pool == 'all calls'")["share"] -> about 0.045 and 0.089
    """
    requests = first_fire_based_requests(run, attributes)
    record = world["runs"]
    by_unit = commitments_by_unit(record["unit_id"].to_numpy(dtype=object), record["dispatched_at"].to_numpy(), record["cleared_at"].to_numpy(),
                                  record["incident_id"].to_numpy(dtype=object))
    rows = []
    for label, moments in [("own time", calls.set_index("call_id")["call_time"]), ("random-day time", shuffle_days(calls).set_index("call_id")["call_time"])]:
        seconds = (moments.loc[requests.index] - DAY_ZERO).dt.total_seconds().to_numpy()
        busy = committed_elsewhere(by_unit, requests["closest_unit"].to_numpy(dtype=object), seconds, requests.index.to_numpy(dtype=object))
        frame = pd.DataFrame({"pool": requests["pool"].to_numpy(), "busy": busy})
        rows.append({"time": label, "pool": "all calls", "calls": len(frame), "closest_unit_committed_in_record": int(frame["busy"].sum()), "share": float(frame["busy"].mean())})
        rows += [{"time": label, "pool": pool, "calls": len(part), "closest_unit_committed_in_record": int(part["busy"].sum()), "share": float(part["busy"].mean())}
                 for pool, part in frame.groupby("pool") if len(part) >= OVERLAP_MIN_CALLS]
    return pd.DataFrame(rows)


def v4_diagnosis(world, templates, generated_calls, verbose=VERBOSE):
    """Look for the causes of the gaps between the generated years and the record, without simulating: compare one
    generated year with the record replayed as synthetic calls at its own days and with the record's calls moved to
    random days (the replay of the latter is the task "v4|record on random days"; its outcomes are a V4 reference).

    Two readings per source: (1) the modelled travel of the closest unit that may go for the first suppression run, at
    the new and at the template's time and place (closest_travel_of_calls), for fire-type calls and structure fires by
    side; (2) template runs left out because no unit of their pool was in service at the new time, by pool.

    Input
        world            : the synthetic world (WORKER["synthetic_world"]); the templates' own values come from the calibration
        templates        : from simulator_link.load_calibrated
        generated_calls  : one generated year (DataFrame, e.g. the seed-1000 file)
        verbose          : whether to print the tables (bool)
    Output
        A dict: travel (DataFrame: source, calls, side, n, closest_now_mean_s, closest_template_mean_s, difference_s,
        share_no_unit_now), dropped (DataFrame: source, request_pool, runs_left_out).
    Example
        diagnosis = v4_diagnosis(world, templates, pd.read_parquet(GENERATED_YEARS[0]))
    """
    record_calls = simulator_link.record_calls(world, templates, verbose=False)
    template_ids = set(pd.read_parquet(TEMPLATES_PARQUET)["template_incident_id"])
    sources = {"record as synthetic calls": record_calls, "record calls on random days": shuffle_days(record_calls),
               "generated year (seed 1000)": generated_calls}
    travel_rows, dropped_rows = [], []
    for name, calls in sources.items():
        scenario = simulator_link.build_synthetic_scenario(world, templates, calls, keep_recorded_from_template=False, verbose=False)
        closest = closest_travel_of_calls(scenario, templates)
        closest = closest[scenario["calls"].set_index("call_id").loc[closest.index, "template_incident_id"].isin(template_ids).to_numpy()]
        fire_type = closest["protocol"].str.startswith(FIRE_PROTOCOL_LETTER)
        for group, mask in [("fire-type calls", fire_type), ("fire-type calls, not structure fires", fire_type & ~closest["structure_fire"]),
                            ("structure fires", closest["structure_fire"])]:
            for side in [GFR_LABEL, simulator_link.OTHER_SIDE_LABEL]:
                part = closest[mask & (closest["side"] == side)]
                travel_rows.append({"source": name, "calls": group, "side": side, "n": len(part),
                                    "closest_now_mean_s": part["closest_now_s"].mean(), "closest_template_mean_s": part["closest_template_s"].mean(),
                                    "difference_s": (part["closest_now_s"] - part["closest_template_s"]).mean(),
                                    "share_no_unit_now": float(part["closest_now_s"].isna().mean())})
        left = scenario["dropped"][scenario["dropped"]["reason"] == simulator_link.NO_UNIT_REASON]
        dropped_rows += [{"source": name, "request_pool": pool, "runs_left_out": count} for pool, count in left["request_pool"].value_counts().items()]
    diagnosis = {"travel": pd.DataFrame(travel_rows), "dropped": pd.DataFrame(dropped_rows)}
    if verbose:
        print(f"--- V4 diagnosis: closest unit that may go (modelled seconds)\n{diagnosis['travel'].round(3).to_string(index=False)}\n"
              f"--- template runs left out for want of a unit in service\n{diagnosis['dropped'].pivot_table(index='request_pool', columns='source', values='runs_left_out', fill_value=0).to_string()}\n")
    return diagnosis


def diagnosis_table(diagnosis):
    """Stack the two readings of v4_diagnosis into one tidy table (v4_diagnosis.csv).

    Input
        diagnosis : from v4_diagnosis
    Output
        One row per source and reading (DataFrame): source, reading, calls, side, request_pool, n, value, unit.
    Example
        diagnosis_table(diagnosis).head()
    """
    travel = diagnosis["travel"].melt(id_vars=["source", "calls", "side", "n"], var_name="reading", value_name="value")
    travel["unit"] = np.where(travel["reading"].str.endswith("_s"), "seconds", "share")
    dropped = diagnosis["dropped"].rename(columns={"runs_left_out": "value"}).assign(reading="runs_left_out", unit="runs")
    return pd.concat([travel, dropped], ignore_index=True)[["source", "reading", "calls", "side", "request_pool", "n", "value", "unit"]]


def record_tail(record, attributes, verbose=VERBOSE):
    """The tail of the record's first suppression arrivals at fire-type calls (the templates): the longest one with
    the time from the call to the dispatch of that unit, and how many fire-type templates have their first suppression
    unit dispatched more than TAIL_CAP_MIN after the call (a delay every copy of the template carries). No incident id:
    the call group, side and hour describe the call.

    Input
        record     : the record (world["dispatches"])
        attributes : the templates' attributes (record_attributes)
        verbose    : whether to print the table (bool)
    Output
        One row per reading (DataFrame): reading, value, unit ("minutes" or "calls"), call_group, side, hour (empty for
        the counts). Readings: the longest first suppression arrival; for that call, minutes from the call to the
        dispatch of its first-arriving suppression unit; fire-type templates; fire-type templates whose first suppression
        unit is dispatched more than TAIL_CAP_MIN after the call; fire-type templates with a first suppression arrival
        above TAIL_CAP_MIN.
    Example
        record_tail(world["dispatches"], attributes).iloc[0]["value"] -> 543.6 (a citizen assist on the ACFR side)
    """
    fire = attributes.index[attributes["protocol"].str.startswith(FIRE_PROTOCOL_LETTER)]
    outcomes = measures.incident_outcomes(record[record["incident_id"].isin(fire)], verbose=False).reindex(fire)
    minutes = outcomes["first_suppression_min"]
    longest = minutes.idxmax()
    suppression = record[(record["unit_class"] == SUPPRESSION_CLASS) & record["incident_id"].isin(fire)]
    first_dispatch_min = ((suppression.groupby("incident_id")["dispatched_at"].min() - outcomes["call_received_at"]).dropna().dt.total_seconds()
                          / SECONDS_PER_MINUTE)
    arrived = suppression[suppression["arrived_at"].notna()].sort_values(["incident_id", "arrived_at"], kind="stable").groupby("incident_id").first()
    call = {"call_group": attributes.at[longest, "call_group"], "side": attributes.at[longest, "side"], "hour": int(outcomes.at[longest, "call_received_at"].hour)}
    nothing = {"call_group": "", "side": "", "hour": np.nan}
    table = pd.DataFrame([
        {"reading": "longest first suppression arrival at a fire-type call", "value": float(minutes.max()), "unit": "minutes", **call},
        {"reading": "that call: from the call to the dispatch of its first-arriving suppression unit",
         "value": (arrived.at[longest, "dispatched_at"] - outcomes.at[longest, "call_received_at"]).total_seconds() / SECONDS_PER_MINUTE, "unit": "minutes", **call},
        {"reading": "fire-type templates", "value": len(fire), "unit": "calls", **nothing},
        {"reading": f"fire-type templates whose first suppression unit is dispatched more than {TAIL_CAP_MIN} minutes after the call",
         "value": int((first_dispatch_min > TAIL_CAP_MIN).sum()), "unit": "calls", **nothing},
        {"reading": f"fire-type templates with a first suppression arrival above {TAIL_CAP_MIN} minutes", "value": int((minutes > TAIL_CAP_MIN).sum()),
         "unit": "calls", **nothing}])
    show_table("record: the tail of first suppression arrivals at fire-type calls", table, verbose)
    return table


# ----------------------------------------------------------------------------------------------------------------------
# B. V6, the screening
# ----------------------------------------------------------------------------------------------------------------------

def scenario_rows():
    """Read the scenario table, one row per scenario.

    Input
        none
    Output
        The table (DataFrame indexed by scenario_id).
    Example
        scenario_rows().loc["real_medium_ageing", "growth_20yr"] -> 0.140761
    """
    return pd.read_csv(SCENARIO_TABLE_CSV).set_index("scenario_id", drop=False)


def v6_variations(baseline, parameters):
    """The one-at-a-time variations of V6: each numeric parameter at its range_low and range_high, all else as the
    baseline, and age_reading switched to the construction era.

    A varied growth parameter is only read by population_housing's rule 3 for a row outside the real set, so such rows
    take scenario_set V6_SCREENING_SET. One pseudo-variation (parameter V6_GROWTH_RULE) is the baseline with that label
    and its own growth values: it measures what reading the growth values instead of the official series changes (the
    totals of 2025, 2035 and 2045 are the same; 2030 and 2040 are interpolated).

    Input
        baseline   : the baseline row (Series of scenario_table)
        parameters : scenario_parameters.csv (DataFrame)
    Output
        A list of dicts: variation ("growth_20yr=high"), parameter, level ("low", "high", "construction era"), value,
        row (Series: the varied scenario row), same_as_baseline (bool: the value equals the baseline's).
    Example
        len(v6_variations(baseline, parameters)) -> 32       # 31 variations and the growth-rule pseudo-variation
    """
    variations = []
    numeric = parameters[parameters["parameter"] != "age_reading"]
    for _, spec in numeric.iterrows():
        for level, column in [("low", "range_low"), ("high", "range_high")]:
            value = float(spec[column])
            row = baseline.copy()
            row[spec["parameter"]] = value
            row["scenario_id"] = f"{baseline['scenario_id']}__{spec['parameter']}={level}"
            if spec["parameter"] in V6_GROWTH_PARAMETERS:
                row["scenario_set"] = V6_SCREENING_SET
            variations.append({"variation": f"{spec['parameter']}={level}", "parameter": spec["parameter"], "level": level, "value": value,
                               "row": row, "same_as_baseline": bool(np.isclose(value, float(baseline[spec["parameter"]])))})
    row = baseline.copy()
    row["age_reading"], row["scenario_id"] = V6_ERA_READING, f"{baseline['scenario_id']}__age_reading=era"
    variations.append({"variation": "age_reading=construction era", "parameter": "age_reading", "level": V6_ERA_READING, "value": np.nan,
                       "row": row, "same_as_baseline": baseline["age_reading"] == V6_ERA_READING})
    row = baseline.copy()
    row["scenario_set"], row["scenario_id"] = V6_SCREENING_SET, f"{baseline['scenario_id']}__growth_rule"
    variations.append({"variation": "growth values read by rule 3", "parameter": V6_GROWTH_RULE, "level": V6_SCREENING_SET, "value": np.nan,
                       "row": row, "same_as_baseline": False})
    return variations


def v6_block_states(baseline, variations, verbose=VERBOSE):
    """The block state at V6_STAGE_YEAR of every variation that changes a population, growth or landing parameter (and of
    the growth-rule pseudo-variation), built with population_housing (build_base once, run_scenario per row).

    Input
        baseline   : the baseline row
        variations : from v6_variations
        verbose    : whether to print the county residents of each state (bool)
    Output
        A dict variation -> block state (DataFrame, one row per block).
    Example
        states = v6_block_states(baseline, variations)
    """
    from scenarios import population_housing                    # heavy (fits the learned surface): imported only here
    base = population_housing.build_base(verbose=False)
    states = {}
    rows = {item["variation"]: item["row"] for item in variations
            if item["parameter"] in V6_STATE_PARAMETERS + [V6_GROWTH_RULE] and not item["same_as_baseline"]}
    for name, row in rows.items():
        table = population_housing.run_scenario(row, base, verbose=False)["table"]
        states[name] = table[table["stage_year"] == V6_STAGE_YEAR].reset_index(drop=True)
        if verbose:
            print(f"  block state {name}: {states[name]['residents'].sum():,.0f} residents, "
                  f"{states[name]['residents_in_new_dwellings'].sum():,.0f} in new dwellings")
    return states


def v6_tasks(baseline, variations, states):
    """The tasks of V6: the baseline and every variation that differs from it, each with the same V6_SEEDS seeds (so
    each seed gives a paired difference); a full year (365 days) at V6_STAGE_YEAR.

    Input
        baseline   : the baseline row
        variations : from v6_variations
        states     : from v6_block_states
    Output
        A list of task dicts (task_id "v6|<variation>|<seed>").
    Example
        tasks = v6_tasks(baseline, variations, states)
    """
    days = [str(day.date()) for day in call_generator.sample_days(365, 0)]
    seeds = [V6_SEED_BASE + offset for offset in range(V6_SEEDS)]
    tasks = [{"task_id": f"v6|baseline|{seed}", "calls_source": "generate", "scenario": baseline.to_dict(), "stage_year": V6_STAGE_YEAR, "days": days, "seed": seed,
              "block_state_key": (baseline["scenario_id"], V6_STAGE_YEAR)} for seed in seeds]
    for item in variations:
        if item["same_as_baseline"]:
            continue
        source = ({"block_state": states[item["variation"]]} if item["variation"] in states
                  else {"block_state_key": (baseline["scenario_id"], V6_STAGE_YEAR)})
        tasks += [{"task_id": f"v6|{item['variation']}|{seed}", "calls_source": "generate", "scenario": item["row"].to_dict(), "stage_year": V6_STAGE_YEAR,
                   "days": days, "seed": seed, **source} for seed in seeds]
    return tasks


def paired_effect(variation_values, baseline_values):
    """The paired test of one outcome of one variation: per seed the variation's value minus the baseline's, their
    mean, standard deviation and standard error, the t value of a two-sided V6_CONFIDENCE interval with pairs - 1
    degrees of freedom, and the flag |mean| > t value x standard error (with a standard error of 0, any nonzero mean is
    flagged). Every seed must give a finite pair: with one missing, the outcome is unavailable (no effect, no flag).

    Input
        variation_values, baseline_values : the outcome per seed (Series indexed by seed, the same seeds)
    Output
        A dict: pairs (int, the finite pairs), difference (mean paired difference), paired_sd, standard_error,
        t_statistic (difference / standard error; 0 when both are 0, inf when only the error is 0), t_critical, flagged
        (bool); difference to flagged are NaN/NA when a pair is missing or there are fewer than 2 seeds.
    Example
        paired_effect(pd.Series([1.0, 2.1, 2.9]), pd.Series([0.0, 1.0, 2.0]))["difference"] -> 1.0
        paired_effect(pd.Series([1.0, np.nan, 2.9]), pd.Series([0.0, 1.0, 2.0]))["flagged"] -> <NA>   (2 of 3 pairs)
    """
    differences = (variation_values - baseline_values).dropna()
    pairs = len(differences)
    if pairs < len(variation_values) or pairs < 2:
        return {"pairs": pairs, "difference": np.nan, "paired_sd": np.nan, "standard_error": np.nan,
                "t_statistic": np.nan, "t_critical": np.nan, "flagged": pd.NA}
    difference, paired_sd = float(differences.mean()), float(differences.std(ddof=1))
    standard_error = paired_sd / np.sqrt(pairs)
    t_critical = float(stats.t.ppf(1 - (1 - V6_CONFIDENCE) / 2, pairs - 1))
    t_statistic = difference / standard_error if standard_error > 0 else (0.0 if difference == 0 else np.inf * np.sign(difference))
    return {"pairs": pairs, "difference": difference, "paired_sd": paired_sd, "standard_error": standard_error, "t_statistic": t_statistic,
            "t_critical": t_critical, "flagged": bool(abs(difference) > t_critical * standard_error)}


def v6_tables(results, variations, verbose=VERBOSE):
    """Screen the variations with paired seeds: every variation runs on the baseline's V6_SEEDS seeds, so each seed
    gives one difference; the effect is their mean, its standard error their standard deviation / sqrt(pairs), and an
    effect is flagged when |effect| > the two-sided V6_CONFIDENCE t value (pairs - 1 df) x standard error
    (paired_effect). The earlier rule is kept beside it: ratio_unpaired = effect / (baseline sd x sqrt(2 / pairs)),
    flagged_unpaired = |ratio_unpaired| > V6_FLAG_RATIO. A variation that lost a seed (its own task or the baseline's
    failed) has status V6_FAILED and no effect; an outcome missing in one of the seeds on either side has status
    V6_UNAVAILABLE and no effect. A parameter with a failed variation or an unavailable main outcome is not counted as
    moving nothing. A variation equal to the baseline has difference 0 by construction.

    Input
        results    : the results of run_tasks(v6_tasks(...))
        variations : from v6_variations
        verbose    : whether to print the summary and the flag counts (bool)
    Output
        Two tables. screening (DataFrame, one row per variation (and the baseline) and outcome): variation, parameter,
        level, value, outcome, status (V6_COMPLETE, V6_FAILED or V6_UNAVAILABLE), lost_seeds (text), mean (variation, over the seeds),
        baseline_mean, the paired_effect columns (pairs, difference, paired_sd, standard_error, t_statistic,
        t_critical, flagged), baseline_sd, ratio_unpaired, flagged_unpaired, same_as_baseline.
        summary (DataFrame, one row per parameter): parameter, status (V6_FAILED when one of its variations failed),
        outcomes_moved (main outcomes flagged by the paired rule, joined), effects (text with the size in seconds or
        percentage points), main_flagged_paired, main_flagged_unpaired (flagged main outcomes under each rule),
        main_outcomes_unavailable (main outcomes of status V6_UNAVAILABLE), flagged_outcomes_all (paired rule, every
        outcome), moves_nothing (bool; NA for a failed parameter or one with an unavailable main outcome).
    Example
        screening, summary = v6_tables(results, variations)
    """
    seeds = [V6_SEED_BASE + offset for offset in range(V6_SEEDS)]
    rows, lost = [], {}
    for result in results:
        _, variation, seed = result["task_id"].split("|")
        if result["error"]:
            lost.setdefault(variation, []).append(int(seed))
            continue
        rows += [{"variation": variation, "seed": int(seed), "outcome": outcome, "value": value} for outcome, value in result["outcomes"].items()]
    long = pd.DataFrame(rows)
    base = long[long["variation"] == "baseline"].pivot_table(index="seed", columns="outcome", values="value", aggfunc="first").reindex(seeds)
    baseline_sd = base.std(ddof=1)
    baseline_lost = sorted(set(lost.get("baseline", [])) | set(base.index[base.isna().all(axis=1)]))
    empty = {"pairs": 0, "difference": np.nan, "paired_sd": np.nan, "standard_error": np.nan, "t_statistic": np.nan, "t_critical": np.nan, "flagged": pd.NA}
    screening = []
    for item in variations:
        part = base if item["same_as_baseline"] else (long[long["variation"] == item["variation"]]
                                                      .pivot_table(index="seed", columns="outcome", values="value", aggfunc="first").reindex(seeds))
        own_lost = [] if item["same_as_baseline"] else sorted(set(lost.get(item["variation"], [])) | set(part.index[part.isna().all(axis=1)]))
        lost_text = "; ".join(text for text in [f"variation seeds {own_lost}" if own_lost else "", f"baseline seeds {baseline_lost}" if baseline_lost else ""] if text)
        failed = bool(lost_text)
        for outcome in base.columns:
            values = part[outcome] if outcome in part else pd.Series(np.nan, index=seeds)
            effect = empty if failed else paired_effect(values, base[outcome])
            unavailable = not failed and effect["pairs"] < V6_SEEDS
            scale = baseline_sd[outcome] * np.sqrt(2 / effect["pairs"]) if effect["pairs"] else np.nan
            if failed or unavailable:
                ratio = np.nan
            elif scale > 0:
                ratio = effect["difference"] / scale
            else:
                ratio = 0.0 if effect["difference"] == 0 else np.inf
            screening.append({"variation": item["variation"], "parameter": item["parameter"], "level": item["level"], "value": item["value"],
                              "outcome": outcome, "status": V6_FAILED if failed else V6_UNAVAILABLE if unavailable else V6_COMPLETE,
                              "lost_seeds": lost_text, "mean": np.nan if failed else values.mean(), "baseline_mean": np.nan if failed else base[outcome].mean(), **effect,
                              "baseline_sd": baseline_sd[outcome], "ratio_unpaired": ratio,
                              "flagged_unpaired": pd.NA if np.isnan(ratio) else bool(abs(ratio) > V6_FLAG_RATIO), "same_as_baseline": item["same_as_baseline"]})
    screening = pd.DataFrame(screening)
    baseline_rows = pd.DataFrame({"variation": "baseline", "parameter": "", "level": "", "value": np.nan, "outcome": base.columns,
                                  "status": V6_FAILED if baseline_lost else V6_COMPLETE, "lost_seeds": f"baseline seeds {baseline_lost}" if baseline_lost else "",
                                  "mean": base.mean().to_numpy(), "baseline_mean": base.mean().to_numpy(), "pairs": int(base.notna().any(axis=1).sum()),
                                  "difference": 0.0, "baseline_sd": baseline_sd.to_numpy(), "same_as_baseline": True})
    screening = pd.concat([baseline_rows, screening], ignore_index=True)
    for column in ["flagged", "flagged_unpaired"]:
        screening[column] = screening[column].astype("boolean")
    summary = []
    for parameter, part in screening[screening["variation"] != "baseline"].groupby("parameter", sort=False):
        failed = bool((part["status"] == V6_FAILED).any())
        main = part[part["outcome"].isin(V6_MAIN_OUTCOMES)]
        unavailable = int((main["status"] == V6_UNAVAILABLE).sum())
        moved = main[main["flagged"].fillna(False)]
        effects = [f"{line['outcome']} {line['level']}: {effect_text(line['outcome'], line['difference'])}" for _, line in moved.iterrows()]
        summary.append({"parameter": parameter, "status": V6_FAILED if failed else V6_COMPLETE,
                        "outcomes_moved": " | ".join(sorted(set(moved["outcome"]))), "effects": " | ".join(effects),
                        "main_flagged_paired": int(main["flagged"].fillna(False).sum()), "main_flagged_unpaired": int(main["flagged_unpaired"].fillna(False).sum()),
                        "main_outcomes_unavailable": unavailable, "flagged_outcomes_all": int(part["flagged"].fillna(False).sum()),
                        "moves_nothing": pd.NA if failed or unavailable else moved.empty})
    summary = pd.DataFrame(summary)
    summary["moves_nothing"] = summary["moves_nothing"].astype("boolean")
    if verbose:
        print(f"--- V6 summary\n{summary.to_string(index=False)}\n"
              f"--- V6 flags over the main outcomes of every variation: paired rule {int(summary['main_flagged_paired'].sum())}, "
              f"earlier rule {int(summary['main_flagged_unpaired'].sum())}; failed variations: "
              f"{sorted(set(screening.loc[screening['status'] == V6_FAILED, 'variation']) - {'baseline'})}; "
              f"outcome rows unavailable: {int((screening['status'] == V6_UNAVAILABLE).sum())}\n")
    return screening, summary


def effect_text(outcome, difference):
    """Write an effect in readable units: percentage points for shares (checked first: a share's name may end in
    "_min", as fire_type_share_above_30_min), seconds for minutes, the outcome's own unit otherwise.

    Input
        outcome    : the outcome name (str)
        difference : the difference from the baseline (float)
    Output
        The text (str), e.g. "+12 s", "-1.5 points", "+0.21".
    Example
        effect_text("fire_type_mean_min", 0.2) -> '+12 s'; effect_text("fire_type_share_above_30_min", 0.013) -> '+1.3 points'
    """
    if "share" in outcome:
        return f"{difference * 100:+.1f} points"
    if outcome.endswith("_min") or "_min_" in outcome:
        return f"{difference * SECONDS_PER_MINUTE:+.0f} s"
    return f"{difference:+.2f}"


# ----------------------------------------------------------------------------------------------------------------------
# C. Every scenario once, under the current system
# ----------------------------------------------------------------------------------------------------------------------

def shared_days():
    """The 28 days shared by every scenario and stage (call_generator_days.csv).

    Input
        none
    Output
        The days (list of str dates).
    Example
        len(shared_days()) -> 28
    """
    return pd.read_csv(DAYS_28_CSV)["day"].astype(str).tolist()


def scenario_tasks(table, stage_years=STAGE_YEARS):
    """The tasks of part C: every scenario at every stage year on the 28 shared days, seeded by stage_seed.

    Input
        table       : the scenario table (from scenario_rows)
        stage_years : the stage years (list of int)
    Output
        A list of task dicts (task_id "c|<scenario_id>|<stage_year>").
    Example
        len(scenario_tasks(scenario_rows())) -> 1430
    """
    days = shared_days()
    return [{"task_id": f"c|{row['scenario_id']}|{stage}", "calls_source": "generate", "scenario": row.to_dict(), "stage_year": stage, "days": days,
             "seed": stage_seed(row["random_seed"], stage), "block_state_key": (row["scenario_id"], stage)}
            for _, row in table.iterrows() for stage in stage_years]


def noise_tasks(table):
    """The tasks of the 28-day noise: real_medium_ageing at NOISE_STAGE_YEAR with NOISE_REPLICATES other seeds
    (SeedSequence([random_seed, stage_year, replicate]) for replicate 1..NOISE_REPLICATES).

    Input
        table : the scenario table
    Output
        A list of task dicts (task_id "noise|<replicate>").
    Example
        len(noise_tasks(scenario_rows())) -> 50
    """
    row = table.loc[V6_BASELINE_SCENARIO]
    return [{"task_id": f"noise|{replicate}", "calls_source": "generate", "scenario": row.to_dict(), "stage_year": NOISE_STAGE_YEAR, "days": shared_days(),
             "seed": int(np.random.SeedSequence([int(row["random_seed"]), NOISE_STAGE_YEAR, replicate]).generate_state(1)[0]),
             "block_state_key": (row["scenario_id"], NOISE_STAGE_YEAR)} for replicate in range(1, NOISE_REPLICATES + 1)]


def scenario_outcome_tables(results, table, noise_results, verbose=VERBOSE):
    """Build the outcome table of every scenario and stage, its summary by set and stage, the place of the real rows in
    the training set's spread, and the 28-day noise.

    Input
        results       : the results of run_tasks(scenario_tasks(...))
        table         : the scenario table
        noise_results : the results of run_tasks(noise_tasks(...))
        verbose       : whether to print the tables (bool)
    Output
        A dict: outcomes (DataFrame: scenario_id, scenario_set, stage_year, seconds, calls_generated, every outcome
        scalar, suppression_committed_share_max_unit (the unit of suppression_committed_share_max)), failures
        (DataFrame: task_id, error; the failed scenario and noise tasks, no rows when none failed), summary (DataFrame:
        scenario_set, stage_year, outcome, the QUANTILES, and largest_unit on the rows of suppression_committed_share_max:
        how often each unit has the largest share), real_percentiles (DataFrame: scenario_id, stage_year, outcome,
        value, training percentile), noise (DataFrame, one row per main outcome: mean, sd over the replicates,
        replicates, sd_over_training_iqr (sd over the training set's 2025 interquartile range), days_needed (days of a
        run x (sd / (NOISE_TARGET_SHARE_OF_IQR x that range))^2: sampled days that bring the noise to a quarter of the
        range, days assumed independent), and on the fire_type_mean_min row largest_raise_by_one_call_min (the most one
        call raises a run's plain mean) and sd_without_that_run), noise_runs (DataFrame, one row per noise run:
        replicate, fire_type_calls, fire_type_calls_with_arrival, fire_type_mean_min, fire_type_max_min (the largest
        single arrival), fire_type_mean_without_largest_min, raise_by_largest_call_min, fire_type_median_min,
        fire_type_restricted_mean_30_min, fire_type_share_above_30_min).
    Example
        tables = scenario_outcome_tables(results, table, noise_results)
        tables["noise"].set_index("outcome").loc["fire_type_mean_min", "days_needed"] -> about 140
    """
    rows = []
    for result in results:
        _, scenario_id, stage = result["task_id"].split("|")
        if result["error"]:
            continue
        rows.append({"scenario_id": scenario_id, "scenario_set": table.at[scenario_id, "scenario_set"], "stage_year": int(stage),
                     "seconds": result["seconds"], "calls_generated": result["calls"], **result["outcomes"],
                     "suppression_committed_share_max_unit": largest_unit(result["unit_shares"])})
    outcomes = pd.DataFrame(rows)
    summary = (outcomes.melt(id_vars=["scenario_id", "scenario_set", "stage_year"], value_vars=MAIN_OUTCOMES, var_name="outcome")
               .groupby(["scenario_set", "stage_year", "outcome"])["value"].quantile(list(QUANTILES.values())).unstack()
               .set_axis(list(QUANTILES), axis=1).reset_index())
    unit_counts = outcomes.groupby(["scenario_set", "stage_year"])["suppression_committed_share_max_unit"].agg(
        lambda units: ", ".join(f"{unit} x{count}" for unit, count in units.value_counts().items()))
    summary["largest_unit"] = [unit_counts[(line["scenario_set"], line["stage_year"])] if line["outcome"] == "suppression_committed_share_max" else ""
                               for _, line in summary.iterrows()]
    percentiles = []
    for (stage, outcome), part in outcomes.melt(id_vars=["scenario_id", "scenario_set", "stage_year"], value_vars=MAIN_OUTCOMES,
                                                var_name="outcome").groupby(["stage_year", "outcome"]):
        training = part.loc[part["scenario_set"] == "training", "value"].dropna().to_numpy()
        for _, line in part[part["scenario_set"] == "real"].iterrows():
            percentiles.append({"scenario_id": line["scenario_id"], "stage_year": stage, "outcome": outcome, "value": line["value"],
                                "training_percentile": 100 * float((training < line["value"]).mean() + 0.5 * (training == line["value"]).mean())})
    restricted, above = f"fire_type_restricted_mean_{TAIL_CAP_MIN}_min", f"fire_type_share_above_{TAIL_CAP_MIN}_min"
    noise_runs = pd.DataFrame([{"replicate": int(result["task_id"].split("|")[1]), **{key: result["outcomes"][key] for key in [
        "fire_type_calls", "fire_type_calls_with_arrival", "fire_type_mean_min", "fire_type_max_min", "fire_type_median_min", restricted, above]}}
        for result in noise_results if not result["error"]])
    reached = noise_runs["fire_type_calls_with_arrival"]
    noise_runs.insert(5, "fire_type_mean_without_largest_min", (noise_runs["fire_type_mean_min"] * reached - noise_runs["fire_type_max_min"]) / (reached - 1))
    noise_runs.insert(6, "raise_by_largest_call_min", noise_runs["fire_type_mean_min"] - noise_runs["fire_type_mean_without_largest_min"])
    noise = pd.DataFrame([result["outcomes"] for result in noise_results if not result["error"]]).reindex(columns=MAIN_OUTCOMES)
    iqr = summary[(summary["scenario_set"] == "training") & (summary["stage_year"] == NOISE_STAGE_YEAR)].set_index("outcome")
    spread = (iqr.loc[MAIN_OUTCOMES, "q75"] - iqr.loc[MAIN_OUTCOMES, "q25"]).to_numpy()
    noise_table = pd.DataFrame({"outcome": MAIN_OUTCOMES, "mean": noise[MAIN_OUTCOMES].mean().to_numpy(), "sd": noise[MAIN_OUTCOMES].std(ddof=1).to_numpy(),
                                "replicates": len(noise)})
    noise_table["sd_over_training_iqr"] = noise_table["sd"] / spread
    noise_table["days_needed"] = len(shared_days()) * (noise_table["sd"] / (NOISE_TARGET_SHARE_OF_IQR * spread)) ** 2
    worst = noise_runs["raise_by_largest_call_min"].idxmax()
    on_mean = noise_table["outcome"] == "fire_type_mean_min"
    noise_table.loc[on_mean, "largest_raise_by_one_call_min"] = noise_runs.at[worst, "raise_by_largest_call_min"]
    noise_table.loc[on_mean, "sd_without_that_run"] = noise_runs.drop(index=worst)["fire_type_mean_min"].std(ddof=1)
    tables = {"outcomes": outcomes, "failures": failed_tasks(results + noise_results), "summary": summary,
              "real_percentiles": pd.DataFrame(percentiles), "noise": noise_table, "noise_runs": noise_runs}
    if verbose:
        for name, frame in tables.items():
            show_table(f"part C: {name}", frame, verbose)
    return tables


# ----------------------------------------------------------------------------------------------------------------------
# Illustration data for the page: two example scenarios
# ----------------------------------------------------------------------------------------------------------------------

def illustration_scenarios(table):
    """The two example scenarios of the page: ILLUSTRATION_REAL_SCENARIO and the training row with the largest
    ILLUSTRATION_TRAINING_RULE.

    Input
        table : the scenario table (from scenario_rows)
    Output
        The scenario ids (list of two str), e.g. ["real_medium_ageing", "sce77"].
    Example
        illustration_scenarios(scenario_rows())
    """
    training = table[table["scenario_set"] == "training"]
    return [ILLUSTRATION_REAL_SCENARIO, training[ILLUSTRATION_TRAINING_RULE].idxmax()]


def tract_arrivals(table, calls, attributes):
    """Fire-type calls per 2020 census tract and their mean and restricted mean first suppression arrival, in one
    simulated set of calls.

    Input
        table      : the simulated dispatch table (DataFrame)
        calls      : the synthetic calls (DataFrame with call_id and census_tract)
        attributes : the calls' attributes (DataFrame from call_attributes): the call type is the template's
    Output
        One row per tract (DataFrame): census_tract, fire_type_calls, fire_type_calls_with_arrival, mean_first_suppression_min,
        restricted_mean_30_min (arrivals counted up to TAIL_CAP_MIN); both NaN for a tract with fewer than
        MIN_TRACT_CALLS fire-type calls.
    Example
        tract_arrivals(run["table"], calls, attributes).head()
    """
    outcomes = measures.incident_outcomes(table, verbose=False).reindex(calls["call_id"])
    frame = pd.DataFrame({"census_tract": calls["census_tract"].astype(str).to_numpy(),
                          "fire_type": attributes.loc[calls["call_id"], "protocol"].str.startswith(FIRE_PROTOCOL_LETTER).to_numpy(),
                          "minutes": outcomes["first_suppression_min"].to_numpy()})
    frame = frame[frame["fire_type"]].assign(capped=lambda part: part["minutes"].clip(upper=TAIL_CAP_MIN))
    grouped = frame.groupby("census_tract").agg(fire_type_calls=("minutes", "size"), fire_type_calls_with_arrival=("minutes", "count"),
                                                mean_first_suppression_min=("minutes", "mean"), restricted_mean=("capped", "mean")).reset_index()
    grouped = grouped.rename(columns={"restricted_mean": f"restricted_mean_{TAIL_CAP_MIN}_min"})
    grouped.loc[grouped["fire_type_calls"] < MIN_TRACT_CALLS, ["mean_first_suppression_min", f"restricted_mean_{TAIL_CAP_MIN}_min"]] = np.nan
    return grouped


def illustration_stages(table, scenario_ids, inputs, outcomes):
    """Per example scenario and stage year: residents, residents in new dwellings, new dwellings built so far, the call
    layer's expected calls a year by kind (call_generator.plan_calls: expectations, not a draw), and the outcomes of one
    full generated year of the scenario at that stage under the current system (the page shows them as a table by stage
    year; a 28-day run would make the rows jump with its noise).

    Input
        table        : the scenario table (from scenario_rows)
        scenario_ids : the example scenarios (from illustration_scenarios)
        inputs       : call_generator.load_generator_inputs()
        outcomes     : the outcome scalars of those full-year runs (DataFrame with scenario_id, stage_year and the outcomes;
                       from run_illustration)
    Output
        One row per scenario and stage year (DataFrame): scenario_id, stage_year, residents, residents_in_new_dwellings,
        new_dwellings_cumulative, expected calls a year (expected_medical, expected_other_not_structure_fire_code,
        expected_structure_fire_line_1, expected_structure_fire_line_2, expected_structure_fire_code_not_structure_fire),
        and fire_type_mean_min, fire_type_restricted_mean_30_min, fire_type_p90_min, fire_type_share_within_target_gfr,
        fire_type_share_within_target_other_side, suppression_committed_share, suppression_committed_peak_hour_mean.
    Example
        illustration_stages(table, ["real_medium_ageing", "sce77"], inputs, outcomes)
    """
    group_medical, group_structure, group_code = call_generator.GROUP_MEDICAL, call_generator.GROUP_STRUCTURE_FIRE, call_generator.GROUP_NOT_STRUCTURE_FIRE
    shown = ["fire_type_mean_min", f"fire_type_restricted_mean_{TAIL_CAP_MIN}_min", "fire_type_p90_min", "fire_type_share_within_target_gfr",
             "fire_type_share_within_target_other_side",
             "suppression_committed_share", "suppression_committed_peak_hour_mean"]
    indexed = outcomes.set_index(["scenario_id", "stage_year"])
    rows = []
    for scenario_id in scenario_ids:
        row = table.loc[scenario_id]
        for stage in STAGE_YEARS:
            state = read_block_state(scenario_id, stage)
            plan = call_generator.plan_calls({**call_generator.REAL_PARAMETERS, **row.to_dict()}, state, stage, inputs)
            per_year = {group: value * call_generator.DAYS_PER_YEAR for group, value in plan["expected_by_group_per_day"].items()}
            working = plan["expected_working_fires_per_day"] * call_generator.DAYS_PER_YEAR
            rows.append({"scenario_id": scenario_id, "stage_year": stage, "residents": float(state["residents"].sum()),
                         "residents_in_new_dwellings": float(state["residents_in_new_dwellings"].sum()),
                         "new_dwellings_cumulative": float(state.filter(regex=r"^new_").sum().sum()),
                         "expected_medical": per_year.get(group_medical, 0.0),
                         "expected_other_not_structure_fire_code": sum(value for group, value in per_year.items()
                                                                       if group not in (group_medical, group_structure, group_code)),
                         "expected_structure_fire_line_1": working,
                         "expected_structure_fire_line_2": per_year.get(group_structure, 0.0) - working,
                         "expected_structure_fire_code_not_structure_fire": per_year.get(group_code, 0.0),
                         **indexed.loc[(scenario_id, stage), shown].to_dict()})
    return pd.DataFrame(rows)


def illustration_tract_growth(scenario_ids):
    """Per example scenario and 2020 tract: residents in 2025 and 2045 and the new dwellings built by 2045, from
    population_housing.parquet (read with a filter on scenario_id).

    Input
        scenario_ids : the example scenarios
    Output
        One row per scenario and tract (DataFrame): scenario_id, census_tract, residents_2025, residents_2045,
        new_dwellings_by_2045.
    Example
        illustration_tract_growth(["real_medium_ageing"]).head()
    """
    first, last = STAGE_YEARS[0], STAGE_YEARS[-1]
    states = pq.read_table(POPULATION_HOUSING_PARQUET, filters=[("scenario_id", "in", list(scenario_ids)), ("stage_year", "in", [first, last])]).to_pandas()
    states["new_dwellings"] = states.filter(regex=r"^new_").sum(axis=1)
    grouped = states.groupby(["scenario_id", "census_tract", "stage_year"]).agg(residents=("residents", "sum"), new_dwellings=("new_dwellings", "sum")).unstack("stage_year")
    return pd.DataFrame({"residents_2025": grouped[("residents", first)], "residents_2045": grouped[("residents", last)],
                         "new_dwellings_by_2045": grouped[("new_dwellings", last)]}).reset_index()


def illustration_tasks(table, scenario_ids):
    """The illustration tasks: each example scenario at every stage year, a full generated year (365 days), seeded by
    stage_seed, with the per-tract arrivals (kept for ILLUSTRATION_TRACT_STAGES).

    Input
        table, scenario_ids : as illustration_stages
    Output
        A list of task dicts (task_id "illustration|<scenario>|<stage>").
    Example
        len(illustration_tasks(table, ["real_medium_ageing", "sce77"])) -> 10
    """
    days = [str(day.date()) for day in call_generator.sample_days(365, 0)]
    return [{"task_id": f"illustration|{scenario_id}|{stage}", "calls_source": "generate", "scenario": table.loc[scenario_id].to_dict(),
             "stage_year": stage, "days": days, "seed": stage_seed(table.at[scenario_id, "random_seed"], stage),
             "block_state_key": (scenario_id, stage), "tract_arrivals": True} for scenario_id in scenario_ids for stage in STAGE_YEARS]


def run_illustration(workers=WORKERS, verbose=VERBOSE):
    """Write the three illustration files of the page and refresh scenario_runs_files.csv.

    Input
        workers : worker processes for the ten full-year runs (int)
        verbose : whether to print the tables (bool)
    Output
        A dict: scenario_ids, stages, tract_growth, tract_arrival.
    Example
        illustration = run_illustration()
    """
    table = scenario_rows()
    scenario_ids = illustration_scenarios(table)
    if verbose:
        print(f"example scenarios: {scenario_ids}\n{table.loc[scenario_ids].T.to_string()}\n")
    tasks = illustration_tasks(table, scenario_ids)
    results = run_tasks(tasks, min(workers, len(tasks)), verbose)
    stop_on_failures(results, "illustration")
    year_outcomes = pd.DataFrame([{"scenario_id": result["task_id"].split("|")[1], "stage_year": int(result["task_id"].split("|")[2]), **result["outcomes"]}
                                  for result in results])
    stages = illustration_stages(table, scenario_ids, call_generator.load_generator_inputs(), year_outcomes)
    growth = illustration_tract_growth(scenario_ids)
    arrival = pd.concat([pd.DataFrame(result["tracts"]).assign(scenario_id=result["task_id"].split("|")[1], stage_year=int(result["task_id"].split("|")[2]))
                         for result in results if int(result["task_id"].split("|")[2]) in ILLUSTRATION_TRACT_STAGES], ignore_index=True)
    arrival = arrival[["scenario_id", "stage_year", "census_tract", "fire_type_calls", "fire_type_calls_with_arrival", "mean_first_suppression_min",
                       f"restricted_mean_{TAIL_CAP_MIN}_min"]]
    write_output(stages, "illustration_stages.csv", verbose)
    write_output(growth, "illustration_tract_growth.csv", verbose)
    write_output(arrival, "illustration_tract_arrival.csv", verbose)
    write_output(describe_output_files(verbose=False), "scenario_runs_files.csv", verbose)
    return {"scenario_ids": scenario_ids, "stages": stages, "tract_growth": growth, "tract_arrival": arrival}


# ----------------------------------------------------------------------------------------------------------------------
# Headline table, file list
# ----------------------------------------------------------------------------------------------------------------------

def write_output(table, name, verbose=VERBOSE):
    """Write one table into OUTPUT_DIR (CSV, or parquet by extension) and show its shape and first rows.

    Input
        table   : the table (DataFrame)
        name    : the file name with extension (str)
        verbose : whether to print (bool)
    Output
        None. The file is written.
    Example
        write_output(summary, "v4_summary.csv")
    """
    path = OUTPUT_DIR / name
    table.to_parquet(path, index=False) if name.endswith(".parquet") else table.to_csv(path, index=False)
    show_table(f"wrote {name}", table, verbose)


def v4_before_after(summary, first_version=None, verbose=VERBOSE):
    """The V4 before-and-after table: for every measure of BEFORE_AFTER_MEASURES and every reference of
    BEFORE_AFTER_REFERENCES, the value of the first version of the generator (FIRST_VERSION_V4_SUMMARY_CSV; empty when
    it did not measure it) beside this batch's, with a note on what changed since.

    Input
        summary       : this batch's v4_summary (from v4_tables)
        first_version : the first version's v4_summary (DataFrame), or None to read FIRST_VERSION_V4_SUMMARY_CSV
        verbose       : whether to print the table (bool)
    Output
        One row per measure and reference (DataFrame): measure, reference, value_first_version, value_this_batch, note.
    Example
        v4_before_after(summary).query("measure == 'structure_fire_median_min'")   # first version 7.53 against this batch
    """
    previous = (pd.read_csv(FIRST_VERSION_V4_SUMMARY_CSV) if first_version is None else first_version).set_index("measure")
    current = summary.set_index("measure")
    rows = []
    for measure in BEFORE_AFTER_MEASURES:
        for reference, column in BEFORE_AFTER_REFERENCES.items():
            before = previous[column].get(measure, np.nan) if column in previous else np.nan
            after = current[column].get(measure, np.nan) if column in current else np.nan
            note = ("no value for this reference" if pd.isna(before) and pd.isna(after) else "not measured in the first version" if pd.isna(before)
                    else BEFORE_AFTER_NOTES["generated" if reference.startswith("generated") else reference])
            rows.append({"measure": measure, "reference": reference, "value_first_version": before, "value_this_batch": after, "note": note})
    table = pd.DataFrame(rows)
    if verbose:
        print(f"--- V4 before and after\n{table.pivot_table(index='measure', columns='reference', values=['value_first_version', 'value_this_batch'], sort=False).round(4).to_string()}\n")
    return table


def v4_validation_rows(summary):
    """The headline rows of V4 for scenario_runs_validation.csv: every V4 measure with its generated mean and range, the
    record and the default-rule reference.

    Input
        summary : v4_summary (from v4_tables)
    Output
        Rows (list of dicts in the column order test_id, test_name, unit_level, method, metric, value, ci_low, ci_high, n, note).
    Example
        v4_validation_rows(summary)[0]["metric"]
    """
    rows = []
    for _, line in summary.iterrows():
        inside = line["record_inside_range"]
        note = (f"record {line['record']:.4g}; record as synthetic calls, default rule {line['record_as_synthetic_default_rule']:.4g}; "
                f"record calls on random days {line['record_calls_on_random_days']:.4g}; record calls with whole days permuted {line['record_whole_days_permuted']:.4g}; "
                + ("record inside the range" if inside is True else f"record outside the range by {line['gap_to_range']:.4g}" if inside is False
                   else f"limit {V4_RMSE_LIMIT}; sampling floor {line['sampling_floor_mean']:.4g}" if str(line["measure"]).startswith("curve_rmse") else "")
                + (f"; {line['note']}" if line["note"] else ""))
        rows.append({"test_id": "V4", "test_name": "reproduction of fiscal year 2025 by generated years", "unit_level": "generated year (full fiscal year)",
                     "method": "simulator, default rule; range = min and max over the generated years", "metric": line["measure"],
                     "value": line["generated_mean"], "ci_low": line["generated_min"], "ci_high": line["generated_max"], "n": line["years"], "note": note})
    return rows


def v6_validation_rows(summary, screening):
    """The headline rows of V6: per parameter, the number of flagged main outcomes (paired rule; the earlier rule in
    the note) and the largest |t|. A failed parameter has no value and says so.

    Input
        summary   : v6_summary (from v6_tables)
        screening : v6_screening (from v6_tables)
    Output
        Rows (list of dicts in the validation column order).
    Example
        v6_validation_rows(summary, screening)
    """
    rows = []
    for _, line in summary.iterrows():
        part = screening[(screening["parameter"] == line["parameter"]) & screening["outcome"].isin(V6_MAIN_OUTCOMES)]
        failed = line["status"] == V6_FAILED
        size = part["t_statistic"].abs()
        top = part.loc[size.idxmax()] if size.notna().any() else None
        largest = f"largest |t| {abs(top['t_statistic']):.2f} on {top['outcome']} ({top['level']}): {effect_text(top['outcome'], top['difference'])}; " if top is not None else ""
        lost = "; ".join(sorted(set(part.loc[part["status"] == V6_FAILED, "variation"] + " lost " + part.loc[part["status"] == V6_FAILED, "lost_seeds"])))
        rows.append({"test_id": "V6", "test_name": "one-at-a-time screening at real_medium_ageing 2045", "unit_level": "parameter",
                     "method": f"low and high of the range against the baseline on the same {V6_SEEDS} seeds; flag |mean paired difference| > "
                               f"t({1 - (1 - V6_CONFIDENCE) / 2:.3f}, {V6_SEEDS - 1} df) x its standard error",
                     "metric": f"{line['parameter']}: main outcomes flagged", "value": np.nan if failed else line["main_flagged_paired"],
                     "ci_low": np.nan, "ci_high": np.nan, "n": len(part),
                     "note": (f"{V6_FAILED}: {lost}; " if failed else "")
                             + (f"{line['main_outcomes_unavailable']} main outcomes unavailable (a missing pair); " if line["main_outcomes_unavailable"] else "")
                             + f"earlier rule (|ratio| > {V6_FLAG_RATIO}) flags {line['main_flagged_unpaired']}; "
                             + largest + (line["effects"] or ("no effect read (failed)" if failed else "moves nothing"))})
    return rows


def describe_output_files(verbose=VERBOSE):
    """List the output files of this module that exist: file, what one row is, rows, columns.

    Input
        verbose : whether to print the table (bool)
    Output
        One row per file (DataFrame): file, one_row_is, rows, columns.
    Example
        describe_output_files()
    """
    rows = []
    for name, meaning in OUTPUT_FILES.items():
        if name == "scenario_runs_files.csv":
            rows.append({"file": name, "one_row_is": meaning, "rows": np.nan, "columns": "file, one_row_is, rows, columns"})
            continue
        path = OUTPUT_DIR / name
        if not path.exists():
            continue
        table = pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)
        rows.append({"file": name, "one_row_is": meaning, "rows": len(table), "columns": ", ".join(table.columns)})
    files = pd.DataFrame(rows)
    files.loc[files["file"] == "scenario_runs_files.csv", "rows"] = len(files)
    show_table("output files", files, verbose)
    return files


def calibration_hashes():
    """SHA-256 of every file in the calibration folder, to show that a run leaves it untouched.

    Input
        none
    Output
        A dict file name -> hex digest (str).
    Example
        before = calibration_hashes(); ...; calibration_hashes() == before -> True
    """
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(run_calibration.OUTPUT_DIR.iterdir()) if path.is_file()}


def run_self_checks():
    """Assert the docstring examples of the small helpers (no world needed); the notebook runs it first.

    Input
        none
    Output
        None; raises AssertionError when a helper is broken.
    Example
        run_self_checks()
    """
    assert hour_bins_committed(np.array([1800.0]), np.array([5400.0])).to_dict() == {0: 1800.0, 1: 1800.0}
    assert hour_bins_committed(np.array([0.0, 7200.0]), np.array([3600.0, 7300.0])).to_dict() == {0: 3600.0, 2: 100.0}
    assert hour_bins_committed(np.array([1800.0, 0.0]), np.array([5400.0, 600.0]), np.array(["E1", "E2"])).to_dict() == {("E1", 0): 1800.0, ("E1", 1): 1800.0, ("E2", 0): 600.0}
    # 3. shares within target over the calls reached and over all calls (a call not reached is not within target)
    arrival = first_arrival_stats(pd.Series([5.0, 8.0, 12.0, np.nan]), pd.Series(["GFR", "GFR", "ACFR", "ACFR"]), "x")
    assert arrival["x_share_within_target_gfr"] == 0.5 and arrival["x_share_within_target_other_side"] == 1.0
    assert arrival["x_calls"] == 4 and arrival["x_calls_with_arrival"] == 3 and arrival["x_share_within_target"] == 2 / 3
    assert arrival["x_calls_gfr"] == 2 and arrival["x_calls_with_arrival_gfr"] == 2 and arrival["x_calls_other_side"] == 2 and arrival["x_calls_with_arrival_other_side"] == 1
    assert arrival["x_share_within_target_gfr_all_calls"] == 0.5 and arrival["x_share_within_target_other_side_all_calls"] == 0.5
    assert arrival["x_share_within_target_all_calls"] == 0.5
    plain = first_arrival_stats(pd.Series([4.0, 40.0, np.nan]), pd.Series(["GFR", "GFR", "GFR"]), "y", targets=False)
    assert plain["y_mean_min"] == 22.0 and plain[f"y_restricted_mean_{TAIL_CAP_MIN}_min"] == (4.0 + TAIL_CAP_MIN) / 2   # an arrival counts up to the cap
    assert plain[f"y_share_above_{TAIL_CAP_MIN}_min"] == 0.5 and plain["y_max_min"] == 40.0 and "y_share_within_target_gfr" not in plain
    shares = [{"unit_id": "E1", "committed_share": 0.2, "can_take_maximum": True}, {"unit_id": "E8", "committed_share": 0.3, "can_take_maximum": True},
              {"unit_id": "TR1", "committed_share": 0.4, "can_take_maximum": False}, {"unit_id": "E9", "committed_share": np.nan, "can_take_maximum": True}]
    assert largest_unit(shares) == "E8"                                          # TR1 is in service too little to take the maximum
    # 1. a call that lost every request keeps its type: it counts as a fire-type call that no unit reached
    one_day = pd.DatetimeIndex([DAY_ZERO])
    received = DAY_ZERO + pd.Timedelta(hours=10)
    table = pd.DataFrame({"incident_id": ["A"], "unit_id": ["E1"], "unit_class": [SUPPRESSION_CLASS], "call_received_at": [received],
                          "dispatched_at": [received + pd.Timedelta(minutes=1)], "arrived_at": [received + pd.Timedelta(minutes=5)],
                          "cleared_at": [received + pd.Timedelta(minutes=30)], "in_gainesville_city_limits": [True], "priority": ["High"],
                          "call_type": ["Fire"], "protocol": ["F52"], "problem_text": ["F52 Alarm"], "jurisdiction": [GFR_LABEL]})
    calls = pd.DataFrame({"call_group": "alarms", "protocol": "F52", "structure_fire": False, "period": "fitting months", "side": GFR_LABEL,
                          "census_block": "", **{zone: False for zone in ZONES}}, index=pd.Index(["A", "B"], name="call_id"))   # B: no run left
    hours = pd.DataFrame({"E1": [24.0]}, index=one_day)
    scalars, _ = outcome_scalars(table, calls, pd.DataFrame(columns=["incident_id", "line", "minutes"]), one_day, hours, hours)
    assert scalars["fire_type_calls"] == 2 and scalars["fire_type_calls_with_arrival"] == 1 and scalars["fire_type_share_within_target_gfr"] == 1.0
    assert scalars["fire_type_share_within_target_gfr_all_calls"] == 0.5 and scalars["not_fire_type_first_fire_based_calls"] == 0
    assert curve_shares(pd.Series([1.0, np.nan]))[measures.RESPONSE_GRID_MINUTES == 2.0][0] == 0.5
    #    a commitment 23:30 to 00:30 counts 30 minutes on its day
    assert float(committed_in_days(np.array([23.5 * SECONDS_PER_HOUR]), np.array([24.5 * SECONDS_PER_HOUR]), one_day).sum()) == 1800.0
    # 1. paired V6 test: a steady effect of +1 (seed noise 0.1) is flagged by the paired rule but not by the earlier one
    seeds = [V6_SEED_BASE + k for k in range(V6_SEEDS)]
    noise = [0.0, 0.1, -0.1, 0.0, 0.0]
    variation = {"variation": "x=high", "parameter": "x", "level": "high", "value": 1.0, "row": None, "same_as_baseline": False}
    fake = [{"task_id": f"v6|baseline|{seed}", "error": None, "outcomes": {"y": float(k)}} for k, seed in enumerate(seeds)]
    fake += [{"task_id": f"v6|x=high|{seed}", "error": None, "outcomes": {"y": k + 1.0 + noise[k]}} for k, seed in enumerate(seeds)]
    screening, summary = v6_tables(fake, [variation], verbose=False)
    row = screening.query("variation == 'x=high'").iloc[0]
    expected_se = np.std(noise, ddof=1) / np.sqrt(V6_SEEDS)
    assert row["status"] == V6_COMPLETE and row["pairs"] == V6_SEEDS and abs(row["difference"] - 1.0) < 1e-12
    assert abs(row["standard_error"] - expected_se) < 1e-12 and abs(row["t_critical"] - stats.t.ppf(0.975, V6_SEEDS - 1)) < 1e-12 and bool(row["flagged"])
    assert abs(row["ratio_unpaired"] - 1.0 / (np.std(range(V6_SEEDS), ddof=1) * np.sqrt(2 / V6_SEEDS))) < 1e-12 and not bool(row["flagged_unpaired"])
    assert summary.iloc[0]["main_flagged_paired"] == 0 and summary.iloc[0]["flagged_outcomes_all"] == 1   # "y" is not a main outcome
    # 2. a lost seed: the variation is failed, has no effect and is not listed as moving nothing
    fake_lost = fake[:-1] + [{"task_id": f"v6|x=high|{seeds[-1]}", "error": "Traceback ...\nValueError: lost", "outcomes": {}}]
    screening, summary = v6_tables(fake_lost, [variation], verbose=False)
    row = screening.query("variation == 'x=high'").iloc[0]
    assert row["status"] == V6_FAILED and np.isnan(row["difference"]) and pd.isna(row["flagged"]) and str(seeds[-1]) in row["lost_seeds"]
    assert summary.iloc[0]["status"] == V6_FAILED and pd.isna(summary.iloc[0]["moves_nothing"])
    # 2. one missing outcome among the five pairs: that outcome is unavailable (no effect, no flag), the others stand
    fake_gap = [{**result, "outcomes": {**result["outcomes"], "z": 1.0}} for result in fake]
    fake_gap[-1] = {**fake_gap[-1], "outcomes": {"y": fake_gap[-1]["outcomes"]["y"], "z": np.nan}}
    screening, summary = v6_tables(fake_gap, [variation], verbose=False)
    rows = screening.query("variation == 'x=high'").set_index("outcome")
    assert rows.at["z", "status"] == V6_UNAVAILABLE and rows.at["z", "pairs"] == V6_SEEDS - 1 and pd.isna(rows.at["z", "flagged"]) and np.isnan(rows.at["z", "difference"])
    assert rows.at["y", "status"] == V6_COMPLETE and bool(rows.at["y", "flagged"])
    #    and a V4 measure missing in one generated year is reported with its years and not judged against the range
    years = [{"task_id": f"v4|seed{1000 + k}", "error": None, "unit_shares": [], "outcomes": {"m": 1.0 + k, **({"n": 5.0} if k else {})}} for k in range(3)]
    reference_units = {"record": pd.DataFrame(), "record as synthetic calls, default rule": pd.DataFrame()}
    references = {"record": {"m": 2.0, "n": 9.0}, "record as synthetic calls, default rule": {"m": 2.0, "n": 5.0},
                  "record calls on random days": {"m": 2.0, "n": 5.0}, "record calls with whole days permuted": {"m": 2.0, "n": 5.0}, "sampling floor": {}}
    summary = v4_tables(years, references, reference_units, verbose=False)[1].set_index("measure")
    assert bool(summary.at["m", "record_inside_range"]) and summary.at["n", "years"] == 2 and pd.isna(summary.at["n", "record_inside_range"])
    assert summary.at["n", "note"].startswith("available in 2 of 3 years")
    lost_baseline = [result for result in fake if result["task_id"] != f"v6|baseline|{seeds[0]}"]   # a baseline seed never ran: every variation fails
    assert v6_tables(lost_baseline, [variation], verbose=False)[0].query("variation == 'x=high'").iloc[0]["status"] == V6_FAILED
    failures = failed_tasks(fake_lost)
    assert failures.to_dict("records") == [{"task_id": f"v6|x=high|{seeds[-1]}", "error": "ValueError: lost"}]
    assert list(failed_tasks(fake).columns) == ["task_id", "error"] and failed_tasks(fake).empty
    try:
        stop_on_failures(fake_lost, "test")
        raise AssertionError("stop_on_failures did not stop")
    except RuntimeError as error:
        assert "ValueError: lost" in str(error)
    assert stage_seed(1, 2025) == stage_seed(1, 2025) != stage_seed(1, 2030)
    #    whole days permuted: the calls of one day stay together and keep their time of day
    day_calls = pd.DataFrame({"call_time": pd.to_datetime(["2024-10-01 08:00", "2024-10-01 17:30", "2024-10-02 09:15"])})
    moved_days = permute_days(day_calls)["call_time"]
    assert moved_days.iloc[0].normalize() == moved_days.iloc[1].normalize() != moved_days.iloc[2].normalize()
    assert (moved_days.dt.time == day_calls["call_time"].dt.time).all()
    assert effect_text("fire_type_mean_min", 0.2) == "+12 s" and effect_text("x_share", -0.015) == "-1.5 points"
    assert effect_text("assembly_median_min_line_1", 0.5) == "+30 s" and effect_text(f"fire_type_share_above_{TAIL_CAP_MIN}_min", 0.012985) == "+1.3 points"
    units = {"fire_type_mean_min": " s", f"fire_type_restricted_mean_{TAIL_CAP_MIN}_min": " s", f"fire_type_share_above_{TAIL_CAP_MIN}_min": " points",
             "fire_type_p90_min": " s", "fire_type_share_within_target_gfr": " points", "fire_type_share_within_target_other_side": " points",
             "structure_fire_mean_min": " s", "structure_fire_median_min": " s", "assembly_median_min_line_1": " s", "assembly_median_min_line_2": " s",
             "suppression_committed_share": " points", "suppression_committed_share_max": " points", "suppression_committed_peak_hour_mean": ""}
    assert set(units) == set(V6_MAIN_OUTCOMES)                                   # every main outcome is printed in its own unit
    assert all(effect_text(name, 0.5).endswith(unit) if unit else not effect_text(name, 0.5).endswith((" s", " points")) for name, unit in units.items())
    # the overlap measure: the first fire-based REQUEST of a call, commitments to the same call do not count. Call A: E1
    # leaves first (request at 0 s), E2 arrives first; call B asks at 50 s, when E1 is still on A
    runs = pd.DataFrame({"incident_id": ["A", "A", "B"], "request_pool": "engine", "dispatched_at": [0.0, 10.0, 50.0]})
    probe = {"scenario": {"runs": runs, "travel": pd.DataFrame({"E1": [100.0] * 3, "E2": [200.0] * 3}), "keep_recorded": pd.Series(False, index=runs.index)},
             "replay": pd.DataFrame({"unit_id": ["E1", "E2", "E2"], "dispatched_at": [0.0, 10.0, 60.0], "cleared_at": [1000.0, 900.0, 1500.0]})}
    probe_calls = pd.DataFrame({"protocol": ["E10", "E10"]}, index=pd.Index(["A", "B"], name="call_id"))
    requests = first_fire_based_requests(probe, probe_calls)
    assert requests["row"].tolist() == [0, 2] and requests["request_s"].tolist() == [0.0, 50.0]
    overlap = closest_unit_committed(probe, probe_calls)
    assert overlap["not_fire_type_closest_known_calls"] == 2 and overlap["not_fire_type_closest_committed_calls"] == 1   # only B: E1 is on another call
    # 5. the fingerprint lists the files an earlier list missed (fingerprint_inputs raises otherwise), none of our outputs, no cache
    inputs = fingerprint_inputs()
    own_outputs = {str((OUTPUT_DIR / name).relative_to(PROJECT_ROOT)) for name in list(OUTPUT_FILES) + list(simulator_link.OUTPUT_FILES)}
    assert not inputs["path"].isin(own_outputs).any() and not inputs["path"].str.contains(TASK_CACHE_DIR.name).any()
    assert {str(path.relative_to(PROJECT_ROOT)) for path in GENERATED_YEARS if path.exists()} <= set(inputs["path"])
    #    and a year the provenance does not list is refused
    assert not check_generated_years([OUTPUT_DIR / "generated_calls" / "not_a_year.parquet"], verbose=False)["produced_by_present_generator"].iloc[0]
    print(f"self-checks passed (fingerprint over {len(inputs)} files)")


def unit_share_table(part_a, part_b, part_c):
    """Stack the unit tables of every run (outcome_scalars) into one long table (unit_committed_shares.parquet).

    Input
        part_a, part_b, part_c : the dicts of run_part_a, run_part_b, run_part_c
    Output
        One row per run and suppression unit (DataFrame): part ("V4", "V6", "C"), run (task id, or "record" for the
        record itself), unit_id, hours_in_service, service_share, committed_hours, committed_share, can_take_maximum.
    Example
        unit_share_table(part_a, part_b, part_c).query("run == 'record'").nlargest(3, "committed_share")
    """
    pieces = [part_a["reference_units"]["record"].assign(part="V4", run="record")]
    for part, results in [("V4", part_a["results"]), ("V6", part_b["results"]), ("C", part_c["results"])]:
        pieces += [pd.DataFrame(result["unit_shares"]).assign(part=part, run=result["task_id"]) for result in results if not result["error"]]
    return pd.concat(pieces, ignore_index=True)[["part", "run", "unit_id", "hours_in_service", "service_share", "committed_hours", "committed_share",
                                                 "can_take_maximum"]]


def run_station9_variant(world, templates, verbose=VERBOSE):
    """Part D: the like-for-like Station 9 comparison (one company against none, beside two companies against none),
    through simulator_link.refresh_station9, which rewrites the Station 9 files and simulator_validation.csv.

    Input
        world, templates : from simulator_link.load_calibrated
        verbose          : whether to print every table (bool)
    Output
        The dict of simulator_link.refresh_station9, plus reference (the calibration replay).
    Example
        station9 = run_station9_variant(world, templates)
    """
    reference = simulator_link.replay_calibration(world, templates, verbose=False)
    return {**simulator_link.refresh_station9(world, templates, reference, verbose), "reference": reference}


def run_part_a(workers=WORKERS, verbose=VERBOSE):
    """Part A, V4: the generated years and the references (tasks, cached), the tables, the diagnosis.

    Input
        workers : worker processes (int)
        verbose : whether to print every step (bool)
    Output
        A dict: years_check, results, references, reference_units, reproduction, summary, diagnosis, record_tail, overlap
        (and the files v4_generated_years_check.csv, v4_reproduction.csv, v4_summary.csv, v4_diagnosis.csv,
        v4_record_tail.csv, v4_overlap_diagnosis.csv, v4_before_after.csv are written).
    Raises
        RuntimeError, before any simulation, when a saved year was not produced by the present generator
        (check_generated_years), and, before any table, when a task failed (all 20 years and the three references must run).
    Example
        part_a = run_part_a()
    """
    years_check = check_generated_years(verbose=verbose)
    write_output(years_check, "v4_generated_years_check.csv", verbose)
    refused = years_check[~years_check["produced_by_present_generator"]]
    if len(refused):
        raise RuntimeError(f"V4 refuses {len(refused)} saved years the present generator did not produce:\n{refused.to_string(index=False)}")
    init_worker()
    world, templates = WORKER["world"], WORKER["templates"]
    results = run_tasks(v4_tasks(), workers, verbose)
    stop_on_failures(results, "V4")
    references, reference_units = v4_references(world, results, verbose)
    reproduction, summary = v4_tables(results, references, reference_units, verbose)
    diagnosis = v4_diagnosis(WORKER["synthetic_world"], templates, pd.read_parquet(GENERATED_YEARS[0]), verbose)
    write_output(reproduction, "v4_reproduction.csv", verbose)
    write_output(summary, "v4_summary.csv", verbose)
    write_output(diagnosis_table(diagnosis), "v4_diagnosis.csv", verbose)
    tail = record_tail(world["dispatches"], record_attributes(pd.read_parquet(TEMPLATES_PARQUET), WORKER["zones"], WORKER["record_outcomes"]), verbose)
    write_output(tail, "v4_record_tail.csv", verbose)
    overlap = pd.DataFrame(next(result for result in results if result["task_id"] == "v4|record")["overlap"])
    write_output(overlap, "v4_overlap_diagnosis.csv", verbose)
    write_output(v4_before_after(summary, verbose=verbose), "v4_before_after.csv", verbose)
    return {"years_check": years_check, "results": results, "references": references, "reference_units": reference_units,
            "reproduction": reproduction, "summary": summary, "diagnosis": diagnosis, "record_tail": tail, "overlap": overlap}


def run_part_b(workers=WORKERS, verbose=VERBOSE):
    """Part B, V6: the variations, their block states, the runs (tasks, cached) and the screening tables.

    Input
        workers : worker processes (int)
        verbose : whether to print every step (bool)
    Output
        A dict: baseline, variations, states, results, screening, summary (and v6_screening.csv, v6_summary.csv are written).
    Example
        part_b = run_part_b()
    """
    table = scenario_rows()
    baseline = table.loc[V6_BASELINE_SCENARIO]
    variations = v6_variations(baseline, pd.read_csv(SCENARIO_PARAMETERS_CSV))
    states = v6_block_states(baseline, variations, verbose)
    results = run_tasks(v6_tasks(baseline, variations, states), workers, verbose)
    screening, summary = v6_tables(results, variations, verbose)
    write_output(screening, "v6_screening.csv", verbose)
    write_output(summary, "v6_summary.csv", verbose)
    return {"baseline": baseline, "variations": variations, "states": states, "results": results, "screening": screening, "summary": summary}


def run_part_c(workers=WORKERS, verbose=VERBOSE):
    """Part C: every scenario at every stage year on the 28 shared days, and the 28-day noise (tasks, cached).

    Input
        workers : worker processes (int)
        verbose : whether to print every step (bool)
    Output
        The dict of scenario_outcome_tables plus results (and scenario_outcomes_current_system.parquet,
        scenario_outcomes_failures.csv (even when empty), scenario_outcomes_summary.csv,
        scenario_outcomes_real_percentiles.csv, scenario_outcomes_noise.csv, scenario_outcomes_noise_runs.csv are written).
    Example
        part_c = run_part_c()
    """
    table = scenario_rows()
    tasks, noise = scenario_tasks(table), noise_tasks(table)
    results = run_tasks(tasks + noise, workers, verbose)
    write_output(failed_tasks(results), "scenario_outcomes_failures.csv", verbose)       # first, so it exists whatever happens next
    tables = scenario_outcome_tables(results[:len(tasks)], table, results[len(tasks):], verbose)
    write_output(tables["outcomes"], "scenario_outcomes_current_system.parquet", verbose)
    write_output(tables["summary"], "scenario_outcomes_summary.csv", verbose)
    write_output(tables["real_percentiles"], "scenario_outcomes_real_percentiles.csv", verbose)
    write_output(tables["noise"], "scenario_outcomes_noise.csv", verbose)
    write_output(tables["noise_runs"], "scenario_outcomes_noise_runs.csv", verbose)
    return {**tables, "results": results}


def run_all(workers=WORKERS, verbose=VERBOSE):
    """Run parts A, B and C in one go and write every output of this module (part D: run_station9_variant).

    Every simulation is a cached task (run_tasks), so an interrupted run restarts where it stopped and a repeated run
    only rebuilds the tables; a change to the call layer, the scenario tables or the code reruns what it affects.

    Input
        workers : worker processes (int)
        verbose : whether to print every step (bool)
    Output
        A dict: part_a, part_b, part_c, validation, files.
    Example
        outputs = run_all()
    """
    part_a, part_b, part_c = run_part_a(workers, verbose), run_part_b(workers, verbose), run_part_c(workers, verbose)
    validation = pd.DataFrame(v4_validation_rows(part_a["summary"]) + v6_validation_rows(part_b["summary"], part_b["screening"]))
    write_output(validation, "scenario_runs_validation.csv", verbose)
    write_output(unit_share_table(part_a, part_b, part_c), "unit_committed_shares.parquet", verbose)
    files = describe_output_files(verbose)
    write_output(files, "scenario_runs_files.csv", verbose)
    return {"part_a": part_a, "part_b": part_b, "part_c": part_c, "validation": validation, "files": files}


if __name__ == "__main__":
    run_all()
