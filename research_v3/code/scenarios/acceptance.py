"""Immediate acceptance checks of the reworked scenario generator: one function per work item, each printing its
numbers against every threshold and returning True only when all hold.

Run one item from research_v3/code with: python -m scenarios.acceptance D4
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from scenarios import landing

# =============================================================================================
# Constants
# =============================================================================================
LEGACY_DIR = landing.OUTPUT_DIR                                          # [DESIGN] outputs of the old generator, never written
ARCHIVE_DIR = landing.PROJECT_ROOT / "research_v3" / "archive" / "scenarios_0be7af4"   # [DESIGN] copy of LEGACY_DIR at commit 0be7af4
LOGS_DIR = landing.PROJECT_ROOT / "research_v3" / "logs"                # [DESIGN] receipts and reviews of every item
HINDCAST_ERROR_MAX = 0.25                    # [DESIGN] work plan: hindcast tract allocation error must stay below this
PLAN_BASELINE_ERRORS = {landing.METHOD_NAIVE_A: 0.382, landing.METHOD_NAIVE_C: 0.625,
                        landing.METHOD_POISSON: 0.367}   # [SOURCE] work plan: the three baselines' tract errors to beat
CORRECTION_SHARE_TOLERANCE = 0.03            # [DESIGN] work plan: corrected shares within this of the 2019-2025 record
HINDCAST_TEST_NAME = "hindcast 2019-2025, all new dwellings"   # [SOURCE] landing_validation.csv test of the hindcast
SHAP_ADDITIVITY_MAX = 1e-6                   # [DESIGN] work plan: base value + sum of SHAP values = log prediction within this
CODE_DIR = landing.PROJECT_ROOT / "research_v3" / "code"                # [DESIGN] the scenario and simulator packages
SIMULATOR_DIR = CODE_DIR / "simulator"                                  # [DESIGN] downstream dispatch code, never imported upstream
SCENARIO_MODULES = ["landing", "housing_stock", "scenario_table", "population_housing", "fire_rates", "call_rates",
                    "call_generator"]           # [DESIGN] the modules of the scenario generator
TRAVEL_OR_CANCELLATION_WORDS = ("travel", "cancel", "line", "fate", "arriv", "turnout", "enroute", "dispatch")   # [DESIGN]
                                             # a column naming one of these would carry travel times or cancellation outcomes
URBAN_STATE = landing.V4_DIR / "urban_state.parquet"                    # [DESIGN] block state of every scenario and stage
DEMAND_RATES = landing.V4_DIR / "demand_rates.parquet"                  # [DESIGN] tract rates (built in D11 / D2)
DIURNAL_PROFILES_PARQUET = landing.V4_DIR / "diurnal_profiles.parquet"   # [DESIGN] hour shares per class
SCENARIO_PARAMS = landing.V4_DIR / "scenario_params.parquet"            # [DESIGN] the scenario table
POPULATION_CHECKS = landing.V4_DIR / "population_housing_scenario_checks.csv"   # [DESIGN] per-scenario allocation checks
STAGE_YEARS = [2025, 2030, 2035, 2040, 2045]   # [DESIGN] stage years of the generator
ESTIMATE_2025 = 298_485                      # [SOURCE] BEBR estimate of county residents, 2025
TOTAL_2025_TOLERANCE = 1e-6                  # [DESIGN] work plan: 2025 county total within this (D5 checks the absolute gap in
                                             # residents, stricter than relative; S3 uses it as a relative gap)
PATH_TOTAL_TOLERANCE = 1e-9                  # [DESIGN] work plan: county totals of every stage within this (relative)
NEW_DWELLINGS_TOLERANCE = 1e-6               # [DESIGN] work plan: new dwellings = added residents x ratio within this (relative)
GROWTH_TRAINING_RANGE = (-0.17, 0.45)        # [SOURCE] work plan: training range of growth_20yr
HISTORICAL_GROWTH_WINDOWS = (0.28, 0.36, 0.44)   # [SOURCE] work plan: county 20-year growth of the windows since 1980
STRESS_GROWTH = 0.60                         # [SOURCE] work plan: growth of the stress set
DWELLINGS_RATIO_FIXED = 0.4797               # [SOURCE] work plan: dwellings per added resident outside the stress rows
DWELLINGS_RATIO_STRESS_ROWS = {"stress_10": 0.323, "stress_11": 0.723}   # [SOURCE] work plan S4 (7): the two stress rows
                                             # of dwellings per added resident, as scenario_table numbers them
CAPACITY_TOLERANCE = 1e-6                    # [DESIGN] dwellings a stage may exceed a block's capacity by (float rounding)
LANDING_TOTAL_MAX = 0.90                     # [SOURCE] work plan: largest total push of a training row
CALL_GROUPS_FY2025 = ["medical", "structure fire", "alarms", "vehicle accidents", "citizen assist", "outside and brush fires",
                      "vehicle fires", "gas, fuel, hazmat, odor, smoke", "structure-fire code, not a structure fire",
                      "other fire-service codes", "no protocol code"]   # [SOURCE] the 11 FY2025 call groups (call_rates)
CALL_CLASSES = ["structure_fire", "other_fire", "ems_other"]   # [SOURCE] work plan: the three planning classes
SUM_TOLERANCE = 1e-9                         # [DESIGN] work plan: relative tolerance of the D11 sums and the D12 factors
MEDICAL_FACTOR_TESTED = 1.6                  # [SOURCE] work plan D12: medical_rate_factor compared with 1.0
MEDICAL_RAMP_EXPECTED = {2045: 1.6, 2035: 1.3}   # [SOURCE] work plan D12: expected ems_other ratio by stage year
NEW_HOUSING_CALL_RATIO_MEASURED = 0.576      # [SOURCE] work plan D12: FY2025 new-housing call-rate ratio
STRUCTURE_FIRES_2025 = 385                   # [SOURCE] FY2025 structure fires (the county's 2025 level)
UNKNOWN_AGE_RATE_MAX = 1.02                  # [SOURCE] work plan: the unknown-age house rate must not exceed this (per 1,000)
STRUCTURE_TOLERANCE = 1e-6                   # [DESIGN] work plan: relative tolerance of the D13 totals and ratios
OUTPUT_A_LIMIT_MB = 150                      # [SOURCE] user ruling of 2026-12-06 (D2): the plan's 50 MB raised, since the
                                             # block-level float64 urban_state that D7 checks at 1e-9 needs about 129 MB
SAMPLED_YEARS = 20                           # [SOURCE] work plan: years sampled for the D2 means
Z_95 = 1.959963984540054                     # [STANDARD] two-sided 95% normal quantile
PRESENT_PARAMETERS = ["population_2025_factor", "present_shift_to_west", "present_shift_to_edge"]   # [SOURCE] removed by D5
SET_ROWS = {"train": 500, "val": 100, "reference": 9, "stress": 12}   # [SOURCE] work plan S1-S4: rows of each set
TRAINING_RANGES = {"growth_20yr": GROWTH_TRAINING_RANGE, "growth_first_decade_share": (0.25, 0.75),
                   "medical_rate_factor": (0.95, 1.60), "new_housing_call_rate_ratio": (0.38, 1.00)}   # [SOURCE] work plan D6, D7, D12
INDEPENDENT_COORDINATES = {**TRAINING_RANGES, "landing_u1": (0.0, 1.0), "landing_u2": (0.0, 1.0), "landing_u3": (0.0, 1.0)}   # [SOURCE]
                                             # work plan S1: the 7 independent coordinates (the landing simplex by its 3 uniforms)
LANDING_SHARE_COLUMNS = ["landing_core", "landing_west", "landing_edge"]   # [DESIGN] scenario_params columns of the pushes
FROZEN_PLAN_VALUES = {"dwellings_per_added_resident": 0.4797, "peak_to_trough_ratio": 3.1126,
                      "new_housing_fire_rate_ratio": 0.448}   # [SOURCE] work plan D7, D12, D13: frozen values (fire ratio to 3 decimals)
FROZEN_DECIMALS = {"dwellings_per_added_resident": 4, "peak_to_trough_ratio": 4, "new_housing_fire_rate_ratio": 3}   # [DESIGN]
QUINTILES = 5                                # [SOURCE] work plan S1 / S2: coverage in fifths of each range
TAIL_ROWS_MIN = 25                           # [SOURCE] work plan S1: train rows lighter than the official low and heavier
                                             # than the official high series at 2045, each at least this many (5%)
S1_RULING_LIGHTER_ROWS = 23                  # [SOURCE] accepted by the user on 2026-12-06 ("可以接受"; Gemini agreed): exactly
                                             # these 23 lighter rows (the plan's ranges imply 4.47%); the threshold stays 25
REFERENCE_IDS = [f"ref_{series}_{pattern}" for series in ["low", "med", "high"] for pattern in ["trend", "core", "west"]]   # [SOURCE] S3
SCENARIO_ADAPTER = landing.PROJECT_ROOT / "code" / "dispatch_simulator" / "scenario_adapter.py"   # [DESIGN] the RL training loader
VALIDATION_DIR = landing.V4_DIR / "validation"   # [DESIGN] tables of validate_scenarios.py
TRACT_SHARE_R_MIN = 0.98                     # [SOURCE] work plan V1: tract-share Pearson r of ems_other and other_fire
HOUR_TVD_MAX = 0.02                          # [SOURCE] work plan V1: 24-hour TVD below this
PERMUTATION_P_MIN = 0.05                     # [SOURCE] work plan V1: structure-fire permutation p at least this
TRACT_ERROR_MAX = 0.25                       # [SOURCE] work plan V2 / D8: tract allocation error below this
SHAP_TOP = 5                                 # [SOURCE] work plan V2: top SHAP features checked
LANDING_TRACTS_MIN = 52                      # [SOURCE] work plan V3 (2): tracts inside the envelope, of 58
MEDICAL_TRACTS_MIN = 33                      # [SOURCE] work plan V3 (3): tracts inside each year, of 37
FACTORS = 17                                 # [SOURCE] work plan V4: factors in the parsimony table
V3_RULING = {"landing tracts": 38, "medical totals outside": {"2022": 8.0}, "medical tracts": {"2019": 14, "2021": 15, "2022": 12}}   # [SOURCE]
                                             # user ruling of 2026-12-06 (after the Gemini discussion, confirmed): exactly these
                                             # coverages accepted as a documented scope limit, targets kept
                                             # (research_v3/logs/gemini_discussion_rulings.md)
EDGE_SHARE_TOLERANCE = 0.03                  # [SOURCE] work plan D8 (2), reading (2b) of the user's ruling of 2026-12-06 (after
                                             # the Gemini discussion): the 2025-state edge share of the saved production model
                                             # within this of the 2019-2025 record
REPRODUCTION_TOLERANCE = 1e-9                # [DESIGN] the scored production model must reproduce landing_potential.parquet
STATIC_INPUTS = [landing.V4_DIR / "template_requirements.parquet", landing.V4_DIR / "template_onscene.parquet"]   # [DESIGN]
                                             # static inputs exported once from the simulator


# =============================================================================================
# Checks
# =============================================================================================
def report(name: str, value, passed: bool) -> bool:
    """Print one acceptance line "PASS | FAIL  name: value" and return passed; used by every check.

    Input:  name (str, what is measured), value (any printable), passed (bool).
    Output: bool, the same passed.

    Example:
        >>> report("files in archive", 1757, True)       # prints "PASS  files in archive: 1757"
    """
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {value}")
    return passed


def relative_files(folder) -> dict:
    """Every file below a folder with its size and modification time, keyed by the path relative to the folder; a
    folder that cannot be read raises instead of being skipped.

    Input:  folder (Path).
    Output: dict relative path (str) -> (bytes, modification time in ns), e.g. {"v6_summary.csv": (8734, 17...)}.

    Example:
        >>> len(relative_files(LEGACY_DIR))                # 1757
    """
    def raise_error(error: OSError) -> None:                       # an unreadable folder must fail, not be skipped
        raise error

    files = {}
    for root, _, names in os.walk(folder, onerror=raise_error):
        for name in names:
            path = os.path.join(root, name)
            status = os.stat(path)
            files[os.path.relpath(path, folder)] = (status.st_size, status.st_mtime_ns)
    return files


def check_archive_matches_legacy() -> bool:
    """The archive is a byte-identical copy of the legacy outputs, the legacy files keep their original modification
    times (nothing rewrote them), and the new output and log folders exist and accept a file.

    Input:  none (walks LEGACY_DIR and ARCHIVE_DIR, writes and deletes one temporary file in V4_DIR).
    Output: bool.

    Example:
        >>> check_archive_matches_legacy()                  # prints five PASS lines, returns True
    """
    legacy, archive = relative_files(LEGACY_DIR), relative_files(ARCHIVE_DIR)
    same_list = bool(legacy) and sorted(legacy) == sorted(archive)        # two empty or missing folders do not pass
    mismatched = [name for name in sorted(legacy) if name in archive
                  and landing.file_sha256(LEGACY_DIR / name) != landing.file_sha256(ARCHIVE_DIR / name)]
    retimed = [name for name in sorted(legacy) if name in archive and legacy[name] != archive[name]]
    with tempfile.NamedTemporaryFile(dir=landing.V4_DIR) as probe:
        writable = os.path.exists(probe.name)
    results = [report("same file list (legacy / archive)", f"{len(legacy)} / {len(archive)} files", same_list),
               report("files whose SHA-256 differs", len(mismatched), not mismatched and same_list),
               report("legacy files with changed size or modification time", len(retimed), not retimed and same_list),
               report("scenarios_v4 exists and is writable", str(landing.V4_DIR.relative_to(landing.PROJECT_ROOT)), writable),
               report("logs folder exists", str(LOGS_DIR.relative_to(landing.PROJECT_ROOT)), LOGS_DIR.is_dir())]
    if mismatched or retimed:
        print("first differing files:", (mismatched + retimed)[:10])
    return all(results)


def check_landing_models() -> bool:
    """The two landing models: (1) the corrected hindcast model's 2019-2025 tract allocation error is below 0.25 and
    below the three baselines (the work plan's numbers and this run's); (2) as ruled by the user on 2026-12-06 after the
    Gemini discussion: (2a) calibration:
    with no push, the production procedure as it stood at the end of 2018 (the saved hindcast surface times the saved
    production correction) allocates the 2019-2025 total from the 2018 state with the recorded shares of the three
    zones and of rebuilding within 0.03; (2b) the saved production model scored at the 2025 state reproduces
    landing_potential.parquet, and its corrected edge share is within 0.03 of the 2019-2025 record (the outward bias
    D8 names), the other groups printed with their raw and corrected gaps; (3) the hindcast model does not
    change when every parcel dated after 2018 is removed from its input stock (fit table, settings, correction and
    in-sample predictions identical), its correction groups are those of the 2010 urban area, and the saved hindcast
    model carries the same settings and correction.

    Input:  none (reads landing_validation.csv, landing_blocks.parquet, landing_potential.parquet and the two saved
            models in V4_DIR; refits the hindcast model twice, a few minutes).
    Output: bool.

    Example:
        >>> check_landing_models()
    """
    validation = pd.read_csv(landing.OUTPUT_FILES["validation"])
    tract = validation[(validation["test_name"] == HINDCAST_TEST_NAME) & (validation["metric"] == "allocation_error")
                       & (validation["unit_level"] == "tract")].set_index("method")["value"]
    corrected = float(tract[landing.METHOD_BOOSTING_CORRECTED])
    results = [report("(1) hindcast tract allocation error, corrected model", f"{corrected:.4f} < {HINDCAST_ERROR_MAX}",
                      corrected < HINDCAST_ERROR_MAX)]
    for method, plan_value in PLAN_BASELINE_ERRORS.items():
        run_value = float(tract[method])
        results.append(report(f"(1) below {method}", f"{corrected:.4f} vs plan {plan_value} / this run {run_value:.4f}",
                              corrected < min(plan_value, run_value)))

    blocks = pd.read_parquet(landing.OUTPUT_FILES["blocks"])
    test = blocks[blocks["period"] == landing.PERIOD_TEST].reset_index(drop=True)
    groups = test[[f"group_{group}" for group in landing.CALIBRATION_GROUPS]].set_axis(landing.CALIBRATION_GROUPS, axis=1)
    hindcast, production = landing.load_landing_model("hindcast"), landing.load_landing_model("production")
    forward = hindcast["model"].predict(test[hindcast["features"]])
    allocated = landing.to_shares(landing.apply_multipliers(forward, groups, production["multipliers"])) * test["new_dwellings"].sum()
    recorded = landing.group_shares(test["new_dwellings"], groups)
    raw_shares, corrected_shares = landing.group_shares(forward, groups), landing.group_shares(allocated, groups)
    print(f"    2019-2025 total allocated from the 2018 state: {allocated.sum():,.0f} dwellings (recorded {test['new_dwellings'].sum():,})")
    for group in landing.CALIBRATION_GROUPS:
        gap = abs(corrected_shares[group] - recorded[group])
        results.append(report(f"(2a) calibration share {group}", f"corrected {corrected_shares[group]:.4f} (raw "
                              f"{raw_shares[group]:.4f}) vs recorded {recorded[group]:.4f}, gap {gap:.2e}",
                              gap < CORRECTION_SHARE_TOLERANCE))
    potential = pd.read_parquet(landing.OUTPUT_FILES["potential"])
    groups_2025 = potential[["zone_core", "zone_west_corridor", "zone_edge"]].assign(
        rebuilding=potential["undeveloped_acres_2025"].to_numpy() <= 0)
    shares_2025 = {label: landing.group_shares(potential[column], groups_2025) for label, column in
                   [("raw", "predicted_new_dwellings_per_7_years"), ("corrected", "corrected_new_dwellings_per_7_years")]}
    print("    production surface from the 2025 state (zones of 2025; record 2019-2025 in brackets): " +
          "; ".join(f"{group} raw {shares_2025['raw'][group]:.3f} -> corrected {shares_2025['corrected'][group]:.3f} "
                    f"[{recorded[group]:.3f}]" for group in landing.CALIBRATION_GROUPS))
    features_2025 = pd.read_parquet(landing.OUTPUT_FILES["shap_blocks"])
    roster_ok = (potential["census_block"].notna().all() and potential["census_block"].is_unique and features_2025["census_block"].is_unique
                 and set(potential["census_block"]) == set(features_2025["census_block"]))
    state_2025 = features_2025.set_index("census_block").reindex(potential["census_block"])
    features_ok = bool(np.isfinite(state_2025[production["features"]].to_numpy(dtype=float)).all())
    scored = production["model"].predict(state_2025[production["features"]])
    rescored = landing.apply_multipliers(scored, groups_2025, production["multipliers"])
    gaps = np.concatenate([scored / potential["predicted_new_dwellings_per_7_years"].to_numpy() - 1,
                           rescored / potential["corrected_new_dwellings_per_7_years"].to_numpy() - 1])
    reproduction = float(np.abs(gaps).max()) if np.isfinite(gaps).all() else float("inf")
    results.append(report("(2b) 2025 roster: blocks unique, complete and equal in both files; features finite",
                          f"{len(potential):,} blocks", roster_ok and features_ok))
    edge_gap = abs(float(shares_2025["corrected"]["zone_edge"]) - float(recorded["zone_edge"]))
    results += [report("(2b) saved production model scored at the 2025 state reproduces landing_potential (largest relative gap)",
                       f"{reproduction:.2e} < {REPRODUCTION_TOLERANCE}", reproduction < REPRODUCTION_TOLERANCE),
                report("(2b) 2025-state edge share of the corrected production surface vs the 2019-2025 record",
                       f"{float(shares_2025['corrected']['zone_edge']):.4f} vs {float(recorded['zone_edge']):.4f} (raw "
                       f"{float(shares_2025['raw']['zone_edge']):.4f}), gap {edge_gap:.4f} < {EDGE_SHARE_TOLERANCE}", edge_gap < EDGE_SHARE_TOLERANCE)]
    print("    (2b) logged, not tested (ruling): " + "; ".join(
        f"{group} gap raw {abs(float(shares_2025['raw'][group]) - float(recorded[group])):.3f} -> corrected "
        f"{abs(float(shares_2025['corrected'][group]) - float(recorded[group])):.3f}" for group in landing.CALIBRATION_GROUPS
        if group != "zone_edge") + " (land use 2018-2025 moved the 2025 state; the trees, fitted on 2011-2025, already "
        "reproduce core and rebuilding before multipliers estimated on the 2011-2018 hindcast; D10 caps rebuilding)")

    raw_blocks = landing.read_blocks(verbose=False)
    edges = landing.read_drive_edges(verbose=False)
    geometry = landing.geometry_features(raw_blocks, edges, verbose=False)
    zones_2010 = landing.zone_geometry(raw_blocks, edges, landing.URBAN_AREAS_2010_GPKG, verbose=False)
    stock, _ = landing.flag_redevelopment(raw_blocks, landing.read_housing_stock(raw_blocks, verbose=False), verbose=False)
    later = (stock["dating_year"] > landing.period_start_year(landing.TEST_YEARS)).fillna(False).to_numpy(dtype=bool)
    full = landing.fit_hindcast(raw_blocks, stock, geometry, zones_2010, verbose=False)
    without_later = landing.fit_hindcast(raw_blocks, stock.loc[~later].reset_index(drop=True), geometry, zones_2010, verbose=False)
    columns = landing.FEATURES + ["new_dwellings", "new_dwellings_no_estimates"]
    same_table = full["fit_table"][columns].equals(without_later["fit_table"][columns])
    same_settings = full["chosen"] == without_later["chosen"]
    same_correction = full["multipliers"].equals(without_later["multipliers"])
    predictions = [run["models"][landing.METHOD_BOOSTING].predict(run["fit_table"][landing.FEATURES]) for run in (full, without_later)]
    same_predictions = bool(np.array_equal(*predictions))
    fit_rows = blocks[blocks["period"] == landing.PERIOD_FIT].reset_index(drop=True)
    saved_groups = fit_rows[[f"hindcast_group_{group}" for group in landing.CALIBRATION_GROUPS]].to_numpy()
    zones_of_2010 = bool((saved_groups == full["groups"][landing.CALIBRATION_GROUPS].to_numpy()).all())
    saved_ok = hindcast["settings"] == full["chosen"] and hindcast["multipliers"].equals(full["multipliers"])
    results += [report("(3) parcels dated after 2018 in the full stock", int(later.sum()), bool(later.any())),
                report("(3) fit table identical without them (units re-estimated from records known by 2018)", same_table, same_table),
                report("(3) settings identical", full["chosen"], same_settings),
                report("(3) correction multipliers identical", same_correction, same_correction),
                report("(3) in-sample predictions identical", same_predictions, same_predictions),
                report("(3) hindcast correction groups are the 2010 urban area's", zones_of_2010, zones_of_2010),
                report("(3) saved hindcast model has these settings and multipliers", saved_ok, saved_ok)]
    return all(results)


def check_shap_additivity() -> bool:
    """SHAP of the production surface: every 2020 block of the roster is explained once; for every block the stored
    base value plus the sum of its stored SHAP values equals the stored log prediction within 1e-6, and the stored log
    prediction equals the saved production model's within 1e-6; no value of either output file is missing, NaN or
    infinite; the summary ranks every feature once.

    Input:  none (reads landing_shap_blocks.parquet, landing_shap_summary.csv, block_zones.csv and the saved production
            model).
    Output: bool.

    Example:
        >>> check_shap_additivity()
    """
    per_block = pd.read_parquet(landing.OUTPUT_FILES["shap_blocks"])
    summary = pd.read_csv(landing.OUTPUT_FILES["shap_summary"])
    roster = pd.read_csv(landing.OUTPUT_FILES["block_zones"], dtype={"census_block": str})["census_block"]
    production = landing.load_landing_model("production")
    features = production["features"]
    shap_columns = [f"shap_{feature}" for feature in features]
    stored_residual = float(np.abs(per_block["base_value"] + per_block[shap_columns].sum(axis=1)
                                   - per_block["model_log_output"]).max())
    model_gap = float(np.abs(per_block["model_log_output"] - np.log(production["model"].predict(per_block[features]))).max())
    same_blocks = per_block["census_block"].is_unique and set(per_block["census_block"]) == set(roster) and roster.is_unique
    complete = not (per_block.isna().any().any() or summary.isna().any().any())
    finite = bool(np.isfinite(per_block.select_dtypes("number").to_numpy()).all()
                  and np.isfinite(summary.select_dtypes("number").to_numpy()).all())
    ranked = sorted(summary["feature"]) == sorted(features) and summary["rank"].tolist() == list(range(1, len(features) + 1))
    print("    top five features by mean |SHAP|: " + ", ".join(f"{row.feature} {row.mean_abs_shap:.3f}"
                                                         for row in summary.head(5).itertuples()))
    return all([report("blocks explained = 2020 block roster", f"{len(per_block)} rows, roster {len(roster)}", same_blocks),
                report("largest |base + sum(SHAP) - stored log prediction|", f"{stored_residual:.2e} < {SHAP_ADDITIVITY_MAX}",
                       stored_residual < SHAP_ADDITIVITY_MAX),
                report("largest |stored log prediction - saved model's|", f"{model_gap:.2e} < {SHAP_ADDITIVITY_MAX}",
                       model_gap < SHAP_ADDITIVITY_MAX),
                report("no missing value in either file", complete, complete),
                report("no NaN or infinite number in either file", finite, finite),
                report("summary ranks every feature once", f"{len(summary)} features", ranked)])


def check_decoupled() -> bool:
    """The scenario generator runs without the dispatch simulator: in a fresh Python process the generator's modules
    are imported and its entry generates one day of calls; no module under research_v3/code/simulator is loaded, no
    scenario module's source imports the simulator package, and no output column names a travel time or a
    cancellation outcome. The static input exported once from the simulator is printed.

    Input:  none (runs a subprocess; about a minute).
    Output: bool.

    Example:
        >>> check_decoupled()
    """
    script = ("import json, sys\n"
              f"from scenarios import {', '.join(SCENARIO_MODULES)}\n"
              "calls = call_generator.sample_calls('ref_med_trend', 2025, 1, 1)\n"
              f"loaded = sorted(name for name, module in list(sys.modules.items()) if str(getattr(module, '__file__', '') or '')"
              f".startswith({str(SIMULATOR_DIR)!r}))\n"
              "print('RESULT ' + json.dumps({'simulator_modules': loaded, 'columns': list(calls.columns), 'rows': len(calls)}))\n")
    environment = {**os.environ, "PYTHONPATH": str(CODE_DIR)}
    run = subprocess.run([sys.executable, "-c", script], cwd=CODE_DIR, env=environment, capture_output=True, text=True)
    lines = [line for line in run.stdout.splitlines() if line.startswith("RESULT ")]
    if run.returncode != 0 or not lines:
        print(run.stdout[-2000:], run.stderr[-3000:])
        return report("generator entry ran in a fresh process", f"exit code {run.returncode}", False)
    result = json.loads(lines[-1].removeprefix("RESULT "))
    importing = [path.name for path in sorted((CODE_DIR / "scenarios").glob("*.py"))
                 if re.search(r"^\s*(from|import)\s+simulator\b", path.read_text(), re.M)]
    flagged = [column for column in result["columns"] if any(word in column.lower() for word in TRAVEL_OR_CANCELLATION_WORDS)]
    for path in STATIC_INPUTS:
        if path.exists():
            static = pd.read_parquet(path)
            print(f"    static input {path.name}: {len(static):,} rows of {static['template_incident_id'].nunique():,} "
                  f"incidents, columns {list(static.columns)}")
    print(f"    output columns ({result['rows']} calls): {result['columns']}")
    return all([report("generator entry ran in a fresh process", f"{result['rows']} calls generated", True),
                report("modules under research_v3/code/simulator loaded", result["simulator_modules"] or 0,
                       not result["simulator_modules"]),
                report("scenario modules whose source imports the simulator", importing or 0, not importing),
                report("output columns naming travel or cancellation", flagged or 0, not flagged)])


def path_targets(params: pd.DataFrame) -> pd.DataFrame:
    """County residents every scenario must reach at every stage year, computed here from the scenario table alone:
    2025 the estimate; reference rows the official series; other rows 2035 = 2025 (1 + share x growth), 2045 =
    2025 (1 + growth), 2030 and 2040 geometric means of their neighbours.

    Input:  params (scenario_params.parquet).
    Output: DataFrame, one row per scenario and stage year, columns scenario_id, stage_year, target.

    Example:
        >>> path_targets(params).query("scenario_id == 'ref_high_west' and stage_year == 2045")["target"]   # 395,400
    """
    official = pd.read_csv(landing.RAW_DIR / "bebr_alachua_projections_2026.csv").pivot_table(
        index="series", columns="year", values="population")
    rows = []
    for row in params.itertuples(index=False):
        if row.split == "reference":
            label = {"low": "Low", "med": "Medium", "high": "High"}[row.growth_series]
            values = {2025: ESTIMATE_2025, **{year: float(official.loc[label, year]) for year in STAGE_YEARS[1:]}}
        else:
            t2035 = ESTIMATE_2025 * (1 + row.growth_first_decade_share * row.growth_20yr)
            t2045 = ESTIMATE_2025 * (1 + row.growth_20yr)
            values = {2025: ESTIMATE_2025, 2030: np.sqrt(ESTIMATE_2025 * t2035), 2035: t2035, 2040: np.sqrt(t2035 * t2045), 2045: t2045}
        rows += [{"scenario_id": row.scenario_id, "stage_year": year, "target": float(value)} for year, value in values.items()]
    return pd.DataFrame(rows)


def urban_base() -> dict:
    """The static block inputs of the population-and-housing layer, read from the source files through its own
    build_base (census blocks, housing stock, landing flags, densities, the saved production model): the roster the
    output must cover and the values its 2025 rows and its capacities must follow.

    Input:  none.  Output: dict from population_housing.build_base (blocks, residents_real, existing_dwellings,
            features_2025, capacity_density, land_use_density, rebuild_rate, side_2025, ...).

    Example:
        >>> base = urban_base(); int((base["residents_real"] > 0).sum())
    """
    from scenarios import population_housing
    return population_housing.build_base(verbose=False)


def read_urban_state(params: pd.DataFrame, columns: list[str], base: dict) -> tuple[pd.DataFrame, list[bool]]:
    """urban_state.parquet read whole and checked for completeness against independent rosters: the stage years are
    exactly 2025-2045; the scenarios are exactly those of the scenario table; the blocks are exactly the 2020 census
    blocks (source roster); every scenario x stage year x block appears exactly once; every row's tract is its block's
    first 11 digits; no read column holds a missing or infinite value; no dwellings_new value is negative.

    Used by every check of the population-and-housing layer, so a truncated, padded or patched table cannot pass.

    Input:  params (scenario_params.parquet), columns (columns to read besides the keys), base (from urban_base).
    Output: (state with ids as str, list of report results).

    Example:
        >>> state, results = read_urban_state(params, ["residents"], urban_base())
    """
    keys = ["scenario_id", "stage_year", "census_block"]
    state = pd.read_parquet(URBAN_STATE, columns=list(dict.fromkeys(keys + ["census_tract", "dwellings_new"] + columns)))
    for column in ["scenario_id", "census_block", "census_tract", "side_2025"]:
        if column in state:
            state[column] = state[column].astype(object).where(state[column].notna(), None)
    expected_blocks = set(base["blocks"]["census_block"])
    expected = len(params) * len(STAGE_YEARS) * len(expected_blocks)
    stages_ok = set(state["stage_year"]) == set(STAGE_YEARS)
    scenarios_ok = set(state["scenario_id"].dropna()) == set(params["scenario_id"])
    blocks_ok = set(state["census_block"].dropna()) == expected_blocks
    unique = not state.duplicated(keys).any()
    tract_ok = bool((state["census_tract"] == state["census_block"].str[:11]).all())
    numeric = state.select_dtypes("number")
    missing = int(state.isna().sum().sum())
    infinite = int((~np.isfinite(numeric.to_numpy())).sum()) - int(numeric.isna().sum().sum())
    negative = int((state["dwellings_new"] < 0).sum())
    results = [report("stage years exactly 2025-2045", sorted(set(state["stage_year"])), stages_ok),
               report("scenarios exactly the scenario table's", f"{state['scenario_id'].nunique()} of {len(params)}", scenarios_ok),
               report("blocks exactly the 2020 census blocks (source roster)", f"{state['census_block'].nunique():,} of "
                      f"{len(expected_blocks):,}", blocks_ok),
               report("every scenario x stage year x block once", f"{len(state):,} rows, expected {expected:,}",
                      unique and len(state) == expected),
               report("every row's tract is its block's tract", tract_ok, tract_ok),
               report("missing or infinite values in the read columns", f"{missing} missing, {infinite} infinite",
                      missing == 0 and infinite == 0),
               report("negative dwellings_new values", negative, negative == 0)]
    return state, results


def check_side_fixed() -> bool:
    """side_2025 is fixed: urban_state.parquet is complete; every row's side equals the side of its block's
    representative point against the city limits at the end of 2025 (recomputed here), so it is one value per block in
    every stage year and scenario; demand_rates.parquet, when it exists, holds every scenario x stage year once and in
    each of them exactly the tract-side pairs of the blocks.

    Input:  none (reads scenario_params.parquet, urban_state.parquet, the source inputs, the city limits).
    Output: bool.

    Example:
        >>> check_side_fixed()
    """
    params = pd.read_parquet(SCENARIO_PARAMS)
    state, results = read_urban_state(params, ["side_2025"], urban_base())
    blocks = landing.read_blocks(verbose=False)
    limits = landing.city_limits_at(2025, verbose=False).iloc[0]
    inside = pd.Series(blocks.geometry.representative_point().within(limits).to_numpy(), index=blocks["census_block"])
    expected = state["census_block"].map(inside.map({True: "GFR", False: "ACFR"}))
    mismatched = int((expected.to_numpy() != state["side_2025"].to_numpy()).sum())
    sides_per_block = state.groupby("census_block")["side_2025"].nunique(dropna=False)
    results += [report("rows whose side differs from the end-of-2025 city limits", f"{mismatched:,} of {len(state):,}",
                       mismatched == 0 and expected.notna().all()),
                report("blocks with more than one side", int((sides_per_block > 1).sum()), bool((sides_per_block == 1).all()))]
    if DEMAND_RATES.exists():
        pairs = set(zip(state["census_tract"], state["side_2025"]))
        rates = pd.read_parquet(DEMAND_RATES, columns=["scenario_id", "stage_year", "census_tract", "side_2025", "call_class"])
        rates = rates.astype({"scenario_id": str, "census_tract": str, "side_2025": str, "call_class": str})
        rates = rates[rates["census_tract"] != "outside_county_blocks"]
        classes = sorted(rates["call_class"].unique())
        cells = set(zip(rates["scenario_id"], rates["stage_year"], rates["call_class"]))
        expected_cells = {(scenario, year, call_class) for scenario in params["scenario_id"] for year in STAGE_YEARS
                          for call_class in classes}
        per_cell = rates.groupby(["scenario_id", "stage_year", "call_class"]).apply(
            lambda frame: sorted(zip(frame["census_tract"], frame["side_2025"])) == sorted(pairs))
        results += [report("demand_rates: scenario x stage year x class cells exactly the expected",
                           f"{len(cells)} of {len(expected_cells)} ({len(classes)} classes)", cells == expected_cells and len(classes) == 3),
                    report("demand_rates: cells holding each tract-side pair of the blocks exactly once", f"{int(per_cell.sum())} of {len(per_cell)}",
                           bool(per_cell.all()))]
    else:
        print("    demand_rates.parquet not built yet (D11 / D2): its part of this check runs again there")
    return all(results)


def check_present_fixed() -> bool:
    """The 2025 present is fixed: urban_state.parquet is complete; every scenario's 2025 county residents equal 298,485
    within 1e-6 residents; every block's 2025 residents and existing dwellings equal, in every scenario, the values of
    the source inputs (rule 1 residents, housing stock dwellings); the scenario table holds no present parameter.

    Input:  none (reads urban_state.parquet, scenario_params.parquet and the source inputs).
    Output: bool.

    Example:
        >>> check_present_fixed()
    """
    params = pd.read_parquet(SCENARIO_PARAMS)
    base = urban_base()
    state, results = read_urban_state(params, ["residents", "dwellings_existing"], base)
    first = state[state["stage_year"] == 2025]
    totals = first.groupby("scenario_id")["residents"].sum()
    worst = float((totals - ESTIMATE_2025).abs().max())
    order = pd.Index(base["blocks"]["census_block"])
    source_residents = pd.Series(base["residents_real"], index=order)
    source_dwellings = pd.Series(base["existing_dwellings"], index=order)
    residents_gap = float((first["residents"] - first["census_block"].map(source_residents)).abs().max())
    spread = first.groupby("census_block")["residents"].agg(lambda v: v.max() - v.min()).max()
    dwellings_gap = float((state["dwellings_existing"] - state["census_block"].map(source_dwellings)).abs().max())
    present = [name for name in PRESENT_PARAMETERS if name in params.columns]
    return all(results + [
        report("largest gap of a 2025 county total from 298,485 (residents)", f"{worst:.2e} < {TOTAL_2025_TOLERANCE}",
               worst < TOTAL_2025_TOLERANCE),
        report("largest gap of a block's 2025 residents from the source inputs, any scenario (exact)", f"{residents_gap:.2e}",
               residents_gap == 0.0),
        report("largest spread of a block's 2025 residents across scenarios (exact)", f"{spread:.2e}", spread == 0.0),
        report("largest gap of a block's existing dwellings from the housing stock, any scenario or stage", f"{dwellings_gap:.2e}",
               dwellings_gap == 0.0),
        report("present parameters left in the scenario table", present or 0, not present)])


def check_growth_range() -> bool:
    """growth_20yr of every train row (500) and val row (100) lies in [-0.17, 0.45] with no missing value; the official
    low and high series and the three historical windows lie inside that range; the stress set holds +0.60.

    Input:  none (reads scenario_params.parquet and the official projections).
    Output: bool.

    Example:
        >>> check_growth_range()
    """
    params = pd.read_parquet(SCENARIO_PARAMS)
    low, high = GROWTH_TRAINING_RANGE
    results = []
    for split, rows in [("train", 500), ("val", 100)]:
        values = params.loc[params["split"] == split, "growth_20yr"].astype(float)
        inside = int(values.between(low, high).sum())
        results.append(report(f"{split} rows inside [-0.17, 0.45], none missing",
                              f"{inside} of {len(values)} (expected {rows}; missing {int(values.isna().sum())})",
                              len(values) == rows and inside == rows))
    official = pd.read_csv(landing.RAW_DIR / "bebr_alachua_projections_2026.csv").set_index(["series", "year"])["population"]
    estimate = float(official[("estimate", 2025)])
    series = {name: float(official[(name, 2045)]) / estimate - 1 for name in ["Low", "High"]}
    inside = {f"official {name} {value:+.4f}": low <= value <= high for name, value in series.items()}
    inside.update({f"historical window {value:+.2f}": low <= value <= high for value in HISTORICAL_GROWTH_WINDOWS})
    stress = params.loc[params["split"] == "stress", "growth_20yr"].astype(float)
    return all(results + [report(name, "inside" if flag else "outside", flag) for name, flag in inside.items()]
               + [report("stress set holds +0.60", sorted(stress.round(4).unique().tolist()),
                         bool(np.isclose(stress, STRESS_GROWTH).any()))])


def check_growth_timing() -> bool:
    """urban_state.parquet is complete; county totals follow each scenario's path (relative error below 1e-9; 2030 and
    2040 geometric); in a growing stage the stage's new dwellings equal its added residents x 0.4797 (gap below 1e-6
    dwellings; the two stress rows of the plan use 0.323 and 0.723), with the ratios taken from the plan, not from the
    table; in a shrinking stage no dwelling is added and every block's residents equal its 2025 residents x the county
    factor; existing dwellings never change; no value is negative or missing; a stage without change counts as flat.

    Input:  none (reads urban_state.parquet, scenario_params.parquet and the source inputs).
    Output: bool.

    Example:
        >>> check_growth_timing()
    """
    params = pd.read_parquet(SCENARIO_PARAMS)
    base = urban_base()
    state, results = read_urban_state(params, ["residents", "dwellings_existing"], base)
    stored = params.set_index("scenario_id")["dwellings_per_added_resident"].astype(float)
    plan_ratio = pd.Series(DWELLINGS_RATIO_FIXED, index=stored.index)
    plan_ratio[list(DWELLINGS_RATIO_STRESS_ROWS)] = list(DWELLINGS_RATIO_STRESS_ROWS.values())
    sums = state.groupby(["scenario_id", "stage_year"])[["residents", "dwellings_new"]].sum().reset_index()
    sums = sums.merge(path_targets(params), on=["scenario_id", "stage_year"], how="outer", validate="one_to_one")
    total_error = float(((sums["residents"] - sums["target"]).abs() / sums["target"]).max())
    sums = sums.sort_values(["scenario_id", "stage_year"])
    sums["added_residents"] = sums.groupby("scenario_id")["target"].diff()
    sums["stage_dwellings"] = sums.groupby("scenario_id")["dwellings_new"].diff()
    sums["plan_ratio"] = sums["scenario_id"].map(plan_ratio)
    growing, shrinking = sums["added_residents"] > 0, sums["added_residents"] < 0
    flat = sums["added_residents"] == 0
    expected = sums.loc[growing, "added_residents"] * sums.loc[growing, "plan_ratio"]
    dwelling_gap = float((sums.loc[growing, "stage_dwellings"] - expected).abs().max())
    blocks_steps = state.sort_values(["scenario_id", "census_block", "stage_year"])
    blocks_steps["step"] = blocks_steps.groupby(["scenario_id", "census_block"])["dwellings_new"].diff()
    no_growth = sums.loc[shrinking | flat, ["scenario_id", "stage_year"]]
    steps = blocks_steps.merge(no_growth, on=["scenario_id", "stage_year"])["step"]
    added_without_growth = float(steps.abs().max()) if len(steps) else 0.0
    targets = sums.set_index(["scenario_id", "stage_year"])["target"]
    first = state.loc[state["stage_year"] == 2025, ["scenario_id", "census_block", "residents"]].rename(columns={"residents": "residents_2025"})
    later = state.merge(sums.loc[shrinking, ["scenario_id", "stage_year"]], on=["scenario_id", "stage_year"]).merge(
        first, on=["scenario_id", "census_block"], validate="many_to_one")
    factor = targets.reindex(pd.MultiIndex.from_arrays([later["scenario_id"], later["stage_year"]])).to_numpy() / ESTIMATE_2025
    shrink_gap = float((later["residents"] - later["residents_2025"] * factor).abs().max()) if len(later) else 0.0
    dwellings_spread = float(state.groupby(["scenario_id", "census_block"])["dwellings_existing"].agg(lambda v: v.max() - v.min()).max())
    stress_ok = all(stored[row] == value for row, value in DWELLINGS_RATIO_STRESS_ROWS.items())
    others_fixed = bool((stored.drop(list(DWELLINGS_RATIO_STRESS_ROWS)) == DWELLINGS_RATIO_FIXED).all())
    return all(results + [
        report("largest relative gap of a county total from its path", f"{total_error:.2e} < {PATH_TOTAL_TOLERANCE}",
               total_error < PATH_TOTAL_TOLERANCE),
        report("growing stages: largest gap of new dwellings from added residents x the plan's ratio",
               f"{dwelling_gap:.2e} < {NEW_DWELLINGS_TOLERANCE} ({int(growing.sum())} stages)", dwelling_gap < NEW_DWELLINGS_TOLERANCE),
        report("shrinking or flat stages: largest change of any block's new dwellings", f"{added_without_growth:.2e} "
               f"({int(shrinking.sum())} shrinking, {int(flat.sum())} flat)", added_without_growth == 0.0),
        report("shrinking stages: largest gap of a block's residents from 2025 residents x county factor", f"{shrink_gap:.2e}",
               shrink_gap < NEW_DWELLINGS_TOLERANCE),
        report("largest change of a block's existing dwellings across stages", dwellings_spread, dwellings_spread == 0.0),
        report("stages accounted (growing + shrinking + flat = 4 per scenario)", int(growing.sum() + shrinking.sum() + flat.sum()),
               int(growing.sum() + shrinking.sum() + flat.sum()) == 4 * len(params)),
        report("smallest residents value", float(state["residents"].min()), float(state["residents"].min()) >= 0),
        report("ratio 0.4797 in every row but stress_10 (0.323) and stress_11 (0.723)",
               f"stress rows as planned {stress_ok}; others fixed {others_fixed}", stress_ok and others_fixed)])


def check_landing_push() -> bool:
    """New dwellings stay within capacity: urban_state.parquet is complete; replaying each scenario's saved stage
    increments through the land accounting of the generator (capacity = undeveloped acres x the 90th-percentile density
    of the block's zone group + dwellings at the stage start x rebuilding rate x 5; land used at the median density,
    cut at zero), no block of any stage receives more than its capacity, remaining undeveloped acres never go below 0
    and no stage removes a new dwelling; the total push s of the 500 train rows (no share missing) lies in [0, 0.90] with
    100 rows in each fifth.

    Input:  none (reads urban_state.parquet, scenario_params.parquet and the source inputs).
    Output: bool.

    Example:
        >>> check_landing_push()
    """
    params = pd.read_parquet(SCENARIO_PARAMS)
    base = urban_base()
    state, results = read_urban_state(params, [], base)
    order = pd.Index(base["blocks"]["census_block"])
    cube = np.zeros((len(params), len(STAGE_YEARS), len(order)))
    scenario_position = pd.Index(params["scenario_id"]).get_indexer(state["scenario_id"])
    stage_position = pd.Index(STAGE_YEARS).get_indexer(state["stage_year"])
    cube[scenario_position, stage_position, order.get_indexer(state["census_block"])] = state["dwellings_new"].to_numpy()
    increments = np.diff(cube, axis=1)
    worst_excess, smallest_left = -np.inf, np.inf
    for scenario in range(len(params)):
        undeveloped = base["features_2025"]["undeveloped_acres"].to_numpy(dtype=float).copy()
        for stage in range(len(STAGE_YEARS) - 1):
            added = increments[scenario, stage]
            land_capacity = undeveloped * base["capacity_density"]
            capacity = land_capacity + (base["existing_dwellings"] + cube[scenario, stage]) * base["rebuild_rate"] * 5
            worst_excess = max(worst_excess, float((added - capacity).max()))
            undeveloped = np.clip(undeveloped - np.minimum(added, land_capacity) / base["land_use_density"], 0, None)
            smallest_left = min(smallest_left, float(undeveloped.min()))
    all_shares = params[["landing_core", "landing_west", "landing_edge"]].astype(float)
    shares_valid = bool((all_shares >= 0).all().all() and (all_shares.sum(axis=1, skipna=False) <= 1).all())
    train = params[params["split"] == "train"]
    shares = train[["landing_core", "landing_west", "landing_edge"]].astype(float)
    push = shares.sum(axis=1, skipna=False)
    fifths = np.histogram(push.dropna(), bins=5, range=(0, LANDING_TOTAL_MAX))[0]
    return all(results + [
        report("largest excess of a stage's new dwellings over a block's capacity (replayed)", f"{worst_excess:.2e} dwellings",
               worst_excess <= CAPACITY_TOLERANCE),
        report("smallest remaining undeveloped acres (replayed)", smallest_left, smallest_left >= 0),
        report("smallest stage increment of new dwellings", f"{increments.min():.3g}", float(increments.min()) >= -CAPACITY_TOLERANCE),
        report("train rows with total push in [0, 0.90], no share missing",
               f"{int(push.between(0, LANDING_TOTAL_MAX).sum())} of {len(train)} (max {push.max():.4f}, missing {int(shares.isna().sum().sum())})",
               bool(push.between(0, LANDING_TOTAL_MAX).all()) and len(train) == 500 and not shares.isna().any().any()),
        report("train rows in each fifth of the total push", fifths.tolist(), fifths.tolist() == [100] * 5),
        report("every landing share of every row non-negative, each row summing to at most 1", shares_valid, shares_valid)])


def demand_rates_table(params: pd.DataFrame) -> tuple[pd.DataFrame, list[bool]]:
    """demand_rates.parquet read and checked: every scenario x stage year x class appears, no missing, infinite or
    negative value, and the scenario ids are those of the scenario table.

    Input:  params (scenario_params.parquet).
    Output: (table with ids as str, list of report results).
    """
    rates = pd.read_parquet(DEMAND_RATES)
    rates = rates.astype({"scenario_id": str, "census_tract": str, "side_2025": str, "call_class": str})
    cells = set(zip(rates["scenario_id"], rates["stage_year"], rates["call_class"]))
    expected = {(scenario, year, call_class) for scenario in params["scenario_id"] for year in STAGE_YEARS for call_class in CALL_CLASSES}
    numbers = rates[["expected_annual_calls", "expected_onscene_unit_hours"]]
    bad = int(rates.isna().sum().sum()) + int((~np.isfinite(numbers.to_numpy())).sum()) + int((numbers < 0).sum().sum())
    return rates, [report("demand_rates: scenario x stage year x class cells exactly the expected", f"{len(cells)} of {len(expected)}",
                          cells == expected),
                   report("demand_rates: missing, infinite or negative values", bad, bad == 0)]


def check_demand_classes() -> bool:
    """Three planning classes: the 11 FY2025 call groups map completely and uniquely onto the 3 classes; demand_rates is
    complete; in every scenario and stage the rows of the tracts plus outside_county_blocks add up to the county's
    expected calls, computed here from county sums alone (base counts x existing-housing ratio + new residents x
    per-resident rate, gamma for ems_other; 385 + new dwellings x ratio x per-dwelling rate for structure fires), within
    a relative 1e-9; the 24 hour shares of every class add up to 1 within 1e-9.

    Input:  none (reads scenario_params, urban_state, demand_rates, diurnal_profiles and the generator's static inputs).
    Output: bool.
    """
    from scenarios import call_generator as cg
    params = pd.read_parquet(SCENARIO_PARAMS)
    mapping = cg.CALL_CLASS_OF_GROUP
    mapped = sorted(mapping) == sorted(CALL_GROUPS_FY2025) and set(mapping.values()) == set(CALL_CLASSES)
    rates, results = demand_rates_table(params)
    inputs = cg.load_demand_inputs()
    templates = inputs["templates"]
    inside = templates["block_position"] >= 0
    state = pd.read_parquet(URBAN_STATE, columns=["scenario_id", "stage_year", "residents", "dwellings_new"])
    state["scenario_id"] = state["scenario_id"].astype(str)
    county = state.groupby(["scenario_id", "stage_year"])[["residents", "dwellings_new"]].sum().reset_index().merge(
        params[["scenario_id", "dwellings_per_added_resident", "medical_rate_factor", "new_housing_call_rate_ratio",
                "new_housing_fire_rate_ratio"]], on="scenario_id", validate="many_to_one")
    county["new_residents"] = county["dwellings_new"] / county["dwellings_per_added_resident"]
    rho = (county["residents"] - county["new_residents"]) / ESTIMATE_2025
    gamma = 1 + (county["medical_rate_factor"] - 1) * (county["stage_year"] - 2025) / 20
    expected = {}
    for call_class in ["other_fire", "ems_other"]:
        total = float((templates["call_class"] == call_class).sum())
        per_resident = total / ESTIMATE_2025
        base_inside = float((inside & (templates["call_class"] == call_class)).sum())
        outside = total - base_inside
        factor = gamma if call_class == "ems_other" else 1.0
        share = county["new_housing_call_rate_ratio"] if call_class == "ems_other" else 1.0
        expected[call_class] = ((base_inside + outside) * rho + county["new_residents"] * per_resident * share) * factor
    expected["structure_fire"] = STRUCTURE_FIRES_2025 + county["dwellings_new"] * county["new_housing_fire_rate_ratio"] * inputs["r_dwelling"]
    sums = rates.groupby(["scenario_id", "stage_year", "call_class"])["expected_annual_calls"].sum()
    gaps = []
    for call_class, values in expected.items():
        stored = sums.xs(call_class, level="call_class").reindex(pd.MultiIndex.from_arrays([county["scenario_id"], county["stage_year"]]))
        gaps.append(float((np.abs(stored.to_numpy() - values.to_numpy()) / values.to_numpy()).max()))
    profiles = pd.read_parquet(DIURNAL_PROFILES_PARQUET)
    hour_sums = profiles.groupby("call_class")["hour_share"].sum()
    complete_profiles = len(profiles) == 72 and sorted(hour_sums.index) == sorted(CALL_CLASSES) and not profiles.isna().any().any() \
        and sorted(profiles.groupby("call_class")["hour"].apply(lambda h: tuple(sorted(h))).unique()) == [tuple(range(24))]
    return all(results + [
        report("11 call groups -> 3 classes, complete and unique", f"{len(mapping)} groups, classes {sorted(set(mapping.values()))}", mapped),
        report("largest relative gap of tracts + outside from the county expectation", f"{max(gaps):.2e} < {SUM_TOLERANCE}",
               max(gaps) < SUM_TOLERANCE),
        report("diurnal profiles: 3 classes x 24 hours, none missing", f"{len(profiles)} rows", complete_profiles),
        report("largest gap of a class's 24 hour shares from 1", f"{float((hour_sums - 1).abs().max()):.2e} < {SUM_TOLERANCE}",
               float((hour_sums - 1).abs().max()) < SUM_TOLERANCE)])


def check_medical_and_new_housing() -> bool:
    """medical_rate_factor and new_housing_call_rate_ratio act as specified: on one fixed urban state, factor 1.6 against
    1.0 multiplies every block's ems_other by exactly 1.6 in 2045 and 1.3 in 2035 and leaves the other classes alone;
    in 2045 with new residents (ref_high_west), ratio 1.0 against 0.576 multiplies every block's new-housing ems_other
    increment by 1.0 / 0.576 and leaves the existing-area part unchanged (relative 1e-9).

    Input:  none (reads scenario_params, urban_state and the generator's static inputs).
    Output: bool.
    """
    from scenarios import call_generator as cg
    params = pd.read_parquet(SCENARIO_PARAMS).set_index("scenario_id", drop=False)
    inputs = cg.load_demand_inputs()
    results = []
    for year, factor in MEDICAL_RAMP_EXPECTED.items():
        state = pd.read_parquet(URBAN_STATE, filters=[("scenario_id", "=", "ref_med_trend"), ("stage_year", "=", year)])
        low, high = params.loc["ref_med_trend"].copy(), params.loc["ref_med_trend"].copy()
        low["medical_rate_factor"], high["medical_rate_factor"] = 1.0, MEDICAL_FACTOR_TESTED
        a, b = cg.block_rates(low, state, inputs)["blocks"], cg.block_rates(high, state, inputs)["blocks"]
        positive = a["ems_other"] > 0
        ratio_gap = float((b.loc[positive, "ems_other"] / a.loc[positive, "ems_other"] - factor).abs().max())
        others = float((b[["other_fire", "structure_fire"]] - a[["other_fire", "structure_fire"]]).abs().max().max())
        results += [report(f"{year}: ems_other(1.6) / ems_other(1.0), largest gap from {factor}", f"{ratio_gap:.2e}", ratio_gap < SUM_TOLERANCE),
                    report(f"{year}: other classes changed by the medical factor (largest)", others, others == 0.0)]
    state = pd.read_parquet(URBAN_STATE, filters=[("scenario_id", "=", "ref_high_west"), ("stage_year", "=", 2045)])
    measured, full = params.loc["ref_high_west"].copy(), params.loc["ref_high_west"].copy()
    measured["new_housing_call_rate_ratio"], full["new_housing_call_rate_ratio"] = NEW_HOUSING_CALL_RATIO_MEASURED, 1.0
    rates = {name: cg.block_rates(row, state, inputs) for name, row in [("measured", measured), ("full", full)]}
    zero = measured.copy()
    zero["new_housing_call_rate_ratio"] = 0.0
    existing = cg.block_rates(zero, state, inputs)["blocks"]["ems_other"]
    increments = {name: result["blocks"]["ems_other"] - existing for name, result in rates.items()}
    built = increments["measured"] > 0
    ratio_gap = float((increments["full"][built] / increments["measured"][built] * NEW_HOUSING_CALL_RATIO_MEASURED - 1.0).abs().max())
    unchanged = float((rates["full"]["blocks"]["ems_other"] - rates["measured"]["blocks"]["ems_other"])[~built].abs().max())
    results += [report("2045 ref_high_west: blocks with new residents", int(built.sum()), int(built.sum()) > 0),
                report("new-housing increment(1.0) / increment(0.576), largest relative gap from 1/0.576", f"{ratio_gap:.2e}",
                       ratio_gap < SUM_TOLERANCE),
                report("blocks without new residents: ems_other changed by the ratio (largest)", f"{unchanged:.2e} over {int((~built).sum())} blocks",
                       unchanged < 1e-9 and int((~built).sum()) > 0)]
    return all(results)


def check_structure_fires() -> bool:
    """Structure fires: the unknown-age house rate of the generator's single stock rate is at most 1.02 per 1,000 (the
    class rate of the age reading is printed beside it); every scenario's 2025 structure_fire total equals the 385
    FY2025 structure fires (relative 1e-6); in ref_high_west the west corridor's share of structure fires is higher in
    2045 than in 2025; with stress_06's 2045 state, ratio 1.0 against 0.448 multiplies the new-dwelling increment of
    every block by 1.0 / 0.448 (relative 1e-6).

    Input:  none (reads fire_rates.csv, demand_rates, urban_state, block_zones.csv and the generator's static inputs).
    Output: bool.
    """
    from scenarios import call_generator as cg
    params = pd.read_parquet(SCENARIO_PARAMS).set_index("scenario_id", drop=False)
    fire = pd.read_csv(cg.FIRE_RATES_CSV)
    fire = fire[fire["outcome_definition"] == "building fires"]
    single = float(fire.loc[(fire["reading"] == "single stock rate") & (fire["rate_group"] == "house"), "rate_per_1000"].iloc[0])
    class_rate = float(fire.loc[(fire["reading"] == "ageing") & (fire["rate_group"] == "house") & (fire["class"] == "unknown"), "rate_per_1000"].iloc[0])
    rates, results = demand_rates_table(params.reset_index(drop=True))
    totals = rates[(rates["stage_year"] == 2025) & (rates["call_class"] == "structure_fire")].groupby("scenario_id")["expected_annual_calls"].sum()
    gap_2025 = float(((totals - STRUCTURE_FIRES_2025).abs() / STRUCTURE_FIRES_2025).max())
    inputs = cg.load_demand_inputs()
    zones = pd.read_csv(landing.OUTPUT_FILES["block_zones"], dtype={"census_block": str}).set_index("census_block")
    west = zones["zone_west_corridor"].reindex(inputs["blocks"].index).fillna(False).to_numpy(dtype=bool)
    shares = {}
    for year in [2025, 2045]:
        state = pd.read_parquet(URBAN_STATE, filters=[("scenario_id", "=", "ref_high_west"), ("stage_year", "=", year)])
        fires = cg.block_rates(params.loc["ref_high_west"], state, inputs)["blocks"]["structure_fire"].to_numpy()
        shares[year] = float(fires[west].sum() / fires.sum())
    state = pd.read_parquet(URBAN_STATE, filters=[("scenario_id", "=", "stress_06"), ("stage_year", "=", 2045)])
    frozen = float(params.loc["ref_med_trend", "new_housing_fire_rate_ratio"])   # the frozen FY2025 ratio (0.448)
    planned, full = params.loc["stress_06"].copy(), params.loc["stress_06"].copy()
    planned["new_housing_fire_rate_ratio"] = frozen
    increments = {name: cg.block_rates(row, state, inputs)["blocks"]["structure_fire"].to_numpy() - inputs["stock"]
                  for name, row in [("planned", planned), ("full", full)]}
    built = increments["planned"] > 0
    ratio_gap = float(np.abs(increments["full"][built] / increments["planned"][built] * frozen - 1.0).max())
    return all(results + [
        report("unknown-age house rate under the single stock rate (per 1,000)", f"{single:.4f} <= {UNKNOWN_AGE_RATE_MAX} "
               f"(age-reading unknown class, rebuilt parcels left out: {class_rate:.4f})", single <= UNKNOWN_AGE_RATE_MAX),
        report("largest relative gap of a 2025 structure_fire total from 385", f"{gap_2025:.2e} ({len(totals)} scenarios)",
               gap_2025 < STRUCTURE_TOLERANCE and len(totals) == len(params)),
        report("ref_high_west: west-corridor share of structure fires 2025 -> 2045", f"{shares[2025]:.4f} -> {shares[2045]:.4f}",
               shares[2045] > shares[2025]),
        report("stress_06 2045: blocks with new dwellings", int(built.sum()), int(built.sum()) > 0),
        report("increment(1.0) / increment(0.448), largest relative gap from 1/0.448", f"{ratio_gap:.2e}", ratio_gap < STRUCTURE_TOLERANCE)])


def check_output_a_and_sampler() -> bool:
    """Output A and the sampler: (1) the Output A files take less than 50 MB on disk; (2) two calls of sample_calls with
    the same arguments return identical tables; (3) at the 2025 baseline (ref_med_trend) and at ref_high_west 2045,
    the mean yearly count of each class over 20 sampled years lies within the 95% sampling interval of its expected
    yearly calls (expected +- 1.96 x sqrt(dispersion x expected / 20); dispersion 1 for structure_fire, the frozen
    daily dispersion for the other two classes, whose day counts are negative binomial).

    Input:  none (reads the Output A files; samples 40 years of calls, about a minute).
    Output: bool.
    """
    from scenarios import call_generator as cg
    files = [SCENARIO_PARAMS, URBAN_STATE, DEMAND_RATES, cg.DIURNAL_PROFILES_PARQUET, cg.BLOCK_DEMAND_WEIGHTS_PARQUET]
    sizes = {path.name: path.stat().st_size / 1e6 for path in files}
    total = sum(sizes.values())
    results = [report("Output A on disk (MB)", f"{total:.1f} < {OUTPUT_A_LIMIT_MB} ({', '.join(f'{k} {v:.1f}' for k, v in sizes.items())})",
                      total < OUTPUT_A_LIMIT_MB)]
    first, second = cg.sample_calls("ref_high_west", 2045, 30, 11), cg.sample_calls("ref_high_west", 2045, 30, 11)
    identical = first.equals(second) and len(first) > 0
    results.append(report("sample_calls twice with the same arguments: identical rows and columns", f"{len(first)} calls", identical))
    rates = pd.read_parquet(DEMAND_RATES).astype({"scenario_id": str, "call_class": str})
    for scenario_id, year in [("ref_med_trend", 2025), ("ref_high_west", 2045)]:
        expected = rates[(rates["scenario_id"] == scenario_id) & (rates["stage_year"] == year)].groupby("call_class")["expected_annual_calls"].sum()
        counts = pd.DataFrame([cg.sample_calls(scenario_id, year, 365, seed)["call_class"].value_counts()
                               for seed in range(1, SAMPLED_YEARS + 1)]).fillna(0)
        for call_class in CALL_CLASSES:
            mean, target = float(counts[call_class].mean()), float(expected[call_class])
            dispersion = 1.0 if call_class == "structure_fire" else cg.TEMPLATE_DAILY_DISPERSION   # yearly variance / mean
            bound = Z_95 * np.sqrt(dispersion * target / SAMPLED_YEARS)
            results.append(report(f"{scenario_id} {year} {call_class}: mean of 20 sampled years vs expected",
                                  f"{mean:.1f} vs {target:.1f} (+- {bound:.1f})", abs(mean - target) <= bound))
    return all(results)


def hypercube_set(params: pd.DataFrame, split: str) -> tuple[pd.DataFrame, list[bool]]:
    """Common checks of a hypercube set (train or val): the row count, every parameter inside its training range (the
    landing pushes non-negative with a total of at most 0.90, the frozen columns at their values), and the same number
    of rows in each fifth of every independent coordinate.

    Input:  params (scenario_params.parquet), split ("train" or "val").
    Output: (the set's rows, list of report results).
    """
    rows = params[params["split"] == split]
    expected_rows = SET_ROWS[split]
    inside = all(rows[name].between(low, high).all() for name, (low, high) in INDEPENDENT_COORDINATES.items())
    shares = rows[LANDING_SHARE_COLUMNS]
    inside = inside and bool((shares >= 0).all().all()) and bool((shares.sum(axis=1) <= LANDING_TOTAL_MAX + 1e-12).all())
    frozen = all((rows[name].round(FROZEN_DECIMALS[name]) == value).all() for name, value in FROZEN_PLAN_VALUES.items())
    counts = {name: np.bincount(np.clip(np.floor((rows[name] - low) / (high - low) * QUINTILES).astype(int), 0, QUINTILES - 1),
                                minlength=QUINTILES).tolist() for name, (low, high) in INDEPENDENT_COORDINATES.items()}
    per_bin = expected_rows // QUINTILES
    even = all(count == [per_bin] * QUINTILES for count in counts.values())
    uneven = {name: count for name, count in counts.items() if count != [per_bin] * QUINTILES}
    return rows, [report(f"{split}: rows", len(rows), len(rows) == expected_rows),
                  report(f"{split}: every parameter inside its training range (pushes >= 0, total <= 0.90)", inside, inside),
                  report(f"{split}: frozen columns at the plan's values {FROZEN_PLAN_VALUES}", frozen, frozen),
                  report(f"{split}: rows in each fifth of the 7 independent coordinates == {per_bin}",
                         "all even" if even else uneven, even)]


def county_calls_2045(rates: pd.DataFrame) -> pd.Series:
    """County expected calls of every scenario at 2045, all classes and tracts (demand_rates.parquet).

    Input: rates (demand_rates_table). Output: Series scenario_id -> expected calls a year.
    """
    return rates[rates["stage_year"] == STAGE_YEARS[-1]].groupby("scenario_id")["expected_annual_calls"].sum()


def check_train_set() -> bool:
    """S1: 500 train rows inside the training ranges, 100 rows in each fifth of every independent coordinate, and at 2045
    at least 25 rows with fewer county expected calls than the official low series (ref_low_trend) and at least 25 with
    more than the official high series (ref_high_trend).

    Input:  none (reads scenario_params and demand_rates).
    Output: bool.
    """
    params = pd.read_parquet(SCENARIO_PARAMS).astype({"scenario_id": str, "split": str})
    rows, results = hypercube_set(params, "train")
    rates, rate_results = demand_rates_table(params)
    county = county_calls_2045(rates)
    low, high = float(county["ref_low_trend"]), float(county["ref_high_trend"])
    train = county.reindex(rows["scenario_id"])
    lighter, heavier = int((train < low).sum()), int((train > high).sum())
    return all(results + rate_results + [
        report("train 2045 county expected calls: rows below the official low series",
               f"{lighter} (low {low:,.0f})" + ("" if lighter >= TAIL_ROWS_MIN else
               f"; below {TAIL_ROWS_MIN}, accepted by the user on 2026-12-06 (the plan's ranges imply 4.47%)"
               if lighter == S1_RULING_LIGHTER_ROWS else f"; below {TAIL_ROWS_MIN}"),
               lighter >= TAIL_ROWS_MIN or lighter == S1_RULING_LIGHTER_ROWS),
        report("train 2045 county expected calls: rows above the official high series", f"{heavier} (high {high:,.0f})",
               heavier >= TAIL_ROWS_MIN)])


def check_val_set() -> bool:
    """S2: 100 val rows inside the training ranges, 20 rows in each fifth, no parameter row and no seed shared with train.

    Input:  none (reads scenario_params).
    Output: bool.
    """
    params = pd.read_parquet(SCENARIO_PARAMS).astype({"scenario_id": str, "split": str})
    rows, results = hypercube_set(params, "val")
    train = params[params["split"] == "train"]
    coordinates = list(INDEPENDENT_COORDINATES)
    shared_rows = len(rows[coordinates].merge(train[coordinates], on=coordinates))
    shared_seeds = len(set(rows["seed"]) & set(train["seed"]))
    return all(results + [report("val parameter rows equal to a train row", shared_rows, shared_rows == 0),
                          report("val seeds shared with train", shared_seeds, shared_seeds == 0)])


def check_reference_set() -> bool:
    """S3: the 9 reference rows ref_{low,med,high}_{trend,core,west}; their county residents equal the official series at
    every stage year (relative 1e-6); in each series with new dwellings, the core-push row has the highest core share of
    the new dwellings of 2045 and the west-push row the highest west-corridor share.

    Input:  none (reads scenario_params, urban_state, block_zones.csv and the official projections).
    Output: bool.
    """
    params = pd.read_parquet(SCENARIO_PARAMS).astype({"scenario_id": str, "split": str})
    rows = params[params["split"] == "reference"]
    ids_ok = sorted(rows["scenario_id"]) == sorted(REFERENCE_IDS)
    state = pd.read_parquet(URBAN_STATE, columns=["scenario_id", "stage_year", "census_block", "residents", "dwellings_new"],
                            filters=[("scenario_id", "in", REFERENCE_IDS)]).astype({"scenario_id": str, "census_block": str})
    totals = state.groupby(["scenario_id", "stage_year"])["residents"].sum().rename("total").reset_index()
    targets = path_targets(rows).merge(totals, on=["scenario_id", "stage_year"], how="left")
    gap = float((np.abs(targets["total"] - targets["target"]) / targets["target"]).max())
    zones = pd.read_csv(landing.OUTPUT_FILES["block_zones"], dtype={"census_block": str}).set_index("census_block")
    final = state[state["stage_year"] == STAGE_YEARS[-1]].copy()
    final["core"] = final["census_block"].map(zones["zone_core"]).fillna(False).astype(bool)
    final["west"] = final["census_block"].map(zones["zone_west_corridor"]).fillna(False).astype(bool)
    shares = final.groupby("scenario_id").apply(lambda frame: pd.Series({
        "new": frame["dwellings_new"].sum(), "core": frame.loc[frame["core"], "dwellings_new"].sum(),
        "west": frame.loc[frame["west"], "dwellings_new"].sum()}), include_groups=False)
    ranked, lines = True, []
    for series in ["low", "med", "high"]:
        group = shares.loc[[f"ref_{series}_{pattern}" for pattern in ["trend", "core", "west"]]]
        if group["new"].max() == 0:
            lines.append(f"{series}: no new dwellings (official series declines)")
            continue
        core_share, west_share = group["core"] / group["new"], group["west"] / group["new"]
        ok = core_share.idxmax() == f"ref_{series}_core" and west_share.idxmax() == f"ref_{series}_west"
        ranked = ranked and ok
        lines.append(f"{series}: core {core_share.round(3).tolist()}, west {west_share.round(3).tolist()} (trend, core, west)")
    return all([report("reference ids exactly ref_{low,med,high}_{trend,core,west}", sorted(rows["scenario_id"]), ids_ok),
                report("largest relative gap of county residents from the official series (all stages)", f"{gap:.2e} < 1e-6",
                       gap < TOTAL_2025_TOLERANCE),
                report("core push -> highest core share, west push -> highest west share of 2045 new dwellings", "; ".join(lines),
                       ranked)])


def check_stress_set() -> bool:
    """S4: 12 stress rows, each outside at least one training range (a frozen column moved counts) while every
    physical bound holds (pushes and shares in [0, 1] with total pushes at most 1, residents and new dwellings
    non-negative, no block above capacity in the allocation checks), and the RL training loader refuses the stress split.

    Input:  none (reads scenario_params, urban_state, population_housing_scenario_checks.csv; imports the RL loader
            code/dispatch_simulator/scenario_adapter.py).
    Output: bool.
    """
    params = pd.read_parquet(SCENARIO_PARAMS).astype({"scenario_id": str, "split": str})
    rows = params[params["split"] == "stress"].set_index("scenario_id")
    outside = pd.DataFrame({name: ~rows[name].between(low, high) for name, (low, high) in TRAINING_RANGES.items()})
    outside["landing_total"] = rows[LANDING_SHARE_COLUMNS].sum(axis=1) > LANDING_TOTAL_MAX
    for name, value in FROZEN_PLAN_VALUES.items():
        outside[name] = rows[name].round(FROZEN_DECIMALS[name]) != value
    moved = outside.apply(lambda flags: ", ".join(flags.index[flags]), axis=1)
    shares = rows[LANDING_SHARE_COLUMNS + ["growth_first_decade_share", "new_housing_call_rate_ratio"]]
    physical = bool(((shares >= 0) & (shares <= 1)).all().all()) and bool((rows[LANDING_SHARE_COLUMNS].sum(axis=1) <= 1).all())
    state = pd.read_parquet(URBAN_STATE, columns=["residents", "dwellings_new"], filters=[("scenario_id", "in", list(rows.index))])
    negative = int((state < 0).sum().sum())
    checks = pd.read_csv(POPULATION_CHECKS).set_index("scenario_id").loc[rows.index]
    over_capacity = int((checks["dwellings left unallocated"] > 0).sum())
    spec = importlib.util.spec_from_file_location("scenario_adapter", SCENARIO_ADAPTER)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    training = adapter.scenario_rows("train", training=True)
    try:
        adapter.scenario_rows("stress", training=True)
        refused = False
    except ValueError:
        refused = True
    return all([report("stress rows", len(rows), len(rows) == SET_ROWS["stress"]),
                report("stress rows outside no training range", [name for name, text in moved.items() if not text],
                       bool((moved != "").all())),
                report("moved per row", "; ".join(f"{name}: {text}" for name, text in moved.items()), True),
                report("pushes and shares inside [0, 1], total pushes <= 1", physical, physical),
                report("negative residents or new dwellings in the stress rows' urban_state", negative, negative == 0),
                report("stress rows with dwellings left unallocated (capacity reached)", over_capacity, over_capacity == 0),
                report("RL training loader: split 'train' rows / stress rows among them", f"{len(training)} / "
                       f"{int((training['split'] != 'train').sum())}", len(training) == SET_ROWS["train"] and (training["split"] == "train").all()),
                report("RL training loader refuses split 'stress'", refused, refused)])


def check_anchor() -> bool:
    """V1 on v1_anchor.csv: the three recorded class totals inside the 95% interval of 20 sampled baseline years; tract
    shares of ems_other and other_fire with Pearson r >= 0.98; 24-hour TVD < 0.02; structure-fire permutation p >= 0.05.

    Input: none (validation/v1_anchor.csv). Output: bool.
    """
    table = pd.read_csv(VALIDATION_DIR / "v1_anchor.csv")
    totals = table[table["metric"] == "observed class total"]
    inside = ((totals["value"] >= totals["low"]) & (totals["value"] <= totals["high"])).tolist()
    r = table[table["metric"] == "tract share Pearson r"].set_index("call_class")["value"]
    hour = float(table.loc[table["metric"] == "24-hour profile TVD", "value"].iloc[0])
    p_value = float(table.loc[table["metric"] == "structure-fire tract permutation p", "value"].iloc[0])
    return all([report("recorded class totals inside the 20-year 95% interval", "; ".join(
                    f"{row.call_class} {row.value:,.0f} in [{row.low:,.1f}, {row.high:,.1f}]" for row in totals.itertuples()), all(inside)),
                report("tract-share Pearson r (ems_other, other_fire) >= 0.98", r.round(5).to_dict(), bool((r >= TRACT_SHARE_R_MIN).all()) and len(r) == 2),
                report("24-hour profile TVD < 0.02", f"{hour:.4f}", hour < HOUR_TVD_MAX),
                report("structure-fire tract permutation p >= 0.05", f"{p_value:.4f}", p_value >= PERMUTATION_P_MIN)])


def check_hindcast_shap() -> bool:
    """V2 on v2_hindcast.csv and v2_shap.csv: the corrected surface's tract error < 0.25; the upper bounds of its paired
    95% intervals against the three baselines all < 0; the top-5 SHAP features are start-state geographic or land
    features and none is an outcome column.

    Input: none (validation/v2_hindcast.csv, v2_shap.csv). Output: bool.
    """
    hindcast = pd.read_csv(VALIDATION_DIR / "v2_hindcast.csv")
    error = hindcast[(hindcast["metric"] == "allocation_error") & hindcast["method"].str.startswith("corrected surface")]["value"]
    paired = hindcast[hindcast["metric"] == "difference_in_allocation_error"]
    shap = pd.read_csv(VALIDATION_DIR / "v2_shap.csv").sort_values("rank").head(SHAP_TOP)
    valid = bool(shap["start_state_feature"].all()) and not bool(shap["outcome_column"].any())
    return all([report("corrected surface tract allocation error < 0.25", f"{float(error.iloc[0]):.4f}", len(error) == 1 and float(error.iloc[0]) < TRACT_ERROR_MAX),
                report("paired 95% upper bounds against the three baselines < 0", paired["ci_high"].round(4).tolist(),
                       len(paired) == 3 and bool((paired["ci_high"] < 0).all())),
                report("top-5 SHAP features: start-state geographic / land, no outcome column", shap["feature"].tolist(), valid)])


def check_envelopes() -> bool:
    """V3 on v3_envelope.csv: layer 1 the three census windows inside the training ranges; layer 2 the three zones inside
    and at least 52 of 58 tracts; layer 3 the three yearly 37-tract totals inside and at least 33 of 37 tracts each year.
    A failing layer is printed with its misses (the plan sends it to the user).

    Input: none (validation/v3_envelope.csv). Output: bool.
    """
    table = pd.read_csv(VALIDATION_DIR / "v3_envelope.csv")
    layer1, layer2, layer3 = (table[table["layer"] == layer] for layer in (1, 2, 3))
    zones, tracts2 = layer2[layer2["note"] == "zone"], layer2[layer2["note"] == "tract"]
    totals, tracts3 = layer3[layer3["note"] == "total"], layer3[layer3["note"] == "tract"]
    tracts3 = tracts3.assign(year=tracts3["unit"].str[:4], tract=tracts3["unit"].str[5:])
    per_year = tracts3.groupby("year").agg(sum=("inside", "sum"), count=("tract", "nunique"))
    complete = tracts2["unit"].nunique() == len(tracts2) == 58 and list(per_year.index) == ["2019", "2021", "2022"] \
        and bool((per_year["count"] == 37).all())
    excess = {unit[:4]: float(row.observed - row.high) for unit, row in zip(totals["unit"], totals.itertuples()) if not row.inside}
    ruled = " (below the plan's target; accepted by the user's ruling of 2026-12-06 as a documented scope limit)"
    results = [report("layer 1: census windows inside the growth and first-decade ranges", f"{int(layer1['inside'].sum())} of {len(layer1)}",
                      bool(layer1["inside"].all()) and len(layer1) == 6),
               report("layer 2: zones inside the 2019-2025 landing envelope", f"{int(zones['inside'].sum())} of {len(zones)}",
                      bool(zones["inside"].all()) and len(zones) == 3),
               report("layers 2-3: tract tables complete (58 distinct tracts; 37 distinct tracts in each of 2019, 2021, 2022)",
                      complete, complete),
               report("layer 2: tracts inside (>= 52 of 58)", f"{int(tracts2['inside'].sum())} of {len(tracts2)}" + ruled,
                      complete and (int(tracts2["inside"].sum()) >= LANDING_TRACTS_MIN
                                    or int(tracts2["inside"].sum()) == V3_RULING["landing tracts"])),
               report("layer 3: yearly 37-tract medical totals inside", f"{int(totals['inside'].sum())} of {len(totals)}; outside "
                      f"{ {year: round(value, 1) for year, value in excess.items()} }" + ruled,
                      len(totals) == 3 and (bool(totals["inside"].all()) or excess == V3_RULING["medical totals outside"])),
               report("layer 3: tracts inside each year (>= 33 of 37)", f"{per_year['sum'].astype(int).to_dict()}" + ruled,
                      complete and (bool((per_year["sum"] >= MEDICAL_TRACTS_MIN).all())
                                    or per_year["sum"].astype(int).to_dict() == V3_RULING["medical tracts"]))]
    misses = table[~table["inside"]]
    if len(misses):
        print(f"    misses ({len(misses)}):")
        print(misses[["layer", "unit", "observed", "low", "high"]].to_string(index=False))
    return all(results)


def check_parsimony() -> bool:
    """V4 on v4_sensitivity_parsimony.csv: the 17 factors, each with a group label, effect numbers and a source pointer,
    no missing entry.

    Input: none (validation/v4_sensitivity_parsimony.csv). Output: bool.
    """
    table = pd.read_csv(VALIDATION_DIR / "v4_sensitivity_parsimony.csv")
    missing = int(table.isna().sum().sum()) + int((table.astype(str).apply(lambda column: column.str.strip() == "")).sum().sum())
    return all([report("factors", len(table), len(table) == FACTORS and table["factor"].is_unique),
                report("factors per group", table["group"].value_counts().to_dict(), table["group"].notna().all()),
                report("missing entries (group, effects, source)", missing, missing == 0)])


CHECKS = {"D4": check_archive_matches_legacy, "D8": check_landing_models, "D9": check_shap_additivity,
          "D1": check_decoupled, "D3": check_side_fixed, "D5": check_present_fixed, "D6": check_growth_range,
          "D7": check_growth_timing, "D10": check_landing_push, "D11": check_demand_classes,
          "D12": check_medical_and_new_housing, "D13": check_structure_fires, "D2": check_output_a_and_sampler,
          "S1": check_train_set, "S2": check_val_set, "S3": check_reference_set, "S4": check_stress_set,
          "V1": check_anchor, "V2": check_hindcast_shap, "V3": check_envelopes, "V4": check_parsimony}   # [DESIGN] work item -> its acceptance check

if __name__ == "__main__":
    item = sys.argv[1]
    print(f"=== acceptance {item}: {CHECKS[item].__name__}")
    passed = CHECKS[item]()
    print(f"=== {item}: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)
