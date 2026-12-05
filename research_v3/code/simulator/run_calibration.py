"""Calibrate the replay simulator on fiscal year 2025 and write its tables and figures.

Run from research_v3/code with: python -m simulator.run_calibration

The pipeline, in order:
1. check_port: the package replays the earlier engine-and-quint table with the earlier settings and must reproduce the
   earlier simulator's numbers exactly (the port check; its reference numbers come from one run of the earlier
   simulator, saved as the port_check_reference_* tables).
2. fit_inputs: every fixed input is fitted on October 2024 to March 2025 (the roster of each period, the travel models
   and spreads by travel group and priority group, the drive home, the aerial penalty, the crew groups and the agency
   line); the fitted inputs are written as fit_* tables.
3. replay_year: one replay of the year. A call asks for the units of the departments' rules where a documented rule
   exists (inside GFR the printed response matrix, outside GFR the county's recorded assignment for structure fires)
   and for its recorded units otherwise, and each call follows its recorded fate.
4. compare_with_record: the replay against the record, for the fitting months, the check months and the whole year:
   response curves, "all units in place" at structure fires on two lines, unit commitment, who responds, units
   committed at once, the generated requests against the recorded ones; tables under plain names, five figures.
5. write_request_rule_agreement: how far one fixed row per problem text would carry on every call (no replay).
Nothing is fitted or chosen on the check months.
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import environment, measures, policies
import build_unit_tables                                                     # the unit-table module; the package runs from the folder that holds it
from .environment import DATA_DIR, PROJECT_ROOT, TIME_COLUMNS, VERBOSE, show_table

OUTPUT_DIR = DATA_DIR / "calibration"                                       # [DESIGN] every table of the calibration
FIGURE_DIR = PROJECT_ROOT / "research_v3" / "figures" / "calibration"       # [DESIGN] every figure of the calibration
RESPONSE_MATRIX_CSV = DATA_DIR / "response_matrix.csv"                     # [SOURCE] printed GFR fire response matrix
REQUIREMENT_TABLES = ["response_matrix", "call_sub_types", "matrix_inference_check", "inferred_requirements",
                      "response_matrix_county"]                             # [SOURCE] the unit-table build's tables a generated request is read from
REFERENCE_RUN = OUTPUT_DIR / "port_check_reference_run.parquet"             # [SOURCE] the earlier simulator's protocol run, saved once
REFERENCE_CURVE_ERRORS = OUTPUT_DIR / "port_check_reference_curve_errors.csv"  # [SOURCE] its curve errors
REFERENCE_STATES = OUTPUT_DIR / "port_check_reference_states.csv"           # [SOURCE] its state checks
REFERENCE_STRATA = OUTPUT_DIR / "port_check_reference_strata.csv"           # [SOURCE] its first-on-scene RMSE by stratum
REFERENCE_SAME_ENGINE = OUTPUT_DIR / "port_check_reference_same_engine.csv"  # [SOURCE] its same-engine shares
NUMERIC_TOLERANCE = 1e-12                                                   # [DESIGN] RMSEs agree when they differ by less than this (the earlier code computed them with another library)
RECORD_COLOR = "#2b2b2b"                                                    # [DESIGN] one dark neutral for the record
SIMULATION_COLOR = "#e07b00"                                                # [DESIGN] one orange for the simulation (never red against blue)
FIGURE_DPI = 150                                                            # [DESIGN] resolution of the PNG figures
PANEL_SIZE_IN = 4.0                                                         # [DESIGN] width and height of one panel, inches
CURVE_PERIODS = ["fitting months", "check months"]                          # [DESIGN] rows of the curve figures


def write_table(table, name, verbose=VERBOSE):
    """Write one table as CSV into OUTPUT_DIR and say where.

    Every part of the pipeline writes its tables through it.

    Input
        table   : the table (DataFrame)
        name    : the file name without extension (str), e.g. "curve_errors"
        verbose : whether to print the path and the shape (bool)
    Output
        None. The file OUTPUT_DIR / f"{name}.csv" is written.
    Example
        write_table(errors, "curve_errors") writes curve_errors.csv
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    if verbose:
        print(f"wrote {name}.csv {table.shape}")


def replay_scenario(world, scenario, verbose=VERBOSE):
    """Replay the whole year of a scenario under the closest-unit rule and time it.

    check_port replays the engine table with it, replay_year the calibration scenario.

    Input
        world    : the dict from build_world
        scenario : a scenario from build_record_scenario or build_generated_scenario
        verbose  : whether to print the replay's first rows and its time (bool)
    Output
        A dict: scenario, replay (DataFrame from simulate), report (dict filled by simulate), seconds (float).
    Example
        replay_scenario(world, world["record"])["seconds"] -> about 110
    """
    report = {}
    started = time.time()
    replay = environment.simulate(world, scenario, policies.closest_unit, report, verbose)
    seconds = time.time() - started
    if verbose:
        print(f"--- full-year replay of {len(replay):,} runs took {seconds:.0f} s\n")
    return {"scenario": scenario, "replay": replay, "report": report, "seconds": seconds}


# ----------------------------------------------------------------------------------------------------------------------
# Port check: the package reproduces the earlier simulator
# ----------------------------------------------------------------------------------------------------------------------

def check_port(verbose=VERBOSE):
    """Replay the earlier engine-and-quint table with the package and compare every number with the earlier simulator.

    The self-check that guards the port: the world is built with the earlier settings (fitting before July 2025, the
    agency rule from the FY2024 automatic aid file, engines and quints in one pool with the aerial penalty, every rule of
    the all-unit calibration off). The comparison covers the simulated runs themselves (every time and engine), the
    eleven response-curve RMSEs, the state checks, the first-on-scene RMSE by stratum and the same-engine shares.

    Input
        verbose : whether to print the engine table, the comparison table and the replay time (bool)
    Output
        The comparison table (DataFrame, one row per compared number): check, earlier_simulator, package,
        absolute_difference, equal (bool). It is also written as port_check_regression.csv.
    Example
        regression = check_port(); regression["equal"].all() -> True
    """
    dispatches, units = environment.load_engine_record(verbose)
    world = environment.build_world(dispatches, units, environment.ENGINE_STUDY_FITTING_END, environment.AID_RULE_FY2024_FILE,
                                    verbose=False)
    run = replay_scenario(world, world["record"], verbose=False)
    replay = run["replay"]
    reference = pd.read_parquet(REFERENCE_RUN)
    table = measures.simulated_dispatch_table(dispatches, replay, units, verbose=False)
    errors = measures.compare_curves(measures.response_curves(table, verbose=False),
                                     measures.response_curves(dispatches, verbose=False), verbose=False)
    states = measures.check_run_states(world["runs"], replay, dispatches, run["report"], verbose=False)
    strata = measures.compare_curves_by_stratum(table, dispatches, verbose=False)
    same = measures.compare_same_unit(world["runs"], replay, dispatches, verbose=False)
    reference_errors = pd.read_csv(REFERENCE_CURVE_ERRORS)
    reference_states = pd.read_csv(REFERENCE_STATES, index_col=0)["value"]
    reference_strata = pd.read_csv(REFERENCE_STRATA, index_col=0)
    reference_same = pd.read_csv(REFERENCE_SAME_ENGINE, index_col=0)
    replay_units = replay["unit_id"].astype(object).where(replay["unit_id"].notna(), "-").to_numpy(dtype=str)
    reference_units = reference["engine_id"].astype(object).where(reference["engine_id"].notna(), "-").to_numpy(dtype=str)
    rows = [("runs whose four simulated times differ", 0,
             int((~np.isclose(replay[TIME_COLUMNS].to_numpy(), reference[TIME_COLUMNS].to_numpy(), rtol=0, atol=0, equal_nan=True)).any(axis=1).sum())),
            ("runs sent another engine", 0, int((replay_units != reference_units).sum()))]
    rows += [(f"curve RMSE: {curve} / {series}", old, new) for curve, series, old, new in
             zip(errors["curve"], errors["series"], reference_errors["rmse"], errors["rmse"])]
    rows += [(f"state: {name}", reference_states.iloc[position], states.iloc[position]) for position, name in enumerate(reference_states.index)]
    rows += [(f"stratum RMSE: {name}", old, new) for name, old, new in zip(strata.index, reference_strata["rmse"], strata["rmse"])]
    rows += [(f"same engine share: {name}", old, new) for name, old, new in
             zip(same.index, reference_same["same_engine_share"], same["same_unit_share"])]
    regression = pd.DataFrame(rows, columns=["check", "earlier_simulator", "package"])
    regression["absolute_difference"] = (regression["package"].astype(float) - regression["earlier_simulator"].astype(float)).abs()
    regression["equal"] = (regression["absolute_difference"].fillna(0) < NUMERIC_TOLERANCE) | (
        regression["package"].isna() & regression["earlier_simulator"].isna())
    write_table(regression, "port_check_regression", verbose)
    if verbose:
        print(f"--- port check: {int(regression['equal'].sum())} of {len(regression)} numbers equal; replay took "
              f"{run['seconds']:.0f} s\n{regression.to_string(index=False)}\n")
    return regression


# ----------------------------------------------------------------------------------------------------------------------
# Fitting the inputs on October to March
# ----------------------------------------------------------------------------------------------------------------------

def describe_pools(world):
    """Tabulate the request pools of the record: unit types, units, runs, class, travel group, agency line and kept runs.

    fit_inputs writes it as fit_request_pools.

    Input
        world : the dict from build_world on the all-unit record (its record scenario carries the aid rule and kept runs)
    Output
        One row per request pool (DataFrame): request_pool, unit_types (joined), unit_class, travel_group,
        units_in_fleet, runs, runs_kept (runs that keep their recorded unit and times), line_applies.
    Example
        describe_pools(world).set_index("request_pool").loc["aerial", "units_in_fleet"] -> 12
    """
    units, dispatches, record = world["units"], world["dispatches"], world["record"]
    rows = []
    for pool in sorted(dispatches["request_pool"].unique()):
        in_pool = dispatches["request_pool"] == pool
        unit_class = dispatches.loc[in_pool, "unit_class"].iloc[0]
        rows.append({"request_pool": pool,
                     "unit_types": ", ".join(sorted(t for t, p in environment.REQUEST_POOL_BY_TYPE.items() if p == pool)),
                     "unit_class": unit_class, "travel_group": world["travel_group_of_class"].get(unit_class, environment.POOLED_TRAVEL_GROUP),
                     "units_in_fleet": int((units["request_pool"] == pool).sum()), "runs": int(in_pool.sum()),
                     "runs_kept": int((in_pool & record["keep_recorded"]).sum()),
                     "line_applies": record["aid_runs"].get(pool) is not None})
    return pd.DataFrame(rows)


def fit_inputs(verbose=VERBOSE):
    """Fit every fixed input of the replay on October 2024 to March 2025 and write the fitted inputs.

    The world holds the all-unit record and every fitted input: the roster read from each period's record, the agency
    line (problem texts with at least AID_MIN_CROSSING_SHARE of a pool's fitting-month responses crossing), the travel
    models and spreads by travel group and priority group (chiefs with their own fit), the drive home, the brush-fire
    spread, the aerial penalty, the crew groups of ACFR's tankers and brush trucks, and the runs that follow the record
    (units already at the scene, transport ambulances, community-health units and units of unknown role).

    Input
        verbose : whether every part prints its tables (bool)
    Output
        The world (dict from build_world; world["record"] is the 2025 record as a scenario with its recorded requests).
        The fitted inputs are written as fit_* tables: request_pools, aid_rule, kept_runs, days_in_service, crew_groups,
        roster, travel_model, travel_spread, travel_spread_check, brush_travel_spread, brush_travel_spread_check,
        return_progress, aerial_penalty.
    Example
        world = fit_inputs(verbose=False); world["aerial_penalty_by_type"]
    """
    dispatches, units = environment.load_unit_record(verbose)
    world = environment.build_world(dispatches, units, environment.FITTING_MONTHS_END, environment.AID_RULE_TEXT_SHARE,
                                    roster_from_record=True, travel_by_priority=True, keep_at_scene=True, keep_ambulances=True,
                                    crew_groups=True, class_travel_minimums=environment.TRAVEL_GROUP_MIN_RUNS_BY_CLASS,
                                    keep_off_matrix=True, verbose=verbose)
    pools = describe_pools(world)
    show_table("request pools of the record", pools, verbose)
    write_table(pools, "fit_request_pools", verbose)
    for name, table in world["fits"].items():
        write_table(table if name == "roster" else table.reset_index(), f"fit_{name}", verbose)
    write_table(environment.describe_aid_rule(dispatches, world["record"]["aid_runs"], environment.FITTING_MONTHS_END), "fit_aid_rule", verbose)
    kept = measures.describe_kept_runs(dispatches, dispatches["at_scene_on_dispatch"].astype(bool),
                                       dispatches["request_pool"].isin(environment.AMBULANCE_POOLS), verbose)
    write_table(kept, "fit_kept_runs", verbose)
    days = pd.DataFrame([{"request_pool": pool, "unit_id": unit_id, "days_allowed": int(arrays["days"][:, position].sum()),
                          "hour_from_median": float(np.median(arrays["hour_from"][:, position])),
                          "hour_to_median": float(np.median(arrays["hour_to"][:, position]))}
                         for pool, arrays in world["service"].items() for position, unit_id in enumerate(arrays["unit_ids"])])
    write_table(days, "fit_days_in_service", verbose)
    write_table(world["crew_groups"], "fit_crew_groups", verbose)
    return world


# ----------------------------------------------------------------------------------------------------------------------
# One replay of the year
# ----------------------------------------------------------------------------------------------------------------------

def replay_year(world, verbose=VERBOSE):
    """Replay the year once: the departments' rules decide what a call asks for where a documented rule exists, the
    record elsewhere, and each call follows its recorded fate.

    The scenario comes from build_generated_scenario: inside GFR the printed row of the call's linked sub-type (plus the
    "Add ..." rows its markers name), changed only in the classes where the fitting-month record shows that practice has
    moved; outside GFR the most frequent recorded assignment of structure fires, its suppression units counted together
    unless the record shows a fixed mix; every other call asks for its recorded units.

    Input
        world   : the world from fit_inputs
        verbose : whether to print the requests, the scenario and the replay (bool)
    Output
        A dict: scenario (from build_generated_scenario), replay, report, seconds (from replay_scenario).
    Example
        run = replay_year(world); run["seconds"] -> about 105
    """
    requirement_tables = {name: pd.read_csv(DATA_DIR / f"{name}.csv") for name in REQUIREMENT_TABLES}
    for name, table in requirement_tables.items():
        show_table(f"{name} (input)", table, verbose)
    scenario = environment.build_generated_scenario(world, world["record"], requirement_tables, environment.FITTING_MONTHS_END, verbose)
    return replay_scenario(world, scenario, verbose)


# ----------------------------------------------------------------------------------------------------------------------
# Comparisons with the record
# ----------------------------------------------------------------------------------------------------------------------

def dropped_slots_by_pool(requests, scenario_runs, report):
    """Count the generated slots that were dropped, by request pool and side: no unit of the pool in service at the
    dispatch moment, or no unit free within MAX_GENERATED_SLOT_WAIT_S.

    compare_with_record writes it as dropped_slots.

    Input
        requests      : the per-call table of the generated scenario (with side and pools_dropped)
        scenario_runs : the scenario's runs (DataFrame with incident_id and request_pool)
        report        : the report dict that simulate filled (needs dropped_after_wait)
    Output
        One row per pool and side with a drop (DataFrame): pool, side, no_unit_in_service, no_unit_free_in_wait, total.
    Example
        dropped_slots_by_pool(scenario["requests"], scenario["runs"], report)
    """
    side_of = requests.set_index("incident_id")["side"]
    at_build = [(pool, side) for pools, side in zip(requests["pools_dropped"], requests["side"]) for pool in pools]
    after_wait = scenario_runs.loc[report["dropped_after_wait"]]
    table = pd.concat([pd.DataFrame(at_build, columns=["pool", "side"]).assign(reason="no_unit_in_service"),
                       pd.DataFrame({"pool": after_wait["request_pool"].to_numpy(), "side": after_wait["incident_id"].map(side_of).to_numpy(),
                                     "reason": "no_unit_free_in_wait"})])
    table = table.groupby(["pool", "side", "reason"]).size().unstack("reason", fill_value=0)
    table = table.reindex(columns=["no_unit_in_service", "no_unit_free_in_wait"], fill_value=0).reset_index()
    table["total"] = table["no_unit_in_service"] + table["no_unit_free_in_wait"]
    return table


def suppression_slot_types(inferred):
    """Tabulate the suppression slots of every row read from the records: the typical total, its usual split, and the slots.

    compare_with_record writes it as suppression_slot_types.

    Input
        inferred : the unit-table rows read from the records (DataFrame with problem_text, scope,
                   typical_suppression_total, incidents_with_total, split_engines, split_aerials, split_share,
                   slot_engines, slot_aerials, slot_all_purpose)
    Output
        One row per row read from the records (DataFrame): problem_text, scope, typical_suppression_total,
        calls_with_total, most_frequent_split ("3 engines + 0 aerial units"), split_share, slots_used ("3 all-purpose").
    Example
        suppression_slot_types(inferred).query("problem_text == 'F71 Veh'")
    """
    return pd.DataFrame({"problem_text": inferred["problem_text"], "scope": inferred["scope"],
                         "typical_suppression_total": inferred["typical_suppression_total"], "calls_with_total": inferred["incidents_with_total"],
                         "most_frequent_split": inferred["split_engines"].astype(str) + " engines + " + inferred["split_aerials"].astype(str) + " aerial units",
                         "split_share": inferred["split_share"],
                         "slots_used": [" + ".join(f"{count} {name}" for name, count in [("engine", e), ("aerial", a), ("all-purpose", p)] if count) or "none"
                                        for e, a, p in zip(inferred["slot_engines"], inferred["slot_aerials"], inferred["slot_all_purpose"])]})


def compare_with_record(world, run, verbose=VERBOSE):
    """Compare the replay with the record for the fitting months, the check months and the whole year; write the tables
    and the five figures.

    The comparisons: the state checks; every response curve (first unit, first fire-based unit, first to third
    suppression unit); "all units in place" at structure fires on two lines; each unit's share of time committed; who
    responds (same unit on the runs the record and the replay share, cross-boundary responses); units committed at once
    by hour of day; and for the calls with a generated request, the request against the recorded initial assignment
    (and, outside GFR, class by class), the share of the record's arriving units also sent, the calls reached, the
    suppression slot types, the rows updated from the records and the dropped slots. summary collects the headline
    numbers.

    Input
        world   : the world from fit_inputs
        run     : the output of replay_year
        verbose : whether to print every comparison (bool)
    Output
        A dict of tables (DataFrames): states, curves, curve_errors, assembly_per_fire, assembly_summary, assembly_curves,
        unit_commitment, commitment_rmse, same_unit, same_unit_by_pool, cross_boundary, committed_by_hour, replay_time,
        requests, request_comparison, request_counts_outside, units_sent_overlap, calls_reached, suppression_slot_types,
        rows_updated_from_records, dropped_slots, inside_requests, outside_requests, generated_calls, summary, plus
        simulated_table and record_table (not written).
    Example
        tables = compare_with_record(world, run)
        tables["curve_errors"].query("series == 'all calls with one sent'")
    """
    dispatches, units, scenario = world["dispatches"], world["units"], run["scenario"]
    response_matrix = pd.read_csv(RESPONSE_MATRIX_CSV)
    states = measures.check_run_states(scenario["runs"], run["replay"], scenario["dispatches"], run["report"], scenario["kept_by_rule"],
                                       verbose, scenario["generated"])
    states["runs kept because their pool had no allowed unit"] = int((scenario["no_allowed_unit"] & ~scenario["kept_by_rule"]).sum())
    simulated_table = measures.simulated_dispatch_table(scenario["dispatches"], run["replay"], units, verbose)
    record_outcomes = measures.incident_outcomes(dispatches, verbose)
    curves, curve_errors = measures.compare_response_curves(record_outcomes, measures.incident_outcomes(simulated_table, verbose=False), verbose)
    per_fire = measures.assembly_per_fire(dispatches, simulated_table, response_matrix, verbose)
    assembly_summary, assembly_curves = measures.compare_assembly(per_fire, verbose)
    unit_commitment, commitment_rmse = measures.compare_unit_commitment(dispatches, simulated_table, units, verbose)
    requests, request_summary = measures.compare_requests(scenario["requests"], dispatches, environment.pools_of_units(world["service"]), verbose)
    inside = scenario["inside_requests"]
    rows_updated = inside[inside["updated_from_records"]].reset_index()[["problem_text", "linked_text", "matrix_protocol", "matrix_sub_type",
                                                                         "printed_requirement", "printed_pools", "pools", "classes_from_records",
                                                                         "fitting_incidents", "differences", "likely_reason"]]
    rows_updated = rows_updated.assign(printed_pools=rows_updated["printed_pools"].str.join(" + "),
                                       used_requirement=rows_updated["pools"].str.join(" + ")).drop(columns="pools")
    tables = {"states": states.rename_axis("check").reset_index(name="value"), "curves": curves, "curve_errors": curve_errors,
              "assembly_per_fire": per_fire, "assembly_summary": assembly_summary, "assembly_curves": assembly_curves,
              "unit_commitment": unit_commitment, "commitment_rmse": commitment_rmse,
              "same_unit": measures.compare_same_unit_by_class(dispatches, simulated_table, verbose=verbose),
              "same_unit_by_pool": measures.compare_same_unit_by_class(dispatches, simulated_table, "request_pool", verbose),
              "cross_boundary": measures.compare_cross_boundary(dispatches, simulated_table, verbose),
              "committed_by_hour": measures.compare_committed_by_hour(dispatches, simulated_table, verbose),
              "replay_time": pd.DataFrame([{"runs": len(run["replay"]), "units": len(units), "replay_seconds": run["seconds"],
                                            "aid_rule": environment.AID_RULE_TEXT_SHARE}]),
              "requests": requests, "request_comparison": request_summary,
              "request_counts_outside": measures.compare_request_counts(scenario["requests"], dispatches, verbose),
              "units_sent_overlap": measures.share_of_record_units_sent(dispatches, simulated_table, scenario["requests"], verbose),
              "calls_reached": measures.calls_reached(curves, verbose),
              "suppression_slot_types": suppression_slot_types(pd.read_csv(DATA_DIR / "inferred_requirements.csv")),
              "rows_updated_from_records": rows_updated,
              "dropped_slots": dropped_slots_by_pool(scenario["requests"], scenario["runs"], run["report"]),
              "inside_requests": inside.assign(printed_pools=inside["printed_pools"].str.join(" + "), pools=inside["pools"].str.join(" + ")).reset_index(),
              "outside_requests": scenario["outside_requests"].assign(pools=scenario["outside_requests"]["pools"].str.join(" + ")).reset_index(),
              "generated_calls": scenario["requests"].assign(requested_pools=scenario["requests"]["requested_pools"].str.join(" + "),
                                                             pools_dropped=scenario["requests"]["pools_dropped"].str.join(" + "))}
    tables["summary"] = measures.summarize_comparisons(tables)
    for name, table in tables.items():
        write_table(table, name, verbose)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    draw_curve_figure(curves, curve_errors, "first fire-based unit on scene", ["all calls with one sent", "inside city", "outside city"],
                      "First fire-based unit on scene (no ambulance, community-health or unknown unit): the headline curve for\n"
                      "all calls, because those runs keep their recorded unit and times", "first_fire_based_unit_curves.png")
    draw_curve_figure(curves, curve_errors, "first unit on scene", ["all calls", "inside city", "outside city"],
                      "First unit on scene, any unit type (ambulance runs keep their recorded unit and times)", "first_unit_curves.png")
    draw_curve_figure(curves, curve_errors, "first suppression unit", ["study fires", "study fires, inside city", "study fires, outside city"],
                      "First suppression unit on scene, study fires (F67, F69, F71, F82)", "first_suppression_study_fires.png")
    draw_assembly_figure(assembly_curves, assembly_summary)
    draw_commitment_figure(unit_commitment, commitment_rmse)
    if verbose:
        print(f"figures written to {FIGURE_DIR}: first_fire_based_unit_curves.png, first_unit_curves.png, "
              f"first_suppression_study_fires.png, all_units_in_place.png, unit_commitment.png\n")
    return {**tables, "simulated_table": simulated_table, "record_table": dispatches}


# ----------------------------------------------------------------------------------------------------------------------
# How far one fixed row per problem text would carry
# ----------------------------------------------------------------------------------------------------------------------

def write_request_rule_agreement(verbose=VERBOSE):
    """Count how far one fixed row per problem text would carry on every call, and write the two tables.

    The replay generates the request of the calls a documented rule covers; the other calls (medical and other) keep
    their recorded request, and these tables show whether a fixed row per text could stand for them. No replay: the
    record's units per call (the unit-table build's count_units_by_class) against the unit-table rows read from the
    records.

    Input
        verbose : whether to print the inputs and both tables (bool)
    Output
        The two tables of measures.request_rule_agreement (by_kind, by_text), also written as request_rule_agreement
        and request_rule_agreement_by_text.
    Example
        by_kind, by_text = write_request_rule_agreement(verbose=False)
    """
    unit_responses = pd.read_parquet(environment.UNIT_RESPONSES_PARQUET)
    units = pd.read_csv(environment.UNITS_CSV)
    inferred = pd.read_csv(DATA_DIR / "inferred_requirements.csv")
    incident_classes = build_unit_tables.count_units_by_class(unit_responses, units, verbose=False)
    show_table("units sent per class and incident (unit-table working table)", incident_classes, verbose)
    by_kind, by_text = measures.request_rule_agreement(incident_classes, inferred, verbose)
    write_table(by_kind, "request_rule_agreement", verbose)
    write_table(by_text, "request_rule_agreement_by_text", verbose)
    return by_kind, by_text


# ----------------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------------

def plot_record_and_simulation(axis, points, x_column="minute"):
    """Draw one record curve and one simulated curve on a panel, with the house colors.

    Every figure function draws its curves through it.

    Input
        axis    : the matplotlib axis
        points  : the curve points (DataFrame with x_column, share_record and share_simulation)
        x_column: the column on the horizontal axis (str)
    Output
        None; the two lines are drawn.
    Example
        plot_record_and_simulation(axis, curves.query("series == 'all calls' and period == 'check months'"))
    """
    axis.plot(points[x_column], points["share_record"], color=RECORD_COLOR, linewidth=1.8, label="record")
    axis.plot(points[x_column], points["share_simulation"], color=SIMULATION_COLOR, linewidth=1.8, linestyle="--", label="simulation")
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.3)


def draw_curve_figure(curves, curve_errors, curve, series_list, title, file_name):
    """Draw response curves, record against simulation: one row per period, one column per series.

    compare_with_record calls it for the first-unit, first-fire-based-unit and first-suppression-unit figures.

    Input
        curves       : the long curve table from compare_response_curves
        curve_errors : the error table from compare_response_curves
        curve        : the curve name (str), e.g. "first unit on scene"
        series_list  : the series to draw, one per column (list of str)
        title        : the figure title (str)
        file_name    : the PNG name in FIGURE_DIR (str)
    Output
        None; the figure is written.
    Example
        draw_curve_figure(curves, errors, "first unit on scene", ["all calls"], "First unit", "first_unit_curves.png")
    """
    figure, axes = plt.subplots(len(CURVE_PERIODS), len(series_list), figsize=(PANEL_SIZE_IN * len(series_list), PANEL_SIZE_IN * len(CURVE_PERIODS)),
                                squeeze=False, sharex=True, sharey=True)
    for row, period in enumerate(CURVE_PERIODS):
        for column, series in enumerate(series_list):
            axis = axes[row, column]
            points = curves[(curves["period"] == period) & (curves["curve"] == curve) & (curves["series"] == series)]
            error = curve_errors[(curve_errors["period"] == period) & (curve_errors["curve"] == curve) & (curve_errors["series"] == series)].iloc[0]
            plot_record_and_simulation(axis, points)
            axis.set_title(f"{series}, {period}\nn = {int(error['n_calls']):,}, RMSE = {error['rmse']:.3f}", fontsize=9)
            if row == len(CURVE_PERIODS) - 1:
                axis.set_xlabel("minutes from call received")
            if column == 0:
                axis.set_ylabel("share of calls reached")
    axes[0, 0].legend(loc="lower right")
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / file_name, dpi=FIGURE_DPI)
    plt.close(figure)


def draw_assembly_figure(assembly_curves, assembly_summary):
    """Draw "all units in place" at structure fires, whole year: line 1 and line 2, inside and outside GFR.

    compare_with_record calls it.

    Input
        assembly_curves  : the long curve table from compare_assembly
        assembly_summary : the summary table from compare_assembly
    Output
        None; FIGURE_DIR / "all_units_in_place.png" is written.
    Example
        draw_assembly_figure(assembly_curves, assembly_summary)
    """
    figure, axes = plt.subplots(2, 2, figsize=(PANEL_SIZE_IN * 2, PANEL_SIZE_IN * 2), sharex=True, sharey=True)
    for row, line in enumerate([1, 2]):
        for column, group in enumerate(["GFR", "outside GFR"]):
            axis = axes[row, column]
            points = assembly_curves[(assembly_curves["period"] == "whole year") & (assembly_curves["line"] == line)
                                     & (assembly_curves["jurisdiction_group"] == group)]
            summary = assembly_summary[(assembly_summary["period"] == "whole year") & (assembly_summary["line"] == line)
                                       & (assembly_summary["jurisdiction_group"] == group)].iloc[0]
            plot_record_and_simulation(axis, points)
            axis.set_title(f"line {line}, {group}: {int(summary['n_fires'])} fires\n"
                           f"filled {int(summary['n_with_value_record'])} / {int(summary['n_with_value_simulation'])} (record / sim), "
                           f"RMSE = {summary['rmse']:.3f}", fontsize=9)
            if row == 1:
                axis.set_xlabel("minutes from call received")
            if column == 0:
                axis.set_ylabel("share of fires with all units in place")
    axes[0, 0].legend(loc="lower right")
    figure.suptitle("All units in place at structure fires, whole year\nline 1: full requirement, no unit cancelled; line 2: reduced requirement")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "all_units_in_place.png", dpi=FIGURE_DPI)
    plt.close(figure)


def draw_commitment_figure(unit_commitment, commitment_rmse):
    """Draw each unit's share of time committed, record against simulation, one point per unit, per period.

    compare_with_record calls it.

    Input
        unit_commitment : the per-unit table from compare_unit_commitment
        commitment_rmse : the RMSE table from compare_unit_commitment
    Output
        None; FIGURE_DIR / "unit_commitment.png" is written.
    Example
        draw_commitment_figure(unit_commitment, commitment_rmse)
    """
    periods = list(measures.PERIODS)
    figure, axes = plt.subplots(1, len(periods), figsize=(PANEL_SIZE_IN * len(periods), PANEL_SIZE_IN), squeeze=False)
    top = float(np.nanmax(unit_commitment[["percent_record", "percent_simulation"]].to_numpy())) * 1.05
    for column, period in enumerate(periods):
        axis = axes[0, column]
        part = unit_commitment[unit_commitment["period"] == period]
        rmse = commitment_rmse[(commitment_rmse["period"] == period) & (commitment_rmse["unit_class"] == "all classes")]["rmse_points"].iloc[0]
        axis.plot([0, top], [0, top], color=RECORD_COLOR, linewidth=1, label="simulation = record")
        axis.scatter(part["percent_record"], part["percent_simulation"], s=14, color=SIMULATION_COLOR, alpha=0.8, label="one unit")
        axis.set_xlim(0, top)
        axis.set_ylim(0, top)
        axis.set_title(f"{period}: {len(part)} units\nRMSE = {rmse:.2f} percentage points", fontsize=9)
        axis.set_xlabel("record: share of time committed (%)")
        if column == 0:
            axis.set_ylabel("simulation: share of time committed (%)")
        axis.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper left")
    figure.suptitle("Share of time each unit is committed")
    figure.tight_layout()
    figure.savefig(FIGURE_DIR / "unit_commitment.png", dpi=FIGURE_DPI)
    plt.close(figure)


if __name__ == "__main__":
    check_port()
    fitted_world = fit_inputs()
    compare_with_record(fitted_world, replay_year(fitted_world))
    write_request_rule_agreement()
