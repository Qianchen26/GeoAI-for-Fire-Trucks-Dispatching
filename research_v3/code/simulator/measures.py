"""Measures of how a simulated replay compares with the record.

The functions fall into these groups, in this order:
- the simulated dispatch table and the earlier simulator's record check (response curves, state checks), used by the
  port check and kept for the calibration replay;
- the comparisons with the record: first-unit and suppression response curves, the two lines of "all units in place"
  at structure fires, unit commitment, who responds, and units committed at once by hour of day;
- traces of concrete cases;
- the comparisons of generated requests: the request against the recorded initial assignment, the share of the
  record's units that the simulation also sent, the calls reached, and how far one fixed row per problem text carries;
- one summary table of the headline numbers.
A simulated table may hold other rows than the record (a generated request replaces the initial assignment of covered
calls), so the comparisons match the two by incident, by unit or by shared rows, never by position.
"""
import numpy as np
import pandas as pd

from .environment import (AMBULANCE_CLASS, AREA_LABELS, DAY_ZERO, FIRE_BASED_CLASSES, FITTING_MONTHS_END, GENERATED_GROUP, GFR_LABEL,
                          STRUCTURE_FIRE_TEXTS, STUDY_FIRE_PROTOCOLS, SUPPRESSION_CLASS, TIME_COLUMNS, UNIT_CLASSES, UNKNOWN_AGENCY,
                          VERBOSE, YEAR_END, initial_assignment_mask, matched_slot_count, printed_requirement_slots, show_table,
                          units_fill_slots)

RESPONSE_GRID_MINUTES = np.round(np.arange(0, 20.0001, 0.1), 1)             # [SOURCE] grid of the record's response curves, in minutes
COMPLETION_GRID_MINUTES = np.arange(0, 241, 1.0)                            # [SOURCE] grid of the record's completion curves, in minutes
PRIORITY_LABELS = ["Low", "Moderate", "High", "(missing)"]                  # [SOURCE] the record's priority groups

# --- Comparisons with the record
PERIODS = {"fitting months": (DAY_ZERO, FITTING_MONTHS_END), "check months": (FITTING_MONTHS_END, YEAR_END),
           "whole year": (DAY_ZERO, YEAR_END)}                              # [DESIGN] fit on October to March, check on April to September
CALL_TYPE_LABELS = ["Medical", "Fire", "Rescue", "Special Hazard", "Other", "no code"]  # [SOURCE] call types of the records description (W2)
ASSEMBLY_GRID_MINUTES = np.round(np.arange(0, 90.0001, 0.5), 1)            # [DESIGN] grid of the "all units in place" curves; covers the line-1 90th percentiles of framework Section 6.7 (31 and 88 min)
TAIL_PERCENTILE = 0.90                                                      # [SOURCE] 90th percentile asked for
HIGH_PERCENTILE = 0.95                                                      # [SOURCE] 95th percentile of units committed at once, asked for
MINUTES_PER_HOUR = 60                                                       # [STANDARD]
SECONDS_PER_HOUR = 3600                                                     # [STANDARD]
PERCENT = 100                                                               # [STANDARD]
PI_MODIFIER = "Any F69 - Trapped, On Fire or PI"                            # [SOURCE] printed F69 row "Add 1RO"
STRUCTURE_FIRE_PRINTED_ROWS = {                                             # [DESIGN] printed F69 row and modifiers of each structure-fire text inside GFR (as in the records description W2)
    "F69 Resd Struc Fire": ("Residential (single-family), Chimney", []),
    "F69 Multi Res": ("High Rise, Commercial, Industrial, Apartments", []),
    "F69 Com-Lg Struc": ("High Rise, Commercial, Industrial, Apartments", []),
    "F69 Resd Struc Fire/PI": ("Residential (single-family), Chimney", [PI_MODIFIER]),
    "F69 Multi Res/PI": ("High Rise, Commercial, Industrial, Apartments", [PI_MODIFIER]),
    "F69 Com-Lg Struc/PI": ("High Rise, Commercial, Industrial, Apartments", [PI_MODIFIER]),
    "F69 Com-Lg Struc/HZ": ("High Rise, Commercial, Industrial, Apartments", []),
    "F69 High Life Haz": ("High Life Hazard", []),
    "F69 High Life Haz/PI": ("High Life Hazard", [PI_MODIFIER]),
    "F69 - Structure Fire": ("Unknown building / structure", []),
    "F69 Lg Non-Dwelling": ("Large Non-dwelling", []),
}
HYDRANT_AREA_SLOTS = ["engine", "engine", "chief", "rescue"]                # [SOURCE] ACFR audit 2023 p. 139, Figure 66, Hydrant Area: 2 engines, 1 District Chief, 1 rescue; the truck "(if available)" not required
REDUCED_SLOTS_GFR = ["E", "ARL"]                                            # [SOURCE] framework Section 6.7, line 2 inside GFR: one engine and one aerial unit (the matrix row "Appliance Fire (contained)", 1E + 1ARL)
REDUCED_SLOTS_OUTSIDE = ["suppression unit"]                                # [SOURCE] framework Section 6.7, line 2 outside GFR: one engine, filled by any suppression unit (a suppression unit arrived at 96% of the cancelled fires)
CHIEF_TYPES = ["DC", "BC"]                                                  # [DESIGN] district chiefs (GFR DC, ACFR BC)
ENGINE_TYPE = "E"                                                           # [SOURCE] an engine company in the audit's plans
FIRE_BASED_UNIT_TYPES = ["E", "Q", "TW", "L", "TR", "SQ", "HR", "BR", "TK", "HZ", "UAS", "CR", "Mar"]  # [SOURCE] records description (W2), unit scope (ii): fire-based units without ambulances and chiefs
CROSSING_DIRECTION = {True: "GFR unit into outside GFR", False: "other unit into GFR"}  # [SOURCE] records description (W2) directions, keyed by "unit is GFR"
FIRE_BASED_LABEL = "fire-based units (no ambulance, community-health or unknown unit)"  # [DESIGN] the summary row over FIRE_BASED_CLASSES; the other classes follow the record
MIN_CALLS_PER_TEXT = 20                                                     # [DESIGN] the request comparison is shown per problem text with at least this many calls
REACHED_CURVES = [("first fire-based unit on scene", "all calls with one sent"), ("first fire-based unit on scene", "inside city"),
                  ("first fire-based unit on scene", "outside city"), ("first suppression unit", "study fires"),
                  ("first suppression unit", "structure fires"), ("third suppression unit", "structure fires")]  # [DESIGN] calls reached, and structure fires with a third suppression arrival: a replay that reaches calls the record never reached raises a curve's plateau
POOL_CLASS = {"engine": SUPPRESSION_CLASS, "aerial": SUPPRESSION_CLASS, "all-purpose unit": SUPPRESSION_CLASS, "chief": "chief",
              "squad and heavy rescue": "squad and heavy rescue", "tanker": "tanker", "brush": "brush",
              "hazardous materials": "hazardous materials and other special rescue"}   # [DESIGN] the unit class whose units fill each requested pool outside GFR
REQUEST_COMPARISON_LABELS = {"equal": "equal", "more": "asks for more", "fewer": "asks for fewer", "different": "different"}  # [DESIGN] column suffix -> outcome of compare_requests
W1_PERIOD_LABELS = {"inference": "fitting months", "check": "check months"}  # [SOURCE] period labels of the unit-table working table (count_units_by_class) and their names here
W1_SIDE_SCOPES = ["GFR", "outside GFR"]                                     # [SOURCE] the unit-table scopes that are a side of the GFR line (the city-COUNTY scope is a part of the second)
CALL_KIND_BY_LETTER = {"F": "fire code (F..)", "E": "medical code (E..)"}   # [SOURCE] first letter of the MPDS card in the problem text: fire or medical protocol
OTHER_CALL_KIND = "other"                                                   # [DESIGN] call kind of a text with no fire or medical card
MIN_FITTING_CALLS_PER_TEXT_SHOWN = 150                                      # [DESIGN] the per-text table shows texts with at least this many fitting-month calls on their side


def curve_rmse(observed, simulated):
    """Compute the root mean squared difference between two curves sampled on the same grid.

    Every curve comparison of the package uses it, so that all RMSEs are computed the same way.

    Input
        observed, simulated : the shares on the grid points (arrays of equal length), e.g. [0.1, 0.5, 0.9]
    Output
        The RMSE (float), in the curves' unit (share of calls).
    Example
        curve_rmse(np.array([0.1, 0.5]), np.array([0.1, 0.7])) -> 0.1414
    """
    observed, simulated = np.asarray(observed, dtype=float), np.asarray(simulated, dtype=float)
    return float(np.sqrt(np.average((observed - simulated) ** 2)))


# ----------------------------------------------------------------------------------------------------------------------
# The simulated dispatch table and the record check of the earlier simulator
# ----------------------------------------------------------------------------------------------------------------------

def simulated_dispatch_table(dispatches, simulated, units, verbose=VERBOSE):
    """Rebuild the record's dispatch table from a simulated replay: simulated times and the unit the replay sent.

    Call attributes are inputs and are carried over. The four CAD times come from the simulation, and the unit columns
    (unit_id, unit_type, unit_class, unit_agency and, when present, matrix_role) describe the unit the replay sent; a
    run that never got a unit has them missing.

    Input
        dispatches : the record the replay simulates (DataFrame, one row per run)
        simulated  : the simulated replay from simulate (DataFrame, same rows)
        units      : the fleet (DataFrame with unit_id, unit_type, unit_class, unit_agency)
        verbose    : whether to print the table (bool)
    Output
        The simulated dispatch table (DataFrame, same rows and columns as dispatches).
    Example
        simulated_dispatch_table(dispatches, replay, units).shape -> (37194, 33) for the engine table
    """
    table = dispatches.copy()
    for column in TIME_COLUMNS:
        seconds = simulated[column]                              # keeps a missing time missing (NaT)
        table[column] = (DAY_ZERO + pd.to_timedelta(seconds.fillna(0), unit="s").where(seconds.notna())).astype(dispatches[column].dtype)
    sent = units.set_index("unit_id").reindex(simulated["unit_id"])
    table["unit_id"] = simulated["unit_id"].astype(dispatches["unit_id"].dtype)
    for column in [name for name in ["unit_type", "unit_class", "request_pool", "unit_agency", "matrix_role"] if name in dispatches]:
        table[column] = pd.Series(sent[column].to_numpy(), index=table.index).astype(dispatches[column].dtype)
    show_table("simulated dispatch table", table, verbose)
    return table


def response_curves(table, verbose=VERBOSE):
    """Compute the share of calls that reached each stage within t minutes of the call, for every curve the record draws.

    The denominator is every call in the group, so a group whose calls were not all reached stays below 100%. The
    curves are: dispatched, en route and first on scene (0 to 20 minutes); first on scene and last cleared (0 to 240
    minutes); first on scene inside and outside the city; and first on scene by priority. Any unit counts.

    Input
        table   : a dispatch table (DataFrame, the record or simulated_dispatch_table's output)
        verbose : whether to print the first rows (bool)
    Output
        The curves (DataFrame, one row per curve, series and minute): curve, series, minute, share, incidents.
    Example
        response_curves(dispatches).query("curve == 'stages' and series == 'first_on_scene' and minute == 20.0")["share"]
        -> about 0.856 for the engine table
    """
    per_call = table.groupby("incident_id").agg(
        call=("call_received_at", "min"), dispatched=("dispatched_at", "min"), en_route=("enroute_at", "min"),
        first_on_scene=("arrived_at", "min"), last_cleared=("cleared_at", "max"),
        in_gainesville_city_limits=("in_gainesville_city_limits", "first"), priority=("priority", "first"))
    minutes = {stage: (per_call[stage] - per_call["call"]).dt.total_seconds() / 60
               for stage in ["dispatched", "en_route", "first_on_scene", "last_cleared"]}
    area = per_call["in_gainesville_city_limits"].map(AREA_LABELS)
    priority = per_call["priority"].astype("string").fillna("(missing)")
    specs = [("stages", stage, minutes[stage], RESPONSE_GRID_MINUTES) for stage in ["dispatched", "en_route", "first_on_scene"]]
    specs += [("completion", stage, minutes[stage], COMPLETION_GRID_MINUTES) for stage in ["first_on_scene", "last_cleared"]]
    specs += [("first_on_scene_by_area", label, minutes["first_on_scene"][area == label], RESPONSE_GRID_MINUTES)
              for label in AREA_LABELS.values()]
    specs += [("first_on_scene_by_priority", label, minutes["first_on_scene"][priority == label], RESPONSE_GRID_MINUTES)
              for label in PRIORITY_LABELS]
    pieces = []
    for curve, series, values, grid in specs:
        reached = np.sort(values.dropna().to_numpy())
        pieces.append(pd.DataFrame({"curve": curve, "series": series, "minute": grid,
                                    "share": np.searchsorted(reached, grid, side="right") / len(values),
                                    "incidents": len(values)}))
    curves = pd.concat(pieces, ignore_index=True)
    show_table("response curves", curves, verbose)
    return curves


def compare_curves(simulated_curves, observed_curves, verbose=VERBOSE):
    """Compare two sets of response curves: for each curve, compute the RMSE and the largest absolute difference in share.

    The step-1 regression compares the package's curves with the earlier simulator's through it.

    Input
        simulated_curves : curves from response_curves for a simulated replay (DataFrame)
        observed_curves  : the record's curves from response_curves (DataFrame)
        verbose          : whether to print the comparison (bool)
    Output
        One row per curve (DataFrame): curve, series, grid points, points found in both, RMSE, largest absolute
        difference, and the call counts of both.
    Example
        compare_curves(curves, curves)[["rmse", "max_abs_difference"]].max().tolist() -> [0.0, 0.0]
    """
    both = simulated_curves.merge(observed_curves, on=["curve", "series", "minute"], how="outer",
                                  suffixes=("_simulated", "_2025"), indicator=True)
    both["abs_difference"] = (both["share_simulated"] - both["share_2025"]).abs()
    by_curve = both.groupby(["curve", "series"], sort=False)
    check = by_curve.agg(
        points=("minute", "size"), points_in_both=("_merge", lambda merge: int((merge == "both").sum())),
        max_abs_difference=("abs_difference", "max"),
        calls_simulated=("incidents_simulated", "first"), calls_2025=("incidents_2025", "first")).reset_index()
    check.insert(4, "rmse", [curve_rmse(part["share_2025"], part["share_simulated"]) for _, part in by_curve])
    if verbose:
        print(f"--- simulated vs 2025 curves {check.shape}\n{check.to_string()}\n")
    return check


def compare_curves_by_stratum(table, dispatches, verbose=VERBOSE):
    """Compare a simulated first-on-scene curve with the record's in four groups of calls that are defined from the record.

    The groups are: all calls, calls with two or more units of one class, calls whose first unit was sent away from
    its home, and calls with a unit from the other agency. Both curves use the same calls.

    Input
        table      : a simulated dispatch table (DataFrame)
        dispatches : the record (DataFrame)
        verbose    : whether to print the comparison (bool)
    Output
        One row per group (DataFrame): calls, RMSE and largest absolute difference of the first-on-scene curve.
    Example
        compare_curves_by_stratum(protocol_table, dispatches).loc["all calls", "rmse"] -> about 0.0103 for the engine table
    """
    first_sent = dispatches.sort_values("dispatched_at").groupby("incident_id").head(1)
    other_agency = (dispatches["unit_agency"] == GFR_LABEL) != (dispatches["jurisdiction"] == GFR_LABEL)
    strata = {"all calls": dispatches["incident_id"].unique(),
              "multi-unit calls (one class)": dispatches.loc[dispatches["n_class_units_sent"] > 1, "incident_id"].unique(),
              "first unit sent away from home": first_sent.loc[~first_sent["at_home"].astype(bool), "incident_id"].unique(),
              "calls with an other-agency unit": dispatches.loc[other_agency, "incident_id"].unique()}
    rows = {}
    for name, incidents in strata.items():
        check = compare_curves(response_curves(table[table["incident_id"].isin(incidents)], verbose=False),
                               response_curves(dispatches[dispatches["incident_id"].isin(incidents)], verbose=False),
                               verbose=False).set_index(["curve", "series"]).loc[("stages", "first_on_scene")]
        rows[name] = {"calls": len(incidents), "rmse": check["rmse"], "max_abs_difference": check["max_abs_difference"]}
    by_stratum = pd.DataFrame(rows).T
    if verbose:
        print(f"--- first-on-scene curve, simulated vs 2025, by stratum\n{by_stratum.round(4).to_string()}\n")
    return by_stratum


def compare_same_unit(runs, simulated, dispatches, verbose=VERBOSE):
    """Count how often the replay sent the same unit as the record, in four groups of runs.

    The groups are: all runs, the first unit of each call, and runs inside and outside the city.

    Input
        runs       : the record's runs (DataFrame with unit_id and dispatched_at)
        simulated  : the simulated replay (DataFrame with unit_id and times)
        dispatches : the record (DataFrame with in_gainesville_city_limits)
        verbose    : whether to print the comparison (bool)
    Output
        One row per group (DataFrame): runs and the share that got the record's unit.
    Example
        compare_same_unit(runs, replay, dispatches).loc["all runs", "same_unit_share"] -> about 0.727 for the engine table
    """
    same_unit = simulated["unit_id"] == runs["unit_id"]
    first_unit = runs.sort_values("dispatched_at").groupby("incident_id").head(1).index
    area = dispatches["in_gainesville_city_limits"].map(AREA_LABELS)
    groups = {"all runs": runs.index, "first unit of each call": first_unit,
              **{label: runs.index[area == label] for label in AREA_LABELS.values()}}
    summary = pd.DataFrame({"runs": {name: len(rows) for name, rows in groups.items()},
                            "same_unit_share": {name: same_unit[rows].mean() for name, rows in groups.items()}})
    if verbose:
        travel_change_min = ((simulated.arrived_at - simulated.enroute_at) - (runs.arrived_at - runs.enroute_at)) / 60
        changed = travel_change_min[~same_unit].dropna()
        print(f"--- units: simulation vs 2025\n{summary.round(3).to_string()}\n"
              f"runs with another unit and an arrival: {len(changed):,}; travel change (min): median {changed.median():.2f}, "
              f"P10 {changed.quantile(0.1):.2f}, P90 {changed.quantile(0.9):.2f}\n")
    return summary


def check_run_states(runs, simulated, dispatches, report, keep_recorded=None, verbose=VERBOSE, generated=None):
    """Check that a simulated replay never breaks the simulator's rules, and describe its waits.

    Five checks must be 0: runs never served, runs sent while their unit was still on an earlier run, calls whose
    number of arrivals differs from the record's, runs with times out of order, and runs served without a clear time.
    The number of runs that kept their recorded times must not exceed the number of runs of calls without a location
    plus the runs kept by rule (units already at the scene, ambulances, community health, unknown). The
    other rows describe the replay. The calls with a generated request (runs 2 and 2b) decide their own arrivals, so
    the arrival count and the first-arrival share are checked on the other calls only, and two rows describe the
    generated slots.

    Input
        runs       : the runs the simulation started from (DataFrame; the scenario's runs)
        simulated  : the simulated replay (DataFrame)
        dispatches : the matching dispatch table (DataFrame with incident_lon and priority)
        report     : the report dict that simulate filled
        keep_recorded : the runs kept by rule (Series of bool), or None when no run is
        verbose    : whether to print the checks and the waits by priority (bool)
        generated  : the generated slots (Series of bool indexed like runs), or None when there are none
    Output
        One value per check (Series, 15 rows; the last two describe generated slots and are 0 without them).
    Example
        check_run_states(runs, replay, dispatches, report)["runs never served"] -> 0
    """
    served = simulated["unit_id"].notna()
    order = simulated[served].sort_values(["unit_id", "dispatched_at"])
    still_busy = order["dispatched_at"] < order.groupby("unit_id")["cleared_at"].shift()
    out_of_order = (simulated[TIME_COLUMNS].ffill(axis=1).diff(axis=1).iloc[:, 1:] < 0).any(axis=1)
    waits = pd.Series(report["waited_seconds"], dtype=float)
    generated = pd.Series(False, index=runs.index) if generated is None else generated
    recorded_calls = ~runs["incident_id"].isin(runs.loc[generated, "incident_id"])
    arrivals = [frame.loc[recorded_calls, "arrived_at"].notna().groupby(runs.loc[recorded_calls, "incident_id"]).sum() for frame in (runs, simulated)]
    first_arrival = [frame.loc[recorded_calls, "arrived_at"].groupby(runs.loc[recorded_calls, "incident_id"]).min() for frame in (simulated, runs)]
    checks = pd.Series({
        "runs never served": len(report["never_served"]),
        "runs sent while their unit was still on an earlier run": int(still_busy.sum()),
        "calls whose number of arrivals differs from 2025": int((arrivals[0] != arrivals[1]).sum()),
        "runs with times out of order": int(out_of_order.sum()),
        "runs served without a clear": int((served & simulated["cleared_at"].isna()).sum()),
        "runs that kept their 2025 times": len(report["kept_recorded"]),
        "runs of calls without a location": int(dispatches["incident_lon"].isna().sum()),
        "cancelled requests that never got a unit": len(report["cancelled_while_waiting"]),
        "calls whose first arrival is the recorded second (share)": float((first_arrival[0] == first_arrival[1]).mean()),
        "runs that waited for a unit": len(waits),
        "wait seconds: median": waits.median(),
        "wait seconds: max": waits.max(),
        "runs kept by rule (at the scene, ambulances)": 0 if keep_recorded is None else int(keep_recorded.sum()),
        "generated slots": int(generated.sum()),
        "generated slots dropped after waiting": len(report.get("dropped_after_wait", [])),
    })
    if verbose:
        print(f"--- state checks\n{checks.round(4).to_string()}\n")
        if len(waits):
            ranks = dispatches.loc[waits.index, "priority"].astype("string").fillna("(missing)")
            print(f"waits by priority (count, median s):\n{waits.groupby(ranks).agg(['size', 'median']).round(0).to_string()}\n")
    return checks


# ----------------------------------------------------------------------------------------------------------------------
# Comparisons with the record: response curves
# ----------------------------------------------------------------------------------------------------------------------

def assign_period(timestamps):
    """Label each moment as fitting months (October 2024 to March 2025) or check months (April to September 2025).

    The step-3 comparisons use it to split calls into fitting and check months.

    Input
        timestamps : moments (Series of datetimes), e.g. the call received times
    Output
        The period of each moment (Series of str, same index): "fitting months" or "check months".
    Example
        assign_period(pd.Series(pd.to_datetime(["2024-12-01", "2025-05-01"]))).tolist() -> ['fitting months', 'check months']
    """
    return pd.Series(np.where(timestamps < FITTING_MONTHS_END, "fitting months", "check months"), index=timestamps.index)


def incident_outcomes(table, verbose=VERBOSE):
    """Summarize each incident of a dispatch table: its attributes and the arrival minutes the calibration compares.

    The record and a simulated table give the same attributes for each incident (they are inputs); the arrival minutes
    differ. Minutes run from the call received to the arrival, and are NaN when no such unit arrived.

    Input
        table   : a dispatch table (DataFrame, the record or simulated_dispatch_table's output) with unit_class,
                  in_gainesville_city_limits, priority, call_type, protocol, problem_text and jurisdiction
        verbose : whether to print the first rows (bool)
    Output
        One row per incident (DataFrame indexed by incident_id): call_received_at, period, area ("inside city",
        "outside city" or missing), priority ("Low", ..., "(missing)"), call_type ("Medical"), protocol ("F69"),
        problem_text, jurisdiction_group ("GFR" or "outside GFR"), study_fire (bool), structure_fire (bool),
        fire_based_sent (bool: a unit of FIRE_BASED_CLASSES was sent), first_unit_min, first_fire_based_min (first
        unit of FIRE_BASED_CLASSES), first_suppression_min, second_suppression_min, third_suppression_min (minutes).
    Example
        incident_outcomes(dispatches).loc["100124-0043", "first_unit_min"] -> 8.0   # E62 arrived 8 min after the call
    """
    per_call = table.groupby("incident_id", sort=False).agg(
        call_received_at=("call_received_at", "min"), first_arrival=("arrived_at", "min"),
        in_city=("in_gainesville_city_limits", "first"), priority=("priority", "first"), call_type=("call_type", "first"),
        protocol=("protocol", "first"), problem_text=("problem_text", "first"), jurisdiction=("jurisdiction", "first"))
    outcomes = pd.DataFrame({"call_received_at": per_call["call_received_at"],
                             "period": assign_period(per_call["call_received_at"]),
                             "area": per_call["in_city"].map(AREA_LABELS),
                             "priority": per_call["priority"].astype("string").fillna("(missing)"),
                             "call_type": per_call["call_type"].astype("string").fillna("no code"),
                             "protocol": per_call["protocol"], "problem_text": per_call["problem_text"],
                             "jurisdiction_group": np.where(per_call["jurisdiction"] == GFR_LABEL, "GFR", "outside GFR"),
                             "study_fire": per_call["protocol"].isin(STUDY_FIRE_PROTOCOLS).fillna(False).to_numpy(),
                             "structure_fire": per_call["problem_text"].isin(STRUCTURE_FIRE_TEXTS).fillna(False).to_numpy()})
    outcomes["first_unit_min"] = (per_call["first_arrival"] - per_call["call_received_at"]).dt.total_seconds() / MINUTES_PER_HOUR
    fire_based = table["unit_class"].isin(FIRE_BASED_CLASSES)
    outcomes["fire_based_sent"] = fire_based.groupby(table["incident_id"]).any().reindex(outcomes.index).fillna(False).to_numpy()
    first_fire_based = table.loc[fire_based, "arrived_at"].groupby(table.loc[fire_based, "incident_id"]).min().reindex(outcomes.index)
    outcomes["first_fire_based_min"] = (first_fire_based - outcomes["call_received_at"]).dt.total_seconds() / MINUTES_PER_HOUR
    suppression = table.loc[(table["unit_class"] == SUPPRESSION_CLASS) & table["arrived_at"].notna(), ["incident_id", "arrived_at"]]
    suppression = suppression.sort_values(["incident_id", "arrived_at"])
    suppression["rank"] = suppression.groupby("incident_id").cumcount() + 1
    for rank, label in [(1, "first"), (2, "second"), (3, "third")]:
        arrived = suppression[suppression["rank"] == rank].set_index("incident_id")["arrived_at"].reindex(outcomes.index)
        outcomes[f"{label}_suppression_min"] = (arrived - outcomes["call_received_at"]).dt.total_seconds() / MINUTES_PER_HOUR
    show_table("incident outcomes", outcomes, verbose)
    return outcomes


def curve_points(record_minutes, simulated_minutes, grid):
    """Build one response curve for the record and the simulation: the share of calls reached within each grid minute.

    The denominator is every call given, so calls never reached keep the curve below 1.

    Input
        record_minutes    : minutes from call to the arrival in the record, one value per call (Series; NaN = never)
        simulated_minutes : the same calls' minutes in the simulation (Series, same index)
        grid              : the minutes at which the curve is read (array), e.g. RESPONSE_GRID_MINUTES
    Output
        One row per grid minute (DataFrame): minute, n_calls (denominator), n_reached_record, share_record,
        n_reached_simulation, share_simulation.
    Example
        curve_points(pd.Series([1.0, 3.0]), pd.Series([2.0, np.nan]), np.array([2.0]))[["share_record", "share_simulation"]]
        -> 0.5, 0.5
    """
    n_calls = len(record_minutes)
    reached = {name: np.searchsorted(np.sort(values.dropna().to_numpy()), grid, side="right")
               for name, values in [("record", record_minutes), ("simulation", simulated_minutes)]}
    return pd.DataFrame({"minute": grid, "n_calls": n_calls,
                         "n_reached_record": reached["record"], "share_record": reached["record"] / max(n_calls, 1),
                         "n_reached_simulation": reached["simulation"], "share_simulation": reached["simulation"] / max(n_calls, 1)})


def response_curve_groups(outcomes):
    """List the response curves of the calibration: which arrival, over which calls.

    compare_response_curves loops over these groups.

    Input
        outcomes : the record's incident outcomes from incident_outcomes (DataFrame)
    Output
        A list of (curve name, series name, arrival column, boolean mask over the incidents) tuples. Curves: first unit
        on scene for all calls, by area, by priority and by call type; the first fire-based unit (a unit of
        FIRE_BASED_CLASSES) over the calls where one was sent, by area, priority and call type; first suppression unit at the study fires (all,
        inside and outside the city) and at structure fires; second and third suppression unit at structure fires.
    Example
        [group[:2] for group in response_curve_groups(outcomes)][:2] -> [('first unit on scene', 'all calls'), ('first unit on scene', 'inside city')]
    """
    everything = pd.Series(True, index=outcomes.index)
    groups = [("first unit on scene", "all calls", "first_unit_min", everything)]
    groups += [("first unit on scene", label, "first_unit_min", outcomes["area"] == label) for label in AREA_LABELS.values()]
    groups += [("first unit on scene", f"priority {label}", "first_unit_min", outcomes["priority"] == label) for label in PRIORITY_LABELS]
    groups += [("first unit on scene", f"call type {label}", "first_unit_min", outcomes["call_type"] == label) for label in CALL_TYPE_LABELS]
    sent = outcomes["fire_based_sent"]
    curve = "first fire-based unit on scene"
    groups += [(curve, "all calls with one sent", "first_fire_based_min", sent)]
    groups += [(curve, label, "first_fire_based_min", sent & (outcomes["area"] == label)) for label in AREA_LABELS.values()]
    groups += [(curve, f"priority {label}", "first_fire_based_min", sent & (outcomes["priority"] == label)) for label in PRIORITY_LABELS]
    groups += [(curve, f"call type {label}", "first_fire_based_min", sent & (outcomes["call_type"] == label)) for label in CALL_TYPE_LABELS]
    study = outcomes["study_fire"]
    groups += [("first suppression unit", "study fires", "first_suppression_min", study)]
    groups += [("first suppression unit", f"study fires, {label}", "first_suppression_min", study & (outcomes["area"] == label))
               for label in AREA_LABELS.values()]
    groups += [("first suppression unit", f"study fire {protocol}", "first_suppression_min", outcomes["protocol"] == protocol)
               for protocol in STUDY_FIRE_PROTOCOLS]
    groups += [(f"{rank} suppression unit", "structure fires", f"{rank}_suppression_min", outcomes["structure_fire"])
               for rank in ["first", "second", "third"]]
    return groups


def compare_response_curves(record_outcomes, simulated_outcomes, verbose=VERBOSE):
    """Compare every response curve of the calibration, record against simulation, for each period.

    The calibration calls it once; its two tables are written as curves and curve_errors.

    Input
        record_outcomes    : incident outcomes of the record (DataFrame from incident_outcomes)
        simulated_outcomes : incident outcomes of the simulated table (same incidents)
        verbose            : whether to print the errors (bool)
    Output
        Two tables. curves (DataFrame, long form): period, curve, series, minute, n_calls, n_reached_record,
        share_record, n_reached_simulation, share_simulation. errors (DataFrame, one row per period and curve): n_calls,
        rmse and max_abs_difference (shares), and the median and 90th percentile minutes among calls reached, record and
        simulation.
    Example
        curves, errors = compare_response_curves(record_outcomes, simulated_outcomes)
        errors.query("period == 'check months' and series == 'all calls'")["rmse"] -> share RMSE of the first-unit curve
    """
    simulated_outcomes = simulated_outcomes.reindex(record_outcomes.index)
    pieces, rows = [], []
    for curve, series, column, mask in response_curve_groups(record_outcomes):
        for period in PERIODS:
            selected = mask & ((record_outcomes["period"] == period) | (period == "whole year"))
            record_minutes, simulated_minutes = record_outcomes.loc[selected, column], simulated_outcomes.loc[selected, column]
            points = curve_points(record_minutes, simulated_minutes, RESPONSE_GRID_MINUTES)
            pieces.append(points.assign(period=period, curve=curve, series=series))
            rows.append({"period": period, "curve": curve, "series": series, "n_calls": int(selected.sum()),
                         "rmse": curve_rmse(points["share_record"], points["share_simulation"]) if selected.any() else np.nan,
                         "max_abs_difference": (points["share_record"] - points["share_simulation"]).abs().max() if selected.any() else np.nan,
                         "median_min_record": record_minutes.median(), "median_min_simulation": simulated_minutes.median(),
                         "p90_min_record": record_minutes.quantile(TAIL_PERCENTILE),
                         "p90_min_simulation": simulated_minutes.quantile(TAIL_PERCENTILE)})
    curves = pd.concat(pieces, ignore_index=True)[["period", "curve", "series", "minute", "n_calls", "n_reached_record", "share_record",
                                                   "n_reached_simulation", "share_simulation"]]
    errors = pd.DataFrame(rows)
    if verbose:
        shown = errors.pivot_table(index=["curve", "series"], columns="period", values="rmse", sort=False)
        print(f"--- response-curve RMSE (share of calls), record against simulation\n{shown.round(4).to_string()}\n")
    return curves, errors


# ----------------------------------------------------------------------------------------------------------------------
# Comparisons with the record: all units in place at structure fires, on two lines
# ----------------------------------------------------------------------------------------------------------------------

def fire_requirement(problem_text, jurisdiction_group, line, response_matrix):
    """Give the slots a structure fire must fill to count as "all units in place", and their source.

    Line 1 (no unit cancelled) counts the full requirement: inside GFR the printed F69 row of the fire's sub-type with
    its modifiers, filled by matrix roles; outside GFR the audit's hydrant-area plan without the truck (2 engines, 1
    chief, 1 rescue), filled by unit classes. Line 2 (units cancelled) counts the fixed reduced requirement: one engine
    and one aerial unit inside GFR, one suppression unit outside (REDUCED_SLOTS_OUTSIDE).

    Input
        problem_text       : the fire's normalized problem text (str), e.g. "F69 Resd Struc Fire"
        jurisdiction_group : "GFR" or "outside GFR" (str)
        line               : 1 or 2 (int)
        response_matrix    : the printed fire response matrix (DataFrame)
    Output
        A pair: the slots (list of str) and the source (str).
    Example
        fire_requirement("F69 Resd Struc Fire", "outside GFR", 1, response_matrix)[0] -> ['engine', 'engine', 'chief', 'rescue']
        fire_requirement("F69 Resd Struc Fire", "GFR", 2, response_matrix)[0] -> ['E', 'ARL']
    """
    if line == 2:
        return (list(REDUCED_SLOTS_GFR), "line 2: one engine and one aerial unit (1E + 1ARL)") if jurisdiction_group == "GFR" else \
               (list(REDUCED_SLOTS_OUTSIDE), "line 2: one suppression unit")
    if jurisdiction_group == "GFR":
        sub_type, modifiers = STRUCTURE_FIRE_PRINTED_ROWS[problem_text]
        return printed_requirement_slots(response_matrix, sub_type, modifiers), f"printed F69 row '{sub_type}'" + (
            f" + '{modifiers[0]}'" if modifiers else "")
    return list(HYDRANT_AREA_SLOTS), "ACFR audit hydrant-area plan without the truck"


def unit_role_set(unit_type, unit_class, matrix_role, jurisdiction_group):
    """Give the roles one arrived unit can fill: matrix roles inside GFR, plan classes outside.

    assembly_minutes and trace_assembly call it for every arrived unit.

    Input
        unit_type          : the unit type (str), e.g. "E"
        unit_class         : the unit's class (str), e.g. "transport ambulance"
        matrix_role        : the unit's matrix roles joined by ";" (str), e.g. "E;APU;NT"
        jurisdiction_group : "GFR" or "outside GFR" (str)
    Output
        The roles (set of str), e.g. {"E", "APU", "NT"} inside GFR, {"engine"} outside.
    Example
        unit_role_set("BC", "chief", "DC", "outside GFR") -> {'chief'}
        unit_role_set("E", "suppression", "E;APU;NT", "outside GFR") -> {'engine', 'suppression unit'}
    """
    if jurisdiction_group == "GFR":
        return set(matrix_role.split(";")) if isinstance(matrix_role, str) and matrix_role else set()
    roles = set()
    if unit_type == ENGINE_TYPE:
        roles.add("engine")
    if unit_type in CHIEF_TYPES:
        roles.add("chief")
    if unit_class == AMBULANCE_CLASS:
        roles.add("rescue")
    if unit_class == SUPPRESSION_CLASS:
        roles.add("suppression unit")
    return roles


def assembly_minutes(fire_rows, call_time, slots, jurisdiction_group):
    """Compute the minutes from the call until the arrived units fill every required slot, or NaN when they never do.

    The fire is followed arrival by arrival; the assembly time is the first arrival after which the units on scene
    fill the slots. Units that never arrived do not count.

    Input
        fire_rows          : the unit rows of one fire (DataFrame with unit_type, unit_class, matrix_role, arrived_at)
        call_time          : the call received time (Timestamp)
        slots              : the slots from fire_requirement (list of str)
        jurisdiction_group : "GFR" or "outside GFR" (str)
    Output
        The assembly minutes (float), e.g. 9.4; NaN when the slots are never all filled.
    Example
        assembly_minutes(fire_rows, call_time, ["engine", "engine", "chief", "rescue"], "outside GFR") -> 11.2
    """
    arrived = fire_rows.dropna(subset=["arrived_at"]).sort_values("arrived_at")
    role_sets = []
    for unit_type, unit_class, matrix_role, arrived_at in zip(arrived["unit_type"], arrived["unit_class"], arrived["matrix_role"],
                                                              arrived["arrived_at"]):
        role_sets.append(unit_role_set(unit_type, unit_class, matrix_role, jurisdiction_group))
        if units_fill_slots(role_sets, slots):
            return (arrived_at - call_time).total_seconds() / MINUTES_PER_HOUR
    return float("nan")


def assembly_per_fire(record_table, simulated_table, response_matrix, verbose=VERBOSE):
    """Compute "all units in place" for every structure fire, in the record and in the simulation.

    A fire is on line 1 when every unit sent to it arrived in the record, and on line 2 otherwise. The replay of
    recorded requests keeps the number of arrivals of each call and class as recorded, so each fire is on the same line
    in both; a generated request is judged on the line of its recorded fire. The simulated units of a fire are
    the simulated table's rows of the same incident, so the two tables need not share rows.

    Input
        record_table    : the record (DataFrame with problem_text, jurisdiction, unit_type, unit_class, matrix_role, times)
        simulated_table : the simulated dispatch table (same incidents; rows of a generated request differ)
        response_matrix : the printed fire response matrix (DataFrame)
        verbose         : whether to print the counts per line (bool)
    Output
        One row per structure fire (DataFrame): incident_id, problem_text, jurisdiction_group, period, line, n_units_sent,
        n_units_arrived, requirement (source), n_slots, assembly_min_record, assembly_min_simulation.
    Example
        per_fire = assembly_per_fire(dispatches, table, response_matrix)
        per_fire.groupby(["jurisdiction_group", "line"]).size() -> GFR 1: 36, GFR 2: 156, ... (framework Section 6.7)
    """
    fires = record_table[record_table["problem_text"].isin(STRUCTURE_FIRE_TEXTS)]
    simulated_fires = dict(tuple(simulated_table[simulated_table["incident_id"].isin(fires["incident_id"])].groupby("incident_id", sort=False)))
    rows = []
    for incident_id, record_rows in fires.groupby("incident_id", sort=False):
        simulated_rows = simulated_fires[incident_id]
        call_time = record_rows["call_received_at"].min()
        group = "GFR" if record_rows["jurisdiction"].iloc[0] == GFR_LABEL else "outside GFR"
        line = 1 if record_rows["arrived_at"].notna().all() else 2
        slots, source = fire_requirement(record_rows["problem_text"].iloc[0], group, line, response_matrix)
        rows.append({"incident_id": incident_id, "problem_text": record_rows["problem_text"].iloc[0], "jurisdiction_group": group,
                     "period": assign_period(pd.Series([call_time])).iloc[0], "line": line, "n_units_sent": len(record_rows),
                     "n_units_arrived": int(record_rows["arrived_at"].notna().sum()), "requirement": source, "n_slots": len(slots),
                     "assembly_min_record": assembly_minutes(record_rows, call_time, slots, group),
                     "assembly_min_simulation": assembly_minutes(simulated_rows, call_time, slots, group)})
    per_fire = pd.DataFrame(rows)
    show_table("all units in place, per structure fire", per_fire, verbose)
    if verbose:
        print(f"structure fires per jurisdiction and line:\n{per_fire.groupby(['jurisdiction_group', 'line']).size().to_string()}\n")
    return per_fire


def compare_assembly(per_fire, verbose=VERBOSE):
    """Summarize "all units in place" per period, jurisdiction and line: median, 90th percentile and curve, both sides.

    The calibration calls it on the per-fire table; the figure of the two lines is drawn from its curves.

    Input
        per_fire : the per-fire table from assembly_per_fire (DataFrame)
        verbose  : whether to print the summary (bool)
    Output
        Two tables. summary (DataFrame, one row per period, jurisdiction group and line): n_fires (denominator),
        n_with_value_record and n_with_value_simulation (fires whose requirement was filled), median and 90th percentile
        minutes of both, and the curve RMSE. curves (DataFrame, long form on ASSEMBLY_GRID_MINUTES): period,
        jurisdiction_group, line, minute, n_calls, n_reached_record, share_record, n_reached_simulation, share_simulation.
    Example
        summary, curves = compare_assembly(per_fire)
        summary.query("period == 'whole year' and line == 1")[["jurisdiction_group", "median_min_record", "median_min_simulation"]]
    """
    rows, pieces = [], []
    for period in PERIODS:
        in_period = (per_fire["period"] == period) | (period == "whole year")
        for (group, line), part in per_fire[in_period].groupby(["jurisdiction_group", "line"]):
            points = curve_points(part["assembly_min_record"], part["assembly_min_simulation"], ASSEMBLY_GRID_MINUTES)
            pieces.append(points.assign(period=period, jurisdiction_group=group, line=line))
            rows.append({"period": period, "jurisdiction_group": group, "line": line, "requirement": "; ".join(sorted(part["requirement"].unique())),
                         "n_fires": len(part),
                         "n_with_value_record": int(part["assembly_min_record"].notna().sum()),
                         "n_with_value_simulation": int(part["assembly_min_simulation"].notna().sum()),
                         "median_min_record": part["assembly_min_record"].median(),
                         "median_min_simulation": part["assembly_min_simulation"].median(),
                         "p90_min_record": part["assembly_min_record"].quantile(TAIL_PERCENTILE),
                         "p90_min_simulation": part["assembly_min_simulation"].quantile(TAIL_PERCENTILE),
                         "rmse": curve_rmse(points["share_record"], points["share_simulation"])})
    summary = pd.DataFrame(rows)
    curves = pd.concat(pieces, ignore_index=True)[["period", "jurisdiction_group", "line", "minute", "n_calls", "n_reached_record",
                                                   "share_record", "n_reached_simulation", "share_simulation"]]
    if verbose:
        print(f"--- all units in place at structure fires (minutes from the call)\n"
              f"{summary.drop(columns='requirement').round(2).to_string(index=False)}\n")
    return summary, curves


# ----------------------------------------------------------------------------------------------------------------------
# Comparisons with the record: unit commitment, who responds, units committed at once
# ----------------------------------------------------------------------------------------------------------------------

def committed_intervals(table):
    """Each unit's committed intervals (dispatch to clear), with a unit's overlapping commitments merged.

    compare_unit_commitment and compare_committed_by_hour build on these intervals.

    Input
        table : a dispatch table (DataFrame with unit_id, unit_class, dispatched_at, cleared_at); rows without a unit or a
                clear, or with a clear before the dispatch, are skipped
    Output
        One row per merged interval (DataFrame): unit_id, unit_class, start, end (datetimes).
    Example
        committed_intervals(dispatches).query("unit_id == 'E3'").shape[0] -> number of separate busy spells of E3
    """
    rows = table.dropna(subset=["unit_id", "dispatched_at", "cleared_at"])
    rows = rows[rows["cleared_at"] >= rows["dispatched_at"]].sort_values(["unit_id", "dispatched_at"])
    merged = []
    for (unit_id, unit_class), part in rows.groupby(["unit_id", "unit_class"], sort=False):
        start, end = None, None
        for begin, finish in zip(part["dispatched_at"], part["cleared_at"]):
            if start is not None and begin <= end:
                end = max(end, finish)
                continue
            if start is not None:
                merged.append((unit_id, unit_class, start, end))
            start, end = begin, finish
        merged.append((unit_id, unit_class, start, end))
    return pd.DataFrame(merged, columns=["unit_id", "unit_class", "start", "end"])


def hours_inside(starts, ends, window_start, window_end):
    """Sum the hours of a set of intervals that fall inside a window.

    compare_unit_commitment uses it for each unit and period.

    Input
        starts, ends              : interval bounds (Series of datetimes)
        window_start, window_end  : the window (Timestamps)
    Output
        The hours inside the window (float).
    Example
        hours_inside(pd.Series([pd.Timestamp("2025-01-01 10:00")]), pd.Series([pd.Timestamp("2025-01-01 12:00")]),
                     pd.Timestamp("2025-01-01 11:00"), pd.Timestamp("2025-01-02")) -> 1.0
    """
    clipped = (ends.clip(upper=window_end) - starts.clip(lower=window_start)).dt.total_seconds().clip(lower=0)
    return float(clipped.sum() / SECONDS_PER_HOUR)


def compare_unit_commitment(record_table, simulated_table, units, verbose=VERBOSE):
    """Compare each unit's share of time committed, record against simulation, per period; and the RMSE per class.

    The share is the union of the unit's dispatch-to-clear intervals inside the period divided by the hours from
    midnight of its first day seen to midnight after its last day seen, inside the period (the utilisation
    rule). The same denominator serves both sides.

    Input
        record_table    : the record (DataFrame)
        simulated_table : the simulated dispatch table (same rows)
        units           : the fleet (DataFrame with unit_id, unit_class, first_seen, last_seen)
        verbose         : whether to print the RMSE table (bool)
    Output
        Two tables. per_unit (DataFrame, one row per period and unit): unit_id, unit_class, available_hours
        (denominator), committed_hours_record, committed_hours_simulation (numerators), percent_record,
        percent_simulation, difference_points. rmse (DataFrame, one row per period and class plus "all classes" and
        FIRE_BASED_LABEL, the units of FIRE_BASED_CLASSES): units, rmse_points (percentage points), mean_percent_record,
        mean_percent_simulation.
    Example
        per_unit, rmse = compare_unit_commitment(dispatches, table, units)
        rmse.query("period == 'whole year' and unit_class == 'all classes'")["rmse_points"] -> RMSE in percentage points
    """
    intervals = {"record": committed_intervals(record_table), "simulation": committed_intervals(simulated_table)}
    by_unit = {side: dict(tuple(frame.groupby("unit_id"))) for side, frame in intervals.items()}
    span_start = units["first_seen"].dt.normalize()
    span_end = units["last_seen"].dt.normalize() + pd.Timedelta(days=1)
    rows = []
    for period, (period_start, period_end) in PERIODS.items():
        for unit_id, unit_class, start, end in zip(units["unit_id"], units["unit_class"], span_start, span_end):
            window_start, window_end = max(start, period_start), min(end, period_end)
            available = max((window_end - window_start).total_seconds(), 0) / SECONDS_PER_HOUR
            if available == 0:
                continue
            committed = {side: hours_inside(by_unit[side][unit_id]["start"], by_unit[side][unit_id]["end"], window_start, window_end)
                         if unit_id in by_unit[side] else 0.0 for side in intervals}
            rows.append({"period": period, "unit_id": unit_id, "unit_class": unit_class, "available_hours": available,
                         "committed_hours_record": committed["record"], "committed_hours_simulation": committed["simulation"]})
    per_unit = pd.DataFrame(rows)
    per_unit["percent_record"] = PERCENT * per_unit["committed_hours_record"] / per_unit["available_hours"]
    per_unit["percent_simulation"] = PERCENT * per_unit["committed_hours_simulation"] / per_unit["available_hours"]
    per_unit["difference_points"] = per_unit["percent_simulation"] - per_unit["percent_record"]
    summary = []
    for period, part in per_unit.groupby("period", sort=False):
        for unit_class, selected in ([("all classes", part), (FIRE_BASED_LABEL, part[part["unit_class"].isin(FIRE_BASED_CLASSES)])]
                                     + [(name, part[part["unit_class"] == name]) for name in UNIT_CLASSES]):
            if selected.empty:
                continue
            summary.append({"period": period, "unit_class": unit_class, "units": len(selected),
                            "rmse_points": curve_rmse(selected["percent_record"], selected["percent_simulation"]),
                            "mean_percent_record": selected["percent_record"].mean(),
                            "mean_percent_simulation": selected["percent_simulation"].mean()})
    rmse = pd.DataFrame(summary)
    if verbose:
        print(f"--- share of time committed, RMSE in percentage points\n"
              f"{rmse.pivot_table(index='unit_class', columns='period', values='rmse_points', sort=False).round(2).to_string()}\n")
    return per_unit, rmse


def compare_same_unit_by_class(record_table, simulated_table, group_column="unit_class", verbose=VERBOSE):
    """Count, per class (or request pool) and period, how often the replay answered a run with the same unit as the record.

    The calibration calls it; it answers 'who responds' per class (framework Section 6.4a, target 4).

    Only the rows the two tables share are compared: the rows of a generated request have no recorded
    counterpart (share_of_record_units_sent measures those calls instead).

    Input
        record_table    : the record (DataFrame with unit_id, unit_class, request_pool, call_received_at)
        simulated_table : the simulated dispatch table (the record's rows, or the record's rows that a generated
                          request did not replace plus the generated rows)
        group_column    : "unit_class" or "request_pool" (str); the output column keeps the name unit_class
        verbose         : whether to print the table (bool)
    Output
        One row per period and class (or pool) plus "all classes" and FIRE_BASED_LABEL (the classes of
        FIRE_BASED_CLASSES) (DataFrame): runs (denominator), same_unit_runs (numerator), same_unit_share.
    Example
        compare_same_unit_by_class(dispatches, table).query("period == 'whole year' and unit_class == 'suppression'")["same_unit_share"]
    """
    shared = record_table.index.intersection(simulated_table.index, sort=False)
    record_table, simulated_table = record_table.loc[shared], simulated_table.loc[shared]
    same = (simulated_table["unit_id"].astype(object) == record_table["unit_id"].astype(object)).fillna(False)
    period = assign_period(record_table["call_received_at"])
    rows = []
    for period_name in PERIODS:
        in_period = (period == period_name) | (period_name == "whole year")
        names = UNIT_CLASSES if group_column == "unit_class" else sorted(record_table[group_column].dropna().unique())
        fire_based = in_period & record_table["unit_class"].isin(FIRE_BASED_CLASSES)
        for unit_class, selected in ([("all classes", in_period), (FIRE_BASED_LABEL, fire_based)]
                                     + [(name, in_period & (record_table[group_column] == name)) for name in names]):
            rows.append({"period": period_name, "unit_class": unit_class, "runs": int(selected.sum()),
                         "same_unit_runs": int(same[selected].sum()), "same_unit_share": same[selected].mean() if selected.any() else np.nan})
    table = pd.DataFrame(rows)
    if verbose:
        print(f"--- runs answered by the same unit as the record\n"
              f"{table.pivot_table(index='unit_class', columns='period', values='same_unit_share', sort=False).round(3).to_string()}\n")
    return table


def compare_cross_boundary(record_table, simulated_table, verbose=VERBOSE):
    """Count the cross-boundary responses of fire-based units (no ambulances, no chiefs) by direction, record against simulation.

    A cross-boundary response is an arrived run whose unit's agency side (GFR or not) differs from the incident's
    jurisdiction; units of unknown agency are left out (the records description W2, unit scope (ii)).

    Input
        record_table    : the record (DataFrame with unit_type, unit_agency, jurisdiction, arrived_at, call_received_at)
        simulated_table : the simulated dispatch table (unit columns describe the unit the replay sent; the rows of a
                          generated request differ from the record's, so each table is counted on its own rows)
        verbose         : whether to print the table (bool)
    Output
        One row per period and direction (DataFrame): responses_record, responses_simulation, difference (simulation
        minus record), arrived_runs_record and arrived_runs_simulation (fire-based arrived runs: the denominators).
    Example
        compare_cross_boundary(dispatches, table).query("period == 'whole year'")[["direction", "responses_record", "responses_simulation"]]
    """
    counts = {}
    for side, table in [("record", record_table), ("simulation", simulated_table)]:
        in_scope = table["arrived_at"].notna() & table["unit_type"].isin(FIRE_BASED_UNIT_TYPES) & (table["unit_agency"] != UNKNOWN_AGENCY)
        unit_is_gfr = table["unit_agency"] == GFR_LABEL
        crossing = in_scope & (unit_is_gfr != (table["jurisdiction"] == GFR_LABEL))
        counts[side] = (in_scope, crossing, unit_is_gfr, assign_period(table["call_received_at"]))
    rows = []
    for period_name in PERIODS:
        for gfr_unit, direction in CROSSING_DIRECTION.items():
            row = {"period": period_name, "direction": direction}
            for side, (in_scope, crossing, unit_is_gfr, period) in counts.items():
                in_period = (period == period_name) | (period_name == "whole year")
                row[f"responses_{side}"] = int((in_period & crossing & (unit_is_gfr == gfr_unit)).sum())
                row[f"arrived_runs_{side}"] = int((in_period & in_scope).sum())
            row["difference"] = row["responses_simulation"] - row["responses_record"]
            rows.append(row)
    table = pd.DataFrame(rows)[["period", "direction", "responses_record", "responses_simulation", "difference",
                                "arrived_runs_record", "arrived_runs_simulation"]]
    if verbose:
        print(f"--- cross-boundary responses, fire-based units without ambulances and chiefs\n{table.to_string(index=False)}\n")
    return table


def committed_per_minute(intervals):
    """Count the units committed at every minute of the fiscal year (a unit counts in a minute it is busy for any part of).

    compare_committed_by_hour reads the hourly mean and 95th percentile from this series.

    Input
        intervals : merged intervals from committed_intervals (DataFrame with start and end)
    Output
        The count at each minute from DAY_ZERO to YEAR_END (array of int, 525,600 entries).
    Example
        committed_per_minute(committed_intervals(dispatches)).max() -> the busiest minute of the year
    """
    n_minutes = int((YEAR_END - DAY_ZERO).total_seconds() // MINUTES_PER_HOUR)
    start = ((intervals["start"] - DAY_ZERO).dt.total_seconds() // MINUTES_PER_HOUR).clip(0, n_minutes).astype(int).to_numpy()
    end = np.ceil((intervals["end"] - DAY_ZERO).dt.total_seconds() / MINUTES_PER_HOUR).clip(0, n_minutes).astype(int).to_numpy()
    steps = np.zeros(n_minutes + 1, dtype=int)
    np.add.at(steps, start, 1)
    np.add.at(steps, end, -1)
    return np.cumsum(steps)[:n_minutes]


def compare_committed_by_hour(record_table, simulated_table, verbose=VERBOSE):
    """Compare the number of units committed at once, by hour of day: mean and 95th percentile, record against simulation.

    The calibration calls it; it answers target 5 of framework Section 6.4a.

    Input
        record_table    : the record (DataFrame)
        simulated_table : the simulated dispatch table (same rows)
        verbose         : whether to print the totals (bool)
    Output
        One row per period, scope ("all units" or "suppression units") and hour of day (DataFrame): n_minutes (minutes
        sampled, the denominator), mean_record, p95_record, mean_simulation, p95_simulation.
    Example
        compare_committed_by_hour(dispatches, table).query("period == 'whole year' and scope == 'all units' and hour == 14")
    """
    minutes = pd.date_range(DAY_ZERO, YEAR_END, freq="min", inclusive="left")
    period = assign_period(pd.Series(minutes))
    hour = minutes.hour
    series = {}
    for side, table in [("record", record_table), ("simulation", simulated_table)]:
        intervals = committed_intervals(table)
        series[(side, "all units")] = committed_per_minute(intervals)
        series[(side, "suppression units")] = committed_per_minute(intervals[intervals["unit_class"] == SUPPRESSION_CLASS])
    rows = []
    for period_name in PERIODS:
        in_period = ((period == period_name) | (period_name == "whole year")).to_numpy()
        for scope in ["all units", "suppression units"]:
            for hour_of_day in range(24):
                selected = in_period & (hour == hour_of_day)
                record_values, simulated_values = series[("record", scope)][selected], series[("simulation", scope)][selected]
                rows.append({"period": period_name, "scope": scope, "hour": hour_of_day, "n_minutes": int(selected.sum()),
                             "mean_record": record_values.mean(), "p95_record": np.quantile(record_values, HIGH_PERCENTILE),
                             "mean_simulation": simulated_values.mean(), "p95_simulation": np.quantile(simulated_values, HIGH_PERCENTILE)})
    table = pd.DataFrame(rows)
    if verbose:
        shown = table[table["period"] == "whole year"].groupby("scope")[["mean_record", "mean_simulation", "p95_record", "p95_simulation"]].mean()
        print(f"--- units committed at once, averaged over the 24 hours (whole year)\n{shown.round(2).to_string()}\n")
    return table


# ----------------------------------------------------------------------------------------------------------------------
# Traces of concrete cases
# ----------------------------------------------------------------------------------------------------------------------

def pick_busy_unit_day(record_table, unit_class=SUPPRESSION_CLASS):
    """Choose the unit and day to trace: the unit of a class with the most runs on one calendar day.

    The notebook uses it to choose the unit and day of trace 2.

    Input
        record_table : the record (DataFrame with unit_id, unit_class, dispatched_at)
        unit_class   : the class to choose from (str)
    Output
        A pair: the unit id (str) and the day (Timestamp at midnight), e.g. ("E3", Timestamp("2025-03-14")).
    Example
        pick_busy_unit_day(dispatches) -> ('E3', Timestamp('2025-...'))
    """
    rows = record_table[record_table["unit_class"] == unit_class]
    counts = rows.groupby([rows["unit_id"].astype(object), rows["dispatched_at"].dt.normalize()]).size()
    unit_id, day = counts.sort_values(ascending=False).index[0]
    return unit_id, day


def trace_unit_day(record_table, simulated_table, unit_id, day):
    """Follow one unit through one day: its runs in the record and its runs in the simulation, side by side.

    The notebook uses it for the trace of one unit's busiest day. The two tables are aligned by row label: a run the
    record and the simulation share shows both sides, a generated slot only the simulation's, a replaced recorded run
    only the record's.

    Input
        record_table    : the record (DataFrame)
        simulated_table : the simulated dispatch table (the record's rows that no generated request replaced, plus the
                          generated rows)
        unit_id         : the unit (str), e.g. "E3"
        day             : the day (Timestamp at midnight)
    Output
        One row per run that the unit made that day in the record, in the simulation, or both (DataFrame): incident_id,
        protocol, unit_record, unit_simulation, who ("both", "record only" or "simulation only"), and the clock times
        (hh:mm:ss) of dispatch, arrival and clear in the record and in the simulation.
    Example
        trace_unit_day(dispatches, table, *pick_busy_unit_day(dispatches)).head()
    """
    next_day = day + pd.Timedelta(days=1)
    in_record = (record_table["unit_id"].astype(object) == unit_id) & record_table["dispatched_at"].between(day, next_day, inclusive="left")
    in_simulation = (simulated_table["unit_id"].astype(object) == unit_id) & simulated_table["dispatched_at"].between(day, next_day, inclusive="left")
    rows = record_table.index[in_record].union(simulated_table.index[in_simulation])
    record_part, simulated_part = record_table.reindex(rows), simulated_table.reindex(rows)
    on_record, on_simulation = in_record.reindex(rows, fill_value=False), in_simulation.reindex(rows, fill_value=False)
    trace = pd.DataFrame({"incident_id": record_part["incident_id"].astype(object).fillna(simulated_part["incident_id"].astype(object)),
                          "protocol": record_part["protocol"].astype(object).fillna(simulated_part["protocol"].astype(object)),
                          "unit_record": record_part["unit_id"], "unit_simulation": simulated_part["unit_id"],
                          "who": np.select([on_record & on_simulation, on_record], ["both", "record only"], "simulation only")}, index=rows)
    for side, part in [("record", record_part), ("simulation", simulated_part)]:
        for column in ["dispatched_at", "arrived_at", "cleared_at"]:
            trace[f"{column.removesuffix('_at')}_{side}"] = part[column].dt.strftime("%H:%M:%S")
    first_dispatch = record_part["dispatched_at"].fillna(simulated_part["dispatched_at"])
    return trace.assign(order=first_dispatch).sort_values("order").drop(columns="order").reset_index(drop=True)


def trace_assembly(fire_rows, call_time, slots, jurisdiction_group):
    """Follow one fire arrival by arrival: after each arrival, can the units on scene fill the required slots?

    The notebook uses it to show, for the traced fire, when the requirement is filled in the record and in the simulation.

    Input
        fire_rows          : the unit rows of one fire (DataFrame with unit_id, unit_type, unit_class, matrix_role, arrived_at)
        call_time          : the call received time (Timestamp)
        slots              : the slots from fire_requirement (list of str)
        jurisdiction_group : "GFR" or "outside GFR" (str)
    Output
        One row per arrived unit in arrival order (DataFrame): unit_id, roles (joined), minutes_after_call,
        requirement_met (bool, over the units arrived so far).
    Example
        trace_assembly(fire_rows, call_time, ["E", "ARL"], "GFR")["requirement_met"].any() -> True
    """
    arrived = fire_rows.dropna(subset=["arrived_at"]).sort_values("arrived_at")
    role_sets, rows = [], []
    for unit_id, unit_type, unit_class, matrix_role, arrived_at in zip(arrived["unit_id"], arrived["unit_type"], arrived["unit_class"],
                                                                       arrived["matrix_role"], arrived["arrived_at"]):
        roles = unit_role_set(unit_type, unit_class, matrix_role, jurisdiction_group)
        role_sets.append(roles)
        rows.append({"unit_id": unit_id, "roles": ";".join(sorted(roles)),
                     "minutes_after_call": round((arrived_at - call_time).total_seconds() / MINUTES_PER_HOUR, 2),
                     "requirement_met": units_fill_slots(role_sets, slots)})
    return pd.DataFrame(rows, columns=["unit_id", "roles", "minutes_after_call", "requirement_met"])


def pick_generated_fire(requests, side, period="check months"):
    """Choose a structure fire with a generated request to trace: a downgraded fire of one side in the check months
    whose initial assignment had the most runs replaced.

    The notebook uses it for the two traces of generated requests, one inside GFR and one outside.

    Input
        requests : the per-call table of the generated scenario (scenario["requests"])
        side     : "GFR" or "outside GFR" (str)
        period   : "fitting months" or "check months" (str)
    Output
        The incident id (str), e.g. "042225-0729".
    Example
        pick_generated_fire(scenario["requests"], "outside GFR") -> an outside structure fire with releases
    """
    fires = requests[(requests["side"] == side) & (requests["period"] == period) & requests["problem_text"].isin(STRUCTURE_FIRE_TEXTS)]
    candidates = fires[fires["downgraded"]] if fires["downgraded"].any() else fires
    return candidates.sort_values(["initial_runs_removed", "incident_id"], ascending=[False, True])["incident_id"].iloc[0]


def trace_generated_call(record_table, simulated_table, scenario, report, incident_id):
    """Follow one call with a generated request: the rule's request and its recorded fate per pool, the record's units,
    and the units the simulation sent with their times and outcome.

    The notebook uses it for the two traces of generated requests. Minutes run from the call received.

    Input
        record_table    : the record (DataFrame)
        simulated_table : the simulated dispatch table of the generated scenario (the scenario's rows)
        scenario        : the generated scenario (dict from build_generated_scenario)
        report          : the report dict that simulate filled for it
        incident_id     : the call (str), e.g. "042225-0729"
    Output
        Three tables. request (DataFrame, one row per requested pool of the call): side, problem_text, source, pool,
        slots, arrivals (the recorded number to arrive), release_min (the recorded release moments, minutes, joined).
        record (DataFrame, one row per recorded run): unit_id, unit_class, initial_assignment, and the minutes of
        dispatch, en route, arrival and clear. simulation (DataFrame, one row per run of the scenario): kind
        ("generated slot", "kept as recorded", "recorded request"), request_pool, record_unit (the recorded unit the
        slot was matched to), unit_sent, the four minutes, outcome ("arrived", "released" on the way or at the scene,
        "not sent", "dropped after waiting").
    Example
        request, record, simulation = trace_generated_call(dispatches, table, scenario, report, pick_generated_fire(scenario["requests"], "GFR"))
    """
    call_time = record_table.loc[record_table["incident_id"] == incident_id, "call_received_at"].min()
    minutes = lambda table: pd.DataFrame({f"{column.removesuffix('_at')}_min": ((table[column] - call_time).dt.total_seconds()
                                                                                 / MINUTES_PER_HOUR).round(2) for column in TIME_COLUMNS})
    record_rows = record_table[record_table["incident_id"] == incident_id]
    record = pd.concat([pd.DataFrame({"unit_id": record_rows["unit_id"], "unit_class": record_rows["unit_class"],
                                      "initial_assignment": initial_assignment_mask(record_table).loc[record_rows.index]}),
                        minutes(record_rows)], axis=1).sort_values("dispatched_min")
    simulated_rows = simulated_table[simulated_table["incident_id"] == incident_id]
    rows = simulated_rows.index
    record_unit = scenario["slot_record_row"].loc[rows].map(lambda row: record_table.at[row, "unit_id"] if row >= 0 else pd.NA)
    kind = np.select([scenario["generated"].loc[rows], scenario["keep_recorded"].loc[rows]], ["generated slot", "kept as recorded"], "recorded request")
    simulation = pd.concat([pd.DataFrame({"kind": kind, "request_pool": scenario["dispatches"].loc[rows, "request_pool"],
                                          "record_unit": record_unit, "unit_sent": simulated_rows["unit_id"]}, index=rows),
                            minutes(simulated_rows)], axis=1)
    simulation["outcome"] = np.select([rows.isin(report["dropped_after_wait"]), simulation["unit_sent"].isna(), simulation["arrived_min"].notna()],
                                      ["dropped after waiting", "not sent", "arrived"], "released")
    call = scenario["requests"].set_index("incident_id").loc[incident_id]
    request = pd.DataFrame([{"side": call["side"], "problem_text": call["problem_text"], "source": call["source"], "pool": pool,
                             "slots": list(call["requested_pools"]).count(pool), "arrivals": fate[0],
                             "release_min": ", ".join(f"{(DAY_ZERO + pd.Timedelta(seconds=moment) - call_time).total_seconds() / MINUTES_PER_HOUR:.2f}"
                                                      for moment in fate[1])}
                            for (incident, pool, *group), fate in scenario["fates"].items() if incident == incident_id and group == [GENERATED_GROUP]])
    return request, record, simulation


def cross_boundary_by_protocol(record_table, simulated_table, verbose=VERBOSE):
    """Count the cross-boundary responses of fire-based units per call type and class, record against simulation (whole year).

    The notebook uses it to locate where the replay crosses the agency line more often than the record.

    Input
        record_table    : the record (DataFrame)
        simulated_table : the simulated dispatch table (same rows)
        verbose         : whether to print the largest differences (bool)
    Output
        One row per class and protocol with a crossing on either side (DataFrame): unit_class, protocol,
        responses_record, responses_simulation, difference; sorted by the largest difference first.
    Example
        cross_boundary_by_protocol(dispatches, table).head(3)
    """
    counts = {}
    for side, table in [("record", record_table), ("simulation", simulated_table)]:
        in_scope = table["arrived_at"].notna() & table["unit_type"].isin(FIRE_BASED_UNIT_TYPES) & (table["unit_agency"] != UNKNOWN_AGENCY)
        crossing = in_scope & ((table["unit_agency"] == GFR_LABEL) != (table["jurisdiction"] == GFR_LABEL))
        counts[f"responses_{side}"] = table[crossing].groupby([table["unit_class"].astype(object), table["protocol"].astype(object)]).size()
    by_protocol = pd.DataFrame(counts).fillna(0).astype(int).rename_axis(["unit_class", "protocol"]).reset_index()
    by_protocol["difference"] = by_protocol["responses_simulation"] - by_protocol["responses_record"]
    by_protocol = by_protocol.sort_values("difference", ascending=False, key=abs).reset_index(drop=True)
    if verbose:
        print(f"--- cross-boundary responses by class and call type, whole year (largest differences)\n{by_protocol.head(10).to_string(index=False)}\n")
    return by_protocol


# ----------------------------------------------------------------------------------------------------------------------
# Generated requests: the request against the record, who was sent, and calls reached
# ----------------------------------------------------------------------------------------------------------------------

def compare_requests(requests, record_table, pools_of_unit, verbose=VERBOSE):
    """Compare each generated request with the recorded initial assignment of its call, pool by pool.

    The generated request is the rule's fire-based slots: the slots that a unit at the scene filled and the generated
    slots, less the slots dropped because no unit of their pool was in service at dispatch (ambulance slots follow the
    record and are left out). The recorded initial assignment is the call's record runs of FIRE_BASED_CLASSES
    dispatched within INITIAL_ASSIGNMENT_WINDOW_S of its first dispatch. A recorded unit fills a slot when it belongs
    to the slot's pool. With S slots, U recorded units and M the largest number of slots filled at once (each unit one
    slot): "equal" when M = S = U; "asks for more" when M = U < S (the rule asks for units the record did not send);
    "asks for fewer" when M = S < U; "different" otherwise (some of each).

    Input
        requests      : the per-call table of the generated scenario (scenario["requests"], with requested_pools and
                        pools_dropped lists)
        record_table  : the record (DataFrame)
        pools_of_unit : the pools of each unit (dict from environment.pools_of_units)
        verbose       : whether to print the summary (bool)
    Output
        Two tables. per_call (DataFrame, one row per generated call): incident_id, side, problem_text, period,
        requested (pools joined by " + "), recorded (recorded unit ids joined), n_requested (S), n_recorded (U),
        n_matched (M), comparison. summary (DataFrame, one row per period, side and problem text, "all texts" or a text
        with at least MIN_CALLS_PER_TEXT calls in the period): calls, share_equal, share_more, share_fewer,
        share_different.
    Example
        per_call, summary = compare_requests(scenario["requests"], dispatches, pools_of_units(service))
        summary.query("problem_text == 'all texts'")
    """
    initial = initial_assignment_mask(record_table) & record_table["unit_class"].isin(FIRE_BASED_CLASSES)
    recorded_units = record_table.loc[initial & record_table["incident_id"].isin(requests["incident_id"])].groupby("incident_id")["unit_id"].agg(list)
    rows = []
    for call in requests.itertuples():
        requested = list(call.requested_pools)
        for pool in call.pools_dropped:
            requested.remove(pool)
        units = [unit_id for unit_id in recorded_units.get(call.incident_id, []) if pd.notna(unit_id)]
        matched = matched_slot_count([set(pools_of_unit.get(unit_id, [])) for unit_id in units], requested)
        comparison = ("equal" if matched == len(requested) == len(units) else "asks for more" if matched == len(units) < len(requested)
                      else "asks for fewer" if matched == len(requested) < len(units) else "different")
        rows.append({"incident_id": call.incident_id, "side": call.side, "problem_text": call.problem_text, "period": call.period,
                     "requested": " + ".join(requested), "recorded": " + ".join(units), "n_requested": len(requested),
                     "n_recorded": len(units), "n_matched": matched, "comparison": comparison})
    per_call = pd.DataFrame(rows)
    pieces = []
    for keys, part in per_call.groupby(["period", "side"]):
        groups = [("all texts", part)] + [(text, by_text) for text, by_text in part.groupby("problem_text") if len(by_text) >= MIN_CALLS_PER_TEXT]
        for text, selected in groups:
            shares = selected["comparison"].value_counts(normalize=True)
            pieces.append({"period": keys[0], "side": keys[1], "problem_text": text, "calls": len(selected),
                           **{f"share_{label}": shares.get(name, 0.0) for label, name in REQUEST_COMPARISON_LABELS.items()}})
    summary = pd.DataFrame(pieces)
    if verbose:
        show_table("generated request against the recorded initial assignment, per call", per_call, verbose)
        print(f"--- generated request against the recorded initial assignment\n{summary.round(3).to_string(index=False)}\n")
    return per_call, summary


def compare_request_counts(requests, record_table, verbose=VERBOSE):
    """Compare, for the structure fires outside GFR, the generated request with the recorded initial assignment class by
    class: whether the suppression counts are equal, and the mean generated minus recorded units per class.

    Equality of the whole assignment is too strict to read outside GFR, where the county
    sends changing mixes. The generated request is the rule's fire-based slots less those dropped for want of a unit in
    service, each pool counted in the class of its units (engine, aerial and all-purpose slots as suppression units);
    the recorded side is the fire's record runs of FIRE_BASED_CLASSES dispatched within INITIAL_ASSIGNMENT_WINDOW_S.

    Input
        requests     : the per-call table of the generated scenario (scenario["requests"])
        record_table : the record (DataFrame)
        verbose      : whether to print the table (bool)
    Output
        One row per period (DataFrame): fires, share_suppression_equal (generated suppression count equals the
        recorded one), and mean_difference_<class> (generated minus recorded units, per fire) for each fire-based class.
    Example
        compare_request_counts(scenario["requests"], dispatches).round(2)
    """
    fires = requests[(requests["side"] == "outside GFR") & requests["problem_text"].isin(STRUCTURE_FIRE_TEXTS)]
    initial = initial_assignment_mask(record_table) & record_table["unit_class"].isin(FIRE_BASED_CLASSES)
    recorded = (record_table[initial & record_table["incident_id"].isin(fires["incident_id"])]
                .groupby(["incident_id", "unit_class"]).size().unstack(fill_value=0).reindex(columns=FIRE_BASED_CLASSES, fill_value=0))
    rows = []
    for call in fires.itertuples():
        requested = list(call.requested_pools)
        for pool in call.pools_dropped:
            requested.remove(pool)
        generated = pd.Series([POOL_CLASS[pool] for pool in requested], dtype=object).value_counts().reindex(FIRE_BASED_CLASSES, fill_value=0)
        rows.append({"incident_id": call.incident_id, "period": call.period,
                     **{f"difference_{name}": int(generated[name] - recorded.reindex([call.incident_id]).fillna(0).iloc[0][name])
                        for name in FIRE_BASED_CLASSES}})
    per_fire = pd.DataFrame(rows)
    table = per_fire.groupby("period").agg(fires=("incident_id", "size"),
                                           share_suppression_equal=(f"difference_{SUPPRESSION_CLASS}", lambda d: (d == 0).mean()),
                                           **{f"mean_difference_{name}": (f"difference_{name}", "mean") for name in FIRE_BASED_CLASSES})
    table = table.reset_index()
    if verbose:
        print(f"--- structure fires outside GFR: generated against recorded initial assignment, by class\n{table.round(3).to_string(index=False)}\n")
    return table


def share_of_record_units_sent(record_table, simulated_table, requests, verbose=VERBOSE):
    """For the calls with a generated request, give the share of the record's arriving fire-based units that the
    simulation also sent to the same call.

    The runs of a generated call no longer map one to one, so the comparison is by unit: a recorded unit of
    FIRE_BASED_CLASSES that arrived at the call (any run, initial or added later) counts once per call, and it is "also
    sent" when the simulation sent that unit to that call (any run, arrived or released).

    Input
        record_table    : the record (DataFrame)
        simulated_table : the simulated dispatch table (DataFrame with incident_id and unit_id)
        requests        : the per-call table of the generated scenario (DataFrame with incident_id, side, period)
        verbose         : whether to print the table (bool)
    Output
        One row per period and side (plus "both sides") (DataFrame): period, side, calls, record_units (the denominator:
        call-unit pairs that arrived in the record), also_sent (the numerator), share.
    Example
        share_of_record_units_sent(dispatches, simulated_table, scenario["requests"]).query("side == 'both sides'")
    """
    calls = requests.set_index("incident_id")[["side", "period"]]
    arrived = record_table[record_table["incident_id"].isin(calls.index) & record_table["unit_class"].isin(FIRE_BASED_CLASSES)
                           & record_table["arrived_at"].notna()]
    record_pairs = arrived[["incident_id", "unit_id"]].astype(object).drop_duplicates().join(calls, on="incident_id")
    sent = simulated_table[simulated_table["incident_id"].isin(calls.index) & simulated_table["unit_id"].notna()]
    sent_pairs = set(zip(sent["incident_id"].astype(object), sent["unit_id"].astype(object)))
    record_pairs["also_sent"] = [pair in sent_pairs for pair in zip(record_pairs["incident_id"], record_pairs["unit_id"])]
    rows = []
    for period in ["fitting months", "check months"]:
        for side in ["GFR", "outside GFR", "both sides"]:
            part = record_pairs[(record_pairs["period"] == period) & ((record_pairs["side"] == side) | (side == "both sides"))]
            rows.append({"period": period, "side": side, "calls": int(part["incident_id"].nunique()), "record_units": len(part),
                         "also_sent": int(part["also_sent"].sum()), "share": part["also_sent"].mean() if len(part) else np.nan})
    table = pd.DataFrame(rows)
    if verbose:
        print(f"--- calls with a generated request: share of the record's arriving fire-based units also sent\n{table.round(3).to_string(index=False)}\n")
    return table


def calls_reached(curves, verbose=VERBOSE):
    """Count, for the curves of REACHED_CURVES, the calls reached within the last minute of the curve grid (20 minutes),
    in the record and in the simulation.

    A replay that reaches calls the record never reached raises the curve's plateau; the count also gives the structure
    fires that get a third suppression unit.

    Input
        curves  : the long curve table from compare_response_curves (DataFrame)
        verbose : whether to print the table (bool)
    Output
        One row per curve, series and period (DataFrame): curve, series, period, n_calls (the denominator),
        reached_record, reached_simulation (calls reached within the grid's last minute).
    Example
        calls_reached(curves).query("series == 'inside city'")
    """
    rows = []
    for curve, series in REACHED_CURVES:
        for period in ["fitting months", "check months"]:
            last = curves[(curves["curve"] == curve) & (curves["series"] == series) & (curves["period"] == period)
                          & np.isclose(curves["minute"], RESPONSE_GRID_MINUTES[-1])].iloc[0]
            rows.append({"curve": curve, "series": series, "period": period, "n_calls": int(last["n_calls"]),
                         "reached_record": int(last["n_reached_record"]), "reached_simulation": int(last["n_reached_simulation"])})
    table = pd.DataFrame(rows)
    if verbose:
        print(f"--- calls reached within {RESPONSE_GRID_MINUTES[-1]:.0f} minutes, record and simulation\n{table.to_string(index=False)}\n")
    return table


def request_rule_agreement(incident_classes, inferred_requirements, verbose=VERBOSE):
    """Measure how far one fixed row per problem text would carry: how often a call's recorded suppression count equals
    the typical count of its text and side, and how many suppression runs the fixed row would send against the record.

    The evidence before the scenario step on whether a fixed row per text could also stand for the calls that still
    take their recorded request (medical and other calls). The fixed row of a text and side is the unit-table row read
    from the records (inferred_requirements: the typical suppression total of the fitting months, for texts with at
    least 20 fitting-month calls on that side). Counts are all units sent to the call (engines + aerial units). A call
    is in a text that has a row when its text and side have such a row; the shares, runs and ratio are over those calls.

    Input
        incident_classes      : one row per incident from the unit-table build's count_units_by_class (DataFrame with incident_id,
                                problem_text, protocol ("E26"), outside_gfr (bool), period ("inference" or "check"),
                                n_suppression_total (int units sent))
        inferred_requirements : the unit-table rows read from the records (DataFrame with problem_text, scope ("GFR",
                                "outside GFR", ...), n_incidents (fitting-month calls) and typical_suppression_total)
        verbose               : whether to print both tables (bool)
    Output
        Two tables. by_kind (DataFrame, one row per period, side and call kind): period ("fitting months", "check
        months"), side ("GFR", "outside GFR"), call_kind ("fire code (F..)", "medical code (E..)", "other"), calls,
        calls_with_row, share_equal (recorded suppression count equals the typical count), recorded_runs (suppression
        runs in the record), fixed_row_runs (typical count x calls), fixed_to_recorded (their ratio, e.g. 1.16 = 16% more).
        by_text (DataFrame, one row per period, side and text with at least MIN_FITTING_CALLS_PER_TEXT_SHOWN
        fitting-month calls): period, side, problem_text, call_kind, fitting_calls, typical_suppression, calls,
        mean_recorded_suppression, share_equal.
    Example
        by_kind, by_text = request_rule_agreement(incident_classes, inferred_requirements)
        by_kind.query("period == 'fitting months' and call_kind == 'medical code (E..)'")[["side", "share_equal"]]
    """
    calls = incident_classes[incident_classes["period"].isin(list(W1_PERIOD_LABELS))].copy()
    calls["period"] = calls["period"].map(W1_PERIOD_LABELS)
    calls["side"] = np.where(calls["outside_gfr"].astype(bool), W1_SIDE_SCOPES[1], W1_SIDE_SCOPES[0])
    calls["call_kind"] = calls["protocol"].astype("string").str[0].map(CALL_KIND_BY_LETTER).fillna(OTHER_CALL_KIND)
    rows = (inferred_requirements[inferred_requirements["scope"].isin(W1_SIDE_SCOPES)]
            .rename(columns={"scope": "side", "n_incidents": "fitting_calls", "typical_suppression_total": "typical_suppression"})
            [["problem_text", "side", "fitting_calls", "typical_suppression"]])
    calls = calls.merge(rows, on=["problem_text", "side"], how="left")
    calls["has_row"] = calls["typical_suppression"].notna()
    calls["equal"] = calls["n_suppression_total"] == calls["typical_suppression"]
    with_row = calls[calls["has_row"]]
    keys = ["period", "side", "call_kind"]
    by_kind = calls.groupby(keys).agg(calls=("incident_id", "size"), calls_with_row=("has_row", "sum")).join(
        with_row.groupby(keys).agg(share_equal=("equal", "mean"), recorded_runs=("n_suppression_total", "sum"),
                                   fixed_row_runs=("typical_suppression", "sum"))).reset_index()
    by_kind["fixed_to_recorded"] = by_kind["fixed_row_runs"] / by_kind["recorded_runs"]
    order = {name: position for position, name in enumerate([*W1_PERIOD_LABELS.values(), *W1_SIDE_SCOPES, *CALL_KIND_BY_LETTER.values(), OTHER_CALL_KIND])}
    by_kind = by_kind.sort_values(keys, key=lambda column: column.map(order)).reset_index(drop=True)
    shown = with_row[with_row["fitting_calls"] >= MIN_FITTING_CALLS_PER_TEXT_SHOWN]
    by_text = (shown.groupby(["period", "side", "problem_text"])
               .agg(call_kind=("call_kind", "first"), fitting_calls=("fitting_calls", "first"), typical_suppression=("typical_suppression", "first"),
                    calls=("incident_id", "size"), mean_recorded_suppression=("n_suppression_total", "mean"), share_equal=("equal", "mean"))
               .reset_index())
    by_text = by_text.sort_values(["period", "side", "fitting_calls"], key=lambda column: column.map(order) if column.name != "fitting_calls" else -column)
    by_text = by_text.reset_index(drop=True)
    if verbose:
        print(f"--- one fixed row per text and side: recorded suppression count against the typical count\n{by_kind.round(3).to_string(index=False)}\n")
        show_table(f"per text (at least {MIN_FITTING_CALLS_PER_TEXT_SHOWN} fitting-month calls on its side)", by_text.round(3), verbose)
    return by_kind, by_text


# ----------------------------------------------------------------------------------------------------------------------
# One summary table
# ----------------------------------------------------------------------------------------------------------------------

def summarize_comparisons(tables):
    """Collect the headline numbers of every step-3 comparison into one long table, one row per comparison and period.

    The calibration writes it as summary. For error statistics (curve
    RMSE, commitment RMSE, same-unit share) the value sits in the simulation column and the record column is empty;
    for paired statistics (medians, counts) both columns are filled.

    Input
        tables : the step-3 tables (dict of DataFrames with the keys curve_errors, assembly_summary, commitment_rmse,
                 same_unit, cross_boundary and committed_by_hour, as compare_with_record returns them)
    Output
        One row per comparison, series, period and statistic (DataFrame): comparison ("first unit on scene"), series
        ("all calls"), period, statistic ("curve RMSE", "median minutes", ...), record, simulation.
    Example
        summarize_comparisons(tables).query("series == 'all calls' and statistic == 'curve RMSE'")
    """
    rows = []
    for row in tables["curve_errors"].itertuples():
        rows += [(row.curve, row.series, row.period, "curve RMSE", np.nan, row.rmse),
                 (row.curve, row.series, row.period, "calls", row.n_calls, row.n_calls),
                 (row.curve, row.series, row.period, "median minutes", row.median_min_record, row.median_min_simulation),
                 (row.curve, row.series, row.period, "P90 minutes", row.p90_min_record, row.p90_min_simulation)]
    for row in tables["assembly_summary"].itertuples():
        series = f"line {row.line}, {row.jurisdiction_group}"
        rows += [("all units in place", series, row.period, "fires", row.n_fires, row.n_fires),
                 ("all units in place", series, row.period, "fires filled", row.n_with_value_record, row.n_with_value_simulation),
                 ("all units in place", series, row.period, "median minutes", row.median_min_record, row.median_min_simulation),
                 ("all units in place", series, row.period, "P90 minutes", row.p90_min_record, row.p90_min_simulation),
                 ("all units in place", series, row.period, "curve RMSE", np.nan, row.rmse)]
    for row in tables["commitment_rmse"].itertuples():
        rows += [("share of time committed", row.unit_class, row.period, "RMSE (percentage points)", np.nan, row.rmse_points),
                 ("share of time committed", row.unit_class, row.period, "mean percent", row.mean_percent_record, row.mean_percent_simulation)]
    for row in tables["same_unit"].itertuples():
        rows.append(("same unit as the record", row.unit_class, row.period, "share of runs", np.nan, row.same_unit_share))
    for row in tables["cross_boundary"].itertuples():
        rows.append(("cross-boundary responses, fire-based units", row.direction, row.period, "responses", row.responses_record,
                     row.responses_simulation))
    hourly = tables["committed_by_hour"].groupby(["period", "scope"], sort=False)[["mean_record", "mean_simulation", "p95_record", "p95_simulation"]].mean()
    for (period, scope), row in hourly.iterrows():
        rows += [("units committed at once (average over hours)", scope, period, "mean", row["mean_record"], row["mean_simulation"]),
                 ("units committed at once (average over hours)", scope, period, "P95", row["p95_record"], row["p95_simulation"])]
    return pd.DataFrame(rows, columns=["comparison", "series", "period", "statistic", "record", "simulation"])


def describe_kept_runs(record_table, at_scene, ambulance, verbose=VERBOSE):
    """Count the runs and calls that keep their recorded unit and times, by reason and class.

    Units already at the scene keep their runs, and transport ambulances follow the record. The calibration writes the
    table among the fitted inputs.

    Input
        record_table : the record (DataFrame with incident_id and unit_class)
        at_scene     : runs already at the scene on dispatch (Series of bool)
        ambulance    : runs kept because they are transport-ambulance runs (Series of bool)
        verbose      : whether to print the table (bool)
    Output
        One row per reason and class plus "all classes" (DataFrame): reason, unit_class, runs, calls (incidents with at
        least one such run), share_of_runs (of the class's runs).
    Example
        describe_kept_runs(dispatches, dispatches["at_scene_on_dispatch"], ambulance).query("unit_class == 'all classes'")
    """
    rows = []
    for reason, flags in [("already at the scene (rule 4)", at_scene), ("transport ambulance (rule 6)", ambulance & ~at_scene),
                          ("either", at_scene | ambulance)]:
        for unit_class, selected in [("all classes", pd.Series(True, index=record_table.index))] + [
                (name, record_table["unit_class"] == name) for name in UNIT_CLASSES]:
            kept = flags & selected
            rows.append({"reason": reason, "unit_class": unit_class, "runs": int(kept.sum()),
                         "calls": int(record_table.loc[kept, "incident_id"].nunique()),
                         "share_of_runs": kept.sum() / max(int(selected.sum()), 1)})
    table = pd.DataFrame(rows)
    if verbose:
        print(f"--- runs that keep their recorded unit and times\n{table[table['runs'] > 0].round(3).to_string(index=False)}\n")
    return table


