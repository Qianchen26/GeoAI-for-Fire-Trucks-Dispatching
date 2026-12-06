"""Link synthetic calls to the calibrated dispatch simulator, and test what the simulator predicts when a unit is busy or
a station is added.

Run from research_v3/code with: python -m simulator.simulator_link

Three parts share the calibrated simulator (the world fitted with the settings of simulator.run_calibration.fit_inputs,
the scenario of the departments' rules from build_generated_scenario, replayed under the closest-unit rule):
1. A scenario built from synthetic calls. A synthetic call is a recorded call (its template) moved to a new time and
   place: it copies the template's requested units (as the calibration generates them), turnouts, on-scene times,
   fates, travel quantiles, priority and problem text; only the call time and location change, and the travel from
   every unit to the new location is computed on the road network with the fitted travel models.
   build_synthetic_scenario makes the scenario, run_synthetic replays it and computes the calibration's measures.
   Three tests: identity (the record as its own synthetic table), the cost of the default rule for synthetic
   scenarios, and moved calls (one week shifted by 7 days; 200 calls moved to another call's location).
2. Test V5a: when the closest suppression unit is busy, does the replay reproduce the extra delay the record shows?
3. Test V5b: GFR Station 9. The city's open record of GFR responses (2011 to 2023) before and after the station,
   against the replay of fiscal year 2025 with and without the units based at Station 9.
Outputs go to research_v3/data/scenarios_v4/simulator_link/ (see OUTPUT_DIR, OUTPUT_FILES). Nothing else in the simulator
package is changed.
"""
import functools
import zlib

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd

from simulator import environment, measures, run_calibration
from simulator.environment import (AMBULANCE_POOLS, CITY_LIMITS_GPKG, DATA_DIR, DAY_ZERO, FITTING_MONTHS_END, GENERATED_GROUP,
                                   GFR_LABEL, OFF_MATRIX_CLASSES, PROJECT_ROOT, SECONDS_PER_DAY, SNAP_WARN_M, STRUCTURE_FIRE_TEXTS,
                                   SUPPRESSION_CLASS, TIME_COLUMNS, VERBOSE, YEAR_END, show_table)

# ----------------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------------
# --- Locations
OUTPUT_DIR = DATA_DIR / "scenarios_v4" / "simulator_link"                                                     # [DESIGN] every table of this module
CITY_RESPONSES_PARQUET = PROJECT_ROOT / "data" / "raw" / "growth" / "gainesville_fire_rescue_responses.parquet"  # [SOURCE] city open data s7de-wj39: one row per GFR incident, one unit, Oct 2011 - Apr 2023
GFR_STATIONS_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "gfr_stations_2022.gpkg"  # [SOURCE] GFR station layer 2022; Station 9 at 4213 SW 30th Ave

# --- Part 1: synthetic calls
SYNTHETIC_CALL_COLUMNS = ["call_id", "template_incident_id", "call_time", "longitude", "latitude", "scene_time_factor"]  # [DESIGN] the input contract, one row per synthetic call
OTHER_SIDE_LABEL = "ACFR"                                                               # [SOURCE] jurisdiction value of the record outside GFR
SHIFT_WEEK_START = pd.Timestamp("2025-06-02")                                           # [DESIGN] test 3a: the calls of the week starting this Monday (check months) are shifted
SHIFT_DAYS = 7                                                                          # [DESIGN] test 3a: by exactly this many days
MOVED_CALLS = 200                                                                       # [DESIGN] test 3b: calls moved to the location of another call of the same side
MOVE_SEED = 20251124                                                                    # [DESIGN] seed of the draw of test 3b
EXAMPLE_MOVE_DAYS = 1                                                                   # [DESIGN] the notebook's three example calls are moved by this many days ...
EXAMPLE_SEED = 20251125                                                                 # [DESIGN] ... and to the location of another call of the same side drawn with this seed
EXAMPLE_PERIOD_START = FITTING_MONTHS_END                                               # [DESIGN] the example calls are the first matching calls of the check months
EXAMPLE_UNITS_SHOWN = 5                                                                 # [DESIGN] closest units shown for an example call, before and after its move
NO_UNIT_REASON = "no unit of the pool in service and allowed at the moved dispatch time"  # [DESIGN] reason of a template run dropped because no unit may go (scenario_runs counts these per run)

# --- Part 1: the roster on synthetic days
ON_VIEW_PRIORITY = "on view (unit at the scene)"                                        # [DESIGN] priority group of an on-view arrival: closest free unit by the all-priority travel model, travel spread effectively zero
ON_VIEW_TRAVEL_RATIO = 1e-9                                                              # [DESIGN] the on-view spread's only ratio: effectively zero travel, strictly positive so the simulator's share-of-the-way divisions stay defined
SYNTHETIC_ROSTER_MIN_FIRST_DUE_DAYS = 20                                                # [DESIGN] research lead: fewer first-due days than this and availability falls back to the roster's day share
SYNTHETIC_ROSTER_KEPT_AS_RECORDED = {"SQ296": "likely a relabel of SQ29: its fallback day share comes from 6 days in an 8-day span"}  # [DESIGN] research lead, 25 Nov 2026: these vehicles keep the record's roster on synthetic days
SYNTHETIC_ROSTER_SEED = 20251204                                                        # [DESIGN] research lead: one draw per vehicle and calendar day, the same for every scenario
ROSTER_PERIODS = {"fitting months": (DAY_ZERO, FITTING_MONTHS_END), "check months": (FITTING_MONTHS_END, YEAR_END)}  # [SOURCE] the periods of environment.build_service_rules

# --- Part 2: V5a, the closest unit busy
CLOSEST_RULES = {"as specified": "the in-service suppression unit with the least modelled travel from home",
                 "agency line": "the same, among the units the agency line allows for the call"}  # [DESIGN] the rule of the design, and the simulator's eligibility as the alternative
BOOTSTRAP_RESAMPLES = 1000                                                              # [DESIGN] resamples of the bootstrap intervals over calls
BOOTSTRAP_SEED = 20251126                                                               # [DESIGN] seed of the bootstrap (record's busy flag, times relative to distance-only)
BOOTSTRAP_SEED_UNADJUSTED = 20251127                                                    # [DESIGN] seed of the same comparison on the times themselves (no distance-only adjustment)
BOOTSTRAP_SEED_REPLAY_FLAG = 20251128                                                   # [DESIGN] seed of the replay's comparison with strata by the replay's own busy flag
CONFIDENCE_LEVEL = 0.95                                                                 # [DESIGN] two-sided interval
MIN_CALLS_PER_STRATUM = 10                                                              # [DESIGN] a stratum with fewer calls is reported without intervals
FIRE_PROTOCOL_LETTER = "F"                                                              # [SOURCE] fire-type calls: MPDS protocol starting with F
V5A_PERIODS = ["check months", "whole year"]                                            # [DESIGN] periods reported

# --- Part 3: V5b, GFR Station 9
STATION9_NUMBER = 9                                                                     # [SOURCE] GFR Station 9
STATION9_HOME = "GFR_09"                                                                # [SOURCE] home_station of the units based at Station 9 (units table)
AREA_RADII_KM = [2.0, 3.0, 4.0]                                                         # [DESIGN] straight-line radius of the area around Station 9; 3 km is the headline
HEADLINE_RADIUS_KM = 3.0                                                                # [DESIGN] the radius of the comparison
CITY_PERIODS = {"before": ("2012-01-01", "2014-06-01"), "squad only": ("2014-06-01", "2017-11-01"),
                "after": ("2018-06-01", "2023-05-01")}                                  # [DESIGN] January 2012 - May 2014, June 2014 - October 2017, June 2018 - April 2023 (end exclusive)
PLACEHOLDER_MONTHS = ("2014-07-01", "2014-12-01")                                       # [SOURCE] every incident of July - November 2014 sits on one point (checked in check_placeholder_months); left out
STATION_LABEL_PATTERN = r"^(?:E|Q|SQ|L|TW|TR)(\d+)$"                                    # [DESIGN] engine, quint, squad, ladder, tower and truck labels carry their station number
SQUAD_AT_STATION9 = ("SQ2", "2014-06-01", "2017-12-01")                                 # [PLACEHOLDER] assumption: SQ2 of June 2014 - November 2017 worked from the Station 9 site
CITY_PROBLEM_GROUPS = ["all", "EMS", "FIRE"]                                            # [DESIGN] all incidents, and the two coarse types asked for
MONTHS_PER_YEAR = 12                                                                    # [STANDARD]
SIMULATED_CALL_GROUPS = {"all calls": None, "GFR jurisdiction": GFR_LABEL}              # [DESIGN] the city record lists GFR units only, so the GFR calls are the closer match
STATION9_VARIANTS = {"two companies": "E9 and the Q9/L9 vehicle (fiscal year 2025 as recorded)",
                     "one company": "the Q9/L9 vehicle only, as Station 9 mostly ran in 2018 to 2023"}  # [DESIGN] each compared with no Station 9 unit
ONE_COMPANY_REMOVED_TYPES = ["E"]                                                       # [DESIGN] the one-company variant removes the Station 9 engine (E9)

OUTPUT_FILES = {                                                                        # [DESIGN] file -> what one row is
    "simulator_link_checks.csv": "one check of part 1 (test, check, value, reference)",
    "synthetic_roster.csv": "one rarely seen vehicle: its pools, crew group, days seen, first-due days, availability, rule, share of days in service on synthetic days",
    "v5_busy_unit.csv": "one statistic of test V5a (closest rule, call group, period, stratum, metric)",
    "v5_station9_record.csv": "one statistic of the city record around Station 9 (radius, period, problem group, metric, station)",
    "v5_station9_simulation.csv": "one statistic of a Station 9 variant against no Station 9 unit (variant, radius, call group, metric)",
    "v5_station9_comparison.csv": "one quantity of the record-against-simulation comparison at the headline radius (both variants)",
    "simulator_validation.csv": "one headline number of tests V5a and V5b",
    "simulator_link_files.csv": "one output file of this module",
}


# ----------------------------------------------------------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------------------------------------------------------

def write_output(table, name, verbose=VERBOSE):
    """Write one table as CSV into OUTPUT_DIR and show its shape and first rows.

    Every part writes its tables through it.

    Input
        table   : the table (DataFrame)
        name    : the file name with extension (str), e.g. "v5_busy_unit.csv"
        verbose : whether to print (bool)
    Output
        None. The file OUTPUT_DIR / name is written.
    Example
        write_output(checks, "simulator_link_checks.csv")
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / name, index=False)
    show_table(f"wrote {name}", table, verbose)


def city_limits_polygon():
    """The 2026 Gainesville city limits as one shapely polygon in WGS84 (the polygon of load_unit_record), read again
    whenever the file changes: the polygon in memory is keyed by the file's path, size and modification time.

    in_city_limits uses it.

    Input
        none
    Output
        The city limits (shapely MultiPolygon, degrees).
    Example
        city_limits_polygon().bounds -> about (-82.42, 29.59, -82.22, 29.76)
    """
    status = CITY_LIMITS_GPKG.stat()
    return read_city_limits(str(CITY_LIMITS_GPKG), status.st_size, status.st_mtime_ns)


@functools.lru_cache(maxsize=1)
def read_city_limits(path, size_bytes, modified_ns):
    """Read a city-limits file as one polygon in WGS84; city_limits_polygon calls it with the file's size and
    modification time, so a changed file is a new key and is read again.

    Input
        path        : the GeoPackage (str)
        size_bytes  : its size (int), part of the key only
        modified_ns : its modification time in nanoseconds (int), part of the key only
    Output
        The polygon (shapely MultiPolygon, degrees).
    Example
        read_city_limits(str(CITY_LIMITS_GPKG), 118784, 1764000000000000000).is_valid -> True
    """
    return gpd.read_file(path).to_crs("EPSG:4326").union_all()


def in_city_limits(longitude, latitude):
    """Tell whether points lie inside the 2026 Gainesville city limits, exactly as load_unit_record marks the record.

    build_synthetic_scenario sets in_gainesville_city_limits of a moved call with it (the travel spread is fitted per
    area), and side_of_locations reads the side from it.

    Input
        longitude, latitude : coordinates in degrees (arrays of equal length), e.g. [-82.3249], [29.6468]
    Output
        One flag per point (array of bool).
    Example
        in_city_limits(np.array([-82.3249]), np.array([29.6468])) -> array([ True])     # GFR Station 1
    """
    points = gpd.GeoSeries(gpd.points_from_xy(np.asarray(longitude, dtype=float), np.asarray(latitude, dtype=float)), crs="EPSG:4326")
    return points.within(city_limits_polygon()).to_numpy()


def side_of_locations(longitude, latitude):
    """Give the side of the GFR line of each point, as the record's jurisdiction would label it: "GFR" or "ACFR".

    The record's side is CAD's Jurisdiction field. Its 123 map areas each carry one jurisdiction, and the 2026 city limits
    reproduce it on 54,899 of the 55,024 located calls of fiscal year 2025 (check_side_rule), so the side of a new
    location is read from the city limits. build_synthetic_scenario counts the calls whose new side differs from their
    template's; a scenario generator should pick templates with this function.

    Input
        longitude, latitude : coordinates in degrees (arrays of equal length)
    Output
        The side of each point (array of str): "GFR" inside the city limits, "ACFR" outside.
    Example
        side_of_locations(np.array([-82.3249, -82.60]), np.array([29.6468, 29.65])) -> array(['GFR', 'ACFR'])
    """
    return np.where(in_city_limits(longitude, latitude), GFR_LABEL, OTHER_SIDE_LABEL)


def check_side_rule(world, verbose=VERBOSE):
    """Compare side_of_locations with the record's jurisdiction on every located call of fiscal year 2025.

    The notebook shows it before Part 1; the agreement is one row of simulator_link_checks.

    Input
        world   : the world from load_calibrated
        verbose : whether to print the cross table (bool)
    Output
        The cross table (DataFrame): rows the record's jurisdiction, columns the side of the location, counts of calls.
    Example
        check_side_rule(world).loc["GFR", "GFR"] -> 30991
    """
    calls = world["dispatches"].drop_duplicates("incident_id").dropna(subset=["incident_lon"])
    table = pd.crosstab(calls["jurisdiction"].astype(str).rename("record jurisdiction"),
                        pd.Series(side_of_locations(calls["incident_lon"], calls["incident_lat"]), index=calls.index, name="side of location"))
    if verbose:
        agree = sum(table.at[side, side] for side in table.index if side in table.columns)
        print(f"--- side of the location (2026 city limits) against the record's jurisdiction: {agree:,} of {int(table.to_numpy().sum()):,} "
              f"calls agree\n{table.to_string()}\n")
    return table


def load_calibrated(verbose=VERBOSE):
    """Fit the calibrated world and build the calibration's scenario of the departments' rules (the templates).

    The same two steps as run_calibration: build_world with the settings of fit_inputs (called directly, because
    fit_inputs also rewrites the calibration's fit_* tables), then build_generated_scenario with replay_year's inputs;
    together they take about 30 s. check_identity confirms that the replay reproduces the published calibration curve
    errors, so the settings cannot drift apart unnoticed. Every part of this module starts from them.

    Input
        verbose : whether the simulator prints its fitted inputs (bool); this module's own prints follow it too
    Output
        Two objects: the world (dict from build_world), and the templates (dict, the scenario of the departments' rules
        from build_generated_scenario: runs, dispatches, travel, call_nodes, fates, keep_recorded, kept_by_rule,
        generated, aid_runs, ... over 105,304 runs of 55,038 calls).
    Example
        world, templates = load_calibrated(verbose=False); len(templates["runs"]) -> 105304
    """
    dispatches, units = environment.load_unit_record(verbose=False)
    world = environment.build_world(dispatches, units, FITTING_MONTHS_END, environment.AID_RULE_TEXT_SHARE, roster_from_record=True,
                                    travel_by_priority=True, keep_at_scene=True, keep_ambulances=True, crew_groups=True,
                                    class_travel_minimums=environment.TRAVEL_GROUP_MIN_RUNS_BY_CLASS, keep_off_matrix=True, verbose=False)
    requirement_tables = {name: pd.read_csv(DATA_DIR / f"{name}.csv") for name in run_calibration.REQUIREMENT_TABLES}
    templates = environment.build_generated_scenario(world, world["record"], requirement_tables, FITTING_MONTHS_END, verbose=False)
    show_table("templates: runs of the calibration's scenario of the departments' rules", templates["runs"], verbose)
    if verbose:
        print(f"templates: {templates['runs']['incident_id'].nunique():,} calls, {len(templates['runs']):,} runs, "
              f"{int(templates['generated'].sum()):,} generated slots, {int(templates['kept_by_rule'].sum()):,} runs kept by rule\n")
    return world, templates


def replay_calibration(world, templates, verbose=VERBOSE):
    """Replay the calibration's scenario once (the reference of every test) and rebuild its dispatch table.

    Input
        world, templates : from load_calibrated
        verbose          : whether to print the replay's first rows (bool)
    Output
        A dict: scenario, replay (DataFrame from simulate, rows like templates["runs"]), report, seconds (from
        run_calibration.replay_scenario), and table (the simulated dispatch table from measures.simulated_dispatch_table).
    Example
        reference = replay_calibration(world, templates); reference["seconds"] -> about 110
    """
    run = run_calibration.replay_scenario(world, templates, verbose)
    table = measures.simulated_dispatch_table(templates["dispatches"], run["replay"], world["units"], verbose=False)
    show_table("calibration replay: simulated dispatch table", table, verbose)
    return {**run, "table": table}


def shift_datetimes(table, delta_s):
    """Move every datetime column of a table by a number of seconds per row (missing times stay missing).

    build_synthetic_scenario moves a template's recorded times to the synthetic call's time with it.

    Input
        table   : a dispatch table (DataFrame)
        delta_s : seconds to add, one value per row (array), e.g. [604800.0, ...]
    Output
        A copy of the table with every datetime column moved (DataFrame).
    Example
        shift_datetimes(rows, np.full(len(rows), 86400.0))["dispatched_at"] -> one day later
    """
    shifted = table.copy()
    step = pd.to_timedelta(np.asarray(delta_s, dtype=float), unit="s")
    for column in shifted.columns:
        if pd.api.types.is_datetime64_any_dtype(shifted[column]):
            shifted[column] = (shifted[column] + step).astype(shifted[column].dtype)
    return shifted


def rows_of_templates(incident_ids, template_ids):
    """List the rows of each template incident, in the order of the synthetic calls.

    build_synthetic_scenario copies the template's rows with it, for the scenario and for the template's record.

    Input
        incident_ids : the incident id of every row of a table (Series), e.g. templates["runs"]["incident_id"]
        template_ids : the template of each synthetic call, in call order (array of str)
    Output
        Two arrays: positions (int, the table positions of every copied row, call after call, each call's rows in the
        table's order) and call_position (int, the position of the synthetic call of each copied row).
    Example
        rows_of_templates(pd.Series(["a", "b", "a"]), np.array(["a", "b"])) -> (array([0, 2, 1]), array([0, 0, 1]))
    """
    rows_of = pd.Series(np.arange(len(incident_ids))).groupby(incident_ids.to_numpy(), sort=False).indices
    pieces = [rows_of[template] for template in template_ids]
    return np.concatenate(pieces), np.repeat(np.arange(len(pieces)), [len(piece) for piece in pieces])


def as_ordinary_requests(runs, rows):
    """Turn runs that kept their recorded times (a unit already at the scene) into ordinary requests of their pool.

    The recorded times of a unit at the scene can run backwards (an arrival before the en-route time). An ordinary
    request keeps its turnout and on-scene time and gets modelled travel, so its times are put in order first: a missing
    en-route time becomes the dispatch (turnout 0), the arrival is at least the en-route time and the clear at least the
    arrival. build_synthetic_scenario uses it for the default rule, remove_units for the units of a removed station.

    Input
        runs : runs in seconds (DataFrame with dispatched_at, enroute_at, arrived_at, cleared_at)
        rows : the rows to convert (boolean array over runs)
    Output
        A copy of runs with those rows' times in order (DataFrame).
    Example
        a run dispatched 0, en route missing, arrived -5, cleared 900 -> 0, 0, 0, 900
    """
    converted = runs.copy()
    part = converted.loc[rows, TIME_COLUMNS]
    part["enroute_at"] = part["enroute_at"].fillna(part["dispatched_at"])
    part["arrived_at"] = part["arrived_at"].where(part["arrived_at"].isna(), np.fmax(part["arrived_at"], part["enroute_at"]))
    part["cleared_at"] = np.fmax(part["cleared_at"], part["arrived_at"])
    converted.loc[rows, TIME_COLUMNS] = part
    return converted


def in_order_arrival(runs):
    """The arrival the simulator uses for a run that keeps its recorded times: at least the en-route time
    (environment.recorded_times_in_order); the arrival as recorded when either time is missing.

    Input
        runs : runs in seconds (DataFrame with enroute_at, arrived_at)
    Output
        The arrival of each run (Series, seconds; NaN without an arrival).
    Example
        en route 60, arrived 30 -> 60
    """
    arrived, enroute = runs["arrived_at"], runs["enroute_at"]
    return arrived.where(enroute.isna() | arrived.isna(), np.fmax(arrived, enroute))


def scale_on_scene(runs, factor):
    """Multiply each run's on-scene time by a factor, measured from the arrival the simulator uses: the arrival becomes
    in_order_arrival and the clear that arrival plus factor x the template's on-scene time (clear minus that arrival).
    Rows with factor 1 are left exactly as they are.

    build_synthetic_scenario applies scene_time_factor with it, to every kind of run.

    Input
        runs   : runs in seconds (DataFrame with dispatched_at, enroute_at, arrived_at, cleared_at)
        factor : one factor per run (array), e.g. 2.0
    Output
        A copy of runs with the scaled rows changed (DataFrame).
    Example
        dispatched 0, en route 60, arrived 30, cleared 900, factor 2 -> arrived 60, cleared 1,740 (60 + 2 x 840)
    """
    scaled = runs.copy()
    arrival = in_order_arrival(runs)
    factor = np.asarray(factor, dtype=float)
    rows = (factor != 1.0) & arrival.notna().to_numpy()
    scaled.loc[rows, "cleared_at"] = (arrival + factor * (runs["cleared_at"] - arrival))[rows]
    scaled.loc[rows, "arrived_at"] = arrival[rows]
    return scaled


def as_on_view_requests(runs, rows, factor):
    """Turn runs of units already at the scene into on-view arrivals: the run starts at its dispatch with turnout 0 and
    arrives at once, then stays the template's on-scene time (clear minus in_order_arrival) times the factor. The
    arrival is at the dispatch of the run (the template's dispatch moved with the call), not at the call's receipt:
    the time from receipt to that dispatch stays in the first arrival. A run without an arrival (released at the
    scene) keeps its release moment. build_synthetic_scenario gives these runs the priority group ON_VIEW_PRIORITY, so
    the closest free unit of the pool is sent with effectively zero travel.

    Input
        runs   : runs in seconds (DataFrame with dispatched_at, enroute_at, arrived_at, cleared_at)
        rows   : the runs to convert (boolean array over runs)
        factor : one scene_time_factor per run (array)
    Output
        A copy of runs with those rows' times set (DataFrame).
    Example
        dispatched 0, en route 60, arrived 30, cleared 900, factor 2 -> 0, 0, 0, 1,680 (2 x 840)
    """
    converted = runs.copy()
    rows = np.asarray(rows, dtype=bool)
    part = converted.loc[rows, TIME_COLUMNS]
    on_scene = part["cleared_at"] - in_order_arrival(part)
    arrived = part["arrived_at"].notna()
    start = part["dispatched_at"]
    part["enroute_at"] = start
    part.loc[arrived, "arrived_at"] = start[arrived]
    part.loc[arrived, "cleared_at"] = (start + np.asarray(factor, dtype=float)[rows] * on_scene)[arrived]
    converted.loc[rows, TIME_COLUMNS] = part
    return converted


def with_on_view(world):
    """The world with the priority group of on-view arrivals: each unit's all-priority travel model (to find the
    closest free unit) and a travel spread whose only ratio is ON_VIEW_TRAVEL_RATIO (effectively zero travel). Every
    other input is unchanged; a world that already has the group is returned as it is.

    Input
        world : a world (from load_calibrated or synthetic_world)
    Output
        The world (dict) with response_models[ON_VIEW_PRIORITY] and travel_spread[(group, ON_VIEW_PRIORITY)].
    Example
        with_on_view(world)["response_models"][ON_VIEW_PRIORITY]["E1"](300.0) -> the E1 travel model at 300 s
    """
    if ON_VIEW_PRIORITY in world["response_models"]:
        return world
    zero_spread = {inside: (np.array([]), [np.array([ON_VIEW_TRAVEL_RATIO])]) for inside in (True, False)}
    return {**world, "response_models": {**world["response_models"], ON_VIEW_PRIORITY: dict(world["drive_home_model_of_unit"])},
            "travel_spread": {**world["travel_spread"], **{(group, ON_VIEW_PRIORITY): zero_spread for group in set(world["travel_group_of_unit"])}}}


# ----------------------------------------------------------------------------------------------------------------------
# Part 1: a scenario built from synthetic calls
# ----------------------------------------------------------------------------------------------------------------------

def validate_calls(calls, templates):
    """Check a synthetic call table against the contract and return it sorted by call time.

    The contract (SYNTHETIC_CALL_COLUMNS): call_id (unique), template_incident_id (an incident of the templates with a
    location), call_time (a timestamp inside fiscal year 2025: the rosters and service windows are by calendar day),
    longitude and latitude (degrees), scene_time_factor (> 0; multiplies the on-scene time of every run of the call).

    Input
        calls     : the synthetic calls (DataFrame with SYNTHETIC_CALL_COLUMNS)
        templates : the calibration's scenario (dict from load_calibrated)
    Output
        The calls sorted by call_time (stable, so equal times keep the input order), with call_s (seconds since
        DAY_ZERO) and delta_s (seconds from the template's call to this one) added (DataFrame).
    Example
        validate_calls(record_calls(world, templates), templates)["delta_s"].abs().max() -> 0.0
    Raises
        ValueError naming the first offending calls, for a missing column, a duplicate call_id, an unknown template,
        a template without a location, a time outside fiscal year 2025, a missing coordinate or a factor not above 0.
    """
    missing = [column for column in SYNTHETIC_CALL_COLUMNS if column not in calls]
    if missing:
        raise ValueError(f"synthetic calls lack the columns {missing}")
    table = calls[SYNTHETIC_CALL_COLUMNS].copy()
    table["call_time"] = pd.to_datetime(table["call_time"])
    runs = templates["runs"]
    first_row = runs.reset_index().groupby("incident_id", sort=False).first()
    located = templates["call_nodes"]["node"].loc[first_row["index"]].notna().set_axis(first_row.index)
    problems = {"duplicate call_id": table["call_id"].duplicated(keep=False),
                "template not an incident of fiscal year 2025": ~table["template_incident_id"].isin(first_row.index),
                "call_time outside fiscal year 2025": (table["call_time"] < DAY_ZERO) | (table["call_time"] >= YEAR_END),
                "missing longitude or latitude": table["longitude"].isna() | table["latitude"].isna(),
                "scene_time_factor not above 0": ~(table["scene_time_factor"] > 0)}
    known = ~problems["template not an incident of fiscal year 2025"]
    problems["template without a location (cannot be used)"] = known & ~table["template_incident_id"].map(located).fillna(True).astype(bool)
    for reason, bad in problems.items():
        if bad.any():
            raise ValueError(f"{int(bad.sum())} synthetic calls: {reason}, e.g. "
                             f"{table.loc[bad, ['call_id', 'template_incident_id']].head(5).to_dict('records')}")
    table = table.sort_values("call_time", kind="stable").reset_index(drop=True)
    table["call_s"] = (table["call_time"] - DAY_ZERO).dt.total_seconds()
    table["delta_s"] = table["call_s"] - table["template_incident_id"].map(first_row["call_received_at"]).to_numpy()
    return table


def record_calls(world, templates, verbose=VERBOSE):
    """Build the synthetic call table of the record itself: every located call of fiscal year 2025 is its own template,
    at its own time and place, scene_time_factor 1.0 (input of the identity test, and the base of the other tests).

    The calls come in the order of their first row in the templates, which is the order in which the calibration starts
    them (calls received in the same second start in this order).

    Input
        world, templates : from load_calibrated
        verbose          : whether to print the table and the calls left out (bool)
    Output
        The synthetic calls (DataFrame with SYNTHETIC_CALL_COLUMNS plus jurisdiction and problem_text of the
        template), one row per located call; call_id equals template_incident_id.
    Example
        record_calls(world, templates).shape -> (55024, 8)
    """
    runs, dispatches = templates["runs"], templates["dispatches"]
    first = runs.reset_index().groupby("incident_id", sort=False).first()["index"]
    located = templates["call_nodes"]["node"].loc[first].notna().to_numpy()
    rows = first[located]
    calls = pd.DataFrame({"call_id": rows.index, "template_incident_id": rows.index,
                          "call_time": dispatches.loc[rows, "call_received_at"].to_numpy(),
                          "longitude": dispatches.loc[rows, "incident_lon"].to_numpy(), "latitude": dispatches.loc[rows, "incident_lat"].to_numpy(),
                          "scene_time_factor": 1.0, "jurisdiction": dispatches.loc[rows, "jurisdiction"].astype(str).to_numpy(),
                          "problem_text": dispatches.loc[rows, "problem_text"].astype(str).to_numpy()})
    show_table("synthetic calls of the record (every located call its own template)", calls, verbose)
    if verbose:
        print(f"calls left out for want of a location: {int((~located).sum())} ({first[~located].index.tolist()}), "
              f"with {int(runs['incident_id'].isin(first[~located].index).sum())} runs\n")
    return calls


def snap_calls(world, calls):
    """Find the road node nearest to each synthetic call's location (the rule of snap_to_network).

    Input
        world : the world (needs graph)
        calls : the validated synthetic calls (DataFrame with longitude, latitude)
    Output
        Two arrays over the calls: node (int, road node id) and snap_m (metres from the location to that node).
    Example
        snap_calls(world, calls.head(1)) -> (array([84918009]), array([12.3]))
    """
    nodes, meters = ox.distance.nearest_nodes(world["graph"], X=calls["longitude"].to_numpy(dtype=float),
                                              Y=calls["latitude"].to_numpy(dtype=float), return_dist=True)
    return np.asarray(nodes, dtype="int64"), np.asarray(meters, dtype=float)


def build_synthetic_scenario(world, templates, calls, keep_recorded_from_template=False, keep_template_units=None, on_view=True, verbose=VERBOSE):
    """Build a scenario that simulate accepts from synthetic calls: each call copies its template's runs and moves them
    to the new time and place.

    What is copied from the template (its rows in the calibration's scenario of the departments' rules): every run,
    with its request pool (generated slots where a documented rule exists, recorded requests otherwise), turnout,
    on-scene time (times scene_time_factor), fate (the recorded groups' fates are recomputed by call_fates from the
    moved times; a generated group's fate is copied with its release moments moved and its on-scene times scaled),
    travel quantile, priority group, problem text, agency-line flags and jurisdiction. What changes: the call time (every
    time of every run moves by the same amount), the location, whether it lies inside the city limits (it picks the
    travel spread's area), and the travel from every unit's home to the new location, computed on the road network
    with the fitted travel models of the run's priority group and the in-service rule at the moved dispatch time.
    The side of the new location is computed (side_of_locations) and the calls whose side differs from the
    template's are counted; their requests and jurisdiction are left as the template's.
    Runs the calibration keeps at their recorded unit and times (units already at the scene, ambulances, community
    health, units of unknown role):
    - keep_recorded_from_template=True: kept exactly as in the calibration (needed for the identity test); the recorded
      unit then works at the moved times, so two copies of calls may claim one recorded unit and the second waits.
    - keep_recorded_from_template=False (default for synthetic scenarios): ambulance, community-health and
      unknown-role runs are dropped (ambulances are not modelled in the scenarios), and a fire-based run that the
      calibration keeps because its unit was already at the scene becomes an on-view arrival (on_view=True,
      as_on_view_requests): a request of its pool served by the closest free unit with effectively zero travel, that
      arrives at the dispatch of its run (not at the call's receipt), stays the template's on-scene time and follows
      the template's fate; with no free unit in service it waits like any other run. Why: "a unit was at the scene"
      is a property of the call (the call came up where a unit already was), so it moves with the call; sending the
      unit from its station adds a travel the record never had.
      on_view=False gives the earlier rule (an ordinary request with travel, as_ordinary_requests), kept for comparison.
    The on-scene time of every run is the template's on-scene time (clear minus in_order_arrival) times
    scene_time_factor (scale_on_scene, as_on_view_requests).
    keep_template_units (default: the same as keep_recorded_from_template) keeps the template's recorded unit on every
    run. The simulator counts a run's recorded unit as staffed whatever the roster says, and sends it when no unit of
    the pool may go; that holds at the recorded moment only, so a synthetic call normally drops it. In a scenario
    without the template units, a run whose pool has no unit in service and allowed at its moved dispatch time is
    dropped and counted (as build_generated_scenario drops such slots); a dropped generated slot stands for one
    release of its group's fate (the earliest), or for one arrival when the fate has no release left.

    Input
        world                       : the world from load_calibrated
        templates                   : the calibration's scenario (dict from load_calibrated)
        calls                       : the synthetic calls (DataFrame with SYNTHETIC_CALL_COLUMNS), e.g.
                                      call_id "S1", template_incident_id "100124-0043", call_time 2025-06-09 13:05,
                                      longitude -82.33, latitude 29.65, scene_time_factor 1.0
        keep_recorded_from_template : see above (bool)
        keep_template_units         : see above (bool or None)
        on_view                     : units already at the scene as on-view arrivals (True) or ordinary requests (bool)
        verbose                     : whether to print the scenario's tables and counts (bool)
    Output
        The scenario (dict) with every key of build_record_scenario (dispatches, runs, travel, call_nodes, fates,
        keep_recorded, kept_by_rule, generated, priority_group, spread_quantile, inside_city, wait_rank,
        aerial_penalty, brush, ...) over new row labels 0..n-1, plus: calls (the validated calls with side_of_location
        and side_differs), template_row (Series: the templates' row label of each run), template_record (the
        template's recorded rows moved to the call, for assembly_per_fire), dropped (DataFrame, one row per template
        run left out: call_id, template_row, request_pool, reason), side_mismatches (int), on_view (Series of bool: the
        on-view arrivals), settings (dict). By design, a run whose pool has no unit in service and allowed at its moved
        time is dropped and counted (reason column).
    Example
        scenario = build_synthetic_scenario(world, templates, record_calls(world, templates), keep_recorded_from_template=True)
        len(scenario["runs"]) -> 105285      # every run of the 55,024 located calls
    """
    keep_template_units = keep_recorded_from_template if keep_template_units is None else keep_template_units
    world = with_on_view(world)
    calls = validate_calls(calls, templates)
    calls["side_of_location"] = side_of_locations(calls["longitude"], calls["latitude"])
    template_rows = templates["runs"].reset_index().groupby("incident_id", sort=False).first()["index"]
    template_side = templates["dispatches"].loc[template_rows, "jurisdiction"].astype(str).set_axis(template_rows.index)
    calls["side_differs"] = calls["side_of_location"] != calls["template_incident_id"].map(template_side).to_numpy()
    calls["inside_city"] = in_city_limits(calls["longitude"], calls["latitude"])
    calls["node"], calls["snap_m"] = snap_calls(world, calls)

    positions, call_position = rows_of_templates(templates["runs"]["incident_id"], calls["template_incident_id"].to_numpy())
    template_row = pd.Series(templates["runs"].index[positions])
    per_row = calls.iloc[call_position].reset_index(drop=True)
    delta, factor = per_row["delta_s"].to_numpy(), per_row["scene_time_factor"].to_numpy()
    runs = templates["runs"].loc[template_row].reset_index(drop=True)
    runs["incident_id"] = per_row["call_id"].to_numpy()
    for column in ["call_received_at"] + TIME_COLUMNS:
        runs[column] = runs[column] + delta
    dispatches = shift_datetimes(templates["dispatches"].loc[template_row].reset_index(drop=True), delta)
    dispatches["incident_id"] = runs["incident_id"]
    dispatches["template_incident_id"] = per_row["template_incident_id"].to_numpy()
    dispatches["incident_lon"], dispatches["incident_lat"] = per_row["longitude"].to_numpy(), per_row["latitude"].to_numpy()
    dispatches["in_gainesville_city_limits"] = pd.array(per_row["inside_city"].to_numpy(), dtype="boolean")
    dispatches["side_of_location"] = per_row["side_of_location"].to_numpy()
    kept_by_rule = templates["kept_by_rule"].loc[template_row].reset_index(drop=True)
    generated = templates["generated"].loc[template_row].reset_index(drop=True)
    priority_group = templates["priority_group"].loc[template_row].reset_index(drop=True)
    spread_quantile = templates["spread_quantile"].loc[template_row].reset_index(drop=True)
    template_position = pd.Series(np.arange(len(templates["runs"])), index=templates["runs"].index).loc[template_row].to_numpy()
    aid_runs = {pool: None if may_cross is None else np.asarray(may_cross)[template_position] for pool, may_cross in templates["aid_runs"].items()}

    leave_out = pd.Series("", index=runs.index)
    if not keep_recorded_from_template:
        not_modelled = (runs["request_pool"].isin(AMBULANCE_POOLS) | runs["unit_class"].isin(OFF_MATRIX_CLASSES)) & ~generated
        leave_out[not_modelled] = "ambulance, community-health or unknown-role run (not modelled in scenarios)"
        at_scene = kept_by_rule & ~not_modelled
        if on_view:
            runs = as_on_view_requests(runs, at_scene.to_numpy(), factor)
            priority_group = priority_group.where(~at_scene, ON_VIEW_PRIORITY)
            on_view_rows = at_scene
        else:
            runs = as_ordinary_requests(runs, at_scene.to_numpy())
        kept_by_rule = pd.Series(False, index=runs.index)
    on_view_rows = on_view_rows if not keep_recorded_from_template and on_view else pd.Series(False, index=runs.index)
    runs = scale_on_scene(runs, np.where(on_view_rows.to_numpy(), 1.0, factor))   # on-view runs are scaled already
    if not keep_template_units:
        runs["unit_id"] = pd.Series(pd.NA, index=runs.index, dtype="object")
        dispatches["unit_id"] = runs["unit_id"].astype(dispatches["unit_id"].dtype)
    call_nodes = pd.DataFrame({"node": pd.array(per_row["node"].to_numpy(), dtype="Int64"), "snap_m": per_row["snap_m"].to_numpy()})
    unit_nodes = world["home_nodes"].rename("node").rename_axis("unit_id").reset_index()
    network_seconds = environment.network_from_stations(dispatches, call_nodes, unit_nodes, world["seconds_from_node"], world["node_position"],
                                                        verbose=False)
    estimated = environment.estimate_network_travel_seconds(dispatches, network_seconds, world["response_models"], priority_group,
                                                            world["service"], verbose=False)
    if not keep_template_units:                                  # no recorded unit to fall back on: a run with no unit that may go is dropped
        allowed = environment.apply_agency_boundaries(estimated, dispatches, world["units"], aid_runs, verbose=False)
        no_unit = allowed.isna().all(axis=1) & ~kept_by_rule & (leave_out == "")
        leave_out[no_unit] = NO_UNIT_REASON

    keep_rows = (leave_out == "").to_numpy()
    dropped = pd.DataFrame({"call_id": runs["incident_id"], "template_row": template_row, "request_pool": runs["request_pool"],
                            "generated": generated, "reason": leave_out})[~keep_rows].reset_index(drop=True)
    labels = pd.RangeIndex(int(keep_rows.sum()))
    take = lambda table: table[keep_rows].set_axis(labels)       # noqa: E731  (one selection for every per-run table)
    view = {**world, "dispatches": take(dispatches), "runs": take(runs), "estimated_travel": take(estimated), "call_nodes": take(call_nodes),
            "priority_group": take(priority_group), "spread_quantile": take(spread_quantile)}
    scenario = environment.build_record_scenario(view, {pool: None if may_cross is None else may_cross[keep_rows] for pool, may_cross in aid_runs.items()},
                                                 take(kept_by_rule), verbose=False, generated=take(generated))

    generated_fates = {}                                         # template incident -> [(pool, fate)]
    for key, fate in templates["fates"].items():
        if len(key) == 3:
            generated_fates.setdefault(key[0], []).append((key[1], fate))
    slots_left = scenario["runs"][scenario["generated"]].groupby(["incident_id", "request_pool"]).size()
    slots_dropped = dropped[dropped["generated"]].groupby(["call_id", "request_pool"]).size()
    for call_id, template, delta_s, scene_factor in zip(calls["call_id"], calls["template_incident_id"], calls["delta_s"], calls["scene_time_factor"]):
        for pool, (arrivals, releases, on_scene) in generated_fates.get(template, []):
            if (call_id, pool) not in slots_left.index:
                continue
            releases, on_scene = [moment + delta_s for moment in releases], [seconds * scene_factor for seconds in on_scene]
            for _ in range(int(slots_dropped.get((call_id, pool), 0))):   # a dropped slot stands for the group's earliest release
                if releases:
                    releases.pop(0)
                else:
                    arrivals, on_scene = arrivals - 1, on_scene[:-1]
            scenario["fates"][(call_id, pool, GENERATED_GROUP)] = (arrivals, releases, on_scene)

    record = world["dispatches"]
    record_positions, record_call = rows_of_templates(record["incident_id"], calls["template_incident_id"].to_numpy())
    template_record = shift_datetimes(record.iloc[record_positions].reset_index(drop=True), calls["delta_s"].to_numpy()[record_call])
    template_record["incident_id"] = calls["call_id"].to_numpy()[record_call]
    on_view_final = take(on_view_rows)
    scenario["brush"] = scenario["brush"] & ~on_view_final              # an on-view arrival draws no brush-fire travel
    scenario.update(calls=calls, template_row=take(template_row), template_record=template_record, dropped=dropped,
                    side_mismatches=int(calls["side_differs"].sum()), on_view=on_view_final,
                    settings={"keep_recorded_from_template": keep_recorded_from_template, "keep_template_units": keep_template_units,
                              "on_view": on_view})
    if verbose:
        show_table("synthetic scenario: runs (seconds since day zero)", scenario["runs"], verbose)
        print(f"--- synthetic scenario: {len(calls):,} calls, {len(scenario['runs']):,} runs ({int(scenario['generated'].sum()):,} generated slots, "
              f"{int(scenario['keep_recorded'].sum()):,} keep recorded unit and times); template runs left out: "
              f"{dropped['reason'].value_counts().to_dict()}; calls whose new side differs from the template's: {scenario['side_mismatches']}; "
              f"calls snapped farther than {SNAP_WARN_M} m from the road network: {int((calls['snap_m'] > SNAP_WARN_M).sum())}\n")
    return scenario


def run_synthetic(world, scenario, verbose=VERBOSE):
    """Replay a synthetic scenario under the closest-unit rule and compute the measures the calibration computes for a
    replay: the dispatch table, the arrivals of each call (first unit, first fire-based unit, first to third
    suppression unit), all required units in place at structure fires, and each unit's share of time committed.

    "All units in place" judges each fire on the line of its template (every recorded unit arrived or not) and against
    its template's requirement; unit commitment is compared with the 2025 record (the synthetic year lies on the same
    calendar days).

    Input
        world    : the world from load_calibrated
        scenario : a scenario from build_synthetic_scenario
        verbose  : whether to print every table (bool)
    Output
        A dict: scenario, replay, report, seconds (as run_calibration.replay_scenario), table (the simulated dispatch
        table), outcomes (measures.incident_outcomes: one row per call, minutes from the call), assembly (one row per
        structure fire from measures.assembly_per_fire, "record" = the template), unit_commitment and commitment_rmse
        (measures.compare_unit_commitment against the 2025 record), states (measures.check_run_states).
    Example
        result = run_synthetic(world, scenario); result["outcomes"]["first_suppression_min"].median() -> about 7
    """
    world = with_on_view(world)
    run = run_calibration.replay_scenario(world, scenario, verbose)
    table = measures.simulated_dispatch_table(scenario["dispatches"], run["replay"], world["units"], verbose)
    outcomes = measures.incident_outcomes(table, verbose)
    assembly = measures.assembly_per_fire(scenario["template_record"], table, pd.read_csv(run_calibration.RESPONSE_MATRIX_CSV), verbose)
    unit_commitment, commitment_rmse = measures.compare_unit_commitment(world["dispatches"], table, world["units"], verbose)
    states = measures.check_run_states(scenario["runs"], run["replay"], scenario["dispatches"], run["report"], scenario["kept_by_rule"],
                                       verbose, scenario["generated"])
    return {**run, "table": table, "outcomes": outcomes, "assembly": assembly, "unit_commitment": unit_commitment,
            "commitment_rmse": commitment_rmse, "states": states}


# ----------------------------------------------------------------------------------------------------------------------
# Part 1: the three tests
# ----------------------------------------------------------------------------------------------------------------------

def check_row(test, check, value, reference=np.nan, passed=None, note=""):
    """Make one row of simulator_link_checks.

    Input
        test      : the test (str), e.g. "1 identity"
        check     : what is counted or measured (str)
        value     : the number (float or int)
        reference : the number it is compared with (float), NaN when none
        passed    : whether the check holds (bool), None when it only describes
        note      : how to read it (str)
    Output
        One row (dict).
    Example
        check_row("1 identity", "runs compared", 105285)
    """
    return {"test": test, "check": check, "value": value, "reference": reference, "passed": passed, "note": note}


def compare_run_for_run(reference, scenario, result):
    """Compare a synthetic replay with the calibration's replay run for run (the run of each template row).

    check_identity uses it.

    Input
        reference : the calibration replay (dict from replay_calibration)
        scenario  : the synthetic scenario (from build_synthetic_scenario; template_row maps its runs to the templates)
        result    : its replay (dict from run_synthetic)
    Output
        One row per synthetic run (DataFrame): call_id, template_row, same_unit, same_times (bool, exact equality of the
        four simulated times, missing equal to missing), and the unit and four times of both replays.
    Example
        compare_run_for_run(reference, scenario, result)[["same_unit", "same_times"]].all().all() -> True when identical
    """
    calibration = reference["replay"].loc[scenario["template_row"]].reset_index(drop=True)
    synthetic = result["replay"].reset_index(drop=True)
    units = [frame["unit_id"].astype(object).where(frame["unit_id"].notna(), "-").to_numpy(dtype=str) for frame in (calibration, synthetic)]
    table = pd.DataFrame({"call_id": scenario["runs"]["incident_id"].to_numpy(), "template_row": scenario["template_row"].to_numpy(),
                          "same_unit": units[0] == units[1],
                          "same_times": np.isclose(calibration[TIME_COLUMNS].to_numpy(float), synthetic[TIME_COLUMNS].to_numpy(float),
                                                   rtol=0, atol=0, equal_nan=True).all(axis=1)})
    for side, frame in [("calibration", calibration), ("synthetic", synthetic)]:
        for column in ["unit_id"] + TIME_COLUMNS:
            table[f"{column}_{side}"] = frame[column].to_numpy()
    return table


def explain_identity_differences(world, templates, comparison, verbose=VERBOSE):
    """Trace why runs differ in the identity test: the calls without a location are left out of the synthetic table, so
    the units their recorded runs held are free in the synthetic replay.

    Input
        world, templates : from load_calibrated
        comparison       : the table from compare_run_for_run
        verbose          : whether to print the traces (bool)
    Output
        One row per run of a call without a location (DataFrame): incident_id, unit_id, dispatched_at, cleared_at
        (seconds), and first_difference_s (the earliest dispatch among the differing runs, the same on every row), and
        the units shared with the differing runs.
    Example
        explain_identity_differences(world, templates, comparison)
    """
    runs = templates["runs"]
    located = templates["call_nodes"]["node"].notna()
    unlocated = runs[~located.to_numpy()]
    differing = comparison[~(comparison["same_unit"] & comparison["same_times"])]
    first_difference = differing[["dispatched_at_calibration", "dispatched_at_synthetic"]].min(axis=1).min() if len(differing) else np.nan
    units_differing = set(differing["unit_id_calibration"].dropna()) | set(differing["unit_id_synthetic"].dropna())
    table = unlocated[["incident_id", "unit_id", "request_pool", "dispatched_at", "cleared_at"]].assign(
        first_difference_s=first_difference, unit_among_differing_runs=lambda frame: frame["unit_id"].isin(units_differing))
    if verbose:
        print(f"--- runs of the {unlocated['incident_id'].nunique()} calls without a location (left out of the synthetic table)\n"
              f"{table.to_string()}\nfirst differing dispatch: {first_difference} s; differing runs: {len(differing):,} in "
              f"{differing['call_id'].nunique():,} calls\n")
    return table


def check_identity(world, templates, reference, verbose=VERBOSE):
    """Test 1: the record as its own synthetic table (every located call its own template, same time and place, factor
    1.0, keep_recorded_from_template=True) must replay exactly as the calibration, run for run.

    Input
        world, templates : from load_calibrated
        reference        : the calibration replay (dict from replay_calibration)
        verbose          : whether to print the scenario, the comparison and the differences (bool)
    Output
        Three objects: rows (list of check_row dicts), comparison (from compare_run_for_run), result (from run_synthetic).
    Example
        rows, comparison, result = check_identity(world, templates, reference)
    """
    calls = record_calls(world, templates, verbose)
    scenario = build_synthetic_scenario(world, templates, calls, keep_recorded_from_template=True, verbose=verbose)
    result = run_synthetic(world, scenario, verbose=False)
    comparison = compare_run_for_run(reference, scenario, result)
    differing = ~(comparison["same_unit"] & comparison["same_times"])
    trace = explain_identity_differences(world, templates, comparison, verbose)
    side_table = check_side_rule(world, verbose)
    side_agrees = sum(side_table.at[side, side] for side in side_table.index if side in side_table.columns)
    _, reference_errors = measures.compare_response_curves(measures.incident_outcomes(world["dispatches"], verbose=False),
                                                           measures.incident_outcomes(reference["table"], verbose=False), verbose=False)
    published = pd.read_csv(run_calibration.OUTPUT_DIR / "curve_errors.csv")
    matched = published.merge(reference_errors, on=["period", "curve", "series"], suffixes=("_published", "_reference"))
    curve_gap = float(np.nanmax(np.abs(matched["rmse_published"] - matched["rmse_reference"])))
    test = "1 identity"
    rows = [check_row(test, "reference replay against the published calibration: largest curve-RMSE difference", curve_gap, 0.0,
                      curve_gap < run_calibration.NUMERIC_TOLERANCE, f"{len(matched)} of {len(published)} curve and period rows of curve_errors.csv matched"),
            check_row(test, "calls in the synthetic table (located calls of the record)", len(calls), templates["runs"]["incident_id"].nunique(),
                      None, "the reference is every call of the record; the difference has no location"),
            check_row(test, "runs left out with their calls (no location)", len(trace), note="they keep their recorded unit and times in the calibration"),
            check_row(test, "runs compared", len(comparison), len(templates["runs"]) - len(trace), len(comparison) == len(templates["runs"]) - len(trace)),
            check_row(test, "runs sent another unit", int((~comparison["same_unit"]).sum()), 0, bool(comparison["same_unit"].all())),
            check_row(test, "runs with any other simulated time", int((~comparison["same_times"]).sum()), 0, bool(comparison["same_times"].all())),
            check_row(test, "calls with any differing run", int(comparison.loc[differing, "call_id"].nunique()), 0, not differing.any()),
            check_row(test, "calls whose new side differs from the template's", scenario["side_mismatches"], 0, None,
                      "same place, so this is where the city limits disagree with CAD's jurisdiction; requests and agency line keep the template's"),
            check_row(test, "located calls whose side of location (city limits) equals the record's jurisdiction", side_agrees,
                      int(side_table.to_numpy().sum()), None, "the side rule that counts side changes of moved calls"),
            check_row(test, "replay seconds", result["seconds"], reference["seconds"], None, "reference: the calibration replay")]
    if verbose:
        print(f"--- test 1, identity\n{pd.DataFrame(rows).to_string(index=False)}\n")
        show_table("differing runs", comparison[differing], verbose)
    return rows, comparison, result


def curve_error_rows(record_outcomes, outcomes, label):
    """Collect the calibration's response-curve RMSE of a replay against the record, for the curves that test 2 reports.

    Input
        record_outcomes : the record's incident outcomes, limited to the calls compared (DataFrame)
        outcomes        : a replay's incident outcomes (DataFrame, same calls)
        label           : the name of the replay (str)
    Output
        One row per curve and period (DataFrame): replay, period, curve, series, n_calls, rmse, median minutes record and replay.
    Example
        curve_error_rows(record_outcomes, result["outcomes"], "default rule")
    """
    _, errors = measures.compare_response_curves(record_outcomes, outcomes, verbose=False)
    shown = [("first suppression unit", "study fires"), ("first suppression unit", "structure fires"),
             ("first fire-based unit on scene", "all calls with one sent"), ("first unit on scene", "all calls")]
    keep = pd.Series(list(zip(errors["curve"], errors["series"]))).isin(shown).to_numpy() & errors["period"].isin(V5A_PERIODS).to_numpy()
    return errors[keep].assign(replay=label)[["replay", "period", "curve", "series", "n_calls", "rmse", "median_min_record", "median_min_simulation"]]


def check_default_rule_cost(world, templates, reference, calls, verbose=VERBOSE):
    """Test 2: what the default rule for synthetic scenarios costs, on the record's own calls at their own time and place.

    Two synthetic scenarios: the default (keep_recorded_from_template=False: ambulance, community-health and
    unknown-role runs dropped, units at the scene as ordinary requests, template units dropped) and the default with
    the template units kept (keep_template_units=True: only the two rules of the design). Each is compared with the
    record by the calibration's response-curve RMSE and unit-commitment RMSE, beside the calibration replay on the same
    calls and the published calibration values.

    Input
        world, templates : from load_calibrated
        reference        : the calibration replay (dict from replay_calibration)
        calls            : the synthetic calls of the record (from record_calls)
        verbose          : whether to print the tables (bool)
    Output
        Three objects: rows (list of check_row dicts), errors (DataFrame from curve_error_rows for the three replays
        plus the published values, and the commitment RMSE rows), results (dict replay name -> run_synthetic output).
    Example
        rows, errors, results = check_default_rule_cost(world, templates, reference, calls)
    """
    record_outcomes = measures.incident_outcomes(world["dispatches"], verbose=False)
    record_outcomes = record_outcomes.loc[record_outcomes.index.isin(calls["call_id"])]
    variants = {"default rule": {}, "default rule, template units kept": {"keep_template_units": True}}
    results = {name: run_synthetic(world, build_synthetic_scenario(world, templates, calls, False, verbose=verbose, **options), verbose=False)
               for name, options in variants.items()}
    reference_outcomes = measures.incident_outcomes(reference["table"], verbose=False)
    pieces = [curve_error_rows(record_outcomes, reference_outcomes, "calibration replay (same calls)")]
    pieces += [curve_error_rows(record_outcomes, result["outcomes"], name) for name, result in results.items()]
    published = pd.read_csv(run_calibration.OUTPUT_DIR / "curve_errors.csv")
    published = published.merge(pieces[0][["period", "curve", "series"]], on=["period", "curve", "series"])
    pieces.append(published.assign(replay="calibration, published (all calls)")[pieces[0].columns])
    errors = pd.concat(pieces, ignore_index=True)
    _, reference_commitment = measures.compare_unit_commitment(world["dispatches"], reference["table"], world["units"], verbose=False)
    commitment = pd.concat([reference_commitment.assign(replay="calibration replay (same calls)")]
                           + [result["commitment_rmse"].assign(replay=name) for name, result in results.items()], ignore_index=True)
    commitment = commitment[commitment["unit_class"].isin([measures.FIRE_BASED_LABEL, SUPPRESSION_CLASS]) & commitment["period"].isin(V5A_PERIODS)]
    test = "2 default rule"
    rows = []
    for name in ["calibration replay (same calls)", *results]:
        for (period, curve, series), part in errors[errors["replay"] == name].groupby(["period", "curve", "series"], sort=False):
            calibration = errors[(errors["replay"] == "calibration replay (same calls)") & (errors["period"] == period)
                                 & (errors["curve"] == curve) & (errors["series"] == series)]["rmse"].iloc[0]
            rows.append(check_row(test, f"{name}: curve RMSE, {curve} / {series}, {period}", float(part["rmse"].iloc[0]), float(calibration),
                                  note=f"{int(part['n_calls'].iloc[0])} calls; reference: the calibration replay on the same calls"))
        for _, line in commitment[commitment["replay"] == name].iterrows():
            calibration = commitment[(commitment["replay"] == "calibration replay (same calls)") & (commitment["period"] == line["period"])
                                     & (commitment["unit_class"] == line["unit_class"])]["rmse_points"].iloc[0]
            rows.append(check_row(test, f"{name}: unit commitment RMSE (points), {line['unit_class']}, {line['period']}",
                                  float(line["rmse_points"]), float(calibration), note=f"{int(line['units'])} units"))
    for name, result in results.items():
        scenario = result["scenario"]
        rows += [check_row(test, f"{name}: runs in the scenario", len(scenario["runs"]), len(reference["scenario"]["runs"])),
                 check_row(test, f"{name}: template runs left out, not modelled", int(scenario["dropped"]["reason"].str.startswith("ambulance").sum())),
                 check_row(test, f"{name}: template runs left out, no unit may go", int(scenario["dropped"]["reason"].str.startswith("no unit").sum())),
                 check_row(test, f"{name}: runs never served", len(result["report"]["never_served"]), 0, len(result["report"]["never_served"]) == 0),
                 check_row(test, f"{name}: replay seconds", result["seconds"])]
    errors = pd.concat([errors, commitment.rename(columns={"unit_class": "series", "rmse_points": "rmse", "units": "n_calls"})
                        .assign(curve="unit commitment (percentage points)")[["replay", "period", "curve", "series", "n_calls", "rmse"]]],
                       ignore_index=True)
    if verbose:
        print(f"--- test 2, cost of the default rule\n{errors.round(4).to_string(index=False)}\n")
    return rows, errors, results


def describe_unserved_runs(result):
    """Count the runs of a replay that got no unit, by the reason the simulator records.

    A run may end without a unit only when its fate says so: the record released it while it waited
    (cancelled_while_waiting, which also counts the runs of a group not sent after a release found no run under way),
    or it is a generated slot dropped after MAX_GENERATED_SLOT_WAIT_S, which the simulator counts as the group's next
    release. never_served (still waiting at the end) and runs with no unit and no reason must be 0.

    Input
        result : a replay (dict with replay and report)
    Output
        A dict: runs_without_unit, released_by_fate, generated_slots_dropped_after_wait, never_served, without_reason.
    Example
        describe_unserved_runs(result)["without_reason"] -> 0
    """
    no_unit = set(result["replay"].index[result["replay"]["unit_id"].isna()])
    report = result["report"]
    explained = set(report["cancelled_while_waiting"]) | set(report["dropped_after_wait"]) | set(report["never_served"])
    return {"runs_without_unit": len(no_unit), "released_by_fate": len(set(report["cancelled_while_waiting"])),
            "generated_slots_dropped_after_wait": len(set(report["dropped_after_wait"])), "never_served": len(report["never_served"]),
            "without_reason": len(no_unit - explained)}


def check_travel_of_moved_runs(world, templates, scenario, moved_calls):
    """Recompute, independently of build_synthetic_scenario, the modelled travel of every unit to each moved call's new
    location, compare it with the scenario's travel, and check that only units in service at the moved dispatch time
    have a travel.

    Input
        world, templates : from load_calibrated
        scenario         : a synthetic scenario
        moved_calls      : the call ids that were moved (iterable of str)
    Output
        A dict over the runs of the moved calls that get a policy decision: moved_runs, runs_with_travel (at least one
        unit may go), node_matches (call node = nearest node of the new location), max_travel_difference_s (largest
        |scenario - recomputed| over the pairs with a travel), units_out_of_service_with_travel (pairs where a unit out of
        service at the moved dispatch time has a travel; must be 0), runs_travel_changed (travel row differs from the
        template's row in the calibration).
    Example
        check_travel_of_moved_runs(world, templates, scenario, moved)["max_travel_difference_s"] -> 0.0
    """
    world = with_on_view(world)                                  # on-view runs look up the travel model of their own priority group
    runs = scenario["runs"]
    rows = runs.index[runs["incident_id"].isin(set(moved_calls)).to_numpy() & ~scenario["keep_recorded"].to_numpy()]
    expected_node = scenario["calls"].set_index("call_id").loc[runs.loc[rows, "incident_id"], "node"].to_numpy()
    travel = scenario["travel"].loc[rows]
    template_travel = templates["travel"].loc[scenario["template_row"].loc[rows]].set_axis(rows)
    differences, out_of_service = [0.0], 0
    for row, node in zip(rows, expected_node):
        pool, priority = runs.at[row, "request_pool"], scenario["priority_group"][row]
        values = travel.loc[row].dropna()
        in_service = pd.Series(environment.in_service_at(world["service"], pool, runs.at[row, "dispatched_at"]),
                               index=world["service"][pool]["unit_ids"])
        out_of_service += int((~in_service.reindex(values.index).fillna(False).astype(bool)).sum())
        for unit_id, value in values.items():
            seconds = world["seconds_from_node"](int(world["home_nodes"][unit_id]))[world["node_position"][int(node)]]
            differences.append(abs(float(world["response_models"][priority][unit_id](seconds)) - value))
    same_as_template = np.isclose(travel.to_numpy(float), template_travel.to_numpy(float), rtol=0, atol=0, equal_nan=True).all(axis=1)
    return {"moved_runs": len(rows), "runs_with_travel": int(travel.notna().any(axis=1).sum()),
            "node_matches": int((scenario["call_nodes"].loc[rows, "node"].to_numpy() == expected_node).sum()),
            "max_travel_difference_s": float(max(differences)), "units_out_of_service_with_travel": out_of_service,
            "runs_travel_changed": int((~same_as_template).sum())}


def shift_one_week(calls):
    """Test 3a input: the record's synthetic calls with every call of the week from SHIFT_WEEK_START moved SHIFT_DAYS later
    (same place), so that week's calls land on top of the next week's.

    Input
        calls : the synthetic calls of the record (from record_calls)
    Output
        Two objects: the shifted table (DataFrame, same rows) and the call ids moved (list of str).
    Example
        shifted, moved = shift_one_week(calls); len(moved) -> about 1,050
    """
    in_week = (calls["call_time"] >= SHIFT_WEEK_START) & (calls["call_time"] < SHIFT_WEEK_START + pd.Timedelta(days=SHIFT_DAYS))
    shifted = calls.copy()
    shifted.loc[in_week, "call_time"] = shifted.loc[in_week, "call_time"] + pd.Timedelta(days=SHIFT_DAYS)
    return shifted, shifted.loc[in_week, "call_id"].tolist()


def move_to_other_locations(calls, count, seed):
    """Move randomly chosen calls to the location of another call of the same side (the record's jurisdiction).

    Test 3b uses it with MOVED_CALLS and MOVE_SEED; the notebook's examples with their own seed.

    Input
        calls : the synthetic calls of the record (from record_calls, with jurisdiction)
        count : how many calls to move (int), or a list of call ids to move
        seed  : the seed of the draws (int)
    Output
        Two objects: the table with the moved calls' longitude and latitude replaced (DataFrame, same rows, plus
        moved_from_call: the call whose location was taken, empty for unmoved calls) and the call ids moved (list).
    Example
        moved_calls, moved = move_to_other_locations(calls, 200, MOVE_SEED); len(moved) -> 200
    """
    rng = np.random.default_rng(seed)
    chosen = (list(count) if not isinstance(count, (int, np.integer))
              else rng.choice(calls["call_id"].to_numpy(), size=count, replace=False).tolist())
    moved = calls.copy()
    moved["moved_from_call"] = ""
    by_id = moved.set_index("call_id")
    for call_id in chosen:
        same_side = by_id.index[(by_id["jurisdiction"] == by_id.at[call_id, "jurisdiction"]).to_numpy() & (by_id.index != call_id)]
        target = same_side[int(rng.integers(len(same_side)))]
        position = moved.index[moved["call_id"] == call_id][0]
        moved.loc[position, ["longitude", "latitude", "moved_from_call"]] = [by_id.at[target, "longitude"], by_id.at[target, "latitude"], target]
    return moved, chosen


def moved_call_rows(test, world, templates, scenario, result, moved, reference_seconds):
    """Make the check rows of one moved-calls run (test 3a or 3b).

    Input
        test              : the test label (str), e.g. "3a week shifted"
        world, templates  : from load_calibrated
        scenario, result  : the synthetic scenario and its replay
        moved             : the call ids moved (list)
        reference_seconds : the calibration replay's seconds (float)
    Output
        The check rows (list of dicts).
    Example
        moved_call_rows("3b moved calls", world, templates, scenario, result, moved, reference["seconds"])
    """
    travel = check_travel_of_moved_runs(world, templates, scenario, moved)
    unserved = describe_unserved_runs(result)
    states = result["states"]
    runs = scenario["runs"]
    return [check_row(test, "calls moved", len(moved)),
            check_row(test, "runs in the scenario", len(runs)),
            check_row(test, "replay completed: replay seconds for the year", result["seconds"], reference_seconds, True,
                      "reference: the calibration replay"),
            check_row(test, "moved runs with a policy decision", travel["moved_runs"]),
            check_row(test, "moved runs whose call node is the new location's nearest node", travel["node_matches"], travel["moved_runs"],
                      travel["node_matches"] == travel["moved_runs"]),
            check_row(test, "moved runs with travel for at least one unit", travel["runs_with_travel"], travel["moved_runs"],
                      travel["runs_with_travel"] == travel["moved_runs"]),
            check_row(test, "largest |scenario - recomputed| travel, s", travel["max_travel_difference_s"], 0.0,
                      travel["max_travel_difference_s"] < 1e-9, "recomputed from the road network and the fitted models"),
            check_row(test, "unit-pairs with travel although out of service at the moved time", travel["units_out_of_service_with_travel"], 0,
                      travel["units_out_of_service_with_travel"] == 0),
            check_row(test, "moved runs whose travel row differs from the template's", travel["runs_travel_changed"], travel["moved_runs"]),
            check_row(test, "template runs left out: not modelled", int(scenario["dropped"]["reason"].str.startswith("ambulance").sum())),
            check_row(test, "template runs left out: no unit may go at the moved time and place",
                      int(scenario["dropped"]["reason"].str.startswith("no unit").sum())),
            check_row(test, "moved calls whose new side differs from the template's",
                      int(scenario["calls"].loc[scenario["calls"]["call_id"].isin(moved), "side_differs"].sum()), 0),
            check_row(test, "runs without a unit", unserved["runs_without_unit"]),
            check_row(test, "runs without a unit: released by their fate while waiting", unserved["released_by_fate"]),
            check_row(test, "runs without a unit: generated slots dropped after the maximum wait", unserved["generated_slots_dropped_after_wait"],
                      note="the simulator counts such a drop as the group's next release"),
            check_row(test, "runs never served", unserved["never_served"], 0, unserved["never_served"] == 0),
            check_row(test, "runs without a unit and without a reason", unserved["without_reason"], 0, unserved["without_reason"] == 0),
            check_row(test, "runs sent while their unit was still on an earlier run",
                      int(states["runs sent while their unit was still on an earlier run"]), 0,
                      int(states["runs sent while their unit was still on an earlier run"]) == 0),
            check_row(test, "runs with times out of order", int(states["runs with times out of order"]), 0, int(states["runs with times out of order"]) == 0)]


def check_moved_calls(world, templates, reference, calls, verbose=VERBOSE):
    """Test 3: moved calls under the default rule. 3a: every call of one week shifted by SHIFT_DAYS (same place); 3b:
    MOVED_CALLS calls (seeded) moved to the location of another call of the same side.

    Input
        world, templates : from load_calibrated
        reference        : the calibration replay (for its seconds)
        calls            : the synthetic calls of the record (from record_calls)
        verbose          : whether to print the scenarios and the checks (bool)
    Output
        Two objects: rows (list of check_row dicts) and results (dict "3a week shifted" / "3b moved calls" -> dict with
        calls, moved, result).
    Example
        rows, results = check_moved_calls(world, templates, reference, calls)
    """
    shifted, shifted_ids = shift_one_week(calls)
    relocated, relocated_ids = move_to_other_locations(calls, MOVED_CALLS, MOVE_SEED)
    rows, results = [], {}
    for test, table, moved in [("3a week shifted", shifted, shifted_ids), ("3b moved calls", relocated, relocated_ids)]:
        show_table(f"{test}: moved calls (input)", table[table["call_id"].isin(moved)], verbose)
        scenario = build_synthetic_scenario(world, templates, table, keep_recorded_from_template=False, verbose=verbose)
        result = run_synthetic(world, scenario, verbose=False)
        rows += moved_call_rows(test, world, templates, scenario, result, moved, reference["seconds"])
        results[test] = {"calls": table, "moved": moved, "result": result}
    if verbose:
        print(f"--- test 3, moved calls\n{pd.DataFrame(rows).to_string(index=False)}\n")
    return rows, results


def pick_example_calls(templates):
    """Pick the notebook's three example calls: the first call of the check months of each kind, with two or more runs.

    Kinds: a medical call (call type Medical) with a suppression or squad unit and an ambulance; a structure fire inside
    GFR with generated slots; a structure fire outside GFR with generated slots.

    Input
        templates : the calibration's scenario (dict from load_calibrated)
    Output
        The incident ids (dict kind -> str).
    Example
        pick_example_calls(templates) -> {"medical call": "040125-...", "structure fire inside GFR": ..., ...}
    """
    dispatches, runs = templates["dispatches"], templates["runs"]
    per_call = pd.DataFrame({"incident_id": runs["incident_id"], "call_s": runs["call_received_at"], "call_type": dispatches["call_type"].astype(str),
                             "structure": dispatches["problem_text"].isin(STRUCTURE_FIRE_TEXTS), "jurisdiction": dispatches["jurisdiction"].astype(str),
                             "generated": templates["generated"], "located": templates["call_nodes"]["node"].notna(),
                             "ambulance": runs["request_pool"].isin(AMBULANCE_POOLS),
                             "fire_based": runs["unit_class"].isin(["suppression", "squad and heavy rescue"])})
    calls = per_call.groupby("incident_id", sort=False).agg(call_s=("call_s", "min"), call_type=("call_type", "first"), structure=("structure", "first"),
                                                            jurisdiction=("jurisdiction", "first"), generated=("generated", "any"),
                                                            located=("located", "all"), ambulance=("ambulance", "any"),
                                                            fire_based=("fire_based", "any"), runs=("call_s", "size"))
    calls = calls[calls["located"] & (calls["runs"] >= 2) & (calls["call_s"] >= (EXAMPLE_PERIOD_START - DAY_ZERO).total_seconds())].sort_values("call_s")
    kinds = {"medical call": (calls["call_type"] == "Medical") & calls["ambulance"] & calls["fire_based"],
             "structure fire inside GFR": calls["structure"] & calls["generated"] & (calls["jurisdiction"] == GFR_LABEL),
             "structure fire outside GFR": calls["structure"] & calls["generated"] & (calls["jurisdiction"] != GFR_LABEL)}
    return {kind: calls.index[mask][0] for kind, mask in kinds.items()}


def example_calls(calls, examples):
    """The notebook's example table: the three example calls moved EXAMPLE_MOVE_DAYS later and to the location of another
    call of the same side (seeded), scene_time_factor 1.0.

    Input
        calls    : the synthetic calls of the record (from record_calls)
        examples : the example incident ids (dict from pick_example_calls)
    Output
        The three synthetic calls (DataFrame with SYNTHETIC_CALL_COLUMNS, kind and moved_from_call).
    Example
        example_calls(calls, pick_example_calls(templates))
    """
    moved, _ = move_to_other_locations(calls, list(examples.values()), EXAMPLE_SEED)
    table = moved[moved["call_id"].isin(examples.values())].copy()
    table["call_time"] = table["call_time"] + pd.Timedelta(days=EXAMPLE_MOVE_DAYS)
    table["kind"] = table["call_id"].map({incident: kind for kind, incident in examples.items()})
    return table.reset_index(drop=True)



def unit_day_flags(world, unit_id):
    """The calendar days on which a unit may be in service in the calibrated world: allowed by the roster and the
    same-vehicle rule, and inside its service window (hours of the day are not looked at).

    Input
        world   : the world (service arrays, units)
        unit_id : e.g. "TK22" (str)
    Output
        One flag per day of fiscal year 2025 (array of bool, 365).
    Example
        unit_day_flags(world, "E1").all() -> True
    """
    arrays = world["service"][world["units"].set_index("unit_id").at[unit_id, "request_pool"]]
    return arrays["days"][:, arrays["unit_ids"].index(unit_id)] & unit_day_flags_window(world, unit_id)


def first_due_availability(world, templates, unit_ids):
    """Each vehicle's availability read from the fitting months: the calendar days (inside its service window) with at
    least one call that asks for a pool the vehicle belongs to and for which it is the closest unit of that pool by
    modelled travel from home (ignoring the roster; the agency line applies), and the share of those days on which the
    vehicle has a run.

    Input
        world, templates : from load_calibrated
        unit_ids         : the vehicles (list of str), e.g. ["E22", "TK22"]
    Output
        One row per vehicle (DataFrame indexed by unit_id): first_due_days, first_due_days_with_run, availability (NaN
        without first-due days).
    Example
        first_due_availability(world, templates, ["E22"]).loc["E22", "availability"] -> about 0.5
    """
    runs, record_runs = templates["runs"], world["runs"]
    fitting_end_s = (FITTING_MONTHS_END - DAY_ZERO).total_seconds()
    first_record_row = record_runs.reset_index().groupby("incident_id")["index"].first()
    record_row = pd.Series(np.where(runs.index.isin(record_runs.index), runs.index, runs["incident_id"].map(first_record_row)), index=runs.index)
    usable = (runs["call_received_at"] < fitting_end_s).to_numpy() & templates["call_nodes"]["node"].notna().to_numpy()
    position = pd.Series(np.arange(len(runs)), index=runs.index)
    units = world["units"].set_index("unit_id")
    pools_of = environment.pools_of_units(world["service"])
    call_in_gfr = templates["dispatches"]["jurisdiction"].eq(GFR_LABEL).to_numpy()
    first_due = {unit_id: set() for unit_id in unit_ids}
    for pool in sorted({pool for unit_id in unit_ids for pool in pools_of.get(unit_id, [])}):
        members = world["service"][pool]["unit_ids"]
        rows = runs.index[usable & (runs["request_pool"] == pool).to_numpy()]
        if not len(rows):
            continue
        network = world["network_seconds"].loc[record_row[rows], members].to_numpy()
        priority = templates["priority_group"].loc[rows].to_numpy()
        travel = np.full(network.shape, np.inf)
        for group in pd.unique(priority):
            selected = priority == group
            for column, unit_id in enumerate(members):
                travel[selected, column] = world["response_models"][group][unit_id](network[selected, column])
        for column, unit_id in enumerate(members):                # the agency line: a unit of the other side only on texts open to its pool
            agency, own_pool = units.at[unit_id, "unit_agency"], units.at[unit_id, "request_pool"]
            may_cross = templates["aid_runs"].get(own_pool)
            if agency == environment.UNKNOWN_AGENCY or may_cross is None:
                continue
            other_side = (agency == GFR_LABEL) != call_in_gfr[position[rows]]
            travel[other_side & ~np.asarray(may_cross)[position[rows]], column] = np.inf
        travel = np.where(np.isfinite(travel), travel, np.inf)
        closest = np.asarray(members)[np.argmin(travel, axis=1)]
        days = (runs.loc[rows, "call_received_at"].to_numpy() // SECONDS_PER_DAY).astype(int)
        for unit_id in unit_ids:
            if pool in pools_of.get(unit_id, []):
                in_window = unit_day_flags_window(world, unit_id)
                first_due[unit_id] |= {day for day in days[closest == unit_id] if in_window[day]}
    run_days = (record_runs.loc[record_runs["dispatched_at"] < fitting_end_s].assign(day=lambda frame: (frame["dispatched_at"] // SECONDS_PER_DAY).astype(int))
                .groupby("unit_id")["day"].agg(set))
    rows = []
    for unit_id in unit_ids:
        with_run = first_due[unit_id] & run_days.get(unit_id, set())
        rows.append({"unit_id": unit_id, "first_due_days": len(first_due[unit_id]), "first_due_days_with_run": len(with_run),
                     "availability": len(with_run) / len(first_due[unit_id]) if first_due[unit_id] else np.nan})
    return pd.DataFrame(rows).set_index("unit_id")


def synthetic_roster(world, templates, verbose=VERBOSE):
    """The roster of synthetic calendar days: which rarely seen vehicles (the calibration's roster: seen on fewer than
    80% of the days of a period, so in service only on the days they appear in the record) are in service on the other
    days, for synthetic scenarios only. The calibration and its replay keep the record's roster.

    Rules, per period in which a vehicle is rarely seen:
    1. cross-staffed: a vehicle of a crew group (world["crew_groups"]) with a partner that is NOT rarely seen in that
       period is in service whenever such a partner is (its being busy still follows the crew logic of simulate);
    1 needs a partner seen on at least environment.ROSTER_MIN_DAY_SHARE of the period's days (not merely missing from the
    roster: a vehicle seen on one day in a one-day span is missing from it too);
    2. other vehicles: availability a from first_due_availability (SYNTHETIC_ROSTER_MIN_FIRST_DUE_DAYS or more first-due
       days; else, by design, the period's roster day share); s = share of the period's days (in its service window)
       on which it is seen; on a day it was not seen it is in service with probability (a - s) / (1 - s) when a > s,
       drawn once per vehicle and calendar day (seed SYNTHETIC_ROSTER_SEED with the unit id), the same for every scenario;
    3. label swaps of one vehicle (same-vehicle groups) keep the record's roster, and so do the vehicles of
       SYNTHETIC_ROSTER_KEPT_AS_RECORDED.
    Vehicles of classes the synthetic scenarios leave out (ambulances, community health, unknown role) are listed and
    left as they are. Service hours stay those of the fitted roster.

    Input
        world, templates : from load_calibrated
        verbose          : whether to print the table (bool)
    Output
        Two objects. table (DataFrame, one row per rarely seen vehicle): vehicle, unit_class, pools, crew_group,
        regular_partners, rule, days_seen_fitting, days_seen_check, s_fitting, s_check, first_due_days,
        first_due_days_with_run, availability (a, from first-due days or the fallback), availability_source,
        probability_unseen_fitting, probability_unseen_check, share_in_service_record_fitting / _check,
        share_in_service_synthetic_fitting / _check / _year, note. service (dict, the service arrays of the synthetic
        days, every pool as in world["service"]).
    Example
        table, service = synthetic_roster(world, templates); table.query("rule.str.startswith('1')", engine="python")
    """
    roster, units = world["roster"], world["units"].set_index("unit_id")
    n_days = len(next(iter(world["service"].values()))["days"])
    day_numbers = np.arange(n_days)
    period_of_day = {period: (day_numbers >= (start - DAY_ZERO).days) & (day_numbers < (end - DAY_ZERO).days) for period, (start, end) in ROSTER_PERIODS.items()}
    rostered = roster.groupby("vehicle")["period"].agg(set)
    rarely_seen_units = {period: {member for vehicle in roster.loc[roster["period"] == period, "vehicle"] for member in vehicle.split("+")}
                         for period in ROSTER_PERIODS}
    run_days = (world["runs"].assign(day=lambda frame: (frame["dispatched_at"] // SECONDS_PER_DAY).astype(int)).groupby("unit_id")["day"].agg(set))
    crew_group_of = world["crew_groups"].set_index("unit_id")["crew_group"].to_dict() if len(world["crew_groups"]) else {}
    pools_of = environment.pools_of_units(world["service"])
    candidates = [vehicle for vehicle in rostered.index if "+" not in vehicle and vehicle in units.index
                  and units.at[vehicle, "unit_class"] in environment.FIRE_BASED_CLASSES and vehicle not in SYNTHETIC_ROSTER_KEPT_AS_RECORDED]
    availability = first_due_availability(world, templates, candidates)
    day_share = {period: roster[roster["period"] == period].set_index("vehicle")["day_share"] for period in ROSTER_PERIODS}
    days_between = {period: roster[roster["period"] == period].set_index("vehicle")["days_between"] for period in ROSTER_PERIODS}
    flags = {}
    rows = []
    for vehicle in sorted(rostered.index):
        members = vehicle.split("+")
        unit_class = units.at[members[0], "unit_class"] if members[0] in units.index else "not in the fleet"
        base = {member: unit_day_flags(world, member) for member in members if member in units.index}
        row = {"vehicle": vehicle, "unit_class": unit_class, "pools": " + ".join(pools_of.get(members[0], [])),
               "crew_group": crew_group_of.get(members[0], "") or "", "regular_partners": "", "rule": "",
               "first_due_days": np.nan, "first_due_days_with_run": np.nan, "availability": np.nan, "availability_source": "", "note": ""}
        seen = run_days.get(members[0], set()) if len(members) == 1 else set().union(*[run_days.get(member, set()) for member in members])
        new = {member: flags_.copy() for member, flags_ in base.items()}
        for period, in_period in period_of_day.items():
            key = period.split()[0]
            in_window = in_period & (unit_day_flags_window(world, members[0]) if members[0] in units.index else in_period)
            seen_flags = np.isin(day_numbers, list(seen))
            row[f"days_seen_{key}"] = int((seen_flags & in_period).sum())
            row[f"s_{key}"] = float((seen_flags & in_window).sum() / in_window.sum()) if in_window.sum() else np.nan
            row[f"probability_unseen_{key}"] = 0.0
            if period not in rostered[vehicle] or "+" in vehicle or vehicle not in candidates:
                continue
            partners = [partner for partner in (crew_group_of.get(vehicle, "") or "").split("+") if partner and partner != vehicle]
            regular = [partner for partner in partners if partner in units.index and partner not in rarely_seen_units[period]
                       and np.isin(day_numbers[in_period], list(run_days.get(partner, set()))).mean() >= environment.ROSTER_MIN_DAY_SHARE]
            if regular:
                row["regular_partners"] = " + ".join(regular)
                partner_flags = np.logical_or.reduce([unit_day_flags(world, partner) for partner in regular])
                new[vehicle] |= partner_flags & in_period
                row["rule"] += f"1 cross-staffed ({key}); "
            else:
                a = availability.at[vehicle, "availability"]
                enough = availability.at[vehicle, "first_due_days"] >= SYNTHETIC_ROSTER_MIN_FIRST_DUE_DAYS
                if not enough:
                    a = float(day_share[period].get(vehicle, row[f"s_{key}"]))
                    span = int(days_between[period].get(vehicle, 0))
                    if span < SYNTHETIC_ROSTER_MIN_FIRST_DUE_DAYS and a > row[f"s_{key}"]:
                        row["note"] += f"{key}: fallback day share {a:.2f} comes from a span of {span} days (implausible). "
                row["availability"] = a
                row["availability_source"] = "first-due days" if enough else f"fallback: the period's roster day share (fewer than {SYNTHETIC_ROSTER_MIN_FIRST_DUE_DAYS} first-due days)"
                s = row[f"s_{key}"]
                probability = max(0.0, (a - s) / (1 - s)) if s < 1 else 0.0
                row[f"probability_unseen_{key}"] = probability
                draw = np.random.default_rng([SYNTHETIC_ROSTER_SEED, zlib.crc32(vehicle.encode())]).random(n_days)
                new[vehicle] |= (draw < probability) & in_period
                row["rule"] += f"2 availability ({key}); "
        if vehicle in candidates:
            row.update(availability.loc[vehicle, ["first_due_days", "first_due_days_with_run"]].to_dict())
            if pd.isna(row["availability"]):
                row["availability"] = availability.at[vehicle, "availability"]
                row["availability_source"] = "first-due days (for reference)"
        if "+" in vehicle:
            row["rule"] = "3 label swap: record's roster"
        elif vehicle in SYNTHETIC_ROSTER_KEPT_AS_RECORDED:
            row["rule"] = "3 kept as recorded (research lead's decision)"
            row["note"] = SYNTHETIC_ROSTER_KEPT_AS_RECORDED[vehicle]
        elif vehicle not in candidates:
            row["rule"] = "left as recorded: class not modelled in synthetic scenarios"
        row["rule"] = row["rule"].strip("; ")
        for period, in_period in period_of_day.items():
            key = period.split()[0]
            in_window = in_period & (unit_day_flags_window(world, members[0]) if members[0] in units.index else in_period)
            if members[0] in base:
                row[f"share_in_service_record_{key}"] = float((base[members[0]] & in_window).sum() / max(in_window.sum(), 1))
                row[f"share_in_service_synthetic_{key}"] = float((new[members[0]] & in_window).sum() / max(in_window.sum(), 1))
        if members[0] in base:
            whole = unit_day_flags_window(world, members[0])
            row["share_in_service_synthetic_year"] = float((new[members[0]] & whole).sum() / max(whole.sum(), 1))
        if row["rule"].startswith("2") and row["availability_source"] == "first-due days" and row["availability"] < np.nanmin([row["s_fitting"], row["s_check"]]):
            row["note"] += "a below s: first-due days with a run are rarer than days seen (it runs mostly where it is not first due). "
        flags.update({member: new[member] for member in new})
        rows.append(row)
    table = pd.DataFrame(rows)
    service = {}
    for pool, arrays in world["service"].items():
        days = arrays["days"].copy()
        for column, unit_id in enumerate(arrays["unit_ids"]):
            if unit_id in flags:
                days[:, column] = days[:, column] | flags[unit_id]
        service[pool] = {**arrays, "days": days}
    if verbose:
        shown = table.drop(columns=["note"]).round(3)
        print(f"--- roster on synthetic days: {len(table)} rarely seen vehicles; rules {table['rule'].str.split(' ', n=1).str[0].value_counts().to_dict()}\n"
              f"{shown.to_string(index=False)}\n")
    return table, service


def unit_day_flags_window(world, unit_id):
    """The days of fiscal year 2025 inside a unit's service window (whatever the roster says).

    Input
        world, unit_id : as unit_day_flags
    Output
        One flag per day (array of bool, 365).
    Example
        unit_day_flags_window(world, "E1").sum() -> 365
    """
    pool = world["units"].set_index("unit_id").at[unit_id, "request_pool"]
    arrays = world["service"][pool]
    position = arrays["unit_ids"].index(unit_id)
    day_start = np.arange(len(arrays["days"])) * SECONDS_PER_DAY
    return (arrays["from_s"][position] < day_start + SECONDS_PER_DAY) & (arrays["to_s"][position] >= day_start)


def synthetic_world(world, templates, verbose=VERBOSE):
    """The world of synthetic scenarios: the calibrated world with the roster of synthetic days (synthetic_roster).
    The calibrated world itself is not changed.

    Input
        world, templates : from load_calibrated
        verbose          : whether to print the roster table (bool)
    Output
        A dict: every key of world, with service replaced, plus synthetic_roster (the table) and the on-view priority
        group (with_on_view).
    Example
        synthetic = synthetic_world(world, templates); simulate_calls(synthetic, templates, calls)
    """
    table, service = synthetic_roster(world, templates, verbose)
    return with_on_view({**world, "service": service, "synthetic_roster": table})


def trace_example_call(templates, scenario, result, call_id):
    """Follow one synthetic call through Part 1: its template's runs, its own runs after the move, the runs left out, the
    modelled travel of the closest units before and after the move, and what the replay sent.

    The notebook calls it for its three example calls.

    Input
        templates : the calibration's scenario (dict from load_calibrated)
        scenario  : a synthetic scenario that holds the call (from build_synthetic_scenario)
        result    : its replay (from run_synthetic)
        call_id   : the synthetic call (str)
    Output
        A dict of small tables: call (the synthetic call's row), template_runs (the template's runs, seconds, with
        generated and keep_recorded), synthetic_runs (the call's runs in the scenario), left_out (template runs not
        copied, with the reason), travel (the EXAMPLE_UNITS_SHOWN closest units of the first run with a policy decision,
        modelled travel in seconds at the template's place and time and at the new ones), simulated (the replay's
        dispatch table rows of the call).
    Example
        trace = trace_example_call(templates, scenario, result, "040125-0012"); trace["travel"]
    """
    call = scenario["calls"][scenario["calls"]["call_id"] == call_id]
    template = call["template_incident_id"].iloc[0]
    template_rows = templates["runs"].index[templates["runs"]["incident_id"] == template]
    rows = scenario["runs"].index[scenario["runs"]["incident_id"] == call_id]
    flags = lambda source, labels: pd.DataFrame({"generated": source["generated"].loc[labels],                     # noqa: E731
                                                 "keep_recorded": source["keep_recorded"].loc[labels]})
    decided = [row for row in rows if not scenario["keep_recorded"][row]]
    travel = pd.DataFrame()
    if decided:
        after = scenario["travel"].loc[decided[0]].dropna()
        before = templates["travel"].loc[scenario["template_row"][decided[0]]].dropna()
        shown = before.nsmallest(EXAMPLE_UNITS_SHOWN).index.union(after.nsmallest(EXAMPLE_UNITS_SHOWN).index)
        travel = pd.DataFrame({"template place and time": before.reindex(shown), "new place and time": after.reindex(shown)}).sort_values("new place and time")
        travel.index.name = f"unit (pool {scenario['runs'].at[decided[0], 'request_pool']})"
    return {"call": call, "template_runs": templates["runs"].loc[template_rows].join(flags(templates, template_rows)),
            "synthetic_runs": scenario["runs"].loc[rows].join(flags(scenario, rows)).assign(template_row=scenario["template_row"].loc[rows]),
            "left_out": scenario["dropped"][scenario["dropped"]["call_id"] == call_id], "travel": travel.round(1),
            "simulated": result["table"].loc[rows, ["incident_id", "unit_id", "request_pool", "call_received_at", "dispatched_at", "enroute_at",
                                                    "arrived_at", "cleared_at"]]}

# ----------------------------------------------------------------------------------------------------------------------
# Part 2: test V5a, the extra delay when the closest suppression unit is busy
# ----------------------------------------------------------------------------------------------------------------------

def commitment_index(unit_ids, starts, ends):
    """Index each unit's committed intervals so that "committed at moment t" is one binary search.

    Input
        unit_ids : the unit of each run (array of str)
        starts   : each run's dispatch, seconds since DAY_ZERO (array)
        ends     : each run's clear, seconds (array; NaN = never cleared, skipped)
    Output
        A dict unit id -> (sorted starts, running maximum of the ends in that order) (arrays).
    Example
        commitment_index(np.array(["E1", "E1"]), np.array([0.0, 50.0]), np.array([100.0, 60.0]))["E1"] -> ([0, 50], [100, 100])
    """
    table = pd.DataFrame({"unit_id": unit_ids, "start": starts, "end": ends}).dropna().sort_values(["unit_id", "start"])
    return {unit_id: (part["start"].to_numpy(), np.maximum.accumulate(part["end"].to_numpy())) for unit_id, part in table.groupby("unit_id")}


def committed_at(index, unit_ids, moments):
    """Tell whether each unit was committed to an incident at a moment: a run of it started before the moment and clears
    after it (dispatch < t < clear).

    The moment is the call's first dispatch, so a run of the same call never started before it: the flag counts other
    incidents only. A run dispatched in the very same second as the call is not counted.

    Input
        index    : the dict from commitment_index
        unit_ids : the unit of each case (array of str)
        moments  : the moment of each case, seconds (array)
    Output
        One flag per case (array of bool).
    Example
        committed_at(commitment_index(["E1"], [0.0], [100.0]), np.array(["E1", "E1"]), np.array([50.0, 150.0])) -> [True, False]
    """
    flags = np.zeros(len(moments), dtype=bool)
    for unit_id in pd.unique(unit_ids):
        if unit_id not in index:
            continue
        cases = np.flatnonzero(unit_ids == unit_id)
        starts, ends = index[unit_id]
        last = np.searchsorted(starts, moments[cases], side="left") - 1
        flags[cases] = (last >= 0) & (ends[np.maximum(last, 0)] > moments[cases])
    return flags


def closest_unit_cases(world, reference, verbose=VERBOSE):
    """Build the V5a table: for every call with a first suppression arrival in the record and in the calibration replay,
    its closest suppression unit, whether that unit was busy, and three times from the call.

    - closest unit: among the suppression units in service at the call's first recorded dispatch (the roster's service
      arrays, plus the suppression units the record sent to the call, which were staffed), the one with the least
      modelled travel from its home position (the fitted model of its travel group and the call's priority group, no
      travel spread). Two rules (CLOSEST_RULES): as specified, and among the units the agency line allows for the call.
    - busy: the unit was committed to another incident at the call's first dispatch, in the record (repaired runs) and
      in the replay's own run of events (the replay's first dispatch of the call).
    - times from the call received, in minutes: the record's first suppression arrival, the replay's, and the
      distance-only time = en-route time of the record's first-arriving suppression unit (call received to dispatch
      plus its turnout) + the closest unit's modelled travel from home.

    Input
        world     : the world from load_calibrated
        reference : the calibration replay (dict from replay_calibration)
        verbose   : whether to print the table and the counts (bool)
    Output
        One row per call and rule (DataFrame): closest_rule, incident_id, period, structure_fire, fire_type,
        closest_unit, closest_travel_s, busy_record, busy_replay, record_min, replay_min, distance_only_min,
        first_unit_record, first_unit_at_scene, first_unit_replay.
    Example
        cases = closest_unit_cases(world, reference); cases.groupby("closest_rule")["busy_record"].mean()
    """
    record, runs, units, service = world["dispatches"], world["runs"], world["units"], world["service"]
    record_outcomes = measures.incident_outcomes(record, verbose=False)
    replay_outcomes = measures.incident_outcomes(reference["table"], verbose=False).reindex(record_outcomes.index)
    both = record_outcomes["first_suppression_min"].notna() & replay_outcomes["first_suppression_min"].notna()
    suppression = record["unit_class"] == SUPPRESSION_CLASS
    arrived = record[suppression & record["arrived_at"].notna()].sort_values(["incident_id", "arrived_at"], kind="stable")
    first_arrival = arrived.reset_index().groupby("incident_id").first()
    enroute_s = runs.loc[first_arrival["index"], "enroute_at"].set_axis(first_arrival.index)
    calls = record_outcomes.index[both.to_numpy() & record_outcomes.index.isin(enroute_s.dropna().index)]
    first_row = runs.sort_values("dispatched_at", kind="stable").reset_index().groupby("incident_id").first()["index"].loc[calls]
    dispatch_s, call_s = runs.loc[first_row, "dispatched_at"].to_numpy(), runs.loc[first_row, "call_received_at"].to_numpy()

    fleet = units[units["unit_class"] == SUPPRESSION_CLASS].reset_index(drop=True)
    unit_ids = fleet["unit_id"].to_numpy()
    in_service = np.zeros((len(calls), len(fleet)), dtype=bool)
    for pool in fleet["request_pool"].unique():
        columns = pd.Index(unit_ids).get_indexer(service[pool]["unit_ids"])
        for position, moment in enumerate(dispatch_s):
            in_service[position, columns] |= environment.in_service_at(service, pool, moment)
    sent = record[suppression & record["incident_id"].isin(calls)]
    in_service[pd.Index(calls).get_indexer(sent["incident_id"]), pd.Index(unit_ids).get_indexer(sent["unit_id"])] = True
    network = world["network_seconds"].loc[first_row, unit_ids].to_numpy()
    priority = world["priority_group"].loc[first_row].to_numpy()
    travel = np.full(network.shape, np.nan)
    for group in pd.unique(priority):
        rows = priority == group
        for column, unit_id in enumerate(unit_ids):
            travel[rows, column] = world["response_models"][group][unit_id](network[rows, column])
    record_position = pd.Series(np.arange(len(runs)), index=runs.index).loc[first_row].to_numpy()
    call_in_gfr = (record.loc[first_row, "jurisdiction"] == GFR_LABEL).to_numpy()
    allowed = np.zeros_like(in_service)
    for column, (pool, agency) in enumerate(zip(fleet["request_pool"], fleet["unit_agency"])):
        may_cross = world["record"]["aid_runs"].get(pool)
        allowed[:, column] = ((agency == GFR_LABEL) == call_in_gfr) | (np.zeros(len(calls), bool) if may_cross is None else may_cross[record_position])

    replay = reference["replay"]
    replay_incident = reference["scenario"]["runs"]["incident_id"]
    replay_dispatch_s = replay["dispatched_at"].groupby(replay_incident.to_numpy()).min().reindex(calls).to_numpy()
    record_index = commitment_index(runs["unit_id"].to_numpy(dtype=object), runs["dispatched_at"].to_numpy(), runs["cleared_at"].to_numpy())
    replay_index = commitment_index(replay["unit_id"].to_numpy(dtype=object), replay["dispatched_at"].to_numpy(), replay["cleared_at"].to_numpy())
    replay_table = reference["table"]
    replay_first = (replay_table[(replay_table["unit_class"] == SUPPRESSION_CLASS) & replay_table["arrived_at"].notna()]
                    .sort_values(["incident_id", "arrived_at"], kind="stable").groupby("incident_id")["unit_id"].first())
    pieces = []
    for rule, mask in [("as specified", in_service), ("agency line", in_service & allowed)]:
        ranked = np.where(mask & np.isfinite(travel), travel, np.inf)
        best = np.argmin(ranked, axis=1)                         # ties go to the unit listed first, as in closest_unit
        found = np.isfinite(ranked[np.arange(len(calls)), best])
        closest, closest_travel = unit_ids[best], ranked[np.arange(len(calls)), best]
        piece = pd.DataFrame({"closest_rule": rule, "incident_id": calls, "period": record_outcomes.loc[calls, "period"].to_numpy(),
                              "structure_fire": record_outcomes.loc[calls, "structure_fire"].to_numpy(),
                              "fire_type": record_outcomes.loc[calls, "protocol"].astype(str).str.startswith(FIRE_PROTOCOL_LETTER).to_numpy(),
                              "closest_unit": closest, "closest_travel_s": closest_travel,
                              "busy_record": committed_at(record_index, closest, dispatch_s),
                              "busy_replay": committed_at(replay_index, closest, replay_dispatch_s),
                              "record_min": record_outcomes.loc[calls, "first_suppression_min"].to_numpy(),
                              "replay_min": replay_outcomes.loc[calls, "first_suppression_min"].to_numpy(),
                              "distance_only_min": (enroute_s.loc[calls].to_numpy() - call_s + closest_travel) / 60,
                              "first_unit_record": first_arrival.loc[calls, "unit_id"].astype(str).to_numpy(),
                              "first_unit_at_scene": first_arrival.loc[calls, "at_scene_on_dispatch"].astype(bool).to_numpy(),
                              "first_unit_replay": replay_first.reindex(calls).astype(str).to_numpy()})
        pieces.append(piece[found])
    cases = pd.concat(pieces, ignore_index=True)
    show_table("V5a cases: one row per call and closest-unit rule", cases, verbose)
    if verbose:
        print(f"calls with a first suppression arrival in the record and the replay: {int(both.sum()):,}; without an en-route time of the "
              f"first-arriving unit (left out): {int(both.sum()) - len(calls)}\n"
              f"{cases.assign(first_unit_is_closest=cases['closest_unit'] == cases['first_unit_record']).groupby('closest_rule').agg(calls=('incident_id', 'size'), busy_record=('busy_record', 'mean'), busy_replay=('busy_replay', 'mean'), first_unit_is_closest=('first_unit_is_closest', 'mean'), first_unit_at_scene=('first_unit_at_scene', 'mean')).round(3).to_string()}\n")
    return cases


def bootstrap_extra_delay(record_gap, replay_gap, busy, rng):
    """Bootstrap the extra delay of the busy stratum over the free stratum, record and replay, over calls.

    The extra delay is mean(gap | busy) - mean(gap | free), where gap is a time minus the call's distance-only time.
    Calls are resampled with replacement within each stratum (BOOTSTRAP_RESAMPLES times), the same calls for the
    record and the replay, so the replay-minus-record difference is paired.

    Input
        record_gap, replay_gap : record and replay time minus distance-only time per call, minutes (arrays)
        busy                   : the record's busy flag per call (array of bool)
        rng                    : the seeded generator (numpy Generator)
    Output
        A dict name -> (estimate, ci_low, ci_high) for "record", "replay" and "replay minus record".
    Example
        bootstrap_extra_delay(np.array([0., 1, 3, 4]), np.array([0., 1, 2, 3]), np.array([False, False, True, True]), rng)["record"][0] -> 3.0
    """
    busy_rows, free_rows = np.flatnonzero(busy), np.flatnonzero(~busy)
    estimate = {"record": record_gap[busy_rows].mean() - record_gap[free_rows].mean(),
                "replay": replay_gap[busy_rows].mean() - replay_gap[free_rows].mean()}
    estimate["replay minus record"] = estimate["replay"] - estimate["record"]
    draws = np.empty((BOOTSTRAP_RESAMPLES, 3))
    for number in range(BOOTSTRAP_RESAMPLES):
        busy_draw, free_draw = rng.choice(busy_rows, len(busy_rows)), rng.choice(free_rows, len(free_rows))
        record_extra = record_gap[busy_draw].mean() - record_gap[free_draw].mean()
        replay_extra = replay_gap[busy_draw].mean() - replay_gap[free_draw].mean()
        draws[number] = record_extra, replay_extra, replay_extra - record_extra
    tail = (1 - CONFIDENCE_LEVEL) / 2
    low, high = np.quantile(draws, [tail, 1 - tail], axis=0)
    return {name: (estimate[name], low[position], high[position]) for position, name in enumerate(estimate)}


def summarize_busy_cases(cases, verbose=VERBOSE):
    """Summarize the V5a table: per closest-unit rule, call group (all calls, structure fires, fire-type calls), period
    and stratum (closest unit free or busy by the record's flag), the counts, the three times, the errors against the
    record and the agreement on free or busy; and the extra delay of the busy stratum with bootstrap intervals, three ways:
    - record's busy flag, times relative to distance-only (time minus the call's distance-only time): record, replay
      and replay minus record, paired over the same calls (seed BOOTSTRAP_SEED);
    - record's busy flag, the times themselves (no distance-only adjustment): the same three (BOOTSTRAP_SEED_UNADJUSTED);
    - replay's busy flag: the replay's extra delay, relative to distance-only and unadjusted (BOOTSTRAP_SEED_REPLAY_FLAG).
    Each comparison draws from its own generator, so adding one leaves the others' intervals unchanged.

    Input
        cases   : the table from closest_unit_cases
        verbose : whether to print the headline table (bool)
    Output
        A tidy table (DataFrame): closest_rule, call_group, period, stratum ("closest free (record's flag)", "closest
        busy (record's flag)", "busy minus free (record's flag)", "busy minus free (replay's flag)"), metric, value,
        ci_low, ci_high, n. Metrics of the first two strata: calls, mean and median of record_min, replay_min and
        distance_only_min, mae_replay_vs_record_min, mae_distance_only_vs_record_min, share_replay_agrees_on_busy.
        "busy minus free (record's flag)": extra_delay_vs_distance_only_record_min, _replay_min, _replay_minus_record_min
        and extra_delay_unadjusted_record_min, _replay_min, _replay_minus_record_min. "busy minus free (replay's flag)":
        extra_delay_vs_distance_only_replay_min, extra_delay_unadjusted_replay_min.
    Example
        summary = summarize_busy_cases(cases)
        summary.query("metric == 'extra_delay_unadjusted_record_min' and period == 'whole year'")
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rng_unadjusted, rng_replay_flag = np.random.default_rng(BOOTSTRAP_SEED_UNADJUSTED), np.random.default_rng(BOOTSTRAP_SEED_REPLAY_FLAG)
    groups = {"all calls": None, "structure fires": "structure_fire", "fire-type calls (F protocols)": "fire_type"}
    no_estimate = {name: (np.nan, np.nan, np.nan) for name in ["record", "replay", "replay minus record"]}
    rows = []
    for rule, by_rule in cases.groupby("closest_rule", sort=False):
        for group, flag in groups.items():
            for period in V5A_PERIODS:
                part = by_rule[((by_rule["period"] == period) | (period == "whole year")) & (True if flag is None else by_rule[flag])]
                key = {"closest_rule": rule, "call_group": group, "period": period}
                for stratum, selected in [("closest free (record's flag)", part[~part["busy_record"]]), ("closest busy (record's flag)", part[part["busy_record"]])]:
                    stats = {"calls": len(selected),
                             **{f"{name}_{column}": getattr(selected[column], name)() for column in ["record_min", "replay_min", "distance_only_min"]
                                for name in ["mean", "median"]},
                             "mae_replay_vs_record_min": (selected["replay_min"] - selected["record_min"]).abs().mean(),
                             "mae_distance_only_vs_record_min": (selected["distance_only_min"] - selected["record_min"]).abs().mean(),
                             "share_replay_agrees_on_busy": (selected["busy_replay"] == selected["busy_record"]).mean()}
                    rows += [{**key, "stratum": stratum, "metric": metric, "value": value, "ci_low": np.nan, "ci_high": np.nan, "n": len(selected)}
                             for metric, value in stats.items()]
                record_time, replay_time = part["record_min"].to_numpy(), part["replay_min"].to_numpy()
                distance_only = part["distance_only_min"].to_numpy()
                comparisons = [("busy minus free (record's flag)", "vs_distance_only", record_time - distance_only, replay_time - distance_only,
                                part["busy_record"].to_numpy(), rng, ["record", "replay", "replay minus record"]),
                               ("busy minus free (record's flag)", "unadjusted", record_time, replay_time,
                                part["busy_record"].to_numpy(), rng_unadjusted, ["record", "replay", "replay minus record"]),
                               ("busy minus free (replay's flag)", "vs_distance_only", record_time - distance_only, replay_time - distance_only,
                                part["busy_replay"].to_numpy(), rng_replay_flag, ["replay"]),
                               ("busy minus free (replay's flag)", "unadjusted", record_time, replay_time,
                                part["busy_replay"].to_numpy(), rng_replay_flag, ["replay"])]
                for stratum, adjustment, record_gap, replay_gap, busy, generator, kept in comparisons:
                    enough = min(int(busy.sum()), int((~busy).sum())) >= MIN_CALLS_PER_STRATUM
                    extra = bootstrap_extra_delay(record_gap, replay_gap, busy, generator) if enough else no_estimate
                    for name in kept:
                        value, low, high = extra[name]
                        rows.append({**key, "stratum": stratum, "metric": f"extra_delay_{adjustment}_{name.replace(' ', '_')}_min", "value": value,
                                     "ci_low": low, "ci_high": high, "n": len(part)})
    summary = pd.DataFrame(rows)
    if verbose:
        headline = summary[summary["metric"].str.startswith("extra_delay") | summary["metric"].isin(["calls", "mae_replay_vs_record_min",
                                                                                                       "mae_distance_only_vs_record_min"])]
        print(f"--- V5a: extra delay when the closest suppression unit is busy (minutes)\n{headline.round(3).to_string(index=False)}\n")
    return summary


# ----------------------------------------------------------------------------------------------------------------------
# Part 3: test V5b, GFR Station 9
# ----------------------------------------------------------------------------------------------------------------------

def station_locations(verbose=VERBOSE):
    """Read the GFR station layer (2022): station number and location.

    Input
        verbose : whether to print the table (bool)
    Output
        One row per station (DataFrame): station (int), address, longitude, latitude (degrees).
    Example
        station_locations().set_index("station").loc[9, "address"] -> '4213 SW 30TH AVE'
    """
    layer = gpd.read_file(GFR_STATIONS_GPKG).to_crs("EPSG:4326")
    stations = pd.DataFrame({"station": layer["FACILITYID"].astype(int), "address": layer["FULLADDR"],
                             "longitude": layer.geometry.x, "latitude": layer.geometry.y}).sort_values("station").reset_index(drop=True)
    show_table("GFR stations, 2022 layer (input)", stations, verbose)
    return stations


def load_city_responses(verbose=VERBOSE):
    """Load the city's open record of GFR responses (one row per incident, one unit) with its point and month.

    Input
        verbose : whether to print the input and the parsed table (bool)
    Output
        One row per incident (DataFrame): incident_id, response_at (datetime), month (period), problem ("EMS", "FIRE",
        "ALM", "HAZ", "SVC"), unit ("Q9"), longitude, latitude (degrees, parsed from "POINT(lon lat)").
    Example
        load_city_responses().shape -> (200338, 7)
    """
    raw = pd.read_parquet(CITY_RESPONSES_PARQUET)
    show_table("city record of GFR responses (input)", raw, verbose)
    point = raw["geo_reference"].str.extract(r"POINT\(\s*(?P<longitude>-?[\d.]+)\s+(?P<latitude>-?[\d.]+)\s*\)").astype(float)
    responses = pd.DataFrame({"incident_id": raw["master_incident_number"], "response_at": pd.to_datetime(raw["response_date"]),
                              "problem": raw["problem"], "unit": raw["unit"], "longitude": point["longitude"], "latitude": point["latitude"]})
    responses["month"] = responses["response_at"].dt.to_period("M")
    show_table("city record, parsed", responses, verbose)
    return responses


def check_placeholder_months(responses, verbose=VERBOSE):
    """Count, per month around PLACEHOLDER_MONTHS, the incidents, their distinct points and the share at the most common
    point, to confirm the months whose incidents all sit on one placeholder point.

    Input
        responses : the city record (from load_city_responses)
        verbose   : whether to print the table (bool)
    Output
        One row per month from one month before to one month after (DataFrame): month, incidents, distinct_points,
        share_at_most_common_point, placeholder (bool, inside PLACEHOLDER_MONTHS).
    Example
        check_placeholder_months(responses).query("placeholder")["distinct_points"].max() -> 1
    """
    start, end = pd.Period(PLACEHOLDER_MONTHS[0], "M"), pd.Period(PLACEHOLDER_MONTHS[1], "M")
    near = responses[(responses["month"] >= start - 1) & (responses["month"] <= end)]
    points = near["longitude"].round(6).astype(str) + " " + near["latitude"].round(6).astype(str)
    table = (pd.DataFrame({"month": near["month"], "point": points}).groupby("month")["point"]
             .agg(incidents="size", distinct_points="nunique", share_at_most_common_point=lambda p: p.value_counts(normalize=True).iloc[0]).reset_index())
    table["placeholder"] = (table["month"] >= start) & (table["month"] < end)
    if verbose:
        print(f"--- months around the placeholder point\n{table.round(3).to_string(index=False)}\n")
    return table


def station_of_responses(responses):
    """Give each response the station of its unit: the number in an engine, quint, squad, ladder, tower or truck label
    (STATION_LABEL_PATTERN), with SQ2 of June 2014 to November 2017 placed at the Station 9 site (SQUAD_AT_STATION9, an
    assumption); other labels (chiefs, hazmat, airport, community paramedicine, ...) have no station.

    Input
        responses : the city record (DataFrame with unit and response_at)
    Output
        The station number of each response (Series of nullable int, missing when none).
    Example
        station_of_responses(pd.DataFrame({"unit": ["Q9", "DC1"], "response_at": pd.to_datetime(["2020-01-01"] * 2)})).tolist() -> [9, <NA>]
    """
    station = responses["unit"].str.extract(STATION_LABEL_PATTERN, expand=False).astype(float).astype("Int64")
    label, start, end = SQUAD_AT_STATION9
    squad = (responses["unit"] == label) & (responses["response_at"] >= start) & (responses["response_at"] < end)
    station[squad] = STATION9_NUMBER
    return station


def network_seconds_between(world, from_lon, from_lat, to_lon, to_lat):
    """Free-flow network seconds from points to points on the project's road network (nearest nodes, fastest path).

    The record side of V5b measures the responding unit's station to the incident with it.

    Input
        world              : the world (graph, seconds_from_node, node_position)
        from_lon, from_lat : the origins, degrees (arrays of equal length; few distinct origins)
        to_lon, to_lat     : the destinations, degrees (arrays of the same length)
    Output
        The seconds (array of float).
    Example
        network_seconds_between(world, [-82.387], [29.626], [-82.39], [29.63]) -> about [70.]
    """
    origins = np.asarray(ox.distance.nearest_nodes(world["graph"], X=np.asarray(from_lon, float), Y=np.asarray(from_lat, float)), dtype="int64")
    targets = np.asarray(ox.distance.nearest_nodes(world["graph"], X=np.asarray(to_lon, float), Y=np.asarray(to_lat, float)), dtype="int64")
    target_positions = world["node_position"].loc[targets].to_numpy()
    seconds = np.full(len(origins), np.nan)
    for origin in np.unique(origins):
        rows = origins == origin
        seconds[rows] = world["seconds_from_node"](int(origin))[target_positions[rows]]
    return seconds


def period_years(start, end):
    """Length of a period in years, without the placeholder months.

    Input
        start, end : the period (str dates, end exclusive), e.g. "2014-06-01", "2017-11-01"
    Output
        Years (float), e.g. 41 months / 12 = 3.42 for the squad-only period.
    Example
        period_years("2012-01-01", "2014-06-01") -> 2.4167
    """
    months = pd.period_range(start, pd.Timestamp(end) - pd.Timedelta(days=1), freq="M")
    placeholder = pd.period_range(PLACEHOLDER_MONTHS[0], pd.Timestamp(PLACEHOLDER_MONTHS[1]) - pd.Timedelta(days=1), freq="M")
    return len(months.difference(placeholder)) / MONTHS_PER_YEAR


def city_record_around_station9(world, responses, stations, verbose=VERBOSE):
    """Describe the city record around Station 9 per period: incidents per year, who answered, and how far the
    responding unit's station is from the incident on the road network.

    Area: incidents within each radius of AREA_RADII_KM (straight line) of Station 9's location in the 2022 layer.
    Periods: CITY_PERIODS without the placeholder months. The responding unit's station comes from station_of_responses;
    a station missing from the 2022 layer (E10) has no location.

    Input
        world     : the world (road network)
        responses : the city record (from load_city_responses)
        stations  : the station layer (from station_locations)
        verbose   : whether to print the per-incident table and the summary (bool)
    Output
        Two tables. summary (DataFrame, tidy): radius_km, period, problem_group, metric, station, value, n. Metrics:
        incidents, incidents_per_year, share_answered (one row per station, "none" for no station, "9" for Station 9),
        share_station_without_location, mean_network_s, median_network_s (from the responding unit's station, over
        incidents whose station has a location). incidents (DataFrame, one row per incident in the widest area):
        incident_id, period, problem, unit, station, distance_km, network_s.
    Example
        summary, incidents = city_record_around_station9(world, responses, stations)
    """
    station9 = stations.set_index("station").loc[STATION9_NUMBER]
    table = responses.copy()
    table["period"] = None
    for period, (start, end) in CITY_PERIODS.items():
        table.loc[(table["response_at"] >= start) & (table["response_at"] < end), "period"] = period
    placeholder = (table["response_at"] >= PLACEHOLDER_MONTHS[0]) & (table["response_at"] < PLACEHOLDER_MONTHS[1])
    table = table[table["period"].notna() & ~placeholder].copy()
    table["distance_km"] = environment.straight_line_km(np.full(len(table), station9["longitude"]), np.full(len(table), station9["latitude"]),
                                                        table["longitude"].to_numpy(), table["latitude"].to_numpy())
    table = table[table["distance_km"] <= max(AREA_RADII_KM)].copy()
    table["station"] = station_of_responses(table)
    located = stations.set_index("station")
    has_location = table["station"].isin(located.index).fillna(False).astype(bool).to_numpy()
    table["network_s"] = np.nan
    table.loc[has_location, "network_s"] = network_seconds_between(
        world, located.loc[table.loc[has_location, "station"].astype(int), "longitude"].to_numpy(),
        located.loc[table.loc[has_location, "station"].astype(int), "latitude"].to_numpy(),
        table.loc[has_location, "longitude"].to_numpy(), table.loc[has_location, "latitude"].to_numpy())
    incidents = table[["incident_id", "period", "problem", "unit", "station", "distance_km", "network_s"]].reset_index(drop=True)
    show_table("city record: incidents near Station 9 with the responding unit's station and network seconds", incidents, verbose)
    rows = []
    for radius in AREA_RADII_KM:
        for period, (start, end) in CITY_PERIODS.items():
            for group in CITY_PROBLEM_GROUPS:
                part = incidents[(incidents["distance_km"] <= radius) & (incidents["period"] == period) & ((incidents["problem"] == group) | (group == "all"))]
                key = {"radius_km": radius, "period": period, "problem_group": group}
                shares = part["station"].astype(object).where(part["station"].notna(), "none").astype(str).value_counts(normalize=True)
                rows += [{**key, "metric": "incidents", "station": "", "value": len(part), "n": len(part)},
                         {**key, "metric": "incidents_per_year", "station": "", "value": len(part) / period_years(start, end), "n": len(part)}]
                rows += [{**key, "metric": "share_answered", "station": station, "value": share, "n": len(part)} for station, share in shares.items()]
                if str(STATION9_NUMBER) not in shares.index:
                    rows.append({**key, "metric": "share_answered", "station": str(STATION9_NUMBER), "value": 0.0, "n": len(part)})
                rows += [{**key, "metric": "share_station_without_location", "station": "",
                          "value": float((part["station"].notna() & part["network_s"].isna()).mean()), "n": len(part)},
                         {**key, "metric": "mean_network_s", "station": "", "value": part["network_s"].mean(), "n": int(part["network_s"].notna().sum())},
                         {**key, "metric": "median_network_s", "station": "", "value": part["network_s"].median(), "n": int(part["network_s"].notna().sum())}]
    summary = pd.DataFrame(rows)
    if verbose:
        headline = summary[summary["metric"].isin(["incidents_per_year", "mean_network_s", "median_network_s"])
                           | ((summary["metric"] == "share_answered") & summary["station"].isin([str(STATION9_NUMBER), "none"]))]
        print(f"--- city record around Station 9\n"
              f"{headline.pivot_table(index=['radius_km', 'problem_group', 'metric', 'station'], columns='period', values='value', sort=False).round(3).to_string()}\n")
    return summary, incidents


def remove_units(world, scenario, unit_ids, verbose=VERBOSE):
    """Take units out of the fleet of a calibrated scenario, keeping every other input and every random draw the same.

    The units leave every pool's service arrays, so no policy decision lists them and their recorded runs lose the
    "recorded unit counts as staffed" exception. Runs that kept their recorded unit and times with a removed unit (a
    unit already at the scene, or a run whose pool had no allowed unit) become ordinary requests of their pool
    (as_ordinary_requests); a run of a removed unit that no other unit may answer (no location, or no other unit of
    its pool in service and allowed) is released at its dispatch moment and ends without a unit. The fates of the
    recorded groups are recomputed (call_fates); the generated groups keep their fates. Each run keeps its own travel
    quantile.

    Input
        world    : the world from load_calibrated
        scenario : the calibration's scenario (the templates)
        unit_ids : the units to remove (list of str), e.g. ["E9", "L9", "Q9"]
        verbose  : whether to print the counts (bool)
    Output
        Three objects: world_view (dict, the world without the units in its service arrays and fleet), scenario_view
        (dict, the scenario with the converted runs and recomputed fates), info (dict: runs_of_removed_units,
        kept_runs_converted, runs_left_without_allowed_unit).
    Example
        world_view, scenario_view, info = remove_units(world, templates, ["E9", "L9", "Q9"])
    """
    removed = set(unit_ids)
    service = {}
    for pool, arrays in world["service"].items():
        keep = np.array([unit_id not in removed for unit_id in arrays["unit_ids"]])
        service[pool] = {"unit_ids": [unit_id for unit_id, flag in zip(arrays["unit_ids"], keep) if flag], "from_s": arrays["from_s"][keep],
                         "to_s": arrays["to_s"][keep], "days": arrays["days"][:, keep], "hour_from": arrays["hour_from"][:, keep],
                         "hour_to": arrays["hour_to"][:, keep]}
    world_view = {**world, "service": service, "units": world["units"][~world["units"]["unit_id"].isin(removed)].reset_index(drop=True),
                  "crew_partners": {unit: [p for p in partners if p not in removed] for unit, partners in world["crew_partners"].items() if unit not in removed}}
    runs = scenario["runs"]
    recorded_removed = runs["unit_id"].isin(removed).to_numpy()
    converted = scenario["keep_recorded"].to_numpy() & recorded_removed
    runs_view = as_ordinary_requests(runs, converted)
    keep = scenario["keep_recorded"] & ~converted
    columns = {pool: scenario["travel"].columns.get_indexer(arrays["unit_ids"]) for pool, arrays in service.items()}
    travel = scenario["travel"].to_numpy()
    no_allowed = np.array([pool not in columns or np.isnan(travel[position, columns[pool]]).all() for position, pool in enumerate(runs["request_pool"])])
    stranded = no_allowed & recorded_removed & ~keep.to_numpy()   # no other unit may go (in 2025: one run of a call without a location)
    runs_view.loc[stranded, "unit_id"] = pd.NA                    # the removed unit may not stand in ...
    runs_view.loc[stranded, "arrived_at"] = np.nan                # ... so the run is released at its dispatch moment, without a unit
    runs_view.loc[stranded, "cleared_at"] = runs_view.loc[stranded, "dispatched_at"]
    fates = {key: fate for key, fate in scenario["fates"].items() if len(key) == 3}
    fates.update(environment.call_fates(runs_view, keep | scenario["generated"]))
    scenario_view = {**scenario, "runs": runs_view, "keep_recorded": keep, "kept_by_rule": scenario["kept_by_rule"] & ~converted, "fates": fates}
    info = {"runs_of_removed_units": int(recorded_removed.sum()), "kept_runs_converted": int(converted.sum()),
            "runs_left_without_allowed_unit": int(stranded.sum())}
    if verbose:
        print(f"--- units removed from the fleet: {sorted(removed)}; {info}\n")
    return world_view, scenario_view, info


def first_suppression_arrivals(table):
    """The first-arriving suppression unit of each call in a dispatch table, with its minutes from the call.

    Input
        table : a dispatch table (DataFrame with incident_id, unit_id, unit_class, call_received_at, arrived_at)
    Output
        One row per call with a suppression arrival (DataFrame indexed by incident_id): unit_id, minutes.
    Example
        first_suppression_arrivals(reference["table"]).head()
    """
    arrived = table[(table["unit_class"] == SUPPRESSION_CLASS) & table["arrived_at"].notna()].sort_values(["incident_id", "arrived_at"], kind="stable")
    first = arrived.groupby("incident_id").first()
    return pd.DataFrame({"unit_id": first["unit_id"].astype(str),
                         "minutes": (first["arrived_at"] - first["call_received_at"]).dt.total_seconds() / 60})


def station9_area_summary(world, stations, with_table, without_table, station9_units):
    """Compare two replays for the calls around Station 9: who arrives first, the first suppression arrival, and the
    network seconds from the first-arriving suppression unit's home.

    station9_simulation calls it once per variant of STATION9_VARIANTS.

    Input
        world          : the world from load_calibrated (record, network seconds)
        stations       : the station layer (from station_locations)
        with_table     : the dispatch table of the replay with the variant's Station 9 units (DataFrame)
        without_table  : the dispatch table of the replay with no Station 9 unit (DataFrame)
        station9_units : the units counted as "from Station 9" in the with-run (list of str), e.g. ["L9", "Q9"]
    Output
        A tidy table (DataFrame): radius_km, call_group, metric, with_station9, without_station9, change (with minus
        without), n. Metrics: calls (with a first suppression arrival in both replays), share_first_suppression_from_station9,
        mean_first_suppression_min, median_first_suppression_min, mean_network_s_first_unit, median_network_s_first_unit.
    Example
        station9_area_summary(world, stations, reference["table"], without["table"], ["E9", "L9", "Q9"])
    """
    station9 = stations.set_index("station").loc[STATION9_NUMBER]
    record = world["dispatches"]
    first_row = record.reset_index().groupby("incident_id").first()
    first_row = first_row[first_row["incident_lon"].notna()]
    distance = pd.Series(environment.straight_line_km(np.full(len(first_row), station9["longitude"]), np.full(len(first_row), station9["latitude"]),
                                                      first_row["incident_lon"].to_numpy(), first_row["incident_lat"].to_numpy()), index=first_row.index)
    arrivals = {"with": first_suppression_arrivals(with_table), "without": first_suppression_arrivals(without_table)}
    for table in arrivals.values():
        rows = first_row.loc[table.index.intersection(first_row.index), "index"]
        positions = world["network_seconds"].columns.get_indexer(table.loc[rows.index, "unit_id"])
        values = world["network_seconds"].loc[rows].to_numpy()
        table["network_s"] = np.nan
        table.loc[rows.index, "network_s"] = np.where(positions >= 0, values[np.arange(len(rows)), np.maximum(positions, 0)], np.nan)
    output = []
    for radius in AREA_RADII_KM:
        for group, jurisdiction in SIMULATED_CALL_GROUPS.items():
            area = distance.index[(distance <= radius).to_numpy() & ((first_row["jurisdiction"] == jurisdiction).to_numpy() if jurisdiction else True)]
            calls = area.intersection(arrivals["with"].index).intersection(arrivals["without"].index)
            with_, without_ = arrivals["with"].loc[calls], arrivals["without"].loc[calls]
            metrics = {"calls": (len(calls), len(calls)),
                       "share_first_suppression_from_station9": (with_["unit_id"].isin(station9_units).mean(), without_["unit_id"].isin(station9_units).mean()),
                       "mean_first_suppression_min": (with_["minutes"].mean(), without_["minutes"].mean()),
                       "median_first_suppression_min": (with_["minutes"].median(), without_["minutes"].median()),
                       "mean_network_s_first_unit": (with_["network_s"].mean(), without_["network_s"].mean()),
                       "median_network_s_first_unit": (with_["network_s"].median(), without_["network_s"].median())}
            output += [{"radius_km": radius, "call_group": group, "metric": metric, "with_station9": a, "without_station9": b,
                        "change": a - b, "n": len(calls)} for metric, (a, b) in metrics.items()]
    return pd.DataFrame(output)


def station9_simulation(world, templates, reference, stations, verbose=VERBOSE):
    """Replay fiscal year 2025 with each variant of Station 9 (STATION9_VARIANTS) and with no Station 9 unit, and compare
    them for the calls around Station 9.

    Variants: "two companies" is the calibration replay as it is (E9 and the Q9/L9 vehicle); "one company" removes the
    Station 9 units of the types in ONE_COMPANY_REMOVED_TYPES (E9), keeping the Q9/L9 vehicle, as Station 9 mostly ran in
    2018 to 2023. Both are compared with the replay with every unit whose home is Station 9 removed. Every other input
    and every draw is the same (remove_units).

    Input
        world, templates : from load_calibrated
        reference        : the calibration replay (the "two companies" run)
        stations         : the station layer (from station_locations)
        verbose          : whether to print the counts and the table (bool)
    Output
        Three objects. summary (DataFrame, tidy): variant, radius_km, call_group, metric, with_station9, without_station9,
        change (with minus without), n (station9_area_summary per variant). runs (dict: "without" and every variant
        with removed units -> dict from run_calibration.replay_scenario plus table). info (dict: units of each run and
        the remove_units counts, replay seconds).
    Example
        summary, runs, info = station9_simulation(world, templates, reference, stations)
    """
    units = world["units"]
    station9_units = units.loc[units["home_station"] == STATION9_HOME, ["unit_id", "unit_type"]]
    removed_in = {"without": station9_units["unit_id"].tolist(), "two companies": [],
                  "one company": station9_units.loc[station9_units["unit_type"].isin(ONE_COMPANY_REMOVED_TYPES), "unit_id"].tolist()}
    runs, info = {"two companies": reference}, {}
    for name, removed in removed_in.items():
        if not removed:
            continue
        world_view, scenario_view, removal = remove_units(world, templates, removed, verbose)
        run = run_calibration.replay_scenario(world_view, scenario_view, verbose=False)
        runs[name] = {**run, "table": measures.simulated_dispatch_table(scenario_view["dispatches"], run["replay"], units, verbose=False)}
        info[name] = {"units_removed": removed, **removal, "replay_seconds": run["seconds"],
                      "runs_never_served": len(run["report"]["never_served"])}
    pieces = []
    for variant, description in STATION9_VARIANTS.items():
        kept = [unit for unit in removed_in["without"] if unit not in removed_in[variant]]
        pieces.append(station9_area_summary(world, stations, runs[variant]["table"], runs["without"]["table"], kept)
                      .assign(variant=variant, station9_units=" + ".join(kept)))
    summary = pd.concat(pieces, ignore_index=True)
    summary = summary[["variant", "station9_units", *[column for column in summary.columns if column not in ("variant", "station9_units")]]]
    if verbose:
        print(f"--- replays with each Station 9 variant against no Station 9 unit; {info}\n{summary.round(3).to_string(index=False)}\n")
    return summary, runs, info


def station9_comparison(record_summary, simulation_summary, verbose=VERBOSE):
    """Put the record's change around Station 9 beside the simulated ones (every variant), at HEADLINE_RADIUS_KM.

    Input
        record_summary     : the summary from city_record_around_station9
        simulation_summary : the summary from station9_simulation (with the variant column)
        verbose            : whether to print the table (bool)
    Output
        One row per compared quantity (DataFrame): quantity, record_value, record_definition, then for every variant
        simulated_<variant>_all_calls and simulated_<variant>_gfr_calls (variant with "_" for spaces), simulated_definition, unit.
    Example
        station9_comparison(record_summary, simulation_summary)[["quantity", "record_value", "simulated_one_company_gfr_calls"]]
    """
    record = record_summary[(record_summary["radius_km"] == HEADLINE_RADIUS_KM) & (record_summary["problem_group"] == "all")]
    value = lambda metric, period, station="": float(record[(record["metric"] == metric) & (record["period"] == period)   # noqa: E731
                                                            & (record["station"] == station)]["value"].iloc[0])
    simulated = simulation_summary[simulation_summary["radius_km"] == HEADLINE_RADIUS_KM].set_index(["variant", "call_group", "metric"])
    quantities = [("change in mean network seconds from the responding unit's station (record) / first-arriving suppression unit's home (simulation)",
                   value("mean_network_s", "after") - value("mean_network_s", "before"), "after minus before", "mean_network_s_first_unit", "change",
                   "with minus without Station 9 units", "seconds"),
                  ("change in mean network seconds (as above)", value("mean_network_s", "after") - value("mean_network_s", "squad only"),
                   f"after minus squad only (assumption: {SQUAD_AT_STATION9[0]} worked from the Station 9 site from {SQUAD_AT_STATION9[1]} "
                   f"until {SQUAD_AT_STATION9[2]}, end exclusive)", "mean_network_s_first_unit", "change", "with minus without Station 9 units", "seconds"),
                  ("share answered from Station 9", value("share_answered", "after", str(STATION9_NUMBER)),
                   "after (share of incidents whose listed unit is a Station 9 unit)", "share_first_suppression_from_station9", "with_station9",
                   "with the variant's Station 9 units (share of calls whose first-arriving suppression unit is one of them)", "share"),
                  ("change in mean first suppression arrival", np.nan, "not in the city record (no arrival times)", "mean_first_suppression_min",
                   "change", "with minus without Station 9 units", "minutes")]
    rows = []
    for quantity, record_value, record_definition, metric, column, definition, unit in quantities:
        row = {"quantity": quantity, "record_value": record_value, "record_definition": record_definition}
        for variant in STATION9_VARIANTS:
            for group, suffix in [("all calls", "all_calls"), ("GFR jurisdiction", "gfr_calls")]:
                row[f"simulated_{variant.replace(' ', '_')}_{suffix}"] = float(simulated.loc[(variant, group, metric), column])
        rows.append({**row, "simulated_definition": definition, "unit": unit})
    table = pd.DataFrame(rows)
    if verbose:
        print(f"--- V5b comparison at {HEADLINE_RADIUS_KM:.0f} km\n{table.round(3).to_string(index=False)}\n")
    return table


def refresh_station9(world, templates, reference, verbose=VERBOSE):
    """Recompute Part 3 (record side, the replays of every Station 9 variant, the comparison) and rewrite the Station 9
    files, simulator_validation.csv (V5a rows read back from v5_busy_unit.csv) and simulator_link_files.csv.

    run_all calls it; scenario_runs calls it for the one-company variant.

    Input
        world, templates : from load_calibrated
        reference        : the calibration replay (from replay_calibration)
        verbose          : whether to print every table (bool)
    Output
        A dict: record_summary, simulation_summary, comparison, validation, runs, info.
    Example
        station9 = refresh_station9(world, templates, reference)
    """
    stations = station_locations(verbose)
    responses = load_city_responses(verbose)
    check_placeholder_months(responses, verbose)
    record_summary, _ = city_record_around_station9(world, responses, stations, verbose)
    write_output(record_summary, "v5_station9_record.csv", verbose)
    simulation_summary, runs, info = station9_simulation(world, templates, reference, stations, verbose)
    write_output(simulation_summary, "v5_station9_simulation.csv", verbose)
    comparison = station9_comparison(record_summary, simulation_summary, verbose)
    write_output(comparison, "v5_station9_comparison.csv", verbose)
    validation = validation_rows(pd.read_csv(OUTPUT_DIR / "v5_busy_unit.csv"), record_summary, simulation_summary, comparison)
    write_output(validation, "simulator_validation.csv", verbose)
    write_output(describe_output_files(verbose), "simulator_link_files.csv", verbose)
    return {"record_summary": record_summary, "simulation_summary": simulation_summary, "comparison": comparison,
            "validation": validation, "runs": runs, "info": info}


# ----------------------------------------------------------------------------------------------------------------------
# Headline table, file list, and the whole pipeline
# ----------------------------------------------------------------------------------------------------------------------

def validation_rows(busy_summary, record_summary, simulation_summary, comparison):
    """Collect the headline numbers of V5a and V5b in one tidy table (simulator_validation.csv).

    Input
        busy_summary       : from summarize_busy_cases
        record_summary     : from city_record_around_station9
        simulation_summary : from station9_simulation
        comparison         : from station9_comparison
    Output
        One row per headline number (DataFrame): test_id, test_name, unit_level, method, metric, value, ci_low, ci_high,
        n, note.
    Example
        validation_rows(busy_summary, record_summary, simulation_summary, comparison).query("test_id == 'V5a'")
    """
    rows = []
    v5a = busy_summary[busy_summary["call_group"] == "all calls"]
    notes = {"extra_delay_vs_distance_only": "extra delay = mean(time - distance-only time | busy) - same | free; 95% bootstrap over calls",
             "extra_delay_unadjusted": "extra delay = mean(time | busy) - mean(time | free), no distance-only adjustment; 95% bootstrap over calls"}
    for _, line in v5a.iterrows():
        extra = line["metric"].startswith("extra_delay")
        if extra or line["metric"] in ["calls", "mae_replay_vs_record_min", "mae_distance_only_vs_record_min", "share_replay_agrees_on_busy"]:
            rows.append({"test_id": "V5a", "test_name": "extra delay when the closest suppression unit is busy",
                         "unit_level": f"call ({line['period']}, {line['stratum']})", "method": f"closest unit {line['closest_rule']}",
                         "metric": line["metric"], "value": line["value"], "ci_low": line["ci_low"], "ci_high": line["ci_high"], "n": line["n"],
                         "note": next(text for prefix, text in notes.items() if line["metric"].startswith(prefix)) if extra
                                 else "minutes; stratum by the record's busy flag"})
    record = record_summary[(record_summary["radius_km"] == HEADLINE_RADIUS_KM) & (record_summary["problem_group"] == "all")]
    for period in CITY_PERIODS:
        part = record[record["period"] == period]
        for metric, station in [("incidents_per_year", ""), ("share_answered", str(STATION9_NUMBER)), ("mean_network_s", "")]:
            line = part[(part["metric"] == metric) & (part["station"] == station)].iloc[0]
            rows.append({"test_id": "V5b", "test_name": "GFR Station 9", "unit_level": f"incident in the city record ({period})",
                         "method": f"city record, {HEADLINE_RADIUS_KM:.0f} km of Station 9", "metric": metric + (f" station {station}" if station else ""),
                         "value": line["value"], "ci_low": np.nan, "ci_high": np.nan, "n": line["n"], "note": "one listed unit per incident"})
    simulated = simulation_summary[simulation_summary["radius_km"] == HEADLINE_RADIUS_KM]
    for _, line in simulated[simulated["metric"] != "calls"].iterrows():
        for column in ["with_station9", "without_station9", "change"]:
            rows.append({"test_id": "V5b", "test_name": "GFR Station 9", "unit_level": f"call of fiscal year 2025 ({line['call_group']})",
                         "method": f"replay, {HEADLINE_RADIUS_KM:.0f} km of Station 9, {line['variant']} ({line['station9_units']}) against none",
                         "metric": f"{line['metric']} {column}", "value": line[column], "ci_low": np.nan, "ci_high": np.nan, "n": line["n"],
                         "note": "change = with minus without the Station 9 units"})
    for _, line in comparison.iterrows():
        simulated_values = ", ".join(f"{variant} {group}: {line[f'simulated_{variant.replace(' ', '_')}_{suffix}']:.3f}"
                                     for variant in STATION9_VARIANTS for group, suffix in [("all calls", "all_calls"), ("GFR calls", "gfr_calls")])
        rows.append({"test_id": "V5b", "test_name": "GFR Station 9", "unit_level": "comparison", "method": line["record_definition"],
                     "metric": line["quantity"], "value": line["record_value"], "ci_low": np.nan, "ci_high": np.nan, "n": np.nan,
                     "note": f"simulated ({line['simulated_definition']}): {simulated_values}"})
    return pd.DataFrame(rows)


def describe_output_files(verbose=VERBOSE):
    """List the output files of this module: file, what one row is, rows, columns.

    Input
        verbose : whether to print the table (bool)
    Output
        One row per file (DataFrame): file, one_row_is, rows, columns (joined by ", ").
    Example
        describe_output_files()
    """
    rows = []
    for name, meaning in OUTPUT_FILES.items():
        if name == "simulator_link_files.csv":                   # this table itself, written after it is built
            rows.append({"file": name, "one_row_is": meaning, "rows": len(OUTPUT_FILES), "columns": "file, one_row_is, rows, columns"})
            continue
        table = pd.read_csv(OUTPUT_DIR / name)
        rows.append({"file": name, "one_row_is": meaning, "rows": len(table), "columns": ", ".join(table.columns)})
    files = pd.DataFrame(rows)
    show_table("output files", files, verbose)
    return files


def run_self_checks():
    """Assert the docstring examples of the small helpers (no world needed); the notebook runs it first.

    Input
        none
    Output
        None; raises AssertionError when a helper is broken.
    Example
        run_self_checks()
    """
    positions, call_position = rows_of_templates(pd.Series(["a", "b", "a"]), np.array(["a", "b"]))
    assert positions.tolist() == [0, 2, 1] and call_position.tolist() == [0, 0, 1]
    index = commitment_index(np.array(["E1", "E1"]), np.array([0.0, 50.0]), np.array([100.0, 60.0]))
    assert committed_at(index, np.array(["E1", "E1", "E2"]), np.array([55.0, 150.0, 55.0])).tolist() == [True, False, False]
    assert not committed_at(index, np.array(["E1"]), np.array([0.0]))[0]          # a run dispatched in the same second is not counted
    runs = pd.DataFrame({"dispatched_at": [0.0], "enroute_at": [np.nan], "arrived_at": [-5.0], "cleared_at": [900.0]})
    assert as_ordinary_requests(runs, np.array([True])).iloc[0].tolist() == [0.0, 0.0, 0.0, 900.0]
    assert abs(period_years("2014-06-01", "2017-11-01") - 36 / MONTHS_PER_YEAR) < 1e-12   # 41 months less the 5 placeholder months
    labels = pd.DataFrame({"unit": ["Q9", "DC1", "SQ2", "SQ2"], "response_at": pd.to_datetime(["2020-01-01", "2020-01-01", "2015-01-01", "2013-01-01"])})
    assert station_of_responses(labels).astype(object).where(lambda s: s.notna(), None).tolist() == [9, None, STATION9_NUMBER, 2]
    extra = bootstrap_extra_delay(np.array([0.0, 1, 3, 4]), np.array([0.0, 1, 2, 3]), np.array([False, False, True, True]), np.random.default_rng(0))
    assert extra["record"][0] == 3.0 and extra["replay"][0] == 2.0 and extra["replay minus record"][0] == -1.0
    # the three V5a comparisons on 30 made-up calls: record busy 10 / free 20, replay busy 15 / free 15
    cases = pd.DataFrame({"closest_rule": "as specified", "period": "check months", "structure_fire": False, "fire_type": False,
                          "busy_record": [True] * 10 + [False] * 20, "busy_replay": [True] * 15 + [False] * 15,
                          "record_min": [8.0] * 10 + [6.0] * 20, "replay_min": [9.0] * 10 + [6.0] * 20, "distance_only_min": [7.0] * 10 + [5.5] * 20})
    busy = summarize_busy_cases(cases, verbose=False).query("call_group == 'all calls' and period == 'whole year'").set_index(["stratum", "metric"])["value"]
    expected = {("busy minus free (record's flag)", "extra_delay_vs_distance_only_record_min"): 0.5,    # (8 - 7) - (6 - 5.5)
                ("busy minus free (record's flag)", "extra_delay_unadjusted_record_min"): 2.0,          # 8 - 6
                ("busy minus free (record's flag)", "extra_delay_unadjusted_replay_min"): 3.0,          # 9 - 6
                ("busy minus free (replay's flag)", "extra_delay_unadjusted_replay_min"): 2.0,          # (10 x 9 + 5 x 6) / 15 - 6
                ("busy minus free (replay's flag)", "extra_delay_vs_distance_only_replay_min"): 1.0}    # (10 x 2 + 5 x 0.5) / 15 - 0.5
    assert all(abs(busy[key] - value) < 1e-12 for key, value in expected.items())
    example = pd.DataFrame({"dispatched_at": [0.0], "enroute_at": [60.0], "arrived_at": [30.0], "cleared_at": [900.0]})
    assert scale_on_scene(example, np.array([2.0])).iloc[0].tolist() == [0.0, 60.0, 60.0, 1740.0]   # on scene 2 x (900 - 60)
    assert as_on_view_requests(example, np.array([True]), np.array([2.0])).iloc[0].tolist() == [0.0, 0.0, 0.0, 1680.0]
    assert scale_on_scene(example, np.array([1.0])).equals(example)                                  # factor 1 changes nothing
    shifted = shift_datetimes(pd.DataFrame({"t": pd.to_datetime(["2025-01-01", None])}), np.array([86400.0, 86400.0]))
    assert shifted["t"].iloc[0] == pd.Timestamp("2025-01-02") and pd.isna(shifted["t"].iloc[1])
    print("self-checks passed")

def run_all(verbose=VERBOSE):
    """Run the three parts in order and write every output table (about 15 minutes: seven replays of the year).

    Input
        verbose : whether every step prints its inputs and outputs (bool)
    Output
        A dict of the main objects: world, templates, reference, checks, busy_cases, busy_summary, record_summary,
        simulation_summary, comparison, validation.
    Example
        outputs = run_all()
    """
    world, templates = load_calibrated(verbose)
    reference = replay_calibration(world, templates, verbose)
    calls = record_calls(world, templates, verbose)
    identity_rows, _, _ = check_identity(world, templates, reference, verbose)
    roster_table, _ = synthetic_roster(world, templates, verbose)
    write_output(roster_table, "synthetic_roster.csv", verbose)
    cost_rows, _, _ = check_default_rule_cost(world, templates, reference, calls, verbose)
    moved_rows, _ = check_moved_calls(world, templates, reference, calls, verbose)
    checks = pd.DataFrame(identity_rows + cost_rows + moved_rows)
    write_output(checks, "simulator_link_checks.csv", verbose)

    busy_cases = closest_unit_cases(world, reference, verbose)
    busy_summary = summarize_busy_cases(busy_cases, verbose)
    write_output(busy_summary, "v5_busy_unit.csv", verbose)

    station9 = refresh_station9(world, templates, reference, verbose)
    return {"world": world, "templates": templates, "reference": reference, "checks": checks, "busy_cases": busy_cases,
            "busy_summary": busy_summary, **station9}


if __name__ == "__main__":
    run_all()
