"""The replay environment: every unit of Gainesville Fire Rescue, Alachua County Fire Rescue and their partners answering
the calls of fiscal year 2025 (October 2024 to September 2025).

The module replays the year in SimPy. A call asks for units: where a documented rule exists, the units the rule names
(build_generated_scenario: inside GFR the printed response-matrix row of the call's sub-type, changed only where GFR's
practice has moved; outside GFR the county's recorded assignment for structure fires), and otherwise the units the
record shows, one request per recorded unit response, each asking for the matrix role of its recorded unit
(REQUEST_POOL_BY_TYPE). A dispatch policy chooses one of the units of the requested pool that are in service and free,
and the environment moves it with a realistic travel time and keeps track of where every unit is, including units still
driving home from their last call. Each call follows its recorded fate: how many units of each pool arrive, and when
the others are released.

Three objects connect the environment to the rest of the package:
- The world is a dict that build_world fills once. It holds the record, the units, the road travel times and every
  fitted input: the roster, the travel model and travel spread of each travel group and priority group, the drive home,
  the aerial penalty, the crew groups and the call types that may get a unit from the other agency.
- A scenario is a dict that holds the runs to simulate. world["record"] holds the 2025 record as a scenario with its
  recorded requests; build_generated_scenario turns it into the scenario of the departments' rules.
- A policy is a function policy(world, scenario, run, available_units, travel_s) that returns the unit to send, or
  None to let the run wait. simulate(world, scenario, policy) runs a scenario under a policy.

The same code also replays the engine-and-quint table of the earlier engine study (load_engine_record) with that
study's settings and must reproduce the earlier simulator exactly: the port check of run_calibration.

Known limits, each marked where it acts:
- A chief who holds two incidents at once in the record cannot do so in the replay; the second run waits.
- The drive home is fitted on suppression units and shared by every class.
- GFR units get no crew groups: their cross-staffing is not documented.
"""
import functools
import re
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import pyproj
import scipy.optimize
import scipy.sparse.csgraph
import simpy

# ----------------------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------------------
# --- Locations
PROJECT_ROOT = Path(__file__).resolve().parents[3]                                       # [DESIGN] this file lives in research_v3/code/simulator/
DATA_DIR = PROJECT_ROOT / "research_v3" / "data"                                        # [DESIGN] the tables of the unit-table build (W1)
UNIT_RESPONSES_PARQUET = DATA_DIR / "unit_responses.parquet"                            # [SOURCE] one row per unit sent to one incident, every unit type
UNITS_CSV = DATA_DIR / "units.csv"                                                       # [SOURCE] one row per unit
CALL_CODES_CSV = DATA_DIR / "call_codes.csv"                                             # [SOURCE] Appendix E call codes with risk type and level
ENGINE_DISPATCHES_PARQUET = PROJECT_ROOT / "data" / "derived" / "engine_dispatches_fy2025" / "engine_dispatches.parquet"  # [SOURCE] earlier engine-and-quint table (port-check input)
ENGINES_CSV = PROJECT_ROOT / "data" / "derived" / "engine_dispatches_fy2025" / "engines.csv"                         # [SOURCE] earlier engine table (port-check input)
ROAD_NETWORK_GRAPHML = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "alachua_drive.graphml"  # [SOURCE] OSM drive network with free-flow travel times (osmnx)
AUTOMATIC_AID_FY2024 = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "acfr_gfr_automatic_aid_fy2024.parquet"  # [SOURCE] automatic aid dispatches FY2024 (agency rule of the port check)
CITY_LIMITS_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "gainesville_city_limits_2026.gpkg"  # [SOURCE] 2026 city limits; the earlier table's in_gainesville_city_limits uses the same polygon

# --- Time
TIME_COLUMNS = ["dispatched_at", "enroute_at", "arrived_at", "cleared_at"]  # [SOURCE] the four CAD times of one run, in order
DAY_ZERO = pd.Timestamp("2024-10-01")                                       # [SOURCE] fiscal year 2025 starts; the simulation clock counts seconds from here
YEAR_END = pd.Timestamp("2025-10-01")                                       # [SOURCE] fiscal year 2025 ends (exclusive)
SECONDS_PER_DAY = 86_400                                                    # [STANDARD]
SECONDS_PER_HOUR = 3600                                                     # [STANDARD]
SERVICE_EDGE_DAYS = 14                                                      # [DESIGN] a unit first sent this close to the year's start is in service from the start; one last sent this close to its end is in service to the end
FITTING_MONTHS_END = pd.Timestamp("2025-04-01")                             # [DESIGN] fitting months are October 2024 to March 2025; check months April to September 2025, never used to fit or choose
ENGINE_STUDY_FITTING_END = pd.Timestamp("2025-07-01")                       # [SOURCE] the earlier engine study fitted on the runs before this date; used only to reproduce it (port check)

# --- Units and classes
UNIT_CLASS_BY_TYPE = {                                                      # [DESIGN] one dispatch pool per class; unit type = leading letters of the unit id
    # suppression: engines and aerial units (framework Section 5.3, fire suppression category)          [SOURCE]
    "E": "suppression", "Q": "suppression", "TW": "suppression", "L": "suppression", "TR": "suppression",
    # squad and heavy rescue: the non-transport medical category (SQ and the others) plus HR, which the framework
    # calls a squad-type unit (it was Squad 23 until FY2022); NEURO, UT, MRU and QR answer the same medical cards
    "SQ": "squad and heavy rescue", "HR": "squad and heavy rescue", "NEURO": "squad and heavy rescue",
    "UT": "squad and heavy rescue", "MRU": "squad and heavy rescue", "QR": "squad and heavy rescue",
    "R": "transport ambulance", "RCC": "transport ambulance", "RACT": "transport ambulance", "AMB": "transport ambulance",
    "DC": "chief", "BC": "chief",
    "TK": "tanker",
    "BR": "brush",
    "HZ": "hazardous materials and other special rescue", "CR": "hazardous materials and other special rescue",
    "UAS": "hazardous materials and other special rescue", "Mar": "hazardous materials and other special rescue",
    "MAT": "community health", "MIH": "community health", "CRP": "community health",
    "TL": "unknown", "SE": "unknown", "MSU": "unknown", "CHT": "unknown",
}
UNIT_CLASSES = ["suppression", "squad and heavy rescue", "transport ambulance", "chief", "tanker", "brush",
                "hazardous materials and other special rescue", "community health", "unknown"]  # [DESIGN] order of the classes in every table; classes group the travel fits and the reports
REQUEST_POOL_BY_TYPE = {                                                    # [DESIGN] a recorded request asks for the matrix role of its recorded unit, so each pool holds one kind of unit
    "E": "engine", "Q": "aerial", "TW": "aerial", "L": "aerial", "TR": "aerial",
    "SQ": "squad and heavy rescue", "HR": "squad and heavy rescue",
    "UT": "other non-transport medical", "MRU": "other non-transport medical", "NEURO": "other non-transport medical",
    "QR": "other non-transport medical",
    "R": "transport rescue", "RACT": "transport rescue", "AMB": "transport rescue", "RCC": "critical-care transport",
    "DC": "chief", "BC": "chief", "TK": "tanker", "BR": "brush",
    "HZ": "hazardous materials", "CR": "airport crash truck", "UAS": "drone", "Mar": "marine",
    "MAT": "community health MAT", "MIH": "community health MIH", "CRP": "community health CRP",
    "TL": "unknown TL", "SE": "unknown SE", "MSU": "unknown MSU", "CHT": "unknown CHT",
}
AMBULANCE_POOLS = ["transport rescue", "critical-care transport"]           # [SOURCE] ACFR's transport units, countywide, no agency line; their runs follow the record: simulated ambulances missed each unit's committed share by 6.1 / 4.7 percentage points (fitting / check) against 0.0 / 0.0 and raised the first-unit RMSE from 0.009 / 0.011 to 0.015 / 0.015
PRIORITY_GROUP_BY_PRIORITY = {"High": "high and moderate", "Moderate": "high and moderate", "Low": "low"}  # [DESIGN] travel fitted by response mode: held-out share above the predicted P90 moves toward 0.10 (ambulances low 0.127 -> 0.097, missing 0.122 -> 0.102; suppression low 0.106 -> 0.098)
MISSING_PRIORITY_GROUP = "missing"                                          # [DESIGN] priority group of calls without an Appendix E level
ALL_PRIORITIES = "all priorities"                                           # [DESIGN] the one priority group when travel is not split by response mode
ROSTER_MIN_DAY_SHARE = 0.80                                                 # [DESIGN] the roster of each period is read from that period's record: a unit seen on fewer of the days between its first and last day is in service only on the days it is seen
ROSTER_HOUR_QUANTILES = (0.05, 0.95)                                        # [DESIGN] the span of the day that holds a rostered unit's dispatches
ROSTER_MAX_HOUR_SPAN = 16                                                   # [DESIGN] the hours limit applies when that span is shorter than this many hours
HOURS_PER_DAY = 24                                                          # [STANDARD]
SECONDS_PER_MINUTE = 60                                                     # [STANDARD]
TAIL_QUANTILE = 0.90                                                        # [SOURCE] the 90th percentile the calibration reports
AT_SCENE_RADIUS_M = 100.0                                                   # [DESIGN] a unit dispatched this close to the incident is already at the scene and keeps its recorded run
CREW_SHARING_TYPES = ["TK", "BR"]                                           # [SOURCE] ACFR audit 2023, printed pp. 16 and 139: ACFR's tankers and brush trucks are staffed by the engine crew of the same station
CREW_ENGINE_TYPE = "E"                                                      # [SOURCE] the engine whose crew staffs them
TANKER_TYPE = "TK"                                                          # [SOURCE] unit type of a tanker (framework Section 5.3)
CREW_GROUP_AGENCIES_LEFT_OUT = ["GFR"]                                      # [PLACEHOLDER] GFR units get no crew groups: their cross-staffing is not documented
SUPPRESSION_CLASS = "suppression"                                           # [SOURCE] the all-purpose units of the Standards of Cover
AMBULANCE_CLASS = "transport ambulance"                                     # [SOURCE] ACFR runs all ambulance transport countywide
FIRE_BASED_CLASSES = ["suppression", "squad and heavy rescue", "chief", "tanker", "brush",
                      "hazardous materials and other special rescue"]       # [SOURCE] the classes that response matrices and plans move (framework Section 5.3)
OFF_MATRIX_CLASSES = ["community health", "unknown"]                        # [SOURCE] on no response matrix and in no plan (framework Section 5.3), so their runs follow the record
AERIAL_UNIT_TYPES = ["Q", "TW", "L", "TR"]                                  # [SOURCE] quint, tower, ladder and truck: the suppression units with the ARL role (framework Section 5.3)
GFR_LABEL = "GFR"                                                           # [SOURCE] agency label of GFR units and jurisdiction value of the city
UNKNOWN_AGENCY = "unknown"                                                  # [SOURCE] agency label of units no rule assigns
UNIT_ID_IN_FLAG_PATTERN = r"(\S+) \(\d+ of \d+ days shared\)"               # [SOURCE] format of the possible_same_vehicle_as column of the unit table

# --- Geography
AREA_LABELS = {True: "inside city", False: "outside city"}                  # [SOURCE] whether a call is inside the 2026 Gainesville city limits
GEOD = pyproj.Geod(ellps="WGS84")                                           # [STANDARD] straight-line distances on the WGS84 ellipsoid
METRIC_CRS = "EPSG:26917"                                                   # [STANDARD] NAD83 / UTM zone 17N, metres; the earlier table measured at_home in it
AT_HOME_RADIUS_M = 150.0                                                    # [SOURCE] a unit dispatched within this distance of its home position left from home (earlier table's rule)
MAX_PLAUSIBLE_SPEED_KMH = 130.0                                             # [SOURCE] straight-line speed above this marks a wrong position or travel time (earlier table's rule)
MAX_PLAUSIBLE_DISTANCE_KM = 50.0                                            # [SOURCE] a unit farther than this from the incident has a wrong position (earlier table's rule)
COORDINATE_TOLERANCE_DEG = 1e-9                                             # [SOURCE] two coordinates closer than this count as equal (earlier table's rule)
SNAP_WARN_M = 500                                                           # [DESIGN] a call farther than this from the road network is reported

# --- Travel and the drive home
RETURN_CHECK_SECONDS = 3600                                                 # [DESIGN] a unit that cleared longer ago than this is back at its station (no drive home is longer)
NODES_KEPT = 512                                                            # [DESIGN] shortest-path arrays kept in memory, one per road node
RETURN_CORRIDOR_FACTOR = 1.5                                                # [DESIGN] a unit is on its way home when the distance from the scene through the unit to its station is at most this many times the direct distance
RETURN_MIN_KM = 0.3                                                         # [DESIGN] a scene this close to the unit's station gives no usable share of the way home
RETURN_MINUTE_BANDS = [0, 1, 2, 4, 8, 60]                                   # [DESIGN] bands of minutes since clearing, for checking the drive home
TRAVEL_GROUP_MIN_RUNS = 1000                                                # [DESIGN] a class with at least this many usable fitting runs gets its own travel model and spread; the other classes share one pooled fit
TRAVEL_GROUP_MIN_RUNS_BY_CLASS = {"chief": 300}                             # [DESIGN] chiefs get their own travel fit (437 usable fitting runs): held-out mean error 2.16 -> 1.76 min, drawn P90 18.3 -> 11.0 min (record 11.9) against the pooled fit
POOLED_TRAVEL_GROUP = "other classes pooled"                                # [DESIGN] label of the pooled travel group
TRAVEL_SPREAD_BINS = 8                                                      # [DESIGN] equal-count bins of modeled travel per area for the travel spread (earlier engine study)
MIN_RUNS_PER_SPREAD_BIN = 50                                                # [DESIGN] a group with fewer fitting runs per area gets fewer bins (the earlier brush spread worked with 58-97 runs a bin)
TRAVEL_SPREAD_SEED = 20241001                                               # [DESIGN] seed of the runs' travel quantiles; drawn once, so every policy sees the same draw
BRUSH_SPREAD_BINS = 2                                                       # [DESIGN] bins of modeled travel per area for brush fires' own travel spread (suppression units)
AERIAL_PENALTY_GRID_S = np.arange(-300, 301, 10)                            # [DESIGN] candidate aerial penalties per call type, seconds; negative means CAD prefers the aerial unit
AERIAL_PENALTY_WIDEN_S = 300                                                # [DESIGN] a penalty fitted at an edge of the grid widens the grid by this many seconds on each side, and the fit is repeated
AERIAL_PENALTY_MAX_S = 1800                                                 # [DESIGN] a call type still at an edge with the grid this wide runs off; its penalty is the pooled value of all call types
STUDY_FIRE_PROTOCOLS = ["F67", "F69", "F71", "F82"]                         # [SOURCE] the study's fire calls: outside, structure, vehicle and brush fires
BRUSH_FIRE_PROTOCOL = "F82"                                                 # [SOURCE] MPDS fire protocol 82: vegetation, wildland, brush or grass fire
AERIAL_RULE_CALL_TYPES = {"F56": "F56 elevator", BRUSH_FIRE_PROTOCOL: "F82 brush fire"}  # [SOURCE] CAD sends the aerial unit to elevator calls and rarely to brush fires; every other call type shares one penalty
PRIORITY_RANK = {"High": 0, "Moderate": 1, "Low": 2}                        # [SOURCE] SOC 2024 Appendix E risk levels; runs waiting for a unit are served in this order, runs with no level last
TRAVEL_UNUSABLE_NOTES = "implausible|equals_incident"                       # [SOURCE] quality notes of the earlier table whose travel the fits leave out

# --- Agency line
AID_RULE_FY2024_FILE = "call types with automatic aid in FY2024"            # [SOURCE] the earlier engine study's rule (port check)
AID_MIN_CROSSING_SHARE = 0.05                                               # [DESIGN] a problem text opens for a pool when this share of the pool's fitting-month responses to it crossed the GFR line
AID_RULE_TEXT_SHARE = "problem texts with at least 5% crossing in the fitting months, per pool"  # [DESIGN] keyed by problem text, which names the sub-type the agreement opens: fitting-month cross-boundary responses off by 48 in both directions together against 85 with the same rule keyed by protocol (check months 45 against 51)

# --- Generated requests: what a call asks for, from the departments' own rules
INITIAL_ASSIGNMENT_WINDOW_S = 180                                           # [DESIGN] the record's units dispatched within this many seconds of the call's first dispatch are its initial assignment, which a generated request replaces
STRUCTURE_FIRE_TEXTS = [                                                    # [SOURCE] the structure fires of the unit-table build (AUDIT_STRUCTURE_FIRE_TEXTS)
    "F69 Resd Struc Fire", "F69 Resd Struc Fire/PI", "F69 Multi Res", "F69 Multi Res/PI", "F69 Com-Lg Struc",
    "F69 Com-Lg Struc/PI", "F69 Com-Lg Struc/HZ", "F69 High Life Haz", "F69 High Life Haz/PI", "F69 - Structure Fire",
    "F69 Lg Non-Dwelling"]
FIRE_MATRIX_ROLES = ["E", "APU", "ARL", "SQ", "SQ1", "TW1", "R", "RO", "NT", "DC", "BR", "HZ2", "DOF", "St6N"]  # [SOURCE] count columns of the printed response matrix
AMBULANCE_SLOT = "transport ambulance (follows the record)"                 # [DESIGN] a requested ambulance: filled by the incident's recorded ambulance run, never simulated
PRINTED_ROLE_POOL = {"E": "engine", "APU": "all-purpose unit", "ARL": "aerial", "SQ": "squad and heavy rescue",
                     "NT": "non-transport unit", "DC": "chief", "HZ2": "hazardous materials", "BR": "brush",
                     "R": AMBULANCE_SLOT, "RO": AMBULANCE_SLOT}             # [SOURCE] printed abbreviations (GFR SOC p. 139): the request pool that fills each printed role
ROLE_POOLS = {"all-purpose unit": "APU", "non-transport unit": "NT"}        # [SOURCE] pools made of every unit whose matrix role (unit table) includes the printed role: all-purpose = engine, quint, truck or tower
MARKER_PATTERN = r"/(PI|HZ)(?=\s|$)"                                        # [SOURCE] markers of the CAD problem text: /PI personal injury, /HZ hazardous materials
MARKER_ADD_ROWS = {("F55", "PI"): "Electrical Hazard with PI", ("F59", "PI"): "Any F59 with PI", ("F60", "PI"): "Any F60 with PI",
                   ("F64", "PI"): "Any F64 with PI", ("F66", "PI"): "Any F66 with PI", ("F67", "PI"): "Any F67 with PI",
                   ("F67", "HZ"): "Any Outside fire with Hazmat", ("F69", "PI"): "Any F69 - Trapped, On Fire or PI",
                   ("F71", "PI"): "Any other F71 - with injuries", ("F71", "HZ"): "Any other F71- with hazmat"}  # [SOURCE] the printed "Add ..." rows and the marker that names each
CLASS_POOL = {"engines": "engine", "aerials": "aerial", "all_purpose": "all-purpose unit", "squads": "squad and heavy rescue",
              "rescues": AMBULANCE_SLOT, "chiefs": "chief", "tankers": "tanker", "brush": "brush", "hazmat": "hazardous materials",
              "other_special_rescue": "squad and heavy rescue"}         # [DESIGN] request pool of each class of the unit-table reading rule; the county's "other special-rescue unit" at structure fires (HR23 at 58 of 101 fitting-month fires) asks the pool of its matrix role SQ
PRINTED_ROLE_CLASS = {"E": "suppression_total", "APU": "suppression_total", "ARL": "suppression_total", "TW1": "suppression_total",
                      "NT": "suppression_total", "SQ": "squads", "SQ1": "squads", "R": "rescues", "RO": "rescues", "DC": "chiefs",
                      "HZ2": "hazmat", "BR": "brush"}                       # [SOURCE] unit-table reading rule (printed_requirement_in_classes): the class in which each printed role is counted
CHECKED_CLASSES = ["suppression_total", "aerials", "squads", "rescues", "chiefs", "hazmat", "brush"]  # [SOURCE] unit-table classes compared with the printed row (matrix_inference_check)
GFR_SCOPE = "GFR"                                                           # [SOURCE] scope of the unit-table rows read from GFR's records
OUTSIDE_SCOPE = "outside GFR"                                               # [SOURCE] scope of the unit-table rows read from the records outside GFR
RECORDED_ROW_SOURCE = "inferred from records"                               # [SOURCE] start of the source text of a county row read from the records
MIN_FITTING_FIRES_FOR_OWN_ROW = 20                                          # [DESIGN] a structure-fire text outside GFR needs this many fitting-month fires for a recorded row of its own; only "F69 Resd Struc Fire" has them (54)
OUTSIDE_FALLBACK_TEXT = "F69 Resd Struc Fire"                               # [DESIGN] the text whose recorded row the other structure fires outside GFR take
MAX_GENERATED_SLOT_WAIT_S = 1800                                            # [DESIGN] a generated slot with no free unit waits at most this long, then it is dropped; without a limit one tanker slot waited 15 days
GENERATED_GROUP = "generated"                                               # [DESIGN] third part of the fate key (incident, pool, GENERATED_GROUP) of a call's generated slots of one pool
MIN_RUNS_FOR_TEXT_DRAW = 30                                                 # [DESIGN] a turnout draw uses the role and problem text when they have at least this many fitting-month runs, else the role alone
REQUEST_DRAW_SEED = 20250402                                                # [DESIGN] seed of the draws of generated requests (turnout and travel quantile of a slot with no recorded run)

# --- Call types (the rules of the records description W2, copied so the package stays self-contained)
PROBLEM_CODE_PATTERN = r"^(?P<protocol>[EF]\d{2})(?P<determinant_level>[A-EO])?(?P<determinant_tail>\d*)"  # [SOURCE] CAD problem text starts with the card number
RISK_TYPE_LABELS = {"Fire": "Fire", "Medical": "Medical", "Rescue": "Rescue", "Special Hazard": "Special Hazard",
                    "Other": "Other", "Not applicable": "Other"}            # [DESIGN] Appendix E risk types folded into five call types
NO_CODE = "no code"                                                         # [DESIGN] problem text with no card number and no Appendix E match

VERBOSE = True                                                              # [DESIGN] print every input and output table


def show_table(name, table, verbose=VERBOSE):
    """Print a table's name, shape and first five rows, with every column.

    Every function that builds a table calls this, so that a reader can check each intermediate result.

    Input
        name    : the label printed above the table (str), e.g. "units (input)"
        table   : the table to print (DataFrame)
        verbose : whether to print anything (bool)
    Output
        None. The table is printed when verbose is True.
    Example
        show_table("demo", pd.DataFrame({"a": [1, 2]})) prints "--- demo (2, 1)" followed by the two rows.
    """
    if verbose:
        with pd.option_context("display.width", 250, "display.max_columns", None):
            print(f"--- {name} {table.shape}\n{table.head(5).to_string()}\n")


# ----------------------------------------------------------------------------------------------------------------------
# The 2025 record
# ----------------------------------------------------------------------------------------------------------------------

def define_service_windows(units):
    """Add each unit's service window: from its first dispatch to its last, stretched to the year's edges when close.

    A unit whose first dispatch falls within SERVICE_EDGE_DAYS of the year's start counts as in service from the start;
    otherwise its service starts at that first dispatch. The end works the same way.

    Input
        units : one row per unit (DataFrame with first_seen and last_seen, datetimes)
    Output
        The same table with in_service_from and in_service_to (datetimes) added.
    Example
        define_service_windows(units).loc[units["unit_id"] == "L9", "in_service_from"] -> 2024-11-10 08:35:06
    """
    edge = pd.Timedelta(days=SERVICE_EDGE_DAYS)
    windows = units.copy()
    windows["in_service_from"] = windows["first_seen"].where(windows["first_seen"] > DAY_ZERO + edge, DAY_ZERO)
    windows["in_service_to"] = windows["last_seen"].where(windows["last_seen"] < YEAR_END - edge, YEAR_END)
    return windows


def load_engine_record(verbose=VERBOSE):
    """Load the earlier engine-and-quint table and its engines in the package's run and unit layout (port-check input).

    The earlier simulator replayed this table. Its columns are renamed to the names the package uses for every unit
    type, and every engine and quint falls in the suppression class, so the replay of this table must reproduce the
    earlier simulator exactly.

    Input
        verbose : whether to print the first rows (bool)
    Output
        Two tables. dispatches (DataFrame, 37,194 rows, one per engine run): incident_id, unit_id ("E62"), unit_type
        ("E" or "Q"), unit_class ("suppression"), request_pool (the pool the run asks for; here "suppression", engines
        and quints together), at_scene_on_dispatch (False), unit_agency ("GFR" or "non-GFR"), call_received_at, dispatched_at,
        enroute_at, arrived_at, cleared_at (datetimes), incident_lon, incident_lat (degrees), protocol ("E26"),
        priority ("Low"), call_type ("Medical"), jurisdiction ("GFR" or "ACFR"), in_gainesville_city_limits (bool),
        unit_lon_at_dispatch, unit_lat_at_dispatch (degrees), at_home (bool, left from its home position), travel_s
        (recorded seconds en route to arrival), travel_usable (bool, position and travel plausible), and
        n_class_units_sent (units of the run's class sent to the incident). units (DataFrame, 29 rows): unit_id,
        unit_type, unit_class, request_pool, unit_agency, home_lon, home_lat, home_station, matrix_role, same_vehicle_group (empty),
        first_seen, last_seen, in_service_from, in_service_to.
    Example
        dispatches, units = load_engine_record(verbose=False)
        dispatches.loc[0, ["unit_id", "unit_class", "travel_s"]].tolist() -> ['E62', 'suppression', 392]
    """
    table = pd.read_parquet(ENGINE_DISPATCHES_PARQUET)
    engines = pd.read_csv(ENGINES_CSV, parse_dates=["first_seen", "last_seen"])
    show_table("earlier engine dispatches (input)", table, verbose)
    show_table("earlier engines (input)", engines, verbose)
    dispatches = table.rename(columns={"engine_id": "unit_id", "engine_type": "unit_type", "engine_agency": "unit_agency",
                                       "engine_lon_at_dispatch": "unit_lon_at_dispatch",
                                       "engine_lat_at_dispatch": "unit_lat_at_dispatch",
                                       "n_engines_sent": "n_class_units_sent"})
    dispatches["unit_class"] = dispatches["unit_type"].map(UNIT_CLASS_BY_TYPE)
    dispatches["request_pool"] = dispatches["unit_class"]                    # the earlier study sent engines and quints from one pool
    dispatches["at_scene_on_dispatch"] = False
    dispatches["travel_usable"] = ~dispatches["qc_note"].str.contains(TRAVEL_UNUSABLE_NOTES).to_numpy()
    units = engines.rename(columns={"engine_id": "unit_id", "engine_type": "unit_type", "engine_agency": "unit_agency"})
    units["unit_class"] = units["unit_type"].map(UNIT_CLASS_BY_TYPE)
    units["request_pool"] = units["unit_class"]
    units["matrix_role"] = ""
    units["same_vehicle_group"] = ""
    units = define_service_windows(units)
    show_table("engine runs in the package layout", dispatches, verbose)
    return dispatches, units


def normalize_problem_text(problem):
    """Trim the problem text, collapse spaces and drop trailing slashes (the rule of the unit-table build).

    load_unit_record uses it to give every run the problem text that the structure-fire list and the response matrix are keyed by.

    Input
        problem : CAD problem texts (Series of str), e.g. "F69 Resd Struc Fire/PI/"
    Output
        The normalized texts (Series of str), e.g. "F69 Resd Struc Fire/PI".
    Example
        normalize_problem_text(pd.Series(["F52  Com Alarm/"])).tolist() -> ['F52 Com Alarm']
    """
    return problem.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.rstrip("/").str.strip()


def normalize_code_text(text):
    """Uppercase, trim, drop a trailing slash and squeeze spaces (the rule of the unit-table build).

    assign_call_type uses it to match problem texts against the Appendix E codes.

    Input
        text : code texts (Series of str), e.g. "e06d"
    Output
        The normalized texts (Series of str), e.g. "E06D".
    Example
        normalize_code_text(pd.Series(["e06d "])).tolist() -> ['E06D']
    """
    return text.astype("string").str.upper().str.strip().str.rstrip("/").str.strip().str.replace(r"\s+", " ", regex=True)


def split_problem_code(problem):
    """Split the start of the problem text into protocol, determinant level letter and determinant code.

    assign_call_type uses it to read the protocol and determinant from the problem text.

    Input
        problem : CAD problem texts (Series of str), e.g. "E10D - CHEST PAIN DELTA"
    Output
        One row per text (DataFrame, same index): protocol ("E10"), determinant_level ("D", missing when none) and
        determinant_code ("E10D").
    Example
        split_problem_code(pd.Series(["E10D - CHEST PAIN DELTA"])).values.tolist() -> [['E10', 'D', 'E10D']]
    """
    parts = problem.str.extract(PROBLEM_CODE_PATTERN)
    code = parts["protocol"] + parts["determinant_level"].fillna("") + parts["determinant_tail"].fillna("")
    return pd.DataFrame({"protocol": parts["protocol"].astype("string"),
                         "determinant_level": parts["determinant_level"].astype("string"),
                         "determinant_code": code.astype("string")})


def assign_call_type(problem, call_codes):
    """Give each problem text its call type: Medical, Fire, Rescue, Special Hazard, Other or "no code".

    The rule of the records description (W2): the Appendix E risk type of the matched call code (tried in order: text before
    " - ", full text, determinant code, protocol plus level, protocol); when nothing matches, a medical protocol or a
    transfer text is Medical, a fire protocol takes the most frequent risk type of its Appendix E codes, and anything
    else is "no code".

    Input
        problem    : CAD problem texts (Series of str)
        call_codes : the Appendix E call codes (DataFrame with code and risk_type)
    Output
        The call type of each text (Series of str, same index), e.g. "Rescue" for "F77-08 MVA/Ent/".
    Example
        assign_call_type(pd.Series(["F77-08 MVA/Ent/"]), call_codes).tolist() -> ['Rescue']
    """
    unique = pd.Series(problem.dropna().unique(), dtype="string")
    lookup = pd.Series(call_codes["risk_type"].map(RISK_TYPE_LABELS).values, index=normalize_code_text(call_codes["code"]))
    code_protocol = split_problem_code(call_codes["code"].fillna(""))["protocol"]
    usual = (pd.DataFrame({"protocol": code_protocol, "risk": call_codes["risk_type"].map(RISK_TYPE_LABELS)}).dropna()
             .groupby("protocol")["risk"].agg(lambda risks: risks.value_counts().index[0]))
    codes = split_problem_code(unique)
    candidates = [normalize_code_text(unique.str.split(" - ").str[0]), normalize_code_text(unique), codes["determinant_code"],
                  codes["protocol"] + codes["determinant_level"].fillna(""), codes["protocol"]]
    call_type = pd.Series(pd.NA, index=unique.index, dtype="string")
    for candidate in candidates:
        found = call_type.isna() & candidate.isin(lookup.index)
        call_type[found] = candidate[found].map(lookup)
    medical = call_type.isna() & (codes["protocol"].str.startswith("E", na=False) | unique.str.contains("TRANSFER", na=False))
    call_type[medical] = "Medical"
    fire = call_type.isna() & codes["protocol"].str.startswith("F", na=False)
    call_type[fire] = codes.loc[fire, "protocol"].map(usual).fillna("Fire")
    by_text = pd.Series(call_type.fillna(NO_CODE).values, index=unique.values)
    return pd.Series(by_text.reindex(problem.values).values, index=problem.index, dtype="string").fillna(NO_CODE)


def metric_distance_m(lon_from, lat_from, lon_to, lat_to):
    """Compute the distance in metres between points, measured in NAD83 / UTM zone 17N (as the earlier table did).

    load_unit_record uses it to decide whether a unit left from home and whether its recorded travel is plausible.

    Input
        lon_from, lat_from, lon_to, lat_to : coordinates in degrees (arrays of equal length); missing gives NaN
    Output
        The distances in metres (array).
    Example
        metric_distance_m(np.array([-82.3249]), np.array([29.6468]), np.array([-82.3250]), np.array([29.6468])) -> about [9.7]
    """
    to_metric = pyproj.Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True)
    x_from, y_from = to_metric.transform(np.asarray(lon_from, dtype=float), np.asarray(lat_from, dtype=float))
    x_to, y_to = to_metric.transform(np.asarray(lon_to, dtype=float), np.asarray(lat_to, dtype=float))
    return np.hypot(x_to - x_from, y_to - y_from)


def parse_same_vehicle_groups(units):
    """Group the unit ids that the unit table flags as possibly one vehicle, keeping only partners of the same request pool.

    The unit table flags two ids of one category at the same home that share at most 10% of their active days. A
    vehicle fills one role, so flags that join two pools (a brush unit and a tanker of one station, which share a crew
    rather than a label; a squad and a utility unit) are left out. Linked ids form one group (Q1, TR1 and TW1 are one
    ladder company).

    Input
        units : one row per unit (DataFrame with unit_id, request_pool and possible_same_vehicle_as, text such as
                "inferred: TR1 (0 of 4 days shared); TW1 (3 of 84 days shared)")
    Output
        The group label of each unit (Series of str indexed like units): the member ids joined by "+", e.g.
        "Q1+TR1+TW1"; empty text for a unit in no group.
    Example
        parse_same_vehicle_groups(units)[units["unit_id"] == "L9"].item() -> 'L9+Q9'
    """
    pool_of = units.set_index("unit_id")["request_pool"]
    graph = nx.Graph()
    for unit_id, flag in zip(units["unit_id"], units["possible_same_vehicle_as"].fillna("")):
        for partner in pd.Series([flag]).str.findall(UNIT_ID_IN_FLAG_PATTERN).iloc[0]:
            if partner in pool_of.index and pool_of[partner] == pool_of[unit_id]:
                graph.add_edge(unit_id, partner)
    label = {member: "+".join(sorted(component)) for component in nx.connected_components(graph) for member in component}
    return units["unit_id"].map(label).fillna("")


def load_unit_record(verbose=VERBOSE):
    """Load every unit run of fiscal year 2025 and every unit, with the fields the replay needs (calibration input).

    The function adds to each run: the unit's class and agency, the call type, whether the call lies inside the 2026
    city limits, whether the unit left from its home position (within AT_HOME_RADIUS_M), the recorded travel and
    whether it is plausible (the earlier table's rules), and the number of units of the run's class sent to the
    incident. Units without a home position cannot be placed on the road network and are left out of the fleet; their
    runs still ask for a unit of their class.

    Input
        verbose : whether to print the inputs and the added fields (bool)
    Output
        Two tables in the layout of load_engine_record. dispatches (DataFrame, 105,484 rows) also carries problem_text
        ("F69 Resd Struc Fire"), matrix_role of the recorded unit ("E;APU;NT"), arrived_destination_at (datetime),
        city, request_pool by the recorded unit's role (REQUEST_POOL_BY_TYPE, e.g. "aerial") and at_scene_on_dispatch
        (bool: the recorded arrival is at or before the dispatch or en-route time, or the unit was dispatched within
        AT_SCENE_RADIUS_M of the incident). units (DataFrame, 140 rows) also carries
        the same_vehicle_group label ("Q1+TR1+TW1"); members of one group share the group's service window.
    Example
        dispatches, units = load_unit_record(verbose=False)
        dispatches["unit_class"].value_counts()["transport ambulance"] -> 48784
    """
    unit_responses = pd.read_parquet(UNIT_RESPONSES_PARQUET)
    unit_table = pd.read_csv(UNITS_CSV, parse_dates=["first_seen", "last_seen"])
    call_codes = pd.read_csv(CALL_CODES_CSV, dtype={"code": "string"})
    for name, table in [("unit responses", unit_responses), ("units", unit_table), ("call codes", call_codes)]:
        show_table(f"{name} (input)", table, verbose)

    units = unit_table.rename(columns={"agency": "unit_agency"})
    units["unit_class"] = units["unit_type"].map(UNIT_CLASS_BY_TYPE)
    units["request_pool"] = units["unit_type"].map(REQUEST_POOL_BY_TYPE)
    assert units["unit_class"].notna().all() and units["request_pool"].notna().all(), "every unit type needs a class and a pool"
    units["matrix_role"] = units["matrix_role"].fillna("")
    units["same_vehicle_group"] = parse_same_vehicle_groups(units)
    no_home = units["home_lon"].isna()
    units = define_service_windows(units)
    grouped = units[units["same_vehicle_group"] != ""].groupby("same_vehicle_group")
    units.loc[units["same_vehicle_group"] != "", "in_service_from"] = grouped["in_service_from"].transform("min")
    units.loc[units["same_vehicle_group"] != "", "in_service_to"] = grouped["in_service_to"].transform("max")
    fleet = units[~no_home].reset_index(drop=True)[
        ["unit_id", "unit_type", "unit_class", "request_pool", "unit_agency", "home_lon", "home_lat", "home_station", "matrix_role",
         "same_vehicle_group", "first_seen", "last_seen", "in_service_from", "in_service_to", "n_responses"]]

    dispatches = unit_responses.merge(units[["unit_id", "unit_type", "unit_class", "request_pool", "unit_agency", "matrix_role", "home_lon", "home_lat"]],
                                      on="unit_id", how="left", validate="many_to_one")
    dispatches["problem_text"] = normalize_problem_text(dispatches["problem"])
    dispatches["call_type"] = assign_call_type(dispatches["problem"], call_codes)
    city = gpd.read_file(CITY_LIMITS_GPKG).to_crs("EPSG:4326").union_all()
    located = dispatches["incident_lon"].notna()
    inside = gpd.GeoSeries(gpd.points_from_xy(dispatches.loc[located, "incident_lon"], dispatches.loc[located, "incident_lat"]),
                           crs="EPSG:4326", index=dispatches.index[located]).within(city)
    dispatches["in_gainesville_city_limits"] = inside.reindex(dispatches.index).astype("boolean")
    from_home_m = metric_distance_m(dispatches["unit_lon_at_dispatch"], dispatches["unit_lat_at_dispatch"],
                                    dispatches["home_lon"], dispatches["home_lat"])
    dispatches["at_home"] = from_home_m <= AT_HOME_RADIUS_M
    dispatches["travel_s"] = (dispatches["arrived_at"] - dispatches["enroute_at"]).dt.total_seconds()
    to_incident_km = metric_distance_m(dispatches["unit_lon_at_dispatch"], dispatches["unit_lat_at_dispatch"],
                                       dispatches["incident_lon"], dispatches["incident_lat"]) / 1000
    speed_kmh = to_incident_km / (dispatches["travel_s"].where(dispatches["travel_s"] > 0) / 3600)
    equals_incident = ((dispatches["unit_lon_at_dispatch"] - dispatches["incident_lon"]).abs().lt(COORDINATE_TOLERANCE_DEG)
                       & (dispatches["unit_lat_at_dispatch"] - dispatches["incident_lat"]).abs().lt(COORDINATE_TOLERANCE_DEG))
    dispatches["travel_usable"] = ~((speed_kmh > MAX_PLAUSIBLE_SPEED_KMH) | (to_incident_km > MAX_PLAUSIBLE_DISTANCE_KM)
                                    | equals_incident).to_numpy()
    dispatches["at_scene_on_dispatch"] = ((dispatches["arrived_at"] <= dispatches["dispatched_at"])
                                          | (dispatches["arrived_at"] <= dispatches["enroute_at"])
                                          | (to_incident_km * 1000 <= AT_SCENE_RADIUS_M)).to_numpy()
    dispatches["n_class_units_sent"] = dispatches.groupby(["incident_id", "unit_class"])["unit_id"].transform("size")
    dispatches = dispatches.drop(columns=["home_lon", "home_lat"])
    show_table("unit runs with the added fields", dispatches, verbose)
    show_table("units in the simulated fleet", fleet, verbose)
    if verbose:
        flagged = units[units["possible_same_vehicle_as"].fillna("") != ""]
        print(f"runs per class:\n{dispatches['unit_class'].value_counts().reindex(UNIT_CLASSES).to_string()}\n"
              f"units per class in the fleet:\n{fleet['unit_class'].value_counts().reindex(UNIT_CLASSES).to_string()}\n"
              f"units left out (no home position): {units.loc[no_home, 'unit_id'].tolist()} with "
              f"{int(dispatches['unit_id'].isin(units.loc[no_home, 'unit_id']).sum())} runs\n"
              f"same-vehicle groups (same class): {sorted(fleet.loc[fleet['same_vehicle_group'] != '', 'same_vehicle_group'].unique())}\n"
              f"flags left out because the partners differ in class: "
              f"{sorted(set(flagged['unit_id']) - set(units.loc[units['same_vehicle_group'] != '', 'unit_id']))}\n"
              f"runs per request pool: {dispatches['request_pool'].value_counts().to_dict()}\n"
              f"runs already at the scene on dispatch: {int(dispatches['at_scene_on_dispatch'].sum()):,}\n"
              f"call types: {dispatches['call_type'].value_counts().to_dict()}\n"
              f"inside city limits: {dispatches['in_gainesville_city_limits'].value_counts(dropna=False).to_dict()}; "
              f"left from home: {dispatches['at_home'].mean():.1%}; travel usable: {dispatches['travel_usable'].mean():.1%}\n")
    return dispatches, fleet


def build_service_rules(dispatches, units, roster_from_record=False, verbose=VERBOSE):
    """Decide, for each day of the year and each unit, whether the unit may be in service that day and between which hours.

    The service window of each unit (first to last dispatch) is applied elsewhere; this function adds two rules.
    - Same-vehicle groups: only one label of a group is in service on a given day: the one seen that day (it has a
      dispatch that day), or, on a day when no label of the group is seen, the one seen nearest in time (on a tie, the
      earlier). On the few days when two labels are both seen, both are in service (conservative choice: the replay
      never removes a unit the record shows active).
    - The roster (only with roster_from_record): within each period (fitting months, check months),
      a vehicle (a same-vehicle group, or a unit in no group) seen on fewer than ROSTER_MIN_DAY_SHARE of the days
      between its first and last day seen in that period is in service only on the days its labels are seen; and when
      the 5th to 95th percentile span of its dispatch hours in that period is shorter than ROSTER_MAX_HOUR_SPAN hours,
      only within that span. A vehicle not seen in a period is not in service in it. The roster of a period is read
      from that period's record: who was staffed is part of what the replay is given, like the calls.
    build_world turns the result into the service arrays that every dispatch decision reads.

    Input
        dispatches         : the record (DataFrame with unit_id and dispatched_at)
        units              : the fleet (DataFrame with unit_id and same_vehicle_group)
        roster_from_record : whether to apply the roster rule (bool)
        verbose            : whether to print the group days and the rostered vehicles (bool)
    Output
        Four objects. allowed (DataFrame, one row per day from DAY_ZERO, one column per unit, bool); hour_from and
        hour_to (DataFrames of the same shape, the hours of the day between which the unit is in service, decimal
        hours from 0 to 24); roster (DataFrame, one row per period and rostered vehicle: period, vehicle, units,
        days_seen, days_between, day_share, dispatches, hour_from, hour_to, hours_limited).
    Example
        allowed, hour_from, hour_to, roster = build_service_rules(dispatches, units, roster_from_record=True)
        allowed.loc[pd.Timestamp("2025-01-15"), ["Q9", "L9"]].tolist() -> [False, True]
    """
    days = pd.date_range(DAY_ZERO, YEAR_END, inclusive="left")
    unit_ids = units["unit_id"].to_numpy()
    allowed = pd.DataFrame(True, index=days, columns=unit_ids)
    hour_from = pd.DataFrame(0.0, index=days, columns=unit_ids)
    hour_to = pd.DataFrame(float(HOURS_PER_DAY), index=days, columns=unit_ids)
    seen = dispatches.assign(day=dispatches["dispatched_at"].dt.normalize()).groupby("unit_id")["day"].unique()
    summary = {}
    for group, members in units[units["same_vehicle_group"] != ""].groupby("same_vehicle_group")["unit_id"]:
        day_numbers = np.arange(len(days))
        seen_on = {member: np.isin(days, seen.get(member, [])) for member in members}
        distance = {}
        for member, flags in seen_on.items():
            seen_numbers = day_numbers[flags]
            if len(seen_numbers) == 0:
                distance[member] = np.full(len(days), np.inf)
                continue
            later = np.searchsorted(seen_numbers, day_numbers)        # the first seen day on or after each day
            after = np.where(later < len(seen_numbers), seen_numbers[np.minimum(later, len(seen_numbers) - 1)] - day_numbers, np.inf)
            before = np.where(later > 0, day_numbers - seen_numbers[np.maximum(later - 1, 0)], np.inf)
            distance[member] = np.minimum(after, before) + 0.5 * (after < before)   # a tie goes to the label seen earlier
        any_seen = np.logical_or.reduce(list(seen_on.values()))
        nearest = np.array(list(distance)).take(np.argmin(np.vstack(list(distance.values())), axis=0))
        for member in members:
            allowed[member] = np.where(any_seen, seen_on[member], nearest == member)
        summary[group] = {member: int(allowed[member].sum()) for member in members}
    roster_rows = []
    if roster_from_record:
        vehicle_of_unit = pd.Series(units["same_vehicle_group"].where(units["same_vehicle_group"] != "", units["unit_id"]).to_numpy(), index=unit_ids)
        fleet_runs = dispatches[dispatches["unit_id"].isin(unit_ids)]
        fleet_runs = fleet_runs.assign(vehicle=fleet_runs["unit_id"].map(vehicle_of_unit), day=fleet_runs["dispatched_at"].dt.normalize(),
                                       hour=fleet_runs["dispatched_at"].dt.hour + fleet_runs["dispatched_at"].dt.minute / 60)
        for period, (start, end) in {"fitting months": (DAY_ZERO, FITTING_MONTHS_END), "check months": (FITTING_MONTHS_END, YEAR_END)}.items():
            period_days = (days >= start) & (days < end)
            period_runs = fleet_runs[(fleet_runs["dispatched_at"] >= start) & (fleet_runs["dispatched_at"] < end)]
            runs_of_vehicle = dict(tuple(period_runs.groupby("vehicle")))
            for vehicle, members in vehicle_of_unit.groupby(vehicle_of_unit).groups.items():
                part = runs_of_vehicle.get(vehicle, period_runs.iloc[:0])
                seen_days = part["day"].unique()
                days_between = (seen_days.max() - seen_days.min()).days + 1 if len(seen_days) else 0
                day_share = len(seen_days) / days_between if days_between else 0.0
                if day_share >= ROSTER_MIN_DAY_SHARE:
                    continue
                low, high = (part["hour"].quantile(list(ROSTER_HOUR_QUANTILES)).tolist() if len(part) else [0.0, float(HOURS_PER_DAY)])
                limit_hours = len(part) > 0 and (high - low) < ROSTER_MAX_HOUR_SPAN
                for member in members:
                    allowed.loc[period_days, member] = np.isin(days[period_days], seen.get(member, []))
                    if limit_hours:
                        hour_from.loc[period_days, member] = low
                        hour_to.loc[period_days, member] = high
                roster_rows.append({"period": period, "vehicle": vehicle, "units": len(members), "days_seen": len(seen_days),
                                    "days_between": days_between, "day_share": day_share, "dispatches": len(part),
                                    "hour_from": low if limit_hours else 0.0, "hour_to": high if limit_hours else float(HOURS_PER_DAY),
                                    "hours_limited": limit_hours})
    roster = pd.DataFrame(roster_rows, columns=["period", "vehicle", "units", "days_seen", "days_between", "day_share", "dispatches",
                                                "hour_from", "hour_to", "hours_limited"])
    if verbose:
        print(f"--- same-vehicle groups: days each label is in service (of {len(days)}, before the roster)\n"
              + "\n".join(f"{group}: {counts}" for group, counts in summary.items()) + "\n")
        if roster_from_record:
            print(f"--- roster: vehicles in service only on the days they are seen, per period "
                  f"({roster.groupby('period').size().to_dict()}); hours limited for {int(roster['hours_limited'].sum())}")
            show_table("rostered vehicles", roster.round(2), verbose)
    return allowed, hour_from, hour_to, roster


def build_crew_groups(units, verbose=VERBOSE):
    """Group each tanker and brush truck that is not GFR's with the engine of the same home station: one crew staffs them.

    ACFR's tankers and brush trucks have no crew of their own; the engine crew of the same station staffs them (ACFR
    audit 2023, printed pp. 16 and 139). A tanker or brush truck joins the engine (type E, not GFR) with the same home
    station; when neither has a station within 150 m in the station layers, the same home position (within
    AT_HOME_RADIUS_M) stands in for it. GFR units get no crew groups (CREW_GROUP_AGENCIES_LEFT_OUT). simulate keeps a
    unit of a group from being sent while another unit of its group is committed to a different incident.

    Input
        units   : the fleet (DataFrame with unit_id, unit_type, unit_agency, home_station, home_lon, home_lat)
        verbose : whether to print the table (bool)
    Output
        One row per tanker or brush truck that is not GFR's and per engine in a group (DataFrame): crew_group (member
        ids joined by "+", empty when no engine matches), unit_id, unit_type, unit_agency, home_station, distance_m
        (from the engine's home), evidence (text).
    Example
        build_crew_groups(units).query("unit_id == 'TK22'")["crew_group"].item() -> 'BR22+E22+TK22'
    """
    candidates = units[~units["unit_agency"].isin(CREW_GROUP_AGENCIES_LEFT_OUT)]
    engines = candidates[candidates["unit_type"] == CREW_ENGINE_TYPE]
    rows, members_of_engine = [], {}
    for unit in candidates[candidates["unit_type"].isin(CREW_SHARING_TYPES)].itertuples():
        distance = metric_distance_m(np.full(len(engines), unit.home_lon), np.full(len(engines), unit.home_lat),
                                     engines["home_lon"].to_numpy(), engines["home_lat"].to_numpy())
        if pd.notna(unit.home_station):
            match = engines["home_station"].eq(unit.home_station).fillna(False).to_numpy()
            evidence = f"same home station {unit.home_station} (home position within 150 m of the station)"
        else:
            match = (distance <= AT_HOME_RADIUS_M) & engines["home_station"].isna().to_numpy()
            evidence = f"same home position within {AT_HOME_RADIUS_M:.0f} m; no station within 150 m in the station layers"
        engine_id = engines["unit_id"].to_numpy()[match][0] if match.any() else None
        if engine_id is not None:
            members_of_engine.setdefault(engine_id, [engine_id]).append(unit.unit_id)
        rows.append({"unit_id": unit.unit_id, "unit_type": unit.unit_type, "unit_agency": unit.unit_agency,
                     "home_station": unit.home_station, "engine": engine_id,
                     "distance_m": float(distance[match][0]) if match.any() else float(np.nanmin(distance)),
                     "evidence": (evidence + f"; staffed by the crew of {engine_id} (ACFR audit 2023, pp. 16 and 139)") if engine_id
                     else "no engine at the same home station or position: no crew group"})
    label_of = {member: "+".join(sorted(members)) for members in members_of_engine.values() for member in members}
    for engine_id in members_of_engine:
        engine = engines.set_index("unit_id").loc[engine_id]
        rows.append({"unit_id": engine_id, "unit_type": CREW_ENGINE_TYPE, "unit_agency": engine["unit_agency"],
                     "home_station": engine["home_station"], "engine": engine_id, "distance_m": 0.0,
                     "evidence": "the engine whose crew staffs the group's tanker and brush truck (ACFR audit 2023, pp. 16 and 139)"})
    groups = pd.DataFrame(rows)
    groups.insert(0, "crew_group", groups["unit_id"].map(label_of).fillna(""))
    groups = groups.drop(columns="engine").sort_values(["crew_group", "unit_type", "unit_id"]).reset_index(drop=True)
    groups["note"] = "GFR units get no crew groups (their cross-staffing is not documented)"
    if verbose:
        print(f"--- crew groups (tankers and brush trucks staffed by the engine crew of their station): "
              f"{groups.loc[groups['crew_group'] != '', 'crew_group'].nunique()} groups; unmatched: "
              f"{groups.loc[groups['crew_group'] == '', 'unit_id'].tolist()}\n{groups.round(0).to_string(index=False)}\n")
    return groups


def build_runs(dispatches, verbose=VERBOSE):
    """Turn the record into runs that the simulator can replay: convert times to seconds and repair broken timelines.

    The simulator counts time in seconds from DAY_ZERO, midnight on 1 October 2024. A few runs in the record have times
    that no unit could follow, so they are repaired. A negative turnout becomes 0, and a clear before the arrival (or,
    for a run that never arrived, before its en route or dispatch) moves to that moment. A run that arrived but never cleared stays
    on scene for the median on-scene time of the complete runs of its class. A run that neither arrived nor cleared is
    released after the median dispatch-to-clear time of the cancelled runs of its class.

    Input
        dispatches : the record from load_engine_record or load_unit_record (DataFrame, one row per run)
        verbose    : whether to print checks of the raw times and the repaired runs (bool)
    Output
        The runs (DataFrame, one row per run, same row labels as dispatches) with the columns incident_id, unit_id,
        unit_class, request_pool, call_received_at, dispatched_at, enroute_at, arrived_at and cleared_at. Times are seconds since
        DAY_ZERO.
    Example
        build_runs(dispatches).loc[0, ["unit_id", "call_received_at", "dispatched_at"]].tolist()
        -> ['E62', 6775.0, 6796.0]          # the call came in at 01:52:55 and E62 was sent at 01:53:16
    """
    runs = dispatches[["incident_id", "unit_id", "unit_class", "request_pool"]].copy()
    for column in ["call_received_at"] + TIME_COLUMNS:
        runs[column] = (dispatches[column] - DAY_ZERO).dt.total_seconds()
    show_table(f"runs, seconds since {DAY_ZERO}", runs, verbose)
    if verbose:
        stamps = runs[TIME_COLUMNS]
        gaps = stamps.ffill(axis=1).diff(axis=1).iloc[:, 1:]                  # between consecutive recorded times
        order = runs.sort_values(["unit_id", "dispatched_at"])
        previous_clear = order.groupby("unit_id")["cleared_at"].shift()
        print("all times whole seconds:", bool(((stamps % 1 == 0) | stamps.isna()).all().all()))
        print("times recorded (1 = present, order dispatched/enroute/arrived/cleared):",
              stamps.notna().astype(int).astype(str).agg("".join, axis=1).value_counts().to_dict())
        print("a later time before an earlier one:", int((gaps < 0).any(axis=1).sum()), "runs")
        print("dispatched before the call:", int((runs.dispatched_at < runs.call_received_at).sum()), "runs")
        print("unit dispatched again before its previous run cleared:", int((order.dispatched_at < previous_clear).sum()), "runs")
    repaired = runs.copy()
    complete = repaired["arrived_at"].notna() & repaired["cleared_at"].notna()
    cancelled = repaired["arrived_at"].isna() & repaired["cleared_at"].notna()
    median_on_scene = (repaired["cleared_at"] - repaired["arrived_at"])[complete].groupby(repaired["unit_class"]).median()
    median_cancelled = (repaired["cleared_at"] - repaired["dispatched_at"])[cancelled].groupby(repaired["unit_class"]).median()
    repaired["enroute_at"] = repaired["enroute_at"].clip(lower=repaired["dispatched_at"])
    repaired["cleared_at"] = repaired["cleared_at"].clip(lower=repaired["arrived_at"])
    repaired["cleared_at"] = repaired["cleared_at"].clip(lower=repaired["enroute_at"])   # a run released before it rolled
    repaired["cleared_at"] = repaired["cleared_at"].clip(lower=repaired["dispatched_at"])
    repaired["cleared_at"] = repaired["cleared_at"].fillna(repaired["arrived_at"] + repaired["unit_class"].map(median_on_scene))
    repaired["cleared_at"] = repaired["cleared_at"].fillna(repaired["dispatched_at"] + repaired["unit_class"].map(median_cancelled))
    if verbose:
        changed = (repaired[TIME_COLUMNS] != runs[TIME_COLUMNS]) & ~(repaired[TIME_COLUMNS].isna() & runs[TIME_COLUMNS].isna())
        rows = changed.any(axis=1)
        print(f"--- timelines repaired: {int(rows.sum())} runs; median on-scene s by class {median_on_scene.round(0).to_dict()}; "
              f"median cancelled s by class {median_cancelled.round(0).to_dict()}\n"
              f"{pd.concat({'recorded': runs.loc[rows, TIME_COLUMNS], 'repaired': repaired.loc[rows, TIME_COLUMNS]}, axis=1).head(20).to_string()}\n")
    return repaired


def two_sided_pools(units):
    """List the request pools whose units of known agency sit on both sides of the GFR line, ambulances excepted.

    Only these pools get an agency line: a pool on one side only would leave some of its recorded requests with no
    unit at all (conservative choice), and transport ambulances are ACFR's countywide.

    Input
        units : the fleet (DataFrame with request_pool and unit_agency)
    Output
        The pool names (list of str), e.g. ["engine", "aerial", "squad and heavy rescue", "chief", ...].
    Example
        "engine" in two_sided_pools(units) -> True
    """
    known = units[units["unit_agency"] != UNKNOWN_AGENCY]
    sides = known.groupby("request_pool")["unit_agency"].agg(lambda agency: (agency == GFR_LABEL).nunique())
    return [pool for pool, count in sides.items() if count == 2 and pool not in AMBULANCE_POOLS]


def aid_runs_from_fy2024_file(dispatches, verbose=VERBOSE):
    """Mark the runs whose call type may get an engine from the other agency, by the FY2024 automatic aid file (port check).

    This is the earlier study's rule: every call type with at least one engine or quint sent by automatic aid in FY2024
    may get an engine of the other agency. It applies to the suppression pool, the only pool of the engine table.

    Input
        dispatches : the 2025 engine record (DataFrame with protocol, unit_agency, jurisdiction)
        verbose    : whether to print the aid dispatches and the coverage (bool)
    Output
        The runs that may cross, per pool (dict): {"suppression": boolean array over the runs}.
    Example
        aid_runs_from_fy2024_file(dispatches)["suppression"].mean() -> share of engine runs on an aid call type
    """
    aid = pd.read_parquet(AUTOMATIC_AID_FY2024)
    engine_aid = aid[aid["Radio_Name"].str.match(r"^(E|Q)\d+$")]
    aid_protocols = set(engine_aid["Problem"].str.extract(r"^([EF]\d{2})", expand=False).dropna())
    show_table("FY2024 automatic aid dispatches (input)", aid, verbose)
    if verbose:
        cross = (dispatches["unit_agency"] == GFR_LABEL) != (dispatches["jurisdiction"] == GFR_LABEL)
        print(f"engine aid dispatches in FY2024: {len(engine_aid):,}; call types with any: {len(aid_protocols)} -> {sorted(aid_protocols)}\n"
              f"FY2025 runs from the other agency whose call type is in the list: {dispatches.loc[cross, 'protocol'].isin(aid_protocols).mean():.1%} "
              f"of {cross.sum():,}\n")
    return {SUPPRESSION_CLASS: dispatches["protocol"].isin(aid_protocols).to_numpy()}


def aid_runs_from_crossing_share(dispatches, units, fit_until, verbose=VERBOSE):
    """Mark the runs whose problem text is open to the other agency for their pool by the fitting-month crossing share.

    Fire-based units cross the GFR line only by this rule: a problem text is open to the other agency for a pool when
    at least AID_MIN_CROSSING_SHARE of the pool's fitting-month responses to it (dispatched runs, units of known agency)
    crossed the line. The key is the normalized problem text, which names the sub-type ("F77-08 MVA/Ent", "F77-14 High
    Mech"), as the 2019 Automatic Aid Agreement opens call types at stated severity levels. A text not seen in the
    fitting months stays closed. Only two-sided pools get a line. build_world applies it for the calibration.

    Input
        dispatches : the record (DataFrame with request_pool, unit_agency, jurisdiction, dispatched_at and problem_text)
        units      : the fleet (DataFrame with request_pool and unit_agency)
        fit_until  : the end of the fitting months (Timestamp, exclusive)
        verbose    : whether to print the open texts per pool (bool)
    Output
        The runs that may cross, per pool (dict): a boolean array over the runs for each two-sided pool, None otherwise.
    Example
        aid_runs_from_crossing_share(dispatches, units, FITTING_MONTHS_END)["engine"].mean() -> share of runs that may cross
    """
    pools = two_sided_pools(units)
    fitting = dispatches[(dispatches["dispatched_at"] < fit_until) & (dispatches["unit_agency"] != UNKNOWN_AGENCY)]
    crossed = (fitting["unit_agency"] == GFR_LABEL) != (fitting["jurisdiction"] == GFR_LABEL)
    share = crossed.groupby([fitting["request_pool"], fitting["problem_text"]]).mean()
    open_keys = {pool: set(share[pool][share[pool] >= AID_MIN_CROSSING_SHARE].index) if pool in share.index.get_level_values(0) else set()
                 for pool in pools}
    if verbose:
        print(f"--- problem texts open to the other agency by crossing share >= {AID_MIN_CROSSING_SHARE:.0%} (fitting months): "
              + "; ".join(f"{pool}: {len(keys)}" for pool, keys in open_keys.items()) + "\n"
              + "\n".join(f"{pool}: {sorted(keys)}" for pool, keys in open_keys.items()) + "\n")
    return {pool: (dispatches["problem_text"].isin(open_keys[pool]).fillna(False).to_numpy() if pool in pools else None)
            for pool in sorted(units["request_pool"].unique())}


def describe_aid_rule(dispatches, aid_runs, fit_until):
    """Tabulate the aid rule per pool: whether a line applies, the call types it opens, and the recorded crossings it allows.

    The calibration writes it among the fitted inputs.

    Input
        dispatches : the record (DataFrame)
        aid_runs   : the runs that may cross per pool, from one of the aid_runs_from_* functions
        fit_until  : the end of the fitting months (Timestamp, exclusive)
    Output
        One row per pool (DataFrame): request_pool, line_applies, open_call_types (protocols joined), crossing runs in
        the record (fitting and check months) and the share of them the rule allows.
    Example
        describe_aid_rule(dispatches, aid_runs, FITTING_MONTHS_END).query("request_pool == 'engine'")
    """
    rows = []
    for pool, may_cross in aid_runs.items():
        in_pool = (dispatches["request_pool"] == pool).to_numpy()
        crossing = in_pool & (dispatches["unit_agency"] != UNKNOWN_AGENCY).to_numpy() & (
            (dispatches["unit_agency"] == GFR_LABEL) != (dispatches["jurisdiction"] == GFR_LABEL)).to_numpy()
        fitting = (dispatches["dispatched_at"] < fit_until).to_numpy()
        row = {"request_pool": pool, "line_applies": may_cross is not None,
               "open_call_types": " ".join(sorted(dispatches.loc[in_pool & may_cross, "protocol"].dropna().unique())) if may_cross is not None else "",
               "crossing_runs_fitting": int((crossing & fitting).sum()), "crossing_runs_check": int((crossing & ~fitting).sum())}
        for months, selected in [("fitting", fitting), ("check", ~fitting)]:
            part = crossing & selected
            row[f"allowed_share_{months}"] = (may_cross[part].mean() if may_cross is not None and part.any() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------------
# Roads and travel time
# ----------------------------------------------------------------------------------------------------------------------

def straight_line_km(lon_from, lat_from, lon_to, lat_to):
    """Compute the straight-line (geodesic) distance in km between points on the WGS84 ellipsoid.

    fit_return_progress uses it to place a unit between its last scene and its home.

    Input
        lon_from, lat_from : longitudes and latitudes of the start points, degrees (floats or arrays)
        lon_to, lat_to     : longitudes and latitudes of the end points, degrees (same shape)
    Output
        The distances in km (float or array of the same shape).
    Example
        straight_line_km(-82.3249, 29.6468, -82.3550, 29.6355) -> 3.17
    """
    return GEOD.inv(lon_from, lat_from, lon_to, lat_to)[2] / 1000


def load_road_network(verbose=VERBOSE):
    """Load the county's drive network and keep its largest strongly connected part, so every node can reach every other.

    build_world loads the network once; every travel time comes from it.

    Input
        verbose : whether to print the network's size and edge speeds (bool)
    Output
        The road network (networkx MultiDiGraph from osmnx). Each edge has a free-flow travel_time in seconds.
    Example
        load_road_network().number_of_nodes() -> 15048
    """
    full_graph = ox.load_graphml(ROAD_NETWORK_GRAPHML)
    graph = ox.truncate.largest_component(full_graph, strongly=True)
    if verbose:
        edges = ox.convert.graph_to_gdfs(graph, nodes=False)
        print(f"road network: {full_graph.number_of_nodes():,} nodes, {full_graph.number_of_edges():,} edges; largest strongly "
              f"connected part kept: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges\n"
              f"edge speed_kph (free flow, OSM): median {edges.speed_kph.median():.0f}, P10 {edges.speed_kph.quantile(0.1):.0f}, "
              f"P90 {edges.speed_kph.quantile(0.9):.0f}; edge travel_time missing: {int(edges.travel_time.isna().sum())}\n")
    return graph


def snap_to_network(graph, dispatches, units, verbose=VERBOSE):
    """Find the road node nearest to each run's call and to each unit's home position.

    build_world uses it so that calls and homes can be routed on the network.

    Input
        graph      : the road network from load_road_network
        dispatches : the record (DataFrame, one row per run); a call without coordinates gets no node
        units      : the fleet (DataFrame with unit_id, home_lon, home_lat)
        verbose    : whether to print the snap distances (bool)
    Output
        Two tables. call_nodes (DataFrame, one row per run): node (road node id, nullable int) and snap_m (metres from
        the call to that node). unit_nodes (DataFrame, one row per unit): unit_id, node and snap_m.
    Example
        snap_to_network(graph, dispatches, units)[1].loc[0, ["unit_id", "snap_m"]].tolist() -> ['E1', 12.3...]
    """
    located = dispatches["incident_lon"].notna()
    nodes, meters = ox.distance.nearest_nodes(graph, X=dispatches.loc[located, "incident_lon"].to_numpy(),
                                              Y=dispatches.loc[located, "incident_lat"].to_numpy(), return_dist=True)
    call_nodes = pd.DataFrame({"node": pd.Series(nodes, index=dispatches.index[located], dtype="Int64"),
                               "snap_m": pd.Series(meters, index=dispatches.index[located])}).reindex(dispatches.index)
    nodes, meters = ox.distance.nearest_nodes(graph, X=units["home_lon"].to_numpy(), Y=units["home_lat"].to_numpy(),
                                              return_dist=True)
    unit_nodes = pd.DataFrame({"unit_id": units["unit_id"], "node": pd.Series(nodes, dtype="Int64"), "snap_m": meters})
    show_table("calls snapped to the network (rows: runs)", call_nodes, verbose)
    show_table("unit home positions snapped to the network", unit_nodes, verbose)
    if verbose:
        print(f"call snap distance (m): median {call_nodes.snap_m.median():.0f}, P90 {call_nodes.snap_m.quantile(0.9):.0f}, "
              f"P99 {call_nodes.snap_m.quantile(0.99):.0f}; over {SNAP_WARN_M} m: {int((call_nodes.snap_m > SNAP_WARN_M).sum())} runs; "
              f"no coordinates: {int(call_nodes.node.isna().sum())} runs\n"
              f"unit snap distance (m): median {unit_nodes.snap_m.median():.0f}, max {unit_nodes.snap_m.max():.0f}; "
              f"distinct home nodes: {unit_nodes.node.nunique()} for {len(unit_nodes)} units\n")
    return call_nodes, unit_nodes


def make_seconds_from_node(graph):
    """Build a function that gives the free-flow network seconds from one road node to every node.

    The returned function computes each node's shortest paths once and keeps them. When it already keeps NODES_KEPT
    nodes and needs a new one, it drops the least recently used node.

    Input
        graph : the road network from load_road_network
    Output
        Two objects. seconds_from_node (function): it takes a road node id and returns an array of seconds, one entry per
        node, in the order of node_position. node_position (Series): the position of each road node in those arrays,
        indexed by road node id.
    Example
        seconds_from_node, node_position = make_seconds_from_node(graph)
        seconds_from_node(84918009)[node_position[84855238]] -> about 41.0
    """
    node_list = list(graph.nodes)
    node_position = pd.Series(np.arange(len(node_list)), index=node_list)
    matrix = nx.to_scipy_sparse_array(ox.convert.to_digraph(graph, weight="travel_time"), nodelist=node_list, weight="travel_time")

    @functools.lru_cache(maxsize=NODES_KEPT)
    def seconds_from_node(node):
        """Free-flow seconds from one road node to every node. Input: road node id (int). Output: array, one entry per
        node in node_position order. Example: seconds_from_node(84918009)[node_position[84855238]] -> about 41.0"""
        return scipy.sparse.csgraph.dijkstra(matrix, directed=True, indices=int(node_position[node]))

    return seconds_from_node, node_position


def network_from_stations(dispatches, call_nodes, unit_nodes, seconds_from_node, node_position, verbose=VERBOSE):
    """Compute the free-flow network seconds from every unit's home position to every run's call (fastest path).

    build_world uses it once; the travel models turn these seconds into modeled travel.

    Input
        dispatches        : the record (DataFrame, one row per run), which gives the row labels
        call_nodes        : each run's call node, from snap_to_network
        unit_nodes        : each unit's home node, from snap_to_network
        seconds_from_node : the function from make_seconds_from_node
        node_position     : each road node's position in the arrays of seconds_from_node (Series, indexed by node id)
        verbose           : whether to print the table's first rows (bool)
    Output
        The network seconds (DataFrame, rows: runs, columns: units). A call without coordinates gets NaN.
    Example
        network_from_stations(dispatches, call_nodes, unit_nodes, seconds_from_node, node_position).loc[0, "E62"]
        -> about 287.0
    """
    located = call_nodes["node"].notna().to_numpy()
    call_positions = node_position[call_nodes.loc[located, "node"].astype("int64")].to_numpy()
    values = np.full((len(dispatches), len(unit_nodes)), np.nan)
    for column, node in enumerate(unit_nodes["node"].astype("int64")):
        values[located, column] = seconds_from_node(node)[call_positions]
    network_seconds = pd.DataFrame(values, index=dispatches.index, columns=unit_nodes["unit_id"])
    show_table("network free-flow seconds, home position -> call (rows: runs)", network_seconds.round(0), verbose)
    if verbose:
        print(f"unreachable pairs: {int(np.isinf(network_seconds.to_numpy()).sum())}\n")
    return network_seconds


def usable_travel_runs(dispatches, network_seconds):
    """Mark the runs whose recorded travel can fit or test the travel model: the unit left from home and travel is real.

    A run is usable when its unit left from its home position, its recorded travel is above 0 s, its unit's network
    seconds to the call are finite, and its position and travel are plausible.

    Input
        dispatches      : the runs (DataFrame with unit_id, at_home, travel_s, travel_usable)
        network_seconds : free-flow network seconds for the same runs (rows: runs, columns: units)
    Output
        Two arrays over the runs: usable (bool) and the network seconds from the run's own unit (float).
    Example
        usable, seconds = usable_travel_runs(dispatches, network_seconds); usable.mean() -> about 0.69 for the engine table
    """
    rows = np.arange(len(dispatches))
    own_unit = network_seconds.columns.get_indexer(dispatches["unit_id"])
    seconds = np.where(own_unit >= 0, network_seconds.to_numpy()[rows, np.maximum(own_unit, 0)], np.nan)
    observed = dispatches["travel_s"].to_numpy(dtype=float, na_value=np.nan)
    usable = (dispatches["at_home"].astype(bool).to_numpy() & (observed > 0) & np.isfinite(seconds)
              & dispatches["travel_usable"].to_numpy(dtype=bool))
    return usable, seconds


def choose_travel_groups(dispatches, network_seconds, fit_until, minimum_runs=None, verbose=VERBOSE):
    """Decide which classes get their own travel fit and which share the pooled fit.

    A class with at least TRAVEL_GROUP_MIN_RUNS usable fitting runs (see usable_travel_runs, dispatched before
    fit_until), or at least its own minimum in minimum_runs (chiefs from TRAVEL_GROUP_MIN_RUNS_BY_CLASS), gets its own travel model and
    travel spread; every other class joins POOLED_TRAVEL_GROUP.

    Input
        dispatches      : the record (DataFrame with unit_class and the fields of usable_travel_runs)
        network_seconds : free-flow network seconds for the same runs
        fit_until       : the end of the fitting months (Timestamp, exclusive)
        minimum_runs    : per-class minimum of usable fitting runs that replaces TRAVEL_GROUP_MIN_RUNS (dict), or None
        verbose         : whether to print the usable runs per class and the groups (bool)
    Output
        The travel group of each class (dict), e.g. {"suppression": "suppression", "tanker": "other classes pooled"}.
    Example
        choose_travel_groups(dispatches, network_seconds, FITTING_MONTHS_END)["brush"] -> 'other classes pooled'
    """
    minimum_runs = minimum_runs or {}
    usable, _ = usable_travel_runs(dispatches, network_seconds)
    fitting = usable & (dispatches["dispatched_at"] < fit_until).to_numpy()
    counts = pd.Series(fitting).groupby(dispatches["unit_class"].to_numpy()).sum()
    group_of_class = {unit_class: unit_class if counts.get(unit_class, 0) >= minimum_runs.get(unit_class, TRAVEL_GROUP_MIN_RUNS) else POOLED_TRAVEL_GROUP
                      for unit_class in dispatches["unit_class"].unique()}
    if verbose:
        print(f"--- usable fitting runs per class (left from home, travel > 0, plausible; before {fit_until.date()}) and travel group\n"
              f"{pd.DataFrame({'usable fitting runs': counts, 'travel group': pd.Series(group_of_class)}).to_string()}\n")
    return group_of_class


def fit_travel_model(dispatches, network_seconds, fit_until, group_label="", verbose=VERBOSE):
    """Fit the travel model of one travel group: a straight line that predicts travel seconds from network seconds.

    The model is travel = a + b x network seconds. It is fitted by least mean absolute error on the usable runs (see
    usable_travel_runs) dispatched before fit_until, and it is tested on the later usable runs.

    Input
        dispatches      : the runs of the group (DataFrame, one row per run)
        network_seconds : free-flow network seconds from every unit to every call, for the same runs
        fit_until       : the end of the fitting months (Timestamp, exclusive)
        group_label     : the group's name, for the printout (str)
        verbose         : whether to print the fitted parameters and the test errors (bool)
    Output
        Two objects. travel_model (function): it takes free-flow network seconds (float or array) and returns modeled
        travel seconds. check (DataFrame, one row): the fitted intercept and slope, the number of fitting and
        test runs, and the mean absolute error, the median absolute error and the mean signed error (bias) of the test
        runs, in minutes.
    Example
        travel_model, check = fit_travel_model(dispatches, network_seconds, ENGINE_STUDY_FITTING_END)
        travel_model(300.0) -> about 449.0        # a = 148.4 s, b = 1.002 on the engine table
    """
    usable, seconds = usable_travel_runs(dispatches, network_seconds)
    observed = dispatches["travel_s"].to_numpy(dtype=float, na_value=np.nan)
    train = usable & (dispatches["dispatched_at"] < fit_until).to_numpy()
    test = usable & ~train

    def linear_seconds(parameters, free_flow_seconds):
        """Travel a + b x network seconds. Input: (a, b) and network seconds (float or array). Output: travel seconds.
        Example: linear_seconds((148.4, 1.002), 300.0) -> 449.0"""
        intercept, slope = parameters
        return intercept + slope * free_flow_seconds

    result = scipy.optimize.minimize(lambda parameters: np.mean(np.abs(linear_seconds(parameters, seconds[train]) - observed[train])),
                                     [60.0, 1.0], method="Nelder-Mead", options={"maxiter": 10_000, "xatol": 1e-8, "fatol": 1e-8})
    error_min = (linear_seconds(result.x, seconds[test]) - observed[test]) / 60
    check = pd.DataFrame({"linear on network time": {
        "intercept s": result.x[0], "slope": result.x[1], "fitting runs": int(train.sum()),
        "test runs": len(error_min), "mean |error| min": np.mean(np.abs(error_min)) if len(error_min) else np.nan,
        "median |error| min": np.median(np.abs(error_min)) if len(error_min) else np.nan,
        "bias min": np.mean(error_min) if len(error_min) else np.nan}}).T
    if verbose:
        print(f"travel model {group_label}: fitted on {train.sum():,} usable runs before {fit_until.date()}, tested on "
              f"{test.sum():,} later runs: travel = {result.x[0]:.1f} s + {result.x[1]:.3f} x network seconds\n{check.to_string()}\n")
    return (lambda free_flow_seconds: linear_seconds(result.x, free_flow_seconds)), check


def pool_members(units, pool):
    """Select the units of the fleet that can answer a request for a pool.

    A unit answers the pool of its own type (REQUEST_POOL_BY_TYPE) and the combined pools of ROLE_POOLS: an
    all-purpose slot of the printed matrix can be filled by any unit whose matrix role includes APU (engine, quint,
    truck or tower), a non-transport slot by any unit whose role includes NT. service_arrays builds the service arrays
    of every pool from it, and build_generated_scenario matches recorded units to requested pools with it.

    Input
        units : the fleet (DataFrame with unit_id, request_pool and matrix_role, e.g. "E;APU;NT")
        pool  : a request pool (str), e.g. "engine" or "all-purpose unit"
    Output
        The member units (DataFrame, a slice of units in the fleet's order).
    Example
        pool_members(units, "all-purpose unit")["unit_id"].tolist()[:3] -> ['E1', 'E2', 'E3']
    """
    if pool in ROLE_POOLS:
        return units[units["matrix_role"].fillna("").str.split(";").apply(lambda roles: ROLE_POOLS[pool] in roles)]
    return units[units["request_pool"] == pool]


def service_arrays(units, allowed, hour_from, hour_to):
    """Collect, per request pool, the arrays that say when each unit of the pool is in service.

    A unit is in service at a moment when the moment lies in its service window, the same-vehicle rule and the roster
    allow the unit that day, and the hour of the day lies in its roster hours. in_service_at reads these arrays at
    every dispatch decision. Besides the pool of each unit type, the combined pools of ROLE_POOLS are listed
    after them when some unit belongs to them, so a unit can belong to two pools.

    Input
        units               : the fleet (DataFrame with unit_id, request_pool, matrix_role, in_service_from, in_service_to)
        allowed             : the allowed days from build_service_rules (DataFrame, days x units, bool)
        hour_from, hour_to  : the roster hours from build_service_rules (DataFrames, days x units, decimal hours)
    Output
        A dict keyed by pool. Each value is a dict: unit_ids (list of str, in the fleet's order), from_s and to_s
        (arrays, seconds since DAY_ZERO), days, hour_from and hour_to (arrays, days x pool units).
    Example
        service_arrays(units, allowed, hour_from, hour_to)["engine"]["unit_ids"][:3] -> ['E1', 'E2', 'E3']
    """
    arrays = {}
    pools = list(units.groupby("request_pool", sort=False))
    pools += [(pool, pool_members(units, pool)) for pool in ROLE_POOLS if len(pool_members(units, pool))]
    for pool, part in pools:
        members = part["unit_id"].tolist()
        arrays[pool] = {"unit_ids": members,
                        "from_s": (part["in_service_from"] - DAY_ZERO).dt.total_seconds().to_numpy(),
                        "to_s": (part["in_service_to"] - DAY_ZERO).dt.total_seconds().to_numpy(),
                        "days": allowed[members].to_numpy(), "hour_from": hour_from[members].to_numpy(),
                        "hour_to": hour_to[members].to_numpy()}
    return arrays


def pools_of_units(service):
    """List, for every unit, the request pools it belongs to, in the order of the service arrays.

    A unit that clears is offered to the waiting runs of every pool it belongs to (simulate), and a crew group's
    partner pools are read from it (build_world). Without combined pools each unit has one pool.

    Input
        service : the arrays from service_arrays (dict keyed by pool, each with unit_ids)
    Output
        The pools of each unit (dict unit id -> list of str), e.g. {"E1": ["engine", "all-purpose unit", "non-transport unit"]}.
    Example
        pools_of_units(service)["Q1"] -> ['aerial', 'all-purpose unit', 'non-transport unit']
    """
    pools = {}
    for pool, arrays in service.items():
        for unit_id in arrays["unit_ids"]:
            pools.setdefault(unit_id, []).append(pool)
    return pools


def in_service_at(service, pool, now_seconds):
    """Tell which units of a request pool are in service at a moment.

    define_available_units calls it at every dispatch decision.

    Input
        service     : the arrays from service_arrays (dict keyed by pool)
        pool        : the request pool (str), e.g. "engine"
        now_seconds : the moment, seconds since DAY_ZERO (float)
    Output
        One flag per unit of the pool, in the order of service[pool]["unit_ids"] (array of bool).
    Example
        in_service_at(service, "engine", 6796.0).sum() -> number of engines in service at 01:53:16 on 1 October
    """
    arrays = service[pool]
    day = min(max(int(now_seconds // SECONDS_PER_DAY), 0), len(arrays["days"]) - 1)
    hour = (now_seconds % SECONDS_PER_DAY) / SECONDS_PER_HOUR
    return ((arrays["from_s"] <= now_seconds) & (arrays["to_s"] >= now_seconds) & arrays["days"][day]
            & (arrays["hour_from"][day] <= hour) & (arrays["hour_to"][day] >= hour))


def estimate_network_travel_seconds(dispatches, network_seconds, response_models, priority_group, service, verbose=VERBOSE):
    """Compute the modeled travel seconds from every unit's home position to every run's call, for the run's own pool.

    Each unit's network seconds go through the travel model of its travel group and of the run's priority group. The
    modeled travel is NaN for a unit outside the pool the run asks for, for a unit out of service at the run's
    recorded dispatch time, and for every unit when the call has no location. The recorded unit always counts as in
    service for its own run: the record shows it staffed at that moment, whatever the roster says. A unit that belongs
    to two pools (an engine is in "engine" and in "all-purpose unit") keeps its travel for a run of either.

    Input
        dispatches      : the runs (DataFrame with request_pool and dispatched_at)
        network_seconds : free-flow network seconds, rows: those runs, columns: units
        response_models : the travel model of each unit for each priority group (dict priority group -> dict unit id ->
                          function)
        priority_group  : each run's priority group (Series indexed like dispatches), e.g. "low"
        service         : the arrays from service_arrays
        verbose         : whether to print the table and the rank of the unit that the record sent (bool)
    Output
        The modeled travel (DataFrame, rows: runs, columns: units, seconds).
    Example
        estimate_network_travel_seconds(dispatches, network_seconds, response_models, priority_group, service).shape -> (37194, 29)
    """
    values = network_seconds.to_numpy()
    estimates = np.full(values.shape, np.nan)
    columns = pd.Index(network_seconds.columns)
    for group_name, models_of_unit in response_models.items():
        rows = np.flatnonzero((priority_group == group_name).to_numpy())
        models = {}
        for unit_id in columns:
            models.setdefault(id(models_of_unit[unit_id]), (models_of_unit[unit_id], []))[1].append(columns.get_loc(unit_id))
        for model, positions in models.values():
            estimates[np.ix_(rows, positions)] = model(values[np.ix_(rows, positions)])
    dispatched_s = (dispatches["dispatched_at"] - DAY_ZERO).dt.total_seconds().to_numpy()
    hour = (dispatched_s % SECONDS_PER_DAY) / SECONDS_PER_HOUR
    run_pool = dispatches["request_pool"].to_numpy()
    allowed = np.zeros(estimates.shape, dtype=bool)                          # in service and in the run's pool, over every pool of the unit
    for pool, arrays in service.items():
        positions = columns.get_indexer(arrays["unit_ids"])
        day = np.clip((dispatched_s // SECONDS_PER_DAY).astype(int), 0, len(arrays["days"]) - 1)
        in_service = ((arrays["from_s"][None, :] <= dispatched_s[:, None]) & (arrays["to_s"][None, :] >= dispatched_s[:, None])
                      & arrays["days"][day] & (arrays["hour_from"][day] <= hour[:, None]) & (arrays["hour_to"][day] >= hour[:, None]))
        own = pd.Index(arrays["unit_ids"]).get_indexer(dispatches["unit_id"])     # the recorded unit was staffed at its own dispatch
        in_service[np.flatnonzero(own >= 0), own[own >= 0]] = True
        allowed[:, positions] |= in_service & (run_pool == pool)[:, None]
    estimated = pd.DataFrame(np.where(allowed, estimates, np.nan), index=dispatches.index, columns=columns)
    show_table("estimated travel seconds along the road network, home -> call, own pool (rows: runs)", estimated.round(0), verbose)
    if verbose:
        rank = estimated.rank(axis=1, method="min")                          # rank 1 is the shortest; units at the same node tie
        own = rank.columns.get_indexer(dispatches["unit_id"])
        rank_of_recorded_unit = np.where(own >= 0, rank.to_numpy()[np.arange(len(rank)), np.maximum(own, 0)], np.nan)
        print("rank of the unit the record sent among in-service units of its pool (by estimated network travel from home):",
              pd.Series(rank_of_recorded_unit).clip(upper=4).map({1: "1st", 2: "2nd", 3: "3rd", 4: "4th or later"})
              .fillna("no estimate").value_counts(normalize=True).round(3).to_dict(), "\n")
    return estimated


def apply_agency_boundaries(estimated_travel, dispatches, units, aid_runs, verbose=VERBOSE):
    """Remove units across the agency line from the modeled travel, except on runs the aid rule lets cross.

    GFR units serve GFR's jurisdiction and every other unit serves the rest of the county. A unit of the other agency
    keeps its travel only on a run that the aid rule of the unit's own pool lets cross; otherwise its travel becomes
    NaN. The rule is read by the unit's pool, not the run's, so that a run of a combined pool (an all-purpose
    slot) lets an engine cross by the engine rule and an aerial unit by the aerial rule; for a run of a single pool the
    two are the same. A pool whose aid rule is None has no line, and units of unknown agency are never removed.

    Input
        estimated_travel : modeled travel (DataFrame, rows: runs, columns: units, seconds)
        dispatches       : the same runs (DataFrame with jurisdiction)
        units            : the fleet (DataFrame with unit_id, request_pool and unit_agency)
        aid_runs         : the runs that may cross per pool of the unit (dict pool -> boolean array over the runs, or None)
        verbose          : whether to print how many run-unit pairs the line removes (bool)
    Output
        The modeled travel with the agency line applied (DataFrame, same shape; removed run-unit pairs are NaN).
    Example
        apply_agency_boundaries(estimated_travel, dispatches, units, aid_runs).loc[0].isna().sum() -> 13
    """
    fleet = units.set_index("unit_id").loc[estimated_travel.columns]
    unit_is_gfr = (fleet["unit_agency"] == GFR_LABEL).to_numpy()
    unit_known = (fleet["unit_agency"] != UNKNOWN_AGENCY).to_numpy()
    call_in_gfr = (dispatches["jurisdiction"] == GFR_LABEL).to_numpy()
    other_agency = unit_is_gfr[None, :] != call_in_gfr[:, None]
    remove = np.zeros(estimated_travel.shape, dtype=bool)
    for pool, may_cross in aid_runs.items():
        if may_cross is None:
            continue
        pool_columns = (fleet["request_pool"] == pool).to_numpy() & unit_known
        remove |= other_agency & ~may_cross[:, None] & pool_columns[None, :]
    bounded = estimated_travel.mask(remove)
    show_table("estimated travel with agency boundaries (rows: runs)", bounded.round(0), verbose)
    if verbose:
        own = bounded.columns.get_indexer(dispatches["unit_id"])
        rows = np.arange(len(bounded))
        unit_removed = (bounded.isna().to_numpy()[rows, np.maximum(own, 0)] & estimated_travel.notna().to_numpy()[rows, np.maximum(own, 0)]) & (own >= 0)
        print(f"run x unit pairs removed by the boundary: {(bounded.isna() & estimated_travel.notna()).to_numpy().mean():.1%}; "
              f"runs whose recorded unit is now outside the rule: {int(unit_removed.sum())} ({unit_removed.mean():.2%}); "
              f"runs left with no allowed unit of their pool: {int(bounded.isna().all(axis=1).sum())}\n")
    return bounded


# ----------------------------------------------------------------------------------------------------------------------
# Where units are: the drive home after a call
# ----------------------------------------------------------------------------------------------------------------------

def return_progress(elapsed_s, drive_home_s, dwell_s=0.0, slowdown=1.0):
    """Compute how much of the drive home a unit has finished some time after it cleared a call.

    The unit first stays dwell_s seconds near the scene. It then drives home, and this drive takes slowdown times as
    long as the modeled drive of drive_home_s seconds.

    Input
        elapsed_s    : seconds since the unit cleared the call (float), e.g. 300.0
        drive_home_s : modeled drive from the scene to the unit's home, in seconds (float), e.g. 600.0
        dwell_s      : seconds the unit stays near the scene before it drives off (float); fitted value about 0
        slowdown     : the real drive time divided by the modeled drive time (float); fitted value about 1.18
    Output
        The fraction of the drive home that the unit has finished, a number from 0 to 1 (float). For example, 0.42
        means the unit has covered 42% of the way home. The function returns None when the unit is already home.
    Example
        return_progress(300.0, 600.0, 0.0, 1.18) -> 0.42      # 300 / (1.18 x 600)
        return_progress(800.0, 600.0, 0.0, 1.18) -> None      # the drive takes 1.18 x 600 = 708 s, so it is home
    """
    if elapsed_s >= dwell_s + slowdown * drive_home_s:
        return None
    return max(0.0, elapsed_s - dwell_s) / (slowdown * drive_home_s)


def fit_return_progress(dispatches, units, call_nodes, home_nodes, seconds_from_node, node_position, travel_model, fit_until,
                        verbose=VERBOSE):
    """Fit the dwell time and the slowdown of return_progress to where units really were when CAD sent them.

    The record gives each unit's AVL position when CAD sent it. The fit uses runs whose unit had arrived at its
    previous call, cleared it less than RETURN_CHECK_SECONDS before, and stood between that scene and its home or at
    home. A unit stands between the two when the straight-line distance from the scene through the unit to its home is
    at most RETURN_CORRIDOR_FACTOR times the direct distance from the scene to its home. The fit keeps units already
    home, because keeping only units still on the road would favor the slow drives. The actual share of the way home
    is the distance from the scene to the unit divided by the sum of that distance and the distance from the unit to
    its home. The fit minimizes the mean absolute share error on runs before fit_until; the later runs test it. The
    calibration gives it the suppression runs only (their clear happens at the scene).

    Input
        dispatches        : the runs to fit on (DataFrame, one row per run)
        units             : the fleet (DataFrame with unit_id, home_lon and home_lat)
        call_nodes        : each run's call node, from snap_to_network
        home_nodes        : the road node of each unit's home position (Series, indexed by unit id)
        seconds_from_node : the function from make_seconds_from_node
        node_position     : each road node's position in the arrays of seconds_from_node (Series, indexed by node id)
        travel_model      : the travel model of these units (function)
        fit_until         : the end of the fitting months (Timestamp, exclusive)
        verbose           : whether to print the fit and the test errors by minutes since clearing (bool)
    Output
        Three objects: the fitted dwell in seconds (float), the fitted slowdown (float), and check (DataFrame, two rows:
        "no dwell, no slowdown" and "AVL-fitted"; columns: test runs, mean absolute share error, median predicted share).
    Example
        fit_return_progress(dispatches, units, call_nodes, home_nodes, seconds_from_node, node_position, travel_model,
                            ENGINE_STUDY_FITTING_END)[:2] -> about (0.0, 1.18)
    """
    order = dispatches.sort_values(["unit_id", "dispatched_at"])
    previous = order.groupby("unit_id")
    sample = pd.DataFrame({"unit_id": order["unit_id"], "dispatched_at": order["dispatched_at"],
                           "scene_row": pd.Series(order.index, index=order.index).groupby(order["unit_id"]).shift(),
                           "elapsed_s": (order["dispatched_at"] - previous["cleared_at"].shift()).dt.total_seconds(),
                           "previous_arrived": previous["arrived_at"].shift().notna(),
                           "at_home": order["at_home"].astype(bool)})
    sample = sample[sample.previous_arrived & sample.elapsed_s.between(0, RETURN_CHECK_SECONDS, inclusive="left")].copy()
    sample["scene_row"] = sample["scene_row"].astype(int)
    scene = dispatches.loc[sample["scene_row"], ["incident_lon", "incident_lat"]].to_numpy()
    home = units.set_index("unit_id").loc[sample["unit_id"], ["home_lon", "home_lat"]].to_numpy()
    avl = dispatches.loc[sample.index, ["unit_lon_at_dispatch", "unit_lat_at_dispatch"]].to_numpy()
    scene_to_unit = straight_line_km(scene[:, 0], scene[:, 1], avl[:, 0], avl[:, 1])
    unit_to_home = straight_line_km(avl[:, 0], avl[:, 1], home[:, 0], home[:, 1])
    scene_to_home = straight_line_km(scene[:, 0], scene[:, 1], home[:, 0], home[:, 1])
    sample["actual_share"] = scene_to_unit / (scene_to_unit + unit_to_home)
    in_corridor = (scene_to_unit + unit_to_home <= RETURN_CORRIDOR_FACTOR * scene_to_home) & (scene_to_home >= RETURN_MIN_KM)
    scene_nodes = call_nodes.loc[sample["scene_row"], "node"].to_numpy()
    usable = in_corridor & ~pd.isna(scene_nodes)
    sample = sample[usable].copy()
    sample["drive_home_s"] = [float(travel_model(seconds_from_node(int(scene_node))[node_position[home_nodes[unit_id]]]))
                              for scene_node, unit_id in zip(scene_nodes[usable], sample["unit_id"])]
    train = (sample["dispatched_at"] < fit_until).to_numpy()

    def predicted_share(part, dwell_s, slowdown):
        """Predicted share of the way home per sample run (1.0 when home). Input: sample rows with elapsed_s and
        drive_home_s, dwell and slowdown. Output: list of floats. Example: predicted_share(sample.head(1), 0.0, 1.18) -> [0.42]"""
        return [1.0 if share is None else share for share in
                (return_progress(elapsed, drive, dwell_s, slowdown) for elapsed, drive in zip(part.elapsed_s, part.drive_home_s))]

    result = scipy.optimize.minimize(lambda parameters: np.mean(np.abs(np.array(predicted_share(sample[train], *np.exp(parameters)))
                                                                       - sample[train].actual_share)),
                                     np.log([60.0, 1.5]), method="Nelder-Mead", options={"maxiter": 10_000, "xatol": 1e-8, "fatol": 1e-8})
    dwell_s, slowdown = np.exp(result.x)
    test = sample[~train].copy()
    test["no dwell, no slowdown"] = predicted_share(test, 0.0, 1.0)
    test["AVL-fitted"] = predicted_share(test, dwell_s, slowdown)
    check = pd.DataFrame({name: {"test runs": len(test), "mean |share error|": np.mean(np.abs(test[name] - test.actual_share)),
                                 "median predicted share": np.median(test[name])}
                          for name in ["no dwell, no slowdown", "AVL-fitted"]}).T
    if verbose:
        minute_band = pd.cut(test.elapsed_s / 60, RETURN_MINUTE_BANDS)
        by_minute = test.groupby(minute_band, observed=True)[["actual_share", "no dwell, no slowdown", "AVL-fitted"]].median()
        by_minute["share at home"] = test.groupby(minute_band, observed=True).at_home.mean()
        by_minute["runs"] = test.groupby(minute_band, observed=True).size()
        print(f"runs sent within {RETURN_CHECK_SECONDS // 60} min of clearing a call they reached, in the scene -> home corridor: "
              f"{len(sample):,}, {sample.at_home.mean():.0%} at home (fit {train.sum():,} before {fit_until.date()}, "
              f"test {len(test):,}); median actual share of the way home {sample.actual_share.median():.2f}\n"
              f"fitted ({result.message}): dwell {dwell_s:.0f} s near the scene, then {slowdown:.2f} x the modeled drive home\n"
              f"{check.round(3).to_string()}\nmedian share by minutes since clear (test runs):\n{by_minute.round(2).to_string()}\n")
    return dwell_s, slowdown, check


def share_of_way_home(unit_id, last_clear, now, call_nodes, home_nodes, seconds_from_node, node_position, travel_model,
                      dwell_s=0.0, slowdown=1.0):
    """Find where a unit is at a given moment: on its way home from its last scene, or at home.

    The simulator stores each unit's last clear in unit_state. After a call the unit reached, last_clear is (clear
    time, row of that run), and the share of the way home is return_progress(elapsed, drive home, dwell_s, slowdown).
    After a cancelled run, last_clear is (release time, row of that run, f), where f is the share of the way to that
    call that the unit had driven. Such a unit drives straight back without dwelling, so its share of the way home is
    1 - f x (1 - b), where b is the share of the drive back that it has finished.

    Input
        unit_id           : the unit (str), e.g. "E3"
        last_clear        : the unit's last clear in the simulation (tuple, see above), or None if it has not run yet
        now               : the current simulation time, seconds since DAY_ZERO (float)
        call_nodes        : each run's call node (DataFrame with column node)
        home_nodes        : the road node of each unit's home position (Series, indexed by unit id)
        seconds_from_node : the function from make_seconds_from_node
        node_position     : each road node's position in the arrays of seconds_from_node (Series, indexed by node id)
        travel_model      : the unit's travel model (function)
        dwell_s, slowdown : the drive-home parameters from fit_return_progress (floats)
    Output
        A pair. While the unit drives home: (share of the way home, array of network seconds from its last scene to
        every node). Otherwise (None, None), which means the unit is at home: it has not run yet, its last run left no
        scene, it cleared RETURN_CHECK_SECONDS or more ago, the scene has no location, or it is already home.
    Example
        A unit that cleared 300 s ago from a scene whose modeled drive home is 600 s (dwell 0, slowdown 1.18):
        share_of_way_home(unit_id, (cleared_s, scene_row), cleared_s + 300, ...)[0] -> 0.42      # 300 / (1.18 x 600)
        share_of_way_home(unit_id, None, now, ...) -> (None, None)                             # has not run yet
    """
    if last_clear is None:
        return None, None
    cleared_s, scene_row, *outbound = last_clear
    elapsed = now - cleared_s
    if scene_row is None or elapsed >= RETURN_CHECK_SECONDS:
        return None, None
    scene_node = call_nodes.at[scene_row, "node"]
    if pd.isna(scene_node):
        return None, None
    from_scene = seconds_from_node(int(scene_node))
    drive_home = float(travel_model(from_scene[node_position[home_nodes[unit_id]]]))
    if outbound:                                                 # released from a cancelled run after a share f of the way out
        progress_back = return_progress(elapsed, outbound[0] * drive_home, 0.0, slowdown)
        share_home = None if progress_back is None else 1 - outbound[0] * (1 - progress_back)
    else:
        share_home = return_progress(elapsed, drive_home, dwell_s, slowdown)
    return (None, None) if share_home is None else (share_home, from_scene)


def travel_while_returning(row, now, unit_state, travel_s, call_nodes, home_nodes, seconds_from_node, node_position,
                           response_model_of_unit, drive_home_model_of_unit, dwell_s=0.0, slowdown=1.0):
    """Correct a run's modeled travel for units that are still driving home from their last call.

    For a unit that has covered a share p of its way home from scene S, the modeled travel to the call is
    (1 - p) x travel(S -> call) + p x travel(home -> call). Every other unit keeps its travel from home. The travel
    model must use network seconds only, as the linear model of fit_travel_model does.

    Input
        row                  : the run's row label (int)
        now                  : the current simulation time, seconds since DAY_ZERO (float)
        unit_state           : each unit's last clear, keyed by unit id (dict, kept by simulate)
        travel_s             : the modeled travel from home to this run's call of each unit of the run's pool, in
                               seconds (Series indexed by unit id; NaN means the unit is not allowed)
        call_nodes           : each run's call node (DataFrame with column node)
        home_nodes, seconds_from_node, node_position, dwell_s, slowdown : as in share_of_way_home
        response_model_of_unit   : each unit's travel model for this run's priority group (dict unit id -> function)
        drive_home_model_of_unit : each unit's travel model over all priorities, for its drive home (dict unit id -> function)
    Output
        Each unit's modeled travel from where it is now to this call, in seconds (Series indexed by unit id). For a
        call without a location the function returns the input travel unchanged; otherwise it returns a new copy.
    Example
        travel_while_returning(row, now, unit_state, travel_s, call_nodes, home_nodes, seconds_from_node, node_position,
                               response_model_of_unit, drive_home_model_of_unit)["E3"] -> about 512.0
    """
    call_node = call_nodes.at[row, "node"]
    if pd.isna(call_node):
        return travel_s
    adjusted = travel_s.copy()
    for unit_id in adjusted.index[adjusted.notna().to_numpy()]:
        share_home, from_scene = share_of_way_home(unit_id, unit_state.get(unit_id), now, call_nodes, home_nodes, seconds_from_node,
                                                   node_position, drive_home_model_of_unit[unit_id], dwell_s, slowdown)
        if share_home is None:
            continue
        from_scene_to_call = float(response_model_of_unit[unit_id](from_scene[node_position[int(call_node)]]))
        adjusted[unit_id] = (1 - share_home) * from_scene_to_call + share_home * travel_s[unit_id]
    return adjusted


# ----------------------------------------------------------------------------------------------------------------------
# Real travel time and aerial units
# ----------------------------------------------------------------------------------------------------------------------

def draw_travel_ratio(spread, inside_city, modeled_seconds, quantile):
    """Draw the ratio of real to modeled travel for one trip, at a given quantile of the ratios of similar trips.

    Similar trips are fitting trips of the same travel group in the same area (inside or outside the city) whose
    modeled travel falls in the same bin. Bins are right-closed, as pd.qcut makes them. A trip shorter or longer than
    every fitting trip uses the first or the last bin.

    Input
        spread          : one group's fitted travel spread from fit_travel_spread (dict keyed by inside_city). Each
                          value is a pair: the inner bin edges in seconds, and one sorted array of observed ratios per bin.
        inside_city     : whether the call is inside the city (bool)
        modeled_seconds : the trip's modeled travel, in seconds (float)
        quantile        : the quantile to draw at, between 0 and 1 (float); each run has its own
    Output
        The ratio of real travel to modeled travel (float).
    Example
        toy = {True: (np.array([300.0]), [np.array([0.5, 1.0, 2.0]), np.array([0.9, 1.0, 1.1])])}
        draw_travel_ratio(toy, True, 200.0, 0.5) -> 1.0     # 200 s falls in the first bin; its median ratio
        draw_travel_ratio(toy, True, 400.0, 0.99) -> 1.1    # 400 s falls in the second bin
    """
    inner_edges, ratios_by_bin = spread[inside_city]
    ratios = ratios_by_bin[int(np.searchsorted(inner_edges, modeled_seconds, side="left"))]
    return float(np.quantile(ratios, quantile, method="inverted_cdf"))


def spread_bin_count(dispatches, network_seconds, fit_until):
    """Choose the number of travel-spread bins per area for a travel group from its number of fitting runs.

    A group gets TRAVEL_SPREAD_BINS bins when each area has at least MIN_RUNS_PER_SPREAD_BIN usable fitting runs per
    bin, and fewer bins (at least one) otherwise.

    Input
        dispatches      : the runs of the group (DataFrame)
        network_seconds : free-flow network seconds for the same runs
        fit_until       : the end of the fitting months (Timestamp, exclusive)
    Output
        The number of bins (int), e.g. 8.
    Example
        spread_bin_count(dispatches, network_seconds, ENGINE_STUDY_FITTING_END) -> 8
    """
    usable, _ = usable_travel_runs(dispatches, network_seconds)
    fitting = usable & (dispatches["dispatched_at"] < fit_until).to_numpy()
    inside = dispatches["in_gainesville_city_limits"].fillna(False).astype(bool).to_numpy()
    smaller_area = min(int((fitting & inside).sum()), int((fitting & ~inside).sum()))
    return int(max(1, min(TRAVEL_SPREAD_BINS, smaller_area // MIN_RUNS_PER_SPREAD_BIN)))


def fit_travel_spread(dispatches, network_seconds, travel_model, spread_quantile, fit_until, bin_count=TRAVEL_SPREAD_BINS,
                      group_label="", verbose=VERBOSE):
    """Fit how real travel spreads around modeled travel for one travel group, and test the fit on the later months.

    The fit uses the travel model's own fitting runs (usable runs before fit_until). For each run, the ratio is
    recorded travel divided by modeled travel. The ratios are kept per area (call inside or outside the city) and per
    bin of modeled travel; each area has bin_count bins with equal numbers of fitting runs. The later runs test the
    fit: each gets its modeled travel times the ratio at the run's own quantile, and if the fit is right, recorded
    travel falls below the predicted 10th percentile and above the predicted 90th percentile about 10% of the time each.
    Brush fires get their own spread on suppression units: pass only their rows and bin_count=BRUSH_SPREAD_BINS.

    Input
        dispatches      : the runs to fit on (DataFrame with travel_s, at_home, in_gainesville_city_limits, travel_usable,
                          dispatched_at)
        network_seconds : free-flow network seconds for the same runs (rows: runs, columns: units)
        travel_model    : the group's travel model (function)
        spread_quantile : each run's quantile, between 0 and 1 (Series indexed by run row)
        fit_until       : the end of the fitting months (Timestamp, exclusive)
        bin_count       : the number of bins of modeled travel per area (int)
        group_label     : the group's name, for the printout (str)
        verbose         : whether to print the trips, the bins and the check (bool)
    Output
        Three objects. spread (dict, the input of draw_travel_ratio). spread_table (DataFrame, one row per area and bin):
        the bin's range of modeled travel in minutes, the number of its fitting runs, the ratio's percentiles P1, P10,
        P50, P90 and P99, the number of test runs, and the shares of test runs below P10 and above P90.
        spread_check (DataFrame, rows: all, inside city, outside city): the number of test runs, the P10, P50 and P90
        of recorded, modeled and drawn travel in minutes, and the shares of test runs whose recorded travel falls below
        the predicted P10 and above the predicted P90.
    Example
        spread, spread_table, spread_check = fit_travel_spread(dispatches, network_seconds, travel_model, spread_quantile,
                                                               ENGINE_STUDY_FITTING_END)
        spread_table.loc[(False, 0), "ratio P50"] -> 1.097      # the shortest engine trips outside the city take ~10% longer
    """
    usable, seconds = usable_travel_runs(dispatches, network_seconds)
    recorded = dispatches["travel_s"].to_numpy(dtype=float, na_value=np.nan)
    trips = pd.DataFrame({"inside_city": dispatches["in_gainesville_city_limits"].fillna(False).astype(bool).to_numpy(),
                          "modeled_s": travel_model(seconds), "recorded_s": recorded,
                          "fitting_run": (dispatches["dispatched_at"] < fit_until).to_numpy()},
                         index=dispatches.index)[usable]
    trips["ratio"] = trips["recorded_s"] / trips["modeled_s"]
    # ponytail: the ratios are kept as recorded, including CAD button slips (P1 as low as 0.02 on the shortest trips); trim them if a use needs physical travel only
    show_table(f"trips for the travel spread {group_label} (runs that left from home)", trips, verbose)
    spread, bins = {}, []
    for inside_city, fit in trips[trips["fitting_run"]].groupby("inside_city"):
        bin_of_trip, edges = pd.qcut(fit["modeled_s"], bin_count, labels=False, retbins=True)
        ratios_by_bin = [np.sort(fit["ratio"][bin_of_trip == b].to_numpy()) for b in range(bin_count)]
        spread[inside_city] = (edges[1:-1], ratios_by_bin)
        for b, ratios in enumerate(ratios_by_bin):
            bins.append({"inside_city": inside_city, "bin": b, "modeled from (min)": edges[b] / 60,
                         "modeled to (min)": edges[b + 1] / 60, "fitting runs": len(ratios),
                         **{f"ratio P{q}": np.quantile(ratios, q / 100) for q in (1, 10, 50, 90, 99)}})
    spread_table = pd.DataFrame(bins).set_index(["inside_city", "bin"])
    test = trips[~trips["fitting_run"]].copy()
    quantile_of_run = {"drawn_s": spread_quantile[test.index], "predicted_p10_s": pd.Series(0.1, index=test.index),
                       "predicted_p90_s": pd.Series(0.9, index=test.index)}
    for name, quantile in quantile_of_run.items():
        test[name] = [modeled * draw_travel_ratio(spread, inside, modeled, quantile[row])
                      for row, inside, modeled in zip(test.index, test["inside_city"], test["modeled_s"])]
    test["bin"] = [int(np.searchsorted(spread[inside][0], modeled, side="left"))      # the bin draw_travel_ratio uses
                   for inside, modeled in zip(test["inside_city"], test["modeled_s"])]
    test["below_p10"], test["above_p90"] = test["recorded_s"] < test["predicted_p10_s"], test["recorded_s"] > test["predicted_p90_s"]
    spread_table = spread_table.join(test.groupby(["inside_city", "bin"]).agg(
        **{"held-out runs": ("below_p10", "size"), "held-out below P10": ("below_p10", "mean"),
           "held-out above P90": ("above_p90", "mean")}))
    checks = {}
    for area, part in [("all", test), *[(AREA_LABELS[flag], test[test["inside_city"] == flag]) for flag in (True, False)]]:
        checks[area] = {"test runs": len(part),
                        **{f"{source} P{q} (min)": part[column].quantile(q / 100) / 60
                           for source, column in [("recorded", "recorded_s"), ("modeled", "modeled_s"),
                                                  ("modeled x drawn ratio", "drawn_s")] for q in (10, 50, 90)},
                        "recorded below predicted P10": part["below_p10"].mean(),
                        "recorded above predicted P90": part["above_p90"].mean()}
    spread_check = pd.DataFrame(checks).T
    if verbose:
        print(f"travel spread {group_label} fitted on {int(trips['fitting_run'].sum()):,} runs before {fit_until.date()} that left "
              f"from home ({bin_count} bins per area), tested on {len(test):,} later runs\n"
              f"--- ratio recorded / modeled travel by area and bin of modeled travel; held-out shares outside the "
              f"bin's P10-P90 (about 0.10 each if calibrated)\n{spread_table.round(3).to_string()}\n"
              f"--- held-out check: travel minutes, and how often recorded travel falls outside the predicted "
              f"P10-P90 (about 0.10 each if calibrated)\n{spread_check.round(3).T.to_string()}\n")
    return spread, spread_table, spread_check


def fit_aerial_penalty(dispatches, runs, units, travel, call_type_of_run, fit_until, verbose=VERBOSE):
    """Fit how many seconds an aerial unit must save over an engine before CAD sends it, separately for each call type.

    An aerial unit (quint, tower, ladder or truck) is a suppression unit with an aerial ladder. CAD does not always send
    the closest suppression unit when an aerial unit could go: for an elevator call CAD prefers it, and for a brush fire
    it rarely sends one. The fit uses calls with one suppression unit whose unit left from home, because there the
    choice and its starting point are known. The units CAD could send are the suppression units with a modeled travel
    (in service and allowed by the agency line) that were not on a run at that moment. The rule adds the penalty to the
    modeled travel of each aerial unit and then sends the unit with the least travel. For each call type, the fit keeps
    the penalty in AERIAL_PENALTY_GRID_S under which the rule most often sends CAD's unit in the fitting months (before
    fit_until); the later months check it. A negative penalty means CAD prefers the aerial unit. When the best penalty
    lies at an edge of the grid, the grid widens by AERIAL_PENALTY_WIDEN_S on each side and the fit is repeated; a call
    type still at an edge beyond AERIAL_PENALTY_MAX_S runs off and takes the penalty fitted on all call types pooled.

    Input
        dispatches       : the suppression runs of the record (DataFrame, one row per run)
        runs             : the repaired runs from build_runs (all classes), which say when each unit was busy
        units            : the fleet (DataFrame with unit_id, unit_class and unit_type)
        travel           : modeled travel with the agency line (DataFrame, rows: runs, columns: units, seconds)
        call_type_of_run : each suppression run's call-type label (Series indexed by run row): "F56 elevator",
                           "F82 brush fire" or "all other calls"
        fit_until        : the end of the fitting months (Timestamp, exclusive)
        verbose          : whether to print the chosen penalties and the agreement around them (bool)
    Output
        Two objects. penalty_by_type (dict): the penalty in seconds for each call-type label. aerial_penalty_fit
        (DataFrame, rows: call type and penalty, with "pooled" for all call types together; columns "fit: all",
        "test: all" (the share of runs where the rule sends CAD's unit), "fitting runs", and "ran off" (whether the call
        type took the pooled penalty)).
    Example
        penalty_by_type, aerial_penalty_fit = fit_aerial_penalty(dispatches, runs, units, record_travel, call_type_of_run,
                                                                 ENGINE_STUDY_FITTING_END)
        penalty_by_type -> {'F56 elevator': -260.0, 'F82 brush fire': 260.0, 'all other calls': 10.0}   # engine table
    """
    suppression = units[units["unit_class"] == SUPPRESSION_CLASS]
    unit_ids = pd.Index(suppression["unit_id"])
    is_aerial = suppression["unit_type"].isin(AERIAL_UNIT_TYPES).to_numpy()
    choices = {}                                                 # per call type: (travel of the candidates, CAD's unit, fitting flags)
    for label, label_rows in call_type_of_run.groupby(call_type_of_run).groups.items():
        part = dispatches.loc[label_rows]
        rows = part.index[(part["n_class_units_sent"] == 1) & part["at_home"].astype(bool) & part["incident_lon"].notna()]
        dispatched_s = runs.loc[rows, "dispatched_at"].to_numpy()
        busy = np.zeros((len(rows), len(unit_ids)), dtype=bool)
        for column, unit_id in enumerate(unit_ids):          # busy: on a run that started before this dispatch and clears after it
            own = runs[runs["unit_id"] == unit_id].sort_values("dispatched_at")
            starts, ends = own["dispatched_at"].to_numpy(), own["cleared_at"].to_numpy()
            # ponytail: only the unit's last run that started before this dispatch is checked; overlapping runs of one unit are rare
            last = np.searchsorted(starts, dispatched_s, side="left") - 1
            busy[:, column] = (last >= 0) & (ends[np.maximum(last, 0)] > dispatched_s)
        candidate_travel = travel.loc[rows, unit_ids].to_numpy()
        choices[label] = (np.where(busy | np.isnan(candidate_travel), np.inf, candidate_travel), unit_ids.get_indexer(part.loc[rows, "unit_id"]),
                          (part.loc[rows, "dispatched_at"] < fit_until).to_numpy())
    choices["pooled"] = tuple(np.concatenate([choice[part] for choice in choices.values()]) for part in range(3))

    def agreement_on_grid(candidate_travel, cad, fitting, grid):
        """Share of runs where the penalized closest unit is CAD's unit, per penalty of the grid. Input: the candidates'
        travel (runs x units), CAD's unit position per run, fitting flags, the grid (array of s). Output: DataFrame indexed
        by penalty, columns "fit: all" and "test: all". Example: agreement_on_grid(*choices["pooled"], AERIAL_PENALTY_GRID_S)"""
        agreement = {}
        for penalty in grid:
            same = np.argmin(candidate_travel + penalty * is_aerial, axis=1) == cad
            agreement[int(penalty)] = {f"{months}: all": same[in_months].mean() if in_months.any() else np.nan
                                       for months, in_months in [("fit", fitting), ("test", ~fitting)]}
        return pd.DataFrame(agreement).T.rename_axis("aerial penalty s")

    penalty_by_type, fit_by_type, ran_off = {}, {}, set()
    for label, choice in choices.items():
        grid = AERIAL_PENALTY_GRID_S
        while True:                                              # widen the grid while the best penalty sits at its edge
            fit = agreement_on_grid(*choice, grid)
            best = float(fit["fit: all"].idxmax())
            at_edge = best in (float(grid[0]), float(grid[-1]))
            if not at_edge or grid[-1] >= AERIAL_PENALTY_MAX_S:
                break
            step = grid[1] - grid[0]
            grid = np.arange(grid[0] - AERIAL_PENALTY_WIDEN_S, grid[-1] + AERIAL_PENALTY_WIDEN_S + step, step)
        if at_edge and label != "pooled":
            ran_off.add(label)
        penalty_by_type[label], fit_by_type[label] = best, fit.assign(**{"fitting runs": int(choice[2].sum())})
    for label in ran_off:
        penalty_by_type[label] = penalty_by_type["pooled"]
    pooled_penalty = penalty_by_type.pop("pooled")
    aerial_penalty_fit = pd.concat(fit_by_type, names=["call type"])
    aerial_penalty_fit["ran off"] = aerial_penalty_fit.index.get_level_values(0).isin(sorted(ran_off))
    if verbose:
        print(f"aerial penalty pooled over all call types: {pooled_penalty:.0f} s; call types that ran off the grid "
              f"(beyond {AERIAL_PENALTY_MAX_S} s) and take it: {sorted(ran_off)}")
        chosen = pd.DataFrame({label: aerial_penalty_fit.loc[(label, int(penalty))] if int(penalty) in aerial_penalty_fit.loc[label].index
                               else aerial_penalty_fit.loc[label].iloc[0] * np.nan for label, penalty in penalty_by_type.items()}).T
        chosen.insert(0, "chosen penalty s", pd.Series(penalty_by_type))
        shown = aerial_penalty_fit[aerial_penalty_fit.index.get_level_values(1) % 60 == 0].unstack(0)
        print(f"--- aerial penalty by call type (calls with one suppression unit, unit from home; negative = the aerial unit "
              f"preferred)\n{chosen.round(3).to_string()}\n"
              f"share of runs where the rule sends CAD's unit, by penalty:\n{shown.round(3).to_string()}\n")
    return penalty_by_type, aerial_penalty_fit


# ----------------------------------------------------------------------------------------------------------------------
# Calls
# ----------------------------------------------------------------------------------------------------------------------

def call_fates(runs, keep_recorded):
    """Collect what the record fixes about the outcome of each call and request pool with two or more simulated runs.

    For such a call and pool, the simulator decides which units arrive for the group as a whole, not row by row. It
    lets the first units of the pool to reach the scene arrive, up to the number of them that arrived in the record,
    and releases the other runs at the moments when the record released them. Runs that keep their recorded unit and
    times are left out of the groups. build_record_scenario stores the result for simulate.

    Input
        runs          : the runs (DataFrame with incident_id, request_pool, arrived_at and cleared_at in seconds)
        keep_recorded : whether each run keeps its recorded unit and times (Series of bool indexed like runs)
    Output
        A dict keyed by (incident id, pool). Each value is a tuple of three parts: the number of runs that arrived
        (int), the moments when the other runs were released (sorted list of seconds), and the on-scene seconds of the
        runs that arrived, in arrival order (list).
    Example
        call_fates(runs, keep_recorded)[("100124-0344", "suppression")] -> (1, [38904.0], [121.0])     # engine table
    """
    fates = {}
    for key, group in runs[~keep_recorded.to_numpy()].groupby(["incident_id", "request_pool"], sort=False):
        if len(group) < 2:
            continue
        arrived = group[group["arrived_at"].notna()].sort_values("arrived_at")
        fates[key] = (len(arrived), sorted(group.loc[group["arrived_at"].isna(), "cleared_at"].tolist()),
                      (arrived["cleared_at"] - arrived["arrived_at"]).tolist())
    return fates


def run_attributes(table, aerial_penalty_by_type):
    """Derive the per-run attributes that the simulator and the policy read, from a dispatch table.

    build_world attaches these to the record scenario; simulate and the policy read them.

    Input
        table                  : a dispatch table (DataFrame with in_gainesville_city_limits, priority and protocol)
        aerial_penalty_by_type : the aerial penalty in seconds for each call-type label (dict, from fit_aerial_penalty)
    Output
        A dict of Series indexed by the table's rows:
        inside_city    : whether the call is inside Gainesville (bool)
        wait_rank      : the order in which waiting runs get a unit, lowest first: 0 for high priority, 1 for moderate,
                         2 for low, 3 for a missing priority
        aerial_penalty : seconds added to an aerial unit's travel when ranking units for this run
        brush          : whether the call is a brush fire; suppression units on brush fires draw their travel from the
                         brush-fire travel spread
    Example
        run_attributes(dispatches, penalty_by_type)["wait_rank"].value_counts().to_dict() -> {2.0: 12740, 0.0: 10409, ...}
    """
    call_type_for_aerial = table["protocol"].map(AERIAL_RULE_CALL_TYPES).fillna("all other calls")
    return {"inside_city": table["in_gainesville_city_limits"].fillna(False).astype(bool),
            "wait_rank": table["priority"].astype("string").map(PRIORITY_RANK).fillna(len(PRIORITY_RANK)).astype(float),
            "aerial_penalty": call_type_for_aerial.map(aerial_penalty_by_type),
            "brush": table["protocol"].eq(BRUSH_FIRE_PROTOCOL).fillna(False)}


# ----------------------------------------------------------------------------------------------------------------------
# Requirements: printed rows, documented plans and matching units to slots
# ----------------------------------------------------------------------------------------------------------------------

def printed_requirement_slots(response_matrix, sub_type, modifiers, protocol="F69"):
    """List the unit slots of a printed row plus its "Add ..." rows, one entry per unit, as matrix-role names.

    The measures read the F69 rows for line 1 of "all units in place"; requests_inside_gfr reads the row of any call
    type to generate the request. A sub-type name that appears twice in a protocol (under two parent rows) is read from the row with no
    parent.

    Input
        response_matrix : the printed fire response matrix (DataFrame with protocol, sub_type, parent_sub_type and
                          n_<role> columns)
        sub_type        : the printed sub-type (str), e.g. "Residential (single-family), Chimney"
        modifiers       : printed "Add ..." rows to add (list of str), e.g. ["Any F69 - Trapped, On Fire or PI"]
        protocol        : the printed protocol of the rows (str), e.g. "F69"
    Output
        The role names (list of str), e.g. ["E", "APU", "ARL", "SQ", "RO", "DC", "DC"].
    Example
        printed_requirement_slots(response_matrix, "Residential (single-family), Chimney", []) -> ['E', 'APU', 'ARL', 'SQ', 'RO', 'DC', 'DC']
        printed_requirement_slots(response_matrix, "Commercial, High-Rise, Apartments", [], "F52") -> ['E', 'ARL']
    """
    rows = response_matrix[response_matrix["protocol"] == protocol]
    slots = []
    for row_name in [sub_type] + modifiers:
        # ponytail: a name printed twice under two parents is read from the parentless row; no generated text needs the others
        row = rows[rows["sub_type"] == row_name].sort_values("parent_sub_type", na_position="first").iloc[0]
        for role in FIRE_MATRIX_ROLES:
            count = row[f"n_{role.lower()}"]
            slots += [role] * (0 if pd.isna(count) else int(count))
    return slots


def matched_slot_count(role_sets, slots):
    """Count the slots that the units can fill at most, each unit filling at most one slot (matching by augmenting paths).

    units_fill_slots asks whether every slot is filled; compare_requests compares a generated request with the recorded
    initial assignment by the size of this matching.

    Input
        role_sets : one set of roles (or pools) per unit (list of sets), e.g. [{"E", "APU", "NT"}, {"APU", "ARL", "NT"}]
        slots     : the slots to fill (list of str), e.g. ["E", "ARL"]
    Output
        The largest number of slots filled at once (int).
    Example
        matched_slot_count([{"APU", "ARL", "NT"}], ["APU", "ARL"]) -> 1     # one quint fills one of the two slots
    """
    holder = {}

    def place(slot, tried):
        """Find a unit for one slot, moving earlier choices if needed. Input: slot index (int), units already visited
        (set). Output: whether the slot got a unit (bool). Example: place(0, set()) -> True when a unit has role slots[0]"""
        for unit, roles in enumerate(role_sets):
            if slots[slot] in roles and unit not in tried:
                tried.add(unit)
                if unit not in holder or place(holder[unit], tried):
                    holder[unit] = slot
                    return True
        return False

    return sum(place(slot, set()) for slot in range(len(slots)))


def units_fill_slots(role_sets, slots):
    """Tell whether the units can fill every slot, each unit filling at most one.

    assembly_minutes calls it after every arrival to see whether the requirement is filled.

    Input
        role_sets : one set of roles per unit (list of sets), e.g. [{"E", "APU", "NT"}, {"APU", "ARL", "NT"}]
        slots     : the slots to fill (list of str), e.g. ["E", "ARL"]
    Output
        Whether every slot gets its own unit (bool).
    Example
        units_fill_slots([{"APU", "ARL", "NT"}], ["APU", "ARL"]) -> False     # one quint cannot fill two slots
    """
    return matched_slot_count(role_sets, slots) == len(slots)


# ----------------------------------------------------------------------------------------------------------------------
# The simulator
# ----------------------------------------------------------------------------------------------------------------------

def define_available_units(unit_resource, now_seconds, service, pool):
    """List the units of a request pool that may be sent now: in service at this moment and not on a run.

    simulate calls it at every dispatch decision, before the policy chooses.

    Input
        unit_resource : each unit's SimPy resource, keyed by unit id (dict); a unit on a run has count 1
        now_seconds : the current simulation time, seconds since DAY_ZERO (float)
        service     : the arrays from service_arrays
        pool        : the request pool the run asks for (str), e.g. "engine"
    Output
        The available unit ids, in the fleet's order (list of str).
    Example
        define_available_units(unit_resource, 6796.0, service, "suppression") -> ['E1', 'E2', 'E4', ...]   # engine table: 25 of 29
    """
    flags = in_service_at(service, pool, now_seconds)
    return [unit_id for unit_id, flag in zip(service[pool]["unit_ids"], flags) if flag and unit_resource[unit_id].count == 0]


def recorded_times_in_order(times):
    """Put a run's recorded times in order where the record has them out of order, for a run that keeps them.

    A unit already at the scene can carry an arrival before its en-route time; the replay moves the arrival to the
    en-route time and the clear to at least the arrival, so the four times run forward. simulate uses it for every run
    that keeps its recorded times.

    Input
        times : the run's four CAD times in seconds (Series: dispatched_at, enroute_at, arrived_at, cleared_at)
    Output
        The times with arrival at least en route and clear at least arrival (Series).
    Example
        recorded_times_in_order(pd.Series({"dispatched_at": 0.0, "enroute_at": 60.0, "arrived_at": 30.0, "cleared_at": 900.0})).tolist()
        -> [0.0, 60.0, 60.0, 900.0]
    """
    ordered = times.copy()
    if pd.notna(ordered["arrived_at"]) and pd.notna(ordered["enroute_at"]):
        ordered["arrived_at"] = max(ordered["arrived_at"], ordered["enroute_at"])
    if pd.notna(ordered["cleared_at"]) and pd.notna(ordered["arrived_at"]):
        ordered["cleared_at"] = max(ordered["cleared_at"], ordered["arrived_at"])
    return ordered


def shift_arrival(times, travel_seconds):
    """Move a run's arrival and clear so that its travel (en route to arrival) takes travel_seconds.

    A run with no en-route time or no arrival time is a cancelled run, and it keeps its times.

    Input
        times          : the run's four CAD times in seconds (Series: dispatched_at, enroute_at, arrived_at, cleared_at)
        travel_seconds : the travel the run should take, in seconds (float)
    Output
        The four times with arrival and clear moved by the same amount (Series).
    Example
        shift_arrival(pd.Series({"dispatched_at": 0.0, "enroute_at": 60.0, "arrived_at": 400.0, "cleared_at": 900.0}),
                      300.0).tolist() -> [0.0, 60.0, 360.0, 860.0]
    """
    if pd.isna(times["enroute_at"]) or pd.isna(times["arrived_at"]):
        return times
    shift = times["enroute_at"] + travel_seconds - times["arrived_at"]
    return times + pd.Series({"dispatched_at": 0.0, "enroute_at": 0.0, "arrived_at": shift, "cleared_at": shift})


def simulate(world, scenario, policy, report=None, verbose=VERBOSE):
    """Simulate every call of a scenario in SimPy, with a dispatch policy choosing the unit of each run within its request pool.

    Each unit is a SimPy resource of capacity one. When a run starts, the environment lists the units of the run's
    request pool that are in service and free, and computes each one's modeled travel from where it is now
    (travel_while_returning, with the travel model of the run's priority group). The policy names the unit to send.
    The environment draws that unit's real travel: its modeled travel times a ratio from the spread of its travel group
    and the run's priority group, taken at the run's own quantile. The run keeps its
    recorded turnout and on-scene time, so its arrival and its clear move together by the same amount; a run that
    waited for a unit also has all its times moved by its wait.
    - A run that keeps its recorded unit and times (scenario["keep_recorded"]: units already at the scene, ambulances,
      community health and units of unknown role), a call without a location, and a run whose pool has no allowed unit
      get the recorded unit with the recorded times when that unit is free, and otherwise wait for it.
    - When no unit can go, the run waits. Each clear offers the free units of that pool to the waiting runs of the
      pool, in order of wait_rank (lower first) and then of waiting time. A run that the record cancelled stops waiting
      at its recorded release and gets no unit.
    - In a call and pool with two or more simulated runs (scenario["fates"]), the group decides which runs arrive: the
      first units of the pool to reach the scene arrive and take the recorded on-scene times in order, up to the recorded
      number of arrivals. At each recorded cancellation moment the group releases one run: a run still waiting if there
      is one, otherwise the unit under way that would arrive last; when no unit is under way, its next run is not sent.
    - A unit released on its way to a call turns home from where it was; a unit that leaves a scene drives home.
    - A unit of a crew group (world["crew_partners"]) cannot be sent by the policy while another unit of its
      group is committed to a different incident; units of one group may go to the same incident together.
    - A unit that clears is offered to the waiting runs of every pool it belongs to (an engine also answers
      all-purpose slots).
    - Generated slots (scenario["generated"]) of one call and pool form a group of their own, keyed (incident,
      pool, GENERATED_GROUP) in the fates, which follows the call's recorded fate for that pool as described above
      (build_generated_scenario sets the arrivals and release moments). A generated slot with no free unit waits at
      most MAX_GENERATED_SLOT_WAIT_S and is then dropped; the drop stands for the group's next release.

    Input
        world    : the dict from build_world (units, road travel, drive-home and travel-spread parameters)
        scenario : the calls to simulate (dict from build_record_scenario or build_generated_scenario): runs
                   (DataFrame, one row per run with request_pool, times in seconds since DAY_ZERO), travel (modeled
                   travel from every home, rows: runs, columns: units), call_nodes, fates (dict keyed by (incident id,
                   pool) or (incident id, pool, GENERATED_GROUP)), keep_recorded, generated, priority_group,
                   spread_quantile, inside_city, wait_rank, aerial_penalty and brush (Series indexed by run row)
        policy   : the dispatch policy (function), called as policy(world, scenario, run, available_units, travel_s); it
                   must return one of available_units whose travel_s is not NaN, or None to wait
        report   : None, or an empty dict that receives: kept_recorded (rows that kept their recorded times),
                   waited_seconds (the seconds each row waited, keyed by row), never_served (rows still waiting at the
                   end), cancelled_while_waiting (rows released before getting a unit), dropped_after_wait (generated
                   slots dropped after MAX_GENERATED_SLOT_WAIT_S) and dispatches (DataFrame, one row per dispatch: run,
                   time_s, unit_id, the unit's last clear, its modeled travel, the travel taken)
        verbose  : whether to print the first rows of the result (bool)
    Output
        The simulated runs (DataFrame, one row per run): dispatched_at, enroute_at, arrived_at and cleared_at in seconds
        since DAY_ZERO, and unit_id. A run that never got a unit has no unit_id. If the record released it while it
        waited, it keeps only its release moment as cleared_at (in a call and pool with two or more runs, also its
        dispatch moment). If it was still waiting when the simulation ended, all its times are missing.
    Example
        simulate(world, world["record"], policies.closest_unit).loc[0].tolist()
        -> [6796.0, 6858.0, 7250.51, 7399.51, 'E62']     # the engine table's first run: E62 sent at 01:53:16
    """
    runs, estimated_travel, wait_rank, fates = scenario["runs"], scenario["travel"], scenario["wait_rank"], scenario["fates"]
    service, call_nodes, keep_recorded = world["service"], scenario["call_nodes"], scenario["keep_recorded"]
    run_pool = runs["request_pool"]
    travel_values = estimated_travel.to_numpy()
    pool_columns = {pool: estimated_travel.columns.get_indexer(arrays["unit_ids"]) for pool, arrays in service.items()}
    pool_index = {pool: pd.Index(arrays["unit_ids"]) for pool, arrays in service.items()}
    env = simpy.Environment()
    unit_resource = {unit_id: simpy.Resource(env, capacity=1)                # every fleet unit, plus recorded units left out of the fleet (their runs keep their times)
                     for unit_id in pd.unique(pd.concat([world["units"]["unit_id"], runs["unit_id"]]).dropna())}
    unit_state = {}                                              # keyed by unit id: (last clear time in seconds, row of the run it left or None, share of the way out if released)
    committed_incident = {}                                      # keyed by unit id: the incident the unit is committed to, from its reservation to its release
    crew_partners = world["crew_partners"]                       # keyed by unit id: the other units of its crew group
    pools_of_unit = pools_of_units(service)                      # keyed by unit id: every pool the unit answers
    generated = scenario["generated"]
    simulated = pd.DataFrame(np.nan, index=runs.index, columns=TIME_COLUMNS)
    simulated["unit_id"] = pd.Series(index=runs.index, dtype="object")
    waiting = []                                                 # runs with no unit yet: (wait_rank, start of the wait, row, wake-up event)
    kept_recorded, waited_seconds, cancelled_while_waiting, dropped_after_wait, dispatch_log = [], {}, [], [], []

    def pick(row):
        """Choose the unit for a run now and draw its travel. Input: run row label (int). Output: (unit id or None,
        travel seconds or None when the recorded times are kept). Example: pick(0) -> ('R23', 632.5)"""
        run = runs.loc[row]
        recorded_unit_free = pd.notna(run["unit_id"]) and unit_resource[run["unit_id"]].count == 0   # a generated slot may have no recorded unit
        travel_s = None
        if keep_recorded[row]:                                   # at the scene, ambulance, community health, unknown: the recorded unit with its recorded times
            unit_id, travel_seconds = (run["unit_id"] if recorded_unit_free else None), None
        else:
            pool, priority = run["request_pool"], scenario["priority_group"][row]
            home_travel = pd.Series(travel_values[estimated_travel.index.get_loc(row), pool_columns[pool]], index=pool_index[pool])
            travel_s = travel_while_returning(row, env.now, unit_state, home_travel, call_nodes, world["home_nodes"],
                                              world["seconds_from_node"], world["node_position"], world["response_models"][priority],
                                              world["drive_home_model_of_unit"], world["dwell_s"], world["slowdown"])
            available = define_available_units(unit_resource, env.now, service, pool)
            if recorded_unit_free and run["unit_id"] not in available and run["unit_id"] in pool_index[pool]:
                available = available + [run["unit_id"]]          # the recorded unit was staffed for this run, whatever the roster says
            available = [unit_id for unit_id in available         # a crew already committed to another incident cannot staff this unit
                         if all(committed_incident.get(partner, run["incident_id"]) == run["incident_id"] for partner in crew_partners.get(unit_id, ()))]
            if travel_s.isna().all():                            # no location or no allowed unit: the recorded unit with its recorded times when free
                unit_id, travel_seconds = (run["unit_id"] if recorded_unit_free else None), None
            else:
                unit_id = policy(world, scenario, run, available, travel_s)
                assert unit_id is None or (unit_id in available and pd.notna(travel_s[unit_id])), \
                    f"the policy chose {unit_id} for run {row}, which is not available or not allowed"
                travel_seconds = None
                if unit_id is not None:
                    modeled_s = float(travel_s[unit_id])
                    group = world["travel_group_of_unit"][unit_id]
                    spread = (world["brush_spread"][group] if scenario["brush"][row] and group in world["brush_spread"]
                              else world["travel_spread"][(group, priority)])
                    travel_seconds = modeled_s * draw_travel_ratio(spread, bool(scenario["inside_city"][row]), modeled_s,
                                                                   scenario["spread_quantile"][row])
        if report is not None and unit_id is not None:          # every caller sends the chosen unit at once, so the dispatch is logged here
            dispatch_log.append((row, env.now, unit_id, unit_state.get(unit_id),
                                 np.nan if travel_s is None else travel_s.get(unit_id, np.nan), travel_seconds))
        return unit_id, travel_seconds

    def serve_waiting(pool):
        """Offer the free units of a pool to the runs of that pool that wait, by wait rank then waiting time. Input:
        the pool of the run that just cleared (str). Output: None (granted runs wake up). Example: serve_waiting("chief")"""
        # ponytail: waiting runs are offered units only at clears of their pool; a unit entering service mid-wait waits for the next clear
        for item in sorted(waiting, key=lambda item: item[:2]):
            if run_pool[item[2]] != pool:
                continue
            unit_id, travel_seconds = pick(item[2])
            if unit_id is not None:
                waiting.remove(item)                             # the request is granted now, so the next run sees the unit busy
                committed_incident[unit_id] = runs.at[item[2], "incident_id"]
                item[3].succeed((unit_id, travel_seconds, unit_resource[unit_id].request()))

    def offer_freed_unit(unit_id, row):
        """Offer a unit that just cleared to the waiting runs of every pool it answers, then to those of its crew
        partners' pools. Input: the unit (str) and the row of the run it cleared (int). Output: None.
        Example: offer_freed_unit("E22", 1043)"""
        for pool in pools_of_unit.get(unit_id, [run_pool[row]]):  # a recorded unit outside the fleet answers its run's pool only
            serve_waiting(pool)
        for pool in world["crew_partner_pools"].get(unit_id, ()):  # the crew is free again for the partner units
            serve_waiting(pool)

    def unit_run(row):
        """SimPy process of a run that is alone in its call and class: wait for its moment, get a unit (or wait), move
        through its times. Input: run row label (int). Output: None (fills simulated). Example: env.process(unit_run(0))"""
        times = runs.loc[row, TIME_COLUMNS]
        start = times.dropna().min()
        yield env.timeout(start - env.now)
        yield env.timeout(0)                                     # runs clearing in this same second free their units first
        unit_id, travel_seconds = pick(row)
        request = None
        if unit_id is None:                                      # no unit to send: wait for a clear
            wake = env.event()
            item = (wait_rank[row], env.now, row, wake)
            waiting.append(item)
            cancelled = pd.isna(times["arrived_at"])             # its release time comes from the record
            if cancelled:                                        # it stops waiting at its recorded release
                yield wake | env.timeout(max(0.0, times["cleared_at"] - env.now))
                if not wake.triggered:
                    waiting.remove(item)
                    cancelled_while_waiting.append(row)
                    simulated.at[row, "cleared_at"] = env.now    # the request ends here, with no unit
                    return
            unit_id, travel_seconds, request = yield wake
            waited_seconds[row] = env.now - start
            release = times["cleared_at"]
            times = times + waited_seconds[row]                  # the run starts when it gets its unit
            if cancelled:                                        # ...but a cancelled run still ends at its recorded release
                times["cleared_at"] = release
                if times["enroute_at"] > release:
                    times["enroute_at"] = np.nan
        if travel_seconds is None:
            kept_recorded.append(row)
            times = recorded_times_in_order(times)
        recorded = (times if travel_seconds is None else shift_arrival(times, travel_seconds)).dropna().sort_values()
        simulated.at[row, "unit_id"] = unit_id
        committed_incident[unit_id] = runs.at[row, "incident_id"]
        with (request or unit_resource[unit_id].request()) as unit:
            yield unit
            for column, at in recorded.items():
                yield env.timeout(at - env.now)
                simulated.at[row, column] = env.now
        committed_incident.pop(unit_id, None)
        enroute_s = simulated.at[row, "enroute_at"]
        if "arrived_at" not in recorded.index and travel_seconds and not pd.isna(enroute_s):
            # ponytail: the share of the way out assumes the unit left from home; a unit that left another scene is placed on the line from its home to the call
            outbound_share = min(1.0, max(0.0, (env.now - enroute_s) / travel_seconds))
            unit_state[unit_id] = (env.now, row, outbound_share) if outbound_share > 0 else (env.now, None)
        else:
            unit_state[unit_id] = (env.now, row if "arrived_at" in recorded.index else None)
        offer_freed_unit(unit_id, row)

    def group_run(row, group_state, under_way):
        """SimPy process of one run of a call and class whose arrivals the group decides (two or more recorded runs, or
        the generated slots of one pool). Input: run row label, the group's shared state (dict) and its units under way
        (dict). Output: None (fills simulated). Example: env.process(group_run(row, group_state, under_way))"""
        times = runs.loc[row, TIME_COLUMNS]
        yield env.timeout(times["dispatched_at"] - env.now)
        yield env.timeout(0)                                     # runs clearing in this same second free their units first
        if group_state["releases_pending"]:                      # a release found no run under way: this run is not sent
            group_state["releases_pending"] -= 1
            cancelled_while_waiting.append(row)
            simulated.loc[row, ["dispatched_at", "cleared_at"]] = env.now
            return
        unit_id, travel_seconds = pick(row)
        request = None
        if unit_id is None:                                      # no unit to send: wait; the group may release the wait
            wake = env.event()
            item = (wait_rank[row], env.now, row, wake)
            waiting.append(item)
            if generated[row]:                                   # a generated slot waits at most MAX_GENERATED_SLOT_WAIT_S
                yield wake | env.timeout(MAX_GENERATED_SLOT_WAIT_S)
                if not wake.triggered:                           # dropped: it stands for the group's next release
                    waiting.remove(item)
                    dropped_after_wait.append(row)
                    group_state["drops_unmatched"] += 1
                    simulated.loc[row, ["dispatched_at", "cleared_at"]] = [times["dispatched_at"], env.now]
                    return
            granted = yield wake
            if granted is None:
                cancelled_while_waiting.append(row)
                simulated.loc[row, ["dispatched_at", "cleared_at"]] = [times["dispatched_at"], env.now]
                return
            unit_id, travel_seconds, request = granted
            waited_seconds[row] = env.now - times["dispatched_at"]
        turnout_s = times["enroute_at"] - times["dispatched_at"]
        simulated.at[row, "unit_id"] = unit_id
        committed_incident[unit_id] = runs.at[row, "incident_id"]
        with (request or unit_resource[unit_id].request()) as unit:
            yield unit
            simulated.at[row, "dispatched_at"] = env.now
            arrival_s = env.now + turnout_s + travel_seconds
            under_way[row] = (arrival_s, env.active_process)
            try:
                yield env.timeout(turnout_s)
                simulated.at[row, "enroute_at"] = env.now
                yield env.timeout(arrival_s - env.now)
            except simpy.Interrupt as interrupt:                 # released by the group at a recorded cancellation moment
                assert interrupt.cause == "released by the call", interrupt.cause
                enroute_s = simulated.at[row, "enroute_at"]
                outbound_share = 0.0 if pd.isna(enroute_s) else min(1.0, (env.now - enroute_s) / travel_seconds)
                unit_state[unit_id] = (env.now, row, outbound_share) if outbound_share > 0 else (env.now, None)
            else:
                under_way.pop(row, None)
                if group_state["arrived"] < group_state["arrivals"]:   # the group still needs a unit on scene
                    simulated.at[row, "arrived_at"] = env.now
                    on_scene_s = group_state["on_scene_s"][group_state["arrived"]]
                    group_state["arrived"] += 1
                    yield env.timeout(on_scene_s)
                    unit_state[unit_id] = (env.now, row)
                else:                                            # the group has its arrivals: released at the scene
                    unit_state[unit_id] = (env.now, row, 1.0)
            simulated.at[row, "cleared_at"] = env.now
        committed_incident.pop(unit_id, None)
        offer_freed_unit(unit_id, row)

    def release_extra_runs(group_rows, group_state, under_way):
        """SimPy process that releases one run of a group at each recorded cancellation moment: a waiting run if any,
        else the unit under way that would arrive last, else the next run is not sent; a generated slot dropped after
        its wait stands for the next moment. Input: the group's row labels (set), its state and its units under way.
        Output: None. Example: env.process(release_extra_runs({2, 3}, state, {}))"""
        for moment in group_state["release_moments"]:
            yield env.timeout(max(0.0, moment - env.now))
            if group_state["drops_unmatched"]:                   # a dropped slot already counts as this release
                group_state["drops_unmatched"] -= 1
                continue
            queued = [item for item in waiting if item[2] in group_rows]   # only the group's own runs
            if queued:
                waiting.remove(queued[-1])
                queued[-1][3].succeed(None)
            elif under_way:
                last = max(under_way, key=lambda row: under_way[row][0])
                under_way.pop(last)[1].interrupt("released by the call")
            else:
                group_state["releases_pending"] += 1

    def call(call_runs):
        """SimPy process of one call: at the call received time, start one process per run, grouped by request pool and
        by whether the run is a generated slot; runs that keep their recorded unit and times run alone. Input: the call's
        run row labels (list of int). Output: None. Example: env.process(call([2, 3]))"""
        yield env.timeout(runs.at[call_runs[0], "call_received_at"] - env.now)
        incident = runs.at[call_runs[0], "incident_id"]
        located = pd.notna(call_nodes.at[call_runs[0], "node"])
        rows_by_group = {}
        for row in call_runs:
            if keep_recorded[row]:
                env.process(unit_run(row))
            else:
                key = (incident, run_pool[row], GENERATED_GROUP) if generated[row] else (incident, run_pool[row])
                rows_by_group.setdefault(key, []).append(row)
        for key, group_rows in rows_by_group.items():
            if located and key in fates:
                arrivals, release_moments, on_scene_s = fates[key]
                group_state = {"arrivals": arrivals, "release_moments": release_moments, "on_scene_s": on_scene_s,
                               "arrived": 0, "releases_pending": 0, "drops_unmatched": 0}
                under_way = {}                                   # keyed by run: (the time its unit would arrive, its process)
                env.process(release_extra_runs(set(group_rows), group_state, under_way))
                for row in group_rows:
                    env.process(group_run(row, group_state, under_way))
            else:
                for row in group_rows:
                    env.process(unit_run(row))

    for call_runs in runs.groupby("incident_id", sort=False).groups.values():
        env.process(call(list(call_runs)))
    env.run()
    show_table("simulated CAD times (seconds since day zero) and unit used", simulated, verbose)
    if report is not None:
        report.update(kept_recorded=kept_recorded, waited_seconds=waited_seconds, never_served=[item[2] for item in waiting],
                      cancelled_while_waiting=cancelled_while_waiting, dropped_after_wait=dropped_after_wait,
                      dispatches=pd.DataFrame(dispatch_log, columns=["run", "time_s", "unit_id", "last_clear", "modeled_s", "travel_s"]))
    return simulated


# ----------------------------------------------------------------------------------------------------------------------
# The world: every fixed input, fitted once
# ----------------------------------------------------------------------------------------------------------------------

def priority_groups(dispatches, travel_by_priority):
    """Give each run its priority group for the travel fits: high and moderate, low, or missing; or one group for all runs.

    Travel is fitted separately by response mode (PRIORITY_GROUP_BY_PRIORITY). build_world uses the groups for the fits, and
    simulate reads each run's group to pick its travel model and spread.

    Input
        dispatches         : the record (DataFrame with priority)
        travel_by_priority : whether travel is split by priority group (bool)
    Output
        The group of each run (Series of str indexed like dispatches): "high and moderate", "low", "missing", or
        ALL_PRIORITIES for every run when travel is not split.
    Example
        priority_groups(dispatches, True).value_counts() -> high and moderate 54,543, low 33,128, missing 17,813
    """
    if not travel_by_priority:
        return pd.Series(ALL_PRIORITIES, index=dispatches.index)
    return dispatches["priority"].astype(object).map(PRIORITY_GROUP_BY_PRIORITY).fillna(MISSING_PRIORITY_GROUP).astype(str)


def keep_recorded_mask(dispatches, keep_at_scene, keep_ambulances, keep_off_matrix=False):
    """Mark the runs that keep their recorded unit and times instead of being dispatched by the policy.

    A unit already at the scene (at_scene_on_dispatch) keeps its run. Every transport-ambulance run follows the record,
    which removes the hospital leg from what the replay has to guess (AMBULANCE_POOLS gives the numbers). Community-health
    units and units of unknown role (OFF_MATRIX_CLASSES) follow the record too, since no response matrix and no plan
    moves them. build_world builds the record scenario from this mask.

    Input
        dispatches      : the record (DataFrame with at_scene_on_dispatch, request_pool and unit_class)
        keep_at_scene   : whether runs already at the scene keep their recorded unit and times (bool)
        keep_ambulances : whether transport-ambulance runs keep theirs (bool)
        keep_off_matrix : whether community-health runs and runs of units of unknown role keep theirs (bool)
    Output
        One flag per run (Series of bool indexed like dispatches).
    Example
        keep_recorded_mask(dispatches, True, True, True).sum() -> runs kept by rules 4 and 6 and by the run-1d rule
    """
    keep = pd.Series(False, index=dispatches.index)
    if keep_at_scene:
        keep |= dispatches["at_scene_on_dispatch"].astype(bool)
    if keep_ambulances:
        keep |= dispatches["request_pool"].isin(AMBULANCE_POOLS)
    if keep_off_matrix:
        keep |= dispatches["unit_class"].isin(OFF_MATRIX_CLASSES)
    return keep


def build_record_scenario(world, aid_runs, keep_recorded, verbose=VERBOSE, generated=None):
    """Assemble the 2025 record as a scenario for simulate, under one agency rule and one set of runs that keep their times.

    build_world makes the record scenario with it; build_generated_scenario passes its own runs in the world's place and
    marks its generated slots, which never keep recorded times and are left out of the call fates.

    Input
        world         : the dict from build_world (needs dispatches, runs, units, estimated_travel, call_nodes,
                        spread_quantile, priority_group, aerial_penalty_by_type)
        aid_runs      : the runs that may cross the agency line, per pool (dict from an aid_runs_from_* function)
        keep_recorded : the runs that keep their recorded unit and times (Series of bool, from keep_recorded_mask)
        verbose       : whether to print what the agency line removes (bool)
        generated     : the generated slots (Series of bool indexed like the runs), or None when there are none
    Output
        The scenario (dict): dispatches, runs, travel (modeled travel with the agency line), call_nodes,
        spread_quantile, priority_group, keep_recorded (the runs kept by rule plus the recorded runs whose pool has no
        allowed unit at the recorded time: no location, or every unit of the pool out of service or across the line;
        they get the recorded unit and times), kept_by_rule, no_allowed_unit,
        aid_runs, fates (from call_fates), generated, and inside_city, wait_rank, aerial_penalty and brush (from
        run_attributes).
    Example
        scenario = build_record_scenario(world, aid_runs, keep_recorded_mask(world["dispatches"], True, False))
    """
    dispatches, runs = world["dispatches"], world["runs"]
    generated = pd.Series(False, index=dispatches.index) if generated is None else generated
    travel = apply_agency_boundaries(world["estimated_travel"], dispatches, world["units"], aid_runs, verbose)
    no_allowed_unit = travel.isna().all(axis=1) & ~generated     # no location, or no unit of the pool in service and allowed at the recorded time
    keep = (keep_recorded | no_allowed_unit) & ~generated
    if verbose:
        print(f"runs that keep their recorded unit and times: {int(keep.sum()):,} (by rule {int(keep_recorded.sum()):,}; with no allowed "
              f"unit of their pool {int(no_allowed_unit.sum()):,}, of which {int((no_allowed_unit & ~keep_recorded).sum()):,} not kept by rule)\n")
    return {"dispatches": dispatches, "runs": runs, "travel": travel, "call_nodes": world["call_nodes"],
            "spread_quantile": world["spread_quantile"], "priority_group": world["priority_group"], "keep_recorded": keep,
            "kept_by_rule": keep_recorded, "no_allowed_unit": no_allowed_unit, "aid_runs": aid_runs,
            "fates": call_fates(runs, keep | generated), "generated": generated,
            **run_attributes(dispatches, world["aerial_penalty_by_type"])}


def build_world(dispatches, units, fit_until, aid_rule, roster_from_record=False, travel_by_priority=False, keep_at_scene=False,
                keep_ambulances=False, crew_groups=False, class_travel_minimums=None, keep_off_matrix=False, verbose=VERBOSE):
    """Fit every fixed input of the environment for a record and its fleet, in an order where each part uses earlier results.

    The parts are: the repaired runs, the service rules (same-vehicle days and, when asked, the roster), the agency
    line, the road network, the travel groups and their travel models and spreads (when asked, also by priority group),
    the modeled travel from every home to every call, the drive home (fitted on suppression runs), the brush-fire
    spread, the aerial penalty (fitted when a request pool mixes engines and aerial units: the engine table's suppression
    pool, or the all-purpose pool of the all-unit table; the suppression runs are then ranked as requests of that pool),
    and the record as a scenario. The calibration fits the all-unit table on FITTING_MONTHS_END with AID_RULE_TEXT_SHARE
    and every flag on; the port check fits the engine table on ENGINE_STUDY_FITTING_END with AID_RULE_FY2024_FILE and
    every flag off, which reproduces the earlier simulator.

    Input
        dispatches         : the record (DataFrame from load_engine_record or load_unit_record)
        units              : the fleet (DataFrame from the same loader)
        fit_until          : the end of the fitting months (Timestamp, exclusive)
        aid_rule           : AID_RULE_TEXT_SHARE (calibration) or AID_RULE_FY2024_FILE (port check) (str)
        roster_from_record : read the roster of each period from that period's record (bool)
        travel_by_priority : fit travel separately by priority group (bool)
        keep_at_scene      : units already at the scene keep their recorded runs (bool)
        keep_ambulances    : transport-ambulance runs follow the record (bool)
        crew_groups        : ACFR's tankers and brush trucks share the crew of their station's engine (bool)
        class_travel_minimums : per-class minimum of usable fitting runs for an own travel fit (dict, e.g.
                             TRAVEL_GROUP_MIN_RUNS_BY_CLASS), or None
        keep_off_matrix    : community-health runs and runs of units of unknown role follow the record (bool)
        verbose            : whether every part prints its tables (bool)
    Output
        The world (dict) with these keys:
        dispatches, runs, units, service, roster : the record, its repaired runs, the fleet, the service arrays per pool
            and the rostered vehicles
        graph, call_nodes, home_nodes, seconds_from_node, node_position, network_seconds : the road network and routing
        travel_group_of_class, travel_group_of_unit, priority_group : travel groups and each run's priority group
        travel_models, travel_spread : model and spread per (travel group, priority group)
        response_models, drive_home_model_of_unit : per priority group, each unit's travel model; each unit's model
            over all priorities for its drive home
        estimated_travel, spread_quantile : modeled travel before the agency line, and each run's travel quantile
        dwell_s, slowdown, brush_spread : the drive-home parameters and the brush-fire spread of suppression units
        aerial_penalty_by_type, aerial_indicator : the penalty per call type and the aerial flag of each unit
        crew_groups, crew_partners, crew_partner_pools : the crew-group table, each unit's partners, and the pools of
            its partners (empty without crew groups)
        fits : the tables that check each fitted input (dict of DataFrames)
        record : the 2025 record as a scenario under aid_rule (from build_record_scenario)
    Example
        world = build_world(*load_engine_record(verbose=False), ENGINE_STUDY_FITTING_END, AID_RULE_FY2024_FILE, verbose=False)
        world["aerial_penalty_by_type"] -> {'F56 elevator': -260.0, 'F82 brush fire': 260.0, 'all other calls': 10.0}
    """
    runs = build_runs(dispatches, verbose)
    allowed, hour_from, hour_to, roster = build_service_rules(dispatches, units, roster_from_record, verbose)
    service = service_arrays(units, allowed, hour_from, hour_to)
    aid_runs = (aid_runs_from_fy2024_file(dispatches, verbose) if aid_rule == AID_RULE_FY2024_FILE
                else aid_runs_from_crossing_share(dispatches, units, fit_until, verbose))
    graph = load_road_network(verbose)
    call_nodes, unit_nodes = snap_to_network(graph, dispatches, units, verbose)
    seconds_from_node, node_position = make_seconds_from_node(graph)
    home_nodes = unit_nodes.set_index("unit_id")["node"].astype("int64")
    network_seconds = network_from_stations(dispatches, call_nodes, unit_nodes, seconds_from_node, node_position, verbose)

    travel_group_of_class = choose_travel_groups(dispatches, network_seconds, fit_until, class_travel_minimums, verbose)
    group_of_run = dispatches["unit_class"].map(travel_group_of_class)
    priority_group = priority_groups(dispatches, travel_by_priority)
    spread_quantile = pd.Series(np.random.default_rng(TRAVEL_SPREAD_SEED).random(len(runs)), index=runs.index)
    base_models, base_spreads, travel_checks, spread_tables, spread_checks = {}, {}, {}, {}, {}
    for group in pd.unique(group_of_run):
        rows = group_of_run == group
        base_models[group], travel_checks[(group, ALL_PRIORITIES)] = fit_travel_model(dispatches[rows], network_seconds[rows], fit_until, group, verbose)
        base_spreads[group], spread_tables[(group, ALL_PRIORITIES)], spread_checks[(group, ALL_PRIORITIES)] = fit_travel_spread(
            dispatches[rows], network_seconds[rows], base_models[group], spread_quantile, fit_until,
            spread_bin_count(dispatches[rows], network_seconds[rows], fit_until), group, verbose)
    suppression_group = travel_group_of_class[SUPPRESSION_CLASS]
    travel_group_of_unit = units.set_index("unit_id")["unit_class"].map(travel_group_of_class).fillna(POOLED_TRAVEL_GROUP)
    for group in set(travel_group_of_unit) - set(base_models):     # a pooled group with no run of its own falls back on suppression
        base_models[group], base_spreads[group] = base_models[suppression_group], base_spreads[suppression_group]
    travel_models, travel_spread = {}, {}
    for group in base_models:
        for priority in pd.unique(priority_group):
            travel_models[(group, priority)], travel_spread[(group, priority)] = base_models[group], base_spreads[group]
            rows = (group_of_run == group) & (priority_group == priority)
            if priority == ALL_PRIORITIES or not rows.any():
                continue
            usable, _ = usable_travel_runs(dispatches[rows], network_seconds[rows])
            if int((usable & (dispatches.loc[rows, "dispatched_at"] < fit_until).to_numpy()).sum()) < TRAVEL_GROUP_MIN_RUNS:
                continue
            label = f"{group}, {priority}"
            travel_models[(group, priority)], travel_checks[(group, priority)] = fit_travel_model(
                dispatches[rows], network_seconds[rows], fit_until, label, verbose)
            travel_spread[(group, priority)], spread_tables[(group, priority)], spread_checks[(group, priority)] = fit_travel_spread(
                dispatches[rows], network_seconds[rows], travel_models[(group, priority)], spread_quantile, fit_until,
                spread_bin_count(dispatches[rows], network_seconds[rows], fit_until), label, verbose)
    response_models = {priority: {unit_id: travel_models[(group, priority)] for unit_id, group in travel_group_of_unit.items()}
                       for priority in pd.unique(priority_group)}
    drive_home_model_of_unit = {unit_id: base_models[group] for unit_id, group in travel_group_of_unit.items()}
    estimated_travel = estimate_network_travel_seconds(dispatches, network_seconds, response_models, priority_group, service, verbose)
    crew_table = build_crew_groups(units, verbose) if crew_groups else pd.DataFrame(columns=["crew_group", "unit_id"])
    grouped = crew_table[crew_table["crew_group"] != ""]
    crew_partners = {unit_id: [member for member in group.split("+") if member != unit_id]
                     for unit_id, group in zip(grouped["unit_id"], grouped["crew_group"])}
    pools_of_unit = pools_of_units(service)
    crew_partner_pools = {unit_id: sorted({pool for partner in partners for pool in pools_of_unit.get(partner, [])})
                          for unit_id, partners in crew_partners.items()}

    suppression_rows = dispatches["unit_class"] == SUPPRESSION_CLASS
    dwell_s, slowdown, return_progress_check = fit_return_progress(
        dispatches[suppression_rows], units, call_nodes, home_nodes, seconds_from_node, node_position,
        base_models[suppression_group], fit_until, verbose)
    brush = suppression_rows & dispatches["protocol"].eq(BRUSH_FIRE_PROTOCOL).fillna(False)
    brush_spread_of_group, brush_table, brush_check = fit_travel_spread(
        dispatches[brush], network_seconds[brush], base_models[suppression_group], spread_quantile, fit_until,
        BRUSH_SPREAD_BINS, "brush fires, suppression units", verbose)
    call_type_for_aerial = dispatches.loc[suppression_rows, "protocol"].map(AERIAL_RULE_CALL_TYPES).fillna("all other calls")
    type_of_unit = units.set_index("unit_id")["unit_type"]
    mixing_pools = [pool for pool, arrays in service.items()             # a pool that holds engines and aerial units together
                    if type_of_unit[arrays["unit_ids"]].isin(AERIAL_UNIT_TYPES).nunique() == 2]
    if mixing_pools:                                             # CAD ranks the suppression runs as requests of that pool
        suppression_requests = dispatches[suppression_rows].assign(request_pool=mixing_pools[0])
        suppression_travel = apply_agency_boundaries(
            estimate_network_travel_seconds(suppression_requests, network_seconds[suppression_rows], response_models,
                                            priority_group[suppression_rows], service, verbose=False),
            suppression_requests, units, {pool: None if may_cross is None else may_cross[suppression_rows.to_numpy()]
                                          for pool, may_cross in aid_runs.items()}, verbose=False)
        aerial_penalty_by_type, aerial_penalty_fit = fit_aerial_penalty(
            dispatches[suppression_rows], runs, units, suppression_travel, call_type_for_aerial, fit_until, verbose)
    else:                                                        # engines and aerial units are asked for separately: no penalty is needed
        aerial_penalty_by_type = {label: 0.0 for label in [*AERIAL_RULE_CALL_TYPES.values(), "all other calls"]}
        aerial_penalty_fit = pd.DataFrame()
    world = {"dispatches": dispatches, "runs": runs, "units": units, "service": service, "roster": roster, "graph": graph,
             "call_nodes": call_nodes, "home_nodes": home_nodes, "seconds_from_node": seconds_from_node,
             "node_position": node_position, "network_seconds": network_seconds, "travel_group_of_class": travel_group_of_class,
             "travel_group_of_unit": travel_group_of_unit, "priority_group": priority_group, "travel_models": travel_models,
             "travel_spread": travel_spread, "response_models": response_models, "drive_home_model_of_unit": drive_home_model_of_unit,
             "estimated_travel": estimated_travel, "spread_quantile": spread_quantile, "dwell_s": dwell_s, "slowdown": slowdown,
             "brush_spread": {suppression_group: brush_spread_of_group}, "aerial_penalty_by_type": aerial_penalty_by_type,
             "aerial_indicator": units.set_index("unit_id")["unit_type"].isin(AERIAL_UNIT_TYPES).astype(float),
             "crew_groups": crew_table, "crew_partners": crew_partners, "crew_partner_pools": crew_partner_pools,
             "fits": {"travel_model": pd.concat(travel_checks, names=["travel group", "priority group", "model"]),
                      "return_progress": return_progress_check,
                      "travel_spread": pd.concat(spread_tables, names=["travel group", "priority group"]),
                      "travel_spread_check": pd.concat(spread_checks, names=["travel group", "priority group"]),
                      "brush_travel_spread": brush_table, "brush_travel_spread_check": brush_check,
                      "aerial_penalty": aerial_penalty_fit, "roster": roster}}
    world["record"] = build_record_scenario(world, aid_runs, keep_recorded_mask(dispatches, keep_at_scene, keep_ambulances, keep_off_matrix),
                                            verbose)
    return world


# ----------------------------------------------------------------------------------------------------------------------
# Generated requests: the departments' own rules decide what a call asks for
# ----------------------------------------------------------------------------------------------------------------------

def initial_assignment_mask(dispatches):
    """Mark the runs of each call's initial assignment: the units dispatched within INITIAL_ASSIGNMENT_WINDOW_S of the
    call's first dispatch.

    build_generated_scenario replaces a covered call's initial assignment by the generated request and keeps the later
    runs as recorded requests; the request comparison reads the recorded initial assignment from it.

    Input
        dispatches : the record (DataFrame with incident_id and dispatched_at)
    Output
        One flag per run (Series of bool indexed like dispatches).
    Example
        initial_assignment_mask(dispatches).mean() -> about 0.945
    """
    first_dispatch = dispatches.groupby("incident_id")["dispatched_at"].transform("min")
    return (dispatches["dispatched_at"] - first_dispatch).dt.total_seconds() <= INITIAL_ASSIGNMENT_WINDOW_S


def pools_of_class_counts(counts):
    """Turn a requirement read from the records (units per class of the unit-table reading rule) into request pools, one
    entry per unit, in the order of CLASS_POOL.

    requests_inside_gfr uses it where GFR's practice has moved from the printed row, requests_outside_gfr for the
    county's structure fires.

    Input
        counts : units per class (dict class -> int), e.g. {"engines": 1, "aerials": 1, "rescues": 0, "other": 0}; a
                 class missing from CLASS_POOL must count 0
    Output
        The pools (list of str), e.g. ["engine", "aerial"].
    Example
        pools_of_class_counts({"engines": 3, "rescues": 1, "chiefs": 2, "other_special_rescue": 1})
        -> ['engine', 'engine', 'engine', AMBULANCE_SLOT, 'chief', 'chief', 'squad and heavy rescue']
    """
    unknown = sorted(name for name, count in counts.items() if count and name not in CLASS_POOL)
    assert not unknown, f"classes {unknown} have no request pool"
    return [CLASS_POOL[name] for name in CLASS_POOL for _ in range(int(counts.get(name, 0) or 0))]


def requests_inside_gfr(response_matrix, call_sub_types, inference_check, inferred_requirements, problem_texts, verbose=VERBOSE):
    """Give each problem text inside GFR that call_sub_types links to a printed sub-type its requested pools: the
    printed row plus the "Add ..." rows its markers name, or the most frequent recorded assignment where practice has
    moved from the printed row.

    A text is linked when call_sub_types maps it to a printed row, or when it is linked once its /PI or /HZ marker is
    removed. The markers of the text always add the printed "Add ..." rows of MARKER_ADD_ROWS that they name (for
    example "F69 Multi Res/PI": "Add 1RO"); a marker with no printed "Add ..." row in the protocol adds nothing. Where the
    fitting-month check of the unit-table reading rule (inference_check) finds that the most frequent recorded assignment
    differs from the printed row, only the classes that moved change (the rest of GFR's printed practice still holds):
    when the suppression
    total or the aerial count moved, the printed suppression roles (E, APU, ARL, TW1, NT) give way to the suppression
    slots of the recorded row (inferred_requirements, scope GFR: typed by the usual split, or all-purpose); every other
    moved class takes its recorded count; the rest of the printed row and the "Add ..." rows stay. Each printed role
    becomes the pool of PRINTED_ROLE_POOL, each recorded class the pool of CLASS_POOL. build_generated_scenario generates
    the request of every call inside GFR whose text is listed here.

    Input
        response_matrix       : the printed fire response matrix (DataFrame)
        call_sub_types        : the link of problem texts to printed rows (DataFrame with problem_text, matrix_protocol,
                                matrix_sub_type and mapping_basis: "text", "units sent" or "none")
        inference_check       : the fitting-month check of the reading rule (DataFrame with problem_text, recovered,
                                differences, likely_reason)
        inferred_requirements : the most frequent recorded assignment per text and scope (DataFrame with problem_text,
                                scope, n_incidents, typical_<class> counts and the suppression slots slot_engines,
                                slot_aerials, slot_all_purpose)
        problem_texts         : the problem texts to look up (Series of str), e.g. the texts of the calls inside GFR
        verbose               : whether to print the table (bool)
    Output
        One row per linked text (DataFrame indexed by problem_text): linked_text, matrix_protocol ("F69"),
        matrix_sub_type, add_rows (joined by "; "), printed_requirement ("1APU + 1RO", the printed row and its "Add ..."
        rows), printed_pools and pools (lists of request pools, AMBULANCE_SLOT for an ambulance; pools is what is
        requested), updated_from_records (bool), classes_from_records (the moved classes, joined), fitting_incidents (of
        the recorded assignment, when used), differences and likely_reason (from the check, when updated), source (text).
    Example
        requests_inside_gfr(response_matrix, call_sub_types, check, inferred, texts).loc["F77-02 MVA/PI", "pools"]
        -> ['all-purpose unit', AMBULANCE_SLOT]       # the printed 1APU stays; the rescue moved
    """
    links = call_sub_types[call_sub_types["mapping_basis"] != "none"].set_index("problem_text")
    moved = inference_check[~inference_check["recovered"].astype(bool)].set_index("problem_text")
    recorded = inferred_requirements[inferred_requirements["scope"] == GFR_SCOPE].set_index("problem_text")
    rows = []
    for text in sorted(set(problem_texts.dropna())):
        markers = re.findall(MARKER_PATTERN, text)
        linked = text if text in links.index else re.sub(MARKER_PATTERN, "", text).strip()
        if linked not in links.index:
            continue
        protocol, sub_type = links.at[linked, "matrix_protocol"], links.at[linked, "matrix_sub_type"]
        add_rows = [MARKER_ADD_ROWS[(protocol, marker)] for marker in markers if (protocol, marker) in MARKER_ADD_ROWS]
        printed_roles = printed_requirement_slots(response_matrix, sub_type, add_rows, protocol)
        unknown = sorted(set(printed_roles) - set(PRINTED_ROLE_POOL))
        assert not unknown, f"{text}: printed roles {unknown} have no request pool"
        printed_pools = [PRINTED_ROLE_POOL[role] for role in printed_roles]
        row = {"problem_text": text, "linked_text": linked, "matrix_protocol": protocol, "matrix_sub_type": sub_type,
               "add_rows": "; ".join(add_rows),
               "printed_requirement": " + ".join(response_matrix.loc[(response_matrix["protocol"] == protocol)
                                                                      & response_matrix["sub_type"].isin([sub_type] + add_rows), "requirement_text"].astype(str)),
               "printed_pools": printed_pools, "pools": printed_pools, "updated_from_records": False, "classes_from_records": "",
               "fitting_incidents": np.nan, "differences": "", "likely_reason": "",
               "source": f"printed {protocol} row '{sub_type}'" + "".join(f" + '{name}'" for name in add_rows)}
        if linked in moved.index:                                # practice has moved: only the moved classes come from the records
            typical = recorded.loc[linked]
            changed = {"suppression_total" if name == "aerials" else name for name in CHECKED_CLASSES
                       if not bool(moved.at[linked, f"{name}_agrees"])}
            counts = ({"engines": int(typical["slot_engines"]), "aerials": int(typical["slot_aerials"]),
                       "all_purpose": int(typical["slot_all_purpose"])} if "suppression_total" in changed else {})
            counts.update({name: int(typical[f"typical_{name}"]) for name in changed - {"suppression_total"}})
            kept_pools = [PRINTED_ROLE_POOL[role] for role in printed_requirement_slots(response_matrix, sub_type, [], protocol)
                          if PRINTED_ROLE_CLASS[role] not in changed]
            add_pools = [PRINTED_ROLE_POOL[role] for name in add_rows for role in printed_requirement_slots(response_matrix, name, [], protocol)]
            row.update(pools=kept_pools + pools_of_class_counts(counts) + add_pools, updated_from_records=True,
                       classes_from_records=" + ".join(sorted(changed)), fitting_incidents=int(typical["n_incidents"]),
                       differences=moved.at[linked, "differences"], likely_reason=moved.at[linked, "likely_reason"],
                       source=f"printed {protocol} row '{sub_type}' with {', '.join(sorted(changed))} from the most frequent recorded "
                              f"assignment of '{linked}', fitting months" + "".join(f" + '{name}'" for name in add_rows))
        rows.append(row)
    requests = pd.DataFrame(rows).set_index("problem_text")
    if verbose:
        shown = requests.assign(printed_pools=requests["printed_pools"].str.join(" + "), pools=requests["pools"].str.join(" + "))
        print(f"--- problem texts inside GFR with a generated request ({len(requests)}; {int((requests.index != requests['linked_text']).sum())} "
              f"through a marker; {int(requests['updated_from_records'].sum())} from the records where practice moved)\n"
              f"{shown.drop(columns=['differences', 'likely_reason']).to_string()}\n")
    return requests


def requests_outside_gfr(county_matrix, problem_texts, verbose=VERBOSE):
    """Give each structure-fire text outside GFR its requested pools: the most frequent recorded assignment of the
    fitting months for that text, or that of OUTSIDE_FALLBACK_TEXT when the text has fewer than
    MIN_FITTING_FIRES_FOR_OWN_ROW fitting-month fires.

    The county sends more than the audit's plans (the hydrant-area plan equalled the recorded initial assignment at 0-2%
    of the fires and carried 26% fewer unit-hours), so the plans stay as the line-1 requirement of "all units in place"
    (measures) and are not the request. The recorded rows are the county table's rows read from the records (scope
    "outside GFR"); their suppression units follow the unit-table reading rule (the typical total, typed by the usual
    engines-aerials split when it is fixed, all-purpose otherwise). build_generated_scenario generates the request of
    every structure fire outside GFR from this table.

    Input
        county_matrix : the county requirement table (DataFrame with problem_text, scope, source, n_incidents,
                        requirement_text and n_<class> counts)
        problem_texts : the problem texts of the calls outside GFR (Series of str)
        verbose       : whether to print the table (bool)
    Output
        One row per structure-fire text present (DataFrame indexed by problem_text): row_text (the text whose recorded
        row is used), fitting_fires (fires behind that row), requirement_text ("3 engines + 1 rescue + ..."), pools
        (list of request pools), source (text).
    Example
        requests_outside_gfr(county, texts).loc["F69 Multi Res", "row_text"] -> 'F69 Resd Struc Fire'
    """
    recorded = county_matrix[(county_matrix["scope"] == OUTSIDE_SCOPE)
                             & county_matrix["source"].astype(str).str.startswith(RECORDED_ROW_SOURCE)].set_index("problem_text")
    rows = []
    for text in [name for name in STRUCTURE_FIRE_TEXTS if name in set(problem_texts.dropna())]:
        own = text in recorded.index and recorded.at[text, "n_incidents"] >= MIN_FITTING_FIRES_FOR_OWN_ROW
        row_text = text if own else OUTSIDE_FALLBACK_TEXT
        row = recorded.loc[row_text]
        counts = {name: int(row[f"n_{name}"]) for name in [*CLASS_POOL, "other"]}
        rows.append({"problem_text": text, "row_text": row_text, "fitting_fires": int(row["n_incidents"]),
                     "requirement_text": row["requirement_text"], "pools": pools_of_class_counts(counts),
                     "source": f"most frequent recorded assignment outside GFR, fitting months, of '{row_text}'"
                     + ("" if own else f" (fewer than {MIN_FITTING_FIRES_FOR_OWN_ROW} fitting-month fires of its own)")})
    requests = pd.DataFrame(rows).set_index("problem_text")
    if verbose:
        print(f"--- structure-fire texts outside GFR: requested pools\n{requests.assign(pools=requests['pools'].str.join(' + ')).to_string()}\n")
    return requests


def recorded_turnouts(dispatches, runs, members, fit_until):
    """Collect the fitting-month turnout seconds of each requested pool, per problem text and over all texts.

    build_generated_scenario draws a generated slot's turnout from these values when the slot has no recorded run with
    an en-route time. A run belongs to a pool when its recorded unit is a member of the pool. Turnout is en route minus
    dispatch, from runs with a recorded en-route time (the repaired runs).

    Input
        dispatches : the record (DataFrame with unit_id, problem_text, dispatched_at, enroute_at)
        runs       : the repaired runs in seconds (DataFrame, same rows)
        members    : the member unit ids of each pool (dict pool -> set of str)
        fit_until  : the end of the fitting months (Timestamp, exclusive)
    Output
        A dict keyed by (pool, problem text) and by (pool, None) for all texts; each value is an array of seconds.
    Example
        recorded_turnouts(dispatches, runs, members, FITTING_MONTHS_END)[("engine", None)].mean() -> about 70
    """
    fitting = (dispatches["dispatched_at"] < fit_until).to_numpy()
    seconds = (runs["enroute_at"] - runs["dispatched_at"]).where(dispatches["enroute_at"].notna())
    turnouts = {}
    for pool, unit_ids in members.items():
        part = seconds[fitting & dispatches["unit_id"].isin(unit_ids).to_numpy()].dropna()
        turnouts[(pool, None)] = part.to_numpy()
        for text, by_text in part.groupby(dispatches.loc[part.index, "problem_text"]):
            turnouts[(pool, text)] = by_text.to_numpy()
    return turnouts


def draw_turnout(turnouts, pool, problem_text, rng):
    """Draw one turnout for a generated slot from the fitting months: by pool and problem text when they have
    MIN_RUNS_FOR_TEXT_DRAW runs, otherwise by pool alone.

    Input
        turnouts     : the values from recorded_turnouts (dict)
        pool         : the slot's request pool (str), e.g. "engine"
        problem_text : the call's problem text (str), e.g. "F52 Com Alarm"
        rng          : the seeded generator of the scenario (numpy Generator)
    Output
        The drawn seconds (float).
    Example
        draw_turnout(turnouts, "engine", "F52 Com Alarm", np.random.default_rng(REQUEST_DRAW_SEED)) -> 64.0
    """
    values = turnouts.get((pool, problem_text), np.array([]))
    if len(values) < MIN_RUNS_FOR_TEXT_DRAW:
        values = turnouts[(pool, None)]
    return float(rng.choice(values))


def build_generated_scenario(world, record_scenario, requirement_tables, fit_until, verbose=VERBOSE):
    """Build the scenario of the departments' rules: the record, with the initial assignment of every call a documented rule covers replaced
    by the request that the rule generates, each generated pool following the call's recorded fate.

    Covered calls: a located call inside GFR whose problem text has a request in requests_inside_gfr (the printed row,
    or the recorded assignment where practice has moved), and a located structure fire outside GFR (STRUCTURE_FIRE_TEXTS),
    which asks for the recorded assignment of requests_outside_gfr. Every other call keeps its recorded requests. For a
    covered call:
    - the initial assignment is the record's units dispatched within INITIAL_ASSIGNMENT_WINDOW_S of its first
      dispatch; units added later stay as recorded requests at their recorded times;
    - runs that keep their recorded unit and times stay (units at the scene, ambulances, community health, unknown);
      an ambulance slot is filled by the incident's recorded ambulance runs and never simulated; a fire-based unit at
      the scene fills a slot of a pool it belongs to;
    - the other runs of the initial assignment are removed, and each open slot becomes a generated run of its pool,
      sent at the call's first recorded dispatch. Slots, most specific pool first, are matched to the removed runs whose
      unit belongs to their pool, in recorded arrival order; a matched slot takes that run's turnout, its recorded unit
      (which counts as staffed) and its travel quantile; a missing turnout is drawn (seeded) by draw_turnout, a missing
      quantile drawn;
    - a slot with no unit of its pool in service and allowed at the dispatch moment is dropped and counted;
    - the generated slots of one pool follow the call's recorded fate for that pool (a single release moment for all
      units on the road filled the reduced line-2 requirement at 84 / 70 of 85 / 71 downgraded GFR fires against the
      record's 69 / 59, so the recorded fate is kept pool by pool): the
      first units to reach the scene arrive, up to the number of matched runs that arrived, with those runs' on-scene
      times in arrival order; the others are released at the matched runs' recorded release moments; a slot with no
      matched run (the rule asks for more than the record sent) is released at the last of those moments, or, when the
      pool has none, at the record's first arrival in the initial assignment (at its last release when nothing
      arrived). Recorded runs left unmatched (the rule asks for fewer) are not there.
    Rows of the record keep their labels; generated rows get new labels after the record's and take the place of the
    removed runs in the row order (which sets the order of decisions at the same moment).

    Input
        world              : the dict from build_world
        record_scenario    : the record as a scenario under the working aid rule (from build_record_scenario)
        requirement_tables : the unit-table build's tables (dict of DataFrames): response_matrix, call_sub_types,
                             matrix_inference_check, inferred_requirements, response_matrix_county
        fit_until          : the end of the fitting months (Timestamp, exclusive); recorded rows and draws come from before it
        verbose            : whether to print the requests and the counts (bool)
    Output
        The scenario (dict) with every key of build_record_scenario, its fates extended by the generated groups (keyed
        (incident, pool, GENERATED_GROUP): number of arrivals, release moments in seconds, on-scene seconds), plus:
        slot_record_row (Series: the matched record row of each generated slot, -1 when none), requests (DataFrame, one
        row per covered call: incident_id, side, problem_text, period, source, requested_pools (fire-based pools, list),
        ambulance_slots, ambulance_runs_recorded, slots_filled_at_scene, slots_generated, slots_matched,
        initial_runs_removed, later_runs, downgraded (a unit of the recorded initial assignment did not arrive),
        pools_dropped (list), slots_dropped, recorded_arrivals, recorded_releases, extra_slots), inside_requests (from
        requests_inside_gfr) and outside_requests (from requests_outside_gfr).
    Example
        scenario = build_generated_scenario(world, world["record"], requirement_tables, FITTING_MONTHS_END)
        scenario["requests"].groupby("side").size() -> GFR 4,4xx, outside GFR 193
    """
    dispatches, runs, units = world["dispatches"], world["runs"], world["units"]
    kept_by_rule = record_scenario["kept_by_rule"]
    initial = initial_assignment_mask(dispatches)
    inside = dispatches["jurisdiction"] == GFR_LABEL
    inside_requests = requests_inside_gfr(requirement_tables["response_matrix"], requirement_tables["call_sub_types"],
                                          requirement_tables["matrix_inference_check"], requirement_tables["inferred_requirements"],
                                          dispatches.loc[inside, "problem_text"], verbose)
    outside_requests = requests_outside_gfr(requirement_tables["response_matrix_county"], dispatches.loc[~inside, "problem_text"], verbose)
    pools = {pool for table in (inside_requests, outside_requests) for listed in table["pools"] for pool in listed if pool != AMBULANCE_SLOT}
    members = {pool: set(pool_members(units, pool)["unit_id"]) for pool in pools}
    turnouts = recorded_turnouts(dispatches, runs, members, fit_until)
    rng = np.random.default_rng(REQUEST_DRAW_SEED)
    covered = world["call_nodes"]["node"].notna() & ((inside & dispatches["problem_text"].isin(inside_requests.index))
                                                     | (~inside & dispatches["problem_text"].isin(outside_requests.index)))
    covered_calls = dispatches["incident_id"].isin(dispatches.loc[covered, "incident_id"])
    position = pd.Series(np.arange(len(dispatches), dtype=float), index=dispatches.index)
    ambulance_run = dispatches["request_pool"].isin(AMBULANCE_POOLS)
    removed_rows, slot_rows, requests, call_moments = [], [], [], {}
    for incident, record_rows in dispatches[covered_calls].groupby("incident_id", sort=False).groups.items():
        first = record_rows[0]
        text, side = dispatches.at[first, "problem_text"], "GFR" if inside[first] else "outside GFR"
        request = (inside_requests if side == "GFR" else outside_requests).loc[text]
        requested = list(request["pools"])
        slots = sorted([pool for pool in requested if pool != AMBULANCE_SLOT], key=lambda pool: len(members[pool]))  # most specific first; stable
        if not slots:                                                   # a request with no fire-based unit: the record stays
            continue
        initial_rows = record_rows[initial[record_rows].to_numpy()]
        kept_initial = initial_rows[kept_by_rule[initial_rows].to_numpy()]
        removed = initial_rows[~kept_by_rule[initial_rows].to_numpy()]
        open_slots, filled_at_scene = list(slots), 0
        for row in kept_initial:                                        # a fire-based unit at the scene fills a slot of its pool
            if dispatches.at[row, "unit_class"] in FIRE_BASED_CLASSES:
                pool = next((pool for pool in open_slots if dispatches.at[row, "unit_id"] in members[pool]), None)
                if pool is not None:
                    open_slots.remove(pool)
                    filled_at_scene += 1
        unused = list(runs.loc[removed].sort_values(["arrived_at", "dispatched_at"], na_position="last").index)
        first_dispatch_s = runs.loc[record_rows, "dispatched_at"].min()
        anchor = position[removed[0]] if len(removed) else position[first]
        matched = 0
        for number, pool in enumerate(open_slots):
            match = next((row for row in unused if dispatches.at[row, "unit_id"] in members[pool]), None)
            if match is not None:
                unused.remove(match)
                matched += 1
            has_turnout = match is not None and pd.notna(dispatches.at[match, "enroute_at"])
            slot_rows.append({"incident_id": incident, "first_row": first, "record_row": -1 if match is None else match, "pool": pool,
                              "first_dispatch_s": first_dispatch_s, "order": anchor + number / (len(open_slots) + 1),
                              "turnout_s": (runs.at[match, "enroute_at"] - runs.at[match, "dispatched_at"]) if has_turnout
                              else draw_turnout(turnouts, pool, text, rng),
                              "spread_quantile": world["spread_quantile"][match] if match is not None else float(rng.random())})
        removed_rows += list(removed)
        arrived_initial = runs.loc[initial_rows, "arrived_at"]
        call_moments[incident] = {"first_arrival_s": arrived_initial.min(), "first_dispatch_s": first_dispatch_s,
                                  "last_release_s": runs.loc[initial_rows[arrived_initial.isna().to_numpy()], "cleared_at"].max()}
        requests.append({"incident_id": incident, "side": side, "problem_text": text,
                         "period": "fitting months" if dispatches.at[first, "call_received_at"] < fit_until else "check months",
                         "source": request["source"], "requested_pools": slots, "ambulance_slots": requested.count(AMBULANCE_SLOT),
                         "ambulance_runs_recorded": int(ambulance_run[record_rows].sum()), "slots_filled_at_scene": filled_at_scene,
                         "slots_generated": len(open_slots), "slots_matched": matched, "initial_runs_removed": len(removed),
                         "later_runs": int((~initial[record_rows]).sum()), "downgraded": bool(arrived_initial.isna().any())})
    requests = pd.DataFrame(requests)

    slots = pd.DataFrame(slot_rows)
    slot_labels = pd.RangeIndex(dispatches.index.max() + 1, dispatches.index.max() + 1 + len(slots))
    slots.index = slot_labels
    generated_table = dispatches.loc[slots["record_row"].where(slots["record_row"] >= 0, slots["first_row"])].set_axis(slot_labels)
    unmatched = slots["record_row"] < 0
    incident_columns = [column for column in ["call_received_at", "incident_lon", "incident_lat", "protocol", "priority", "problem",
                                              "jurisdiction", "map_area", "city", "zip_code", "incident_created_at", "incident_closed_at",
                                              "problem_text", "call_type", "in_gainesville_city_limits"] if column in dispatches]
    generated_table[incident_columns] = dispatches.loc[slots["first_row"], incident_columns].set_axis(slot_labels)
    for column in ["unit_id", "unit_type", "unit_class", "unit_agency", "matrix_role"]:   # the matched run's recorded unit, if any
        generated_table.loc[unmatched, column] = pd.NA
    generated_table["request_pool"] = slots["pool"]
    generated_table["dispatched_at"] = DAY_ZERO + pd.to_timedelta(slots["first_dispatch_s"], unit="s")
    generated_table["enroute_at"] = generated_table["dispatched_at"] + pd.to_timedelta(slots["turnout_s"], unit="s")
    for column in ["staged_at", "arrived_at", "departed_scene_at", "arrived_destination_at", "cleared_at"]:
        if column in generated_table:
            generated_table[column] = pd.NaT
    for column, value in [("unit_lon_at_dispatch", np.nan), ("unit_lat_at_dispatch", np.nan), ("travel_s", np.nan),
                          ("at_home", False), ("travel_usable", False), ("at_scene_on_dispatch", False)]:
        generated_table[column] = value
    generated_runs = pd.DataFrame({"incident_id": slots["incident_id"], "unit_id": generated_table["unit_id"],
                                   "unit_class": generated_table["unit_class"], "request_pool": slots["pool"],
                                   "call_received_at": runs.loc[slots["first_row"], "call_received_at"].to_numpy(),
                                   "dispatched_at": slots["first_dispatch_s"], "enroute_at": slots["first_dispatch_s"] + slots["turnout_s"],
                                   "arrived_at": np.nan, "cleared_at": np.nan}, index=slot_labels)

    kept_rows = dispatches.index.difference(pd.Index(removed_rows), sort=False)
    order = pd.concat([position[kept_rows], slots["order"]]).sort_values(kind="stable").index
    source_row = pd.concat([pd.Series(kept_rows, index=kept_rows), slots["first_row"]]).loc[order]
    is_generated = pd.Series(np.isin(order, slot_labels), index=order)
    generated_travel = estimate_network_travel_seconds(generated_table, world["network_seconds"].loc[slots["first_row"]].set_axis(slot_labels),
                                                       world["response_models"], world["priority_group"].loc[slots["first_row"]].set_axis(slot_labels),
                                                       world["service"], verbose=False)
    view = {**world, "dispatches": pd.concat([dispatches.loc[kept_rows], generated_table]).loc[order],
            "runs": pd.concat([runs.loc[kept_rows], generated_runs]).loc[order],
            "estimated_travel": pd.concat([world["estimated_travel"].loc[kept_rows], generated_travel]).loc[order],
            "call_nodes": world["call_nodes"].loc[source_row].set_axis(order),
            "priority_group": world["priority_group"].loc[source_row].set_axis(order),
            "spread_quantile": pd.concat([world["spread_quantile"].loc[kept_rows], slots["spread_quantile"]]).loc[order]}
    aid_runs = {pool: None if may_cross is None else pd.Series(may_cross, index=dispatches.index).loc[source_row].to_numpy()
                for pool, may_cross in record_scenario["aid_runs"].items()}    # the aid rule reads the call's text or protocol
    keep = pd.concat([kept_by_rule.loc[kept_rows], pd.Series(False, index=slot_labels)]).loc[order]
    scenario = build_record_scenario(view, aid_runs, keep, verbose=False, generated=is_generated)
    dropped = is_generated & scenario["travel"].isna().all(axis=1)  # no unit of the slot's pool in service and allowed at dispatch
    if dropped.any():
        kept_order = order[~dropped.to_numpy()]
        view = {**view, **{key: view[key].loc[kept_order] for key in ["dispatches", "runs", "estimated_travel", "call_nodes",
                                                                       "priority_group", "spread_quantile"]}}
        aid_runs = {pool: None if may_cross is None else may_cross[~dropped.to_numpy()] for pool, may_cross in aid_runs.items()}
        scenario = build_record_scenario(view, aid_runs, keep.loc[kept_order], verbose=False, generated=is_generated.loc[kept_order])

    fate_rows = []                                                   # the recorded fate of each call's generated slots of one pool
    for (incident, pool), group in slots[~dropped.loc[slot_labels].to_numpy()].groupby(["incident_id", "pool"], sort=False):
        matched_rows = group.loc[group["record_row"] >= 0, "record_row"]
        recorded = runs.loc[matched_rows]
        arrived = recorded[recorded["arrived_at"].notna()].sort_values("arrived_at")
        release_moments = sorted(recorded.loc[recorded["arrived_at"].isna(), "cleared_at"].tolist())
        moments = call_moments[incident]
        extra_moment = (release_moments[-1] if release_moments else moments["first_arrival_s"] if pd.notna(moments["first_arrival_s"])
                        else moments["last_release_s"] if pd.notna(moments["last_release_s"]) else moments["first_dispatch_s"])
        extras = int((group["record_row"] < 0).sum())
        scenario["fates"][(incident, pool, GENERATED_GROUP)] = (len(arrived), sorted(release_moments + [extra_moment] * extras),
                                                                (arrived["cleared_at"] - arrived["arrived_at"]).tolist())
        fate_rows.append({"incident_id": incident, "recorded_arrivals": len(arrived), "recorded_releases": len(release_moments),
                          "extra_slots": extras})
    fate_counts = pd.DataFrame(fate_rows).groupby("incident_id")[["recorded_arrivals", "recorded_releases", "extra_slots"]].sum()
    requests = requests.join(fate_counts, on="incident_id")
    pools_dropped = slots.loc[dropped[dropped].index].groupby("incident_id")["pool"].agg(list)
    requests["pools_dropped"] = [pools_dropped.get(incident, []) for incident in requests["incident_id"]]
    requests["slots_dropped"] = requests["pools_dropped"].str.len()
    rows = scenario["runs"].index
    scenario.update(slot_record_row=slots["record_row"].reindex(rows).fillna(-1).astype(int), requests=requests,
                    inside_requests=inside_requests, outside_requests=outside_requests)
    if verbose:
        show_table("generated requests, one row per covered call", requests.assign(requested_pools=requests["requested_pools"].str.join(" + ")), verbose)
        show_table("generated slots (rows of the scenario)", slots, verbose)
        print(f"--- scenario of the departments' rules: {len(requests):,} calls with a generated request ({requests.groupby('side').size().to_dict()}); "
              f"{len(slots):,} generated slots, of which {int(slots['record_row'].ge(0).sum()):,} matched to a recorded run and "
              f"{int(dropped.sum())} dropped for want of a unit in service; {len(removed_rows):,} recorded runs removed; recorded fates: "
              f"{int(requests['recorded_arrivals'].sum()):,} arrivals, {int(requests['recorded_releases'].sum()):,} releases, "
              f"{int(requests['extra_slots'].sum()):,} slots beyond the record; scenario runs {len(rows):,}\n")
    return scenario
