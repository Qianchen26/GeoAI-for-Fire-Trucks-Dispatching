"""Describe the fiscal year 2025 records with all unit types (step W2, first-order numbers).

A self-contained script. It reads the step-W1 tables in research_v3/data (it does not import the W1 build) and writes
the tables A to G into research_v3/data/records_summary, plus the Attachment 1 call types of the 2019 Automatic Aid
Agreement into research_v3/data. Every table carries its numerators and denominators and a notes column with the
choices behind it. Run this file with Python; the W2 notebook imports its functions instead.
"""
from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]                    # [DESIGN] this file lives in research_v3/code/
DATA_DIR = PROJECT_ROOT / "research_v3" / "data"                      # [DESIGN] the step-W1 tables
OUTPUT_DIR = DATA_DIR / "records_summary"                             # [DESIGN] tables A to G
AUTOMATIC_AID_CSV = DATA_DIR / "automatic_aid_call_types.csv"         # [DESIGN] Attachment 1 as data
CITY_LIMITS_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "gainesville_city_limits_2026.gpkg"  # [SOURCE] city limits, read only

# --- Study period ----------------------------------------------------------------------------------
STUDY_PERIOD_START = pd.Timestamp("2024-10-01")   # [SOURCE] fiscal year 2025 starts 1 October 2024
STUDY_PERIOD_END = pd.Timestamp("2025-10-01")     # [SOURCE] and ends 30 September 2025
MINUTES_PER_DAY = 24 * 60                         # [STANDARD]
WEEKDAYS = [0, 1, 2, 3, 4]                        # [STANDARD] Monday to Friday (public holidays not removed)
TIME_BLOCKS = {"0-5": range(0, 6), "7-9": range(7, 10), "10-15": range(10, 16), "16-18": range(16, 19)}  # [DESIGN] hours of day; every other hour is "other"
OTHER_BLOCK = "other"                             # [DESIGN] hours 6 and 19-23

# --- Units -----------------------------------------------------------------------------------------
FIRE_SUPPRESSION = "fire_suppression"             # [SOURCE] W1 category of engines, quints, trucks, towers, ladders
TRANSPORT_AMBULANCE = "transport_ambulance"       # [SOURCE] W1 category of rescues
GFR_AGENCY = "GFR"                                # [SOURCE] W1 agency label and jurisdiction value of the city
UNKNOWN_AGENCY = "unknown"                        # [SOURCE] W1 agency label when no rule applies
NO_STATION = "none within 150 m"                  # [DESIGN] label for units whose home is not near a station
AT_HOME_RADIUS_M = 150.0                          # [DESIGN] same as W1: a unit within this distance of its home position left from home
METRIC_CRS = "EPSG:26917"                         # [STANDARD] NAD83 / UTM zone 17N, metres
MAX_PLAUSIBLE_SPEED_KMH = 130.0                   # [DESIGN] same as W1: straight-line speed above this marks a wrong position or time
# Fire-based unit scopes for cross-boundary counts, by unit type (letter prefix). [DESIGN] The agreement says
# "fire based units" without listing them; these three scopes bracket the reading.
SCOPE_SUPPRESSION = ["E", "Q", "TW", "L", "TR"]
SCOPE_FIRE_BASED = SCOPE_SUPPRESSION + ["SQ", "HR", "BR", "TK", "HZ", "UAS", "CR", "Mar"]
SCOPE_FIRE_BASED_WITH_COMMAND = SCOPE_FIRE_BASED + ["DC", "BC"]
UNIT_SCOPES = {"(i) fire suppression": SCOPE_SUPPRESSION,
               "(ii) fire-based without rescues and command": SCOPE_FIRE_BASED,
               "(iii) fire-based with command": SCOPE_FIRE_BASED_WITH_COMMAND}
MONTHLY_UNIT_SCOPE = "(ii) fire-based without rescues and command"  # [SOURCE] the coordinator asked the monthly series for scope (ii)
TOP_CROSSING_UNITS = 10                           # [SOURCE] ten units per direction

# --- Call types ------------------------------------------------------------------------------------
PROBLEM_CODE_PATTERN = r"^(?P<protocol>[EF]\d{2})(?P<determinant_level>[A-EO])?(?P<determinant_tail>\d*)"  # [SOURCE] same as W1
RISK_TYPE_LABELS = {"Fire": "Fire", "Medical": "Medical", "Rescue": "Rescue", "Special Hazard": "Special Hazard",
                    "Other": "Other", "Not applicable": "Other"}   # [DESIGN] Appendix E risk types folded into five call types
NO_CODE = "no code"                               # [DESIGN] problem text with no card number and no Appendix E match
CALL_TYPE_ORDER = ["Medical", "Fire", "Rescue", "Special Hazard", "Other", NO_CODE]  # [SOURCE] order asked for

# --- Automatic Aid Agreement 2019 (Alachua County and City of Gainesville) -------------------------
AVERAGE_COST_PER_RESPONSE = 869.92                # [SOURCE] Section 1.2 and Attachment 2: dollars per response from 1 October 2019
AUTOMATIC_AID_CALL_TYPES = [                      # [SOURCE] Attachment 1, PDF page 6, transcribed from the page image
    ("F51", "D", "Aircraft Crash", "fire"), ("F54", "D", "Confined Space Rescue", "fire"),
    ("F56", "D", "Elevator/Escalator Rescue", "fire"), ("F57", "D", "Explosion", "fire"),
    ("F58", "D", "Extrication/Entrapped", "fire"), ("F60", "D", "Gas Leak/Odor", "fire"),
    ("F62", "D", "High Angle Rescue", "fire"), ("F69", "D, E", "Structure Fire", "fire"),
    ("F71", "D", "Vehicle Fire", "fire"), ("F72", "D, E", "Water Rescue/Sinking Veh", "fire"),
    ("F73", "D", "Watercraft Collision", "fire"), ("F75", "D", "Train/Rail Fire", "fire"),
    ("F77", "D", "Vehicle Accident", "fire"),
    ("E01", "D", "Abdominal Pain", "medical"), ("E02", "D & E", "Allergic Reaction", "medical"),
    ("E03", "D", "Animal Bite", "medical"), ("E04", "D", "Assault", "medical"),
    ("E06", "C, D & E", "Breathing Problems", "medical"), ("E07", "D, E", "Burns/Explosion", "medical"),
    ("E08", "D", "Hazmat/Inhalation", "medical"), ("E09", "B, D, & E", "Cardiac Arrest", "medical"),
    ("E10", "A, C D", "Chest Pain", "medical"), ("E11", "D & E", "Choking", "medical"),
    ("E14", "D", "Drowning/Diving", "medical"), ("E15", "D & E", "Electrocution", "medical"),
    ("E17", "D", "Significant Fall", "medical"), ("E22", "D", "Inaccessible Incident", "medical"),
    ("E28", "A, C", "Stroke", "medical"), ("E30", "D", "Traumatic Injury", "medical"),
    ("E31", "A, C D & E", "Unconscious/Fainting", "medical"),
]

# --- Structure fires ---------------------------------------------------------------------------------
# [SOURCE] the same list as AUDIT_STRUCTURE_FIRE_TEXTS of the W1 build; checked against the note of
# response_matrix_county.csv when the inputs are read.
STRUCTURE_FIRE_TEXTS = [
    "F69 Resd Struc Fire", "F69 Resd Struc Fire/PI", "F69 Multi Res", "F69 Multi Res/PI", "F69 Com-Lg Struc",
    "F69 Com-Lg Struc/PI", "F69 Com-Lg Struc/HZ", "F69 High Life Haz", "F69 High Life Haz/PI", "F69 - Structure Fire",
    "F69 Lg Non-Dwelling",
]
PI_MODIFIER = "Any F69 - Trapped, On Fire or PI"  # [SOURCE] printed F69 row "Add 1RO"
# Printed F69 row (and modifiers) for each structure-fire text inside GFR. The first three agree with call_sub_types.csv
# (checked); the others have too few GFR incidents to be mapped there and are read from their words here. [DESIGN]
STRUCTURE_FIRE_PRINTED_ROWS = {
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
FIRE_MATRIX_ROLES = ["E", "APU", "ARL", "SQ", "SQ1", "TW1", "R", "RO", "NT", "DC", "BR", "HZ2", "DOF", "St6N"]  # [SOURCE] count columns of response_matrix.csv
HYDRANT_AREA_SLOTS = ["engine", "engine", "chief", "rescue"]  # [SOURCE] ACFR audit 2023 p. 139, Figure 66, Hydrant Area: 2 engines, 1 District Chief, 1 rescue; the truck "(if available)" not required
CHIEF_TYPES = ["DC", "BC"]                        # [DESIGN] district chiefs (GFR DC, ACFR BC)
JURISDICTION_GROUPS = ["GFR", "outside GFR", "outside GFR, city COUNTY"]  # [DESIGN] outside GFR = unincorporated county plus municipalities
COUNTY_CITY = "COUNTY"                            # [SOURCE] city value of unincorporated Alachua County

AUDIT_UTILISATION_FY2022 = {   # [SOURCE] ACFR audit 2023, printed p. 27, Figure 12, FY2022 column: name -> (our unit id, percent)
    "Engine 21": ("E21", 7.03), "Engine 24": ("E24", 4.29), "Engine 25": ("E25", 2.67), "Engine 40": ("E40", 3.98),
    "Engine 60": ("E60", 4.93), "Engine 62": ("E62", 3.55), "Engine 80": ("E80", 9.19), "Engine 81": ("E81", 6.10),
    "Engine 82": ("E82", 3.06), "Heavy Rescue 23": ("HR23", 10.59), "Quint 23": ("Q23+TR23", 5.48),
}
JOINED_UNIT_IDS = {"Q23+TR23": ["Q23", "TR23"]}   # [SOURCE] W1: TR23 replaces Q23 in February to May 2025; the audit's Quint 23 is compared with both ids joined

# --- Statistics --------------------------------------------------------------------------------------
HIGH_PERCENTILE = 0.95                            # [SOURCE] activity table: 95th percentile asked for
TAIL_PERCENTILE = 0.90                            # [SOURCE] arrival and travel tables: 90th percentile asked for

VERBOSE = True                                    # [DESIGN] print intermediate tables and counts


# =============================================================================================
# Helpers
# =============================================================================================
def show_table(name: str, table: pd.DataFrame, verbose: bool = VERBOSE) -> None:
    """Print a table's name, shape and first five rows.

    Input:  name, a label; table, any DataFrame.
    Output: None (prints).

    Example:
        >>> show_table("demo", pd.DataFrame({"unit_id": ["E3"]}))      # prints "--- demo (1, 1)" and the row
    """
    if verbose:
        print(f"--- {name} {table.shape}")
        print(table.head(5).to_string(), "\n")


def to_metric_points(lon: pd.Series, lat: pd.Series) -> gpd.GeoSeries:
    """Longitude and latitude columns (degrees, WGS84) as points in metres (NAD83 / UTM 17N).

    Input:  lon, lat: Series of float degrees, e.g. -82.32, 29.65; missing gives an empty point.
    Output: GeoSeries of points, same index.

    Example:
        >>> to_metric_points(pd.Series([-82.32]), pd.Series([29.65])).x.round().tolist()   # [372240.0]
    """
    return gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326", index=lon.index).to_crs(METRIC_CRS)


def normalize_problem_text(problem: pd.Series) -> pd.Series:
    """Problem text trimmed, spaces collapsed, trailing slashes dropped (same rule as the W1 build).

    Input:  Series of text, e.g. "F69 Resd Struc Fire/PI/".
    Output: Series of text, e.g. "F69 Resd Struc Fire/PI".

    Example:
        >>> normalize_problem_text(pd.Series(["F52  Com Alarm/"])).tolist()       # ['F52 Com Alarm']
    """
    return problem.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.rstrip("/").str.strip()


def normalize_code_text(text: pd.Series) -> pd.Series:
    """Uppercase, trim, drop a trailing slash and squeeze spaces (same rule as the W1 build).

    Input:  Series of text, e.g. "F52 Com Alarm/ ".
    Output: Series of text, e.g. "F52 COM ALARM".

    Example:
        >>> normalize_code_text(pd.Series(["e06d"])).tolist()                     # ['E06D']
    """
    return (text.astype("string").str.upper().str.strip().str.rstrip("/").str.strip()
            .str.replace(r"\s+", " ", regex=True))


def split_problem_code(problem: pd.Series) -> pd.DataFrame:
    """Protocol, determinant level letter and determinant code at the start of the problem text.

    Input:  Series of text, e.g. "E10D - CHEST PAIN DELTA", "F69 Resd Struc Fire/".
    Output: DataFrame, same index: protocol ("E10"), determinant_level ("D", missing when none), determinant_code.

    Example:
        >>> split_problem_code(pd.Series(["E10D - CHEST PAIN DELTA"])).values.tolist()   # [['E10', 'D', 'E10D']]
    """
    parts = problem.str.extract(PROBLEM_CODE_PATTERN)
    code = parts["protocol"] + parts["determinant_level"].fillna("") + parts["determinant_tail"].fillna("")
    return pd.DataFrame({"protocol": parts["protocol"].astype("string"),
                         "determinant_level": parts["determinant_level"].astype("string"),
                         "determinant_code": code.astype("string")})


def quantile_or_nan(values: pd.Series, q: float) -> float:
    """A quantile of a numeric Series, or NaN when it is empty.

    Input:  values (float or int); q in 0-1.
    Output: float.

    Example:
        >>> quantile_or_nan(pd.Series([1.0, 2.0, 3.0]), 0.5)          # 2.0
    """
    return float(values.quantile(q)) if len(values) else float("nan")


def most_frequent(values: pd.Series) -> float:
    """The most frequent value (ties to the smaller), or NaN when empty.

    Input:  Series of counts, e.g. [1, 2, 2, 1, 0].
    Output: float, e.g. 1.0.

    Example:
        >>> most_frequent(pd.Series([1, 2, 2, 1, 0]))                  # 1.0
    """
    if values.empty:
        return float("nan")
    frequency = values.value_counts()
    return float(frequency[frequency == frequency.max()].index.min())


# =============================================================================================
# Inputs
# =============================================================================================
def read_inputs(verbose: bool = VERBOSE) -> dict:
    """Read the step-W1 tables this script uses and add the derived fields every table needs.

    Adds to unit_responses: unit_type, category, agency, home station and position, matrix_role (from units),
    problem_text (normalized) and committed_hours (dispatch to cleared). Checks that the structure-fire list equals the W1 list.

    Input:  none.
    Output: dict: unit_responses (105,484 rows), units (141), incidents (55,038), call_codes (642),
            call_sub_types, response_matrix (153 rows).

    Example:
        >>> inputs = read_inputs(verbose=False)
        >>> inputs["unit_responses"]["category"].isna().sum()                  # 0
    """
    unit_responses = pd.read_parquet(DATA_DIR / "unit_responses.parquet")
    units = pd.read_csv(DATA_DIR / "units.csv", parse_dates=["first_seen", "last_seen"])
    units["matrix_role"] = units["matrix_role"].fillna("")
    units["possible_same_vehicle_as"] = units["possible_same_vehicle_as"].fillna("")
    incidents = pd.read_parquet(DATA_DIR / "incidents.parquet")
    call_codes = pd.read_csv(DATA_DIR / "call_codes.csv", dtype={"code": "string"})
    call_sub_types = pd.read_csv(DATA_DIR / "call_sub_types.csv").fillna({"matrix_sub_type": ""})
    response_matrix = pd.read_csv(DATA_DIR / "response_matrix.csv")
    county_note = pd.read_csv(DATA_DIR / "response_matrix_county.csv")["note"].dropna().iloc[0]
    assert all(text in county_note for text in STRUCTURE_FIRE_TEXTS), "structure-fire list differs from the W1 build"
    mapped = call_sub_types.set_index("problem_text")["matrix_sub_type"]
    for text, (sub_type, _) in STRUCTURE_FIRE_PRINTED_ROWS.items():
        assert mapped.get(text, "") in ("", sub_type), f"{text}: differs from call_sub_types.csv"
    for name, table in [("unit_responses", unit_responses), ("units", units), ("incidents", incidents),
                        ("call_codes", call_codes), ("call_sub_types", call_sub_types), ("response_matrix", response_matrix)]:
        show_table(f"{name} (input)", table, verbose)

    unit_responses = unit_responses.merge(
        units[["unit_id", "unit_type", "category", "agency", "home_station", "home_lon", "home_lat", "matrix_role"]], on="unit_id",
        how="left")
    unit_responses["problem_text"] = normalize_problem_text(unit_responses["problem"])
    committed = (unit_responses["cleared_at"] - unit_responses["dispatched_at"]).dt.total_seconds() / 3600
    unit_responses["committed_hours"] = committed.where(committed >= 0)
    if verbose:
        print(f"committed time missing (no cleared time): {unit_responses['cleared_at'].isna().sum()} rows; "
              f"negative (cleared before dispatch, left missing): {int((committed < 0).sum())} rows\n")
    return {"unit_responses": unit_responses, "units": units, "incidents": incidents, "call_codes": call_codes,
            "call_sub_types": call_sub_types, "response_matrix": response_matrix}


def write_automatic_aid_call_types(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Attachment 1 of the 2019 Automatic Aid Agreement as a table, written to the data folder.

    Input:  none (uses AUTOMATIC_AID_CALL_TYPES, transcribed from PDF page 6).
    Output: DataFrame, 30 rows: code ("F69"), determinant_levels as printed ("D, E"), levels (letters joined, "DE"),
            description ("Structure Fire"), kind ("fire" or "medical"), source.

    Example:
        >>> write_automatic_aid_call_types(verbose=False).query("code == 'E10'")["levels"].item()   # 'ACD'
    """
    table = pd.DataFrame(AUTOMATIC_AID_CALL_TYPES, columns=["code", "determinant_levels", "description", "kind"])
    table.insert(2, "levels", table["determinant_levels"].str.findall(r"[A-E]").str.join(""))
    table["source"] = "Automatic Aid Agreement 2019, Attachment 1, PDF page 6"
    table.to_csv(AUTOMATIC_AID_CSV, index=False)
    show_table("automatic aid call types (written)", table, verbose)
    return table


def assign_call_type(problem: pd.Series, call_codes: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Call type of each problem: Medical, Fire, Rescue, Special Hazard, Other or no code.

    Rule: the Appendix E risk type of the matched call code (matching as in the W1 build: text before " - ", full
    text, determinant code, protocol + level, protocol; "Not applicable" counts as Other). When nothing matches: an E
    protocol or a transfer text is Medical; an F protocol takes the most frequent risk type of its Appendix E codes
    (Fire when the protocol has none); anything else is "no code".

    Input:  problem, Series of CAD problem text; call_codes from call_codes.csv.
    Output: DataFrame, same index: call_type, call_type_basis ("Appendix E match", "protocol letter or transfer text",
            "usual risk type of the protocol", "none").

    Example:
        >>> assign_call_type(pd.Series(["F77-08 MVA/Ent/"]), call_codes, verbose=False).values.tolist()
        [['Rescue', 'Appendix E match']]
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
    basis = pd.Series("none", index=unique.index, dtype="string")
    for candidate in candidates:
        found = call_type.isna() & candidate.isin(lookup.index)
        call_type[found] = candidate[found].map(lookup)
        basis[found] = "Appendix E match"
    medical = call_type.isna() & (codes["protocol"].str.startswith("E", na=False) | unique.str.contains("TRANSFER", na=False))
    call_type[medical], basis[medical] = "Medical", "protocol letter or transfer text"
    fire = call_type.isna() & codes["protocol"].str.startswith("F", na=False)
    call_type[fire] = codes.loc[fire, "protocol"].map(usual).fillna("Fire")
    basis[fire] = "usual risk type of the protocol"
    call_type = call_type.fillna(NO_CODE)
    by_text = pd.DataFrame({"call_type": call_type.values, "call_type_basis": basis.values}, index=unique.values)
    result = by_text.reindex(problem.values).set_axis(problem.index)
    if verbose:
        print("call type by basis (rows):")
        print(pd.crosstab(result["call_type"], result["call_type_basis"]), "\n")
    return result


# =============================================================================================
# A. Fleet inventory
# =============================================================================================
def build_fleet_inventory(units: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per unit: agency, category, home station, first and last day seen, responses.

    Input:  units from units.csv.
    Output: DataFrame, 141 rows: agency, category, home_station ("none within 150 m" when no station is near), unit_id,
            unit_type, first_day, last_day (dates), days_seen (last - first + 1), n_responses, all_responses
            (denominator), share_of_all_responses, possible_same_vehicle_as, notes.

    Example:
        >>> fleet = build_fleet_inventory(units, verbose=False)
        >>> fleet.loc[fleet["unit_id"] == "E3", "n_responses"].item()      # 4185
    """
    fleet = units.assign(home_station=units["home_station"].fillna(NO_STATION), first_day=units["first_seen"].dt.date,
                         last_day=units["last_seen"].dt.date)
    fleet["days_seen"] = (units["last_seen"].dt.normalize() - units["first_seen"].dt.normalize()).dt.days + 1
    fleet["all_responses"] = int(fleet["n_responses"].sum())
    fleet["share_of_all_responses"] = fleet["n_responses"] / fleet["all_responses"]
    fleet["notes"] = ("home station as in units.csv (E and Q from the earlier engine table, others inferred from the most "
                      "frequent dispatch position)")
    fleet = fleet.sort_values(["agency", "category", "home_station", "unit_id"])[
        ["agency", "category", "home_station", "unit_id", "unit_type", "first_day", "last_day", "days_seen", "n_responses",
         "all_responses", "share_of_all_responses", "possible_same_vehicle_as", "notes"]].reset_index(drop=True)
    show_table("A. fleet inventory", fleet, verbose)
    return fleet


def group_same_vehicle_ids(units: pd.DataFrame) -> dict:
    """Group unit ids that W1 flagged as possibly one physical vehicle (connected flags at the same home station).

    Input:  units (unit_id, home_station, possible_same_vehicle_as, e.g. "inferred: TW1 (3 of 84 days shared); TR1 (...)").
    Output: dict unit_id -> group label, the sorted ids of its group joined by "+", e.g. "Q1+TR1+TW1".

    Example:
        >>> group_same_vehicle_ids(units)["TW1"]                                 # 'Q1+TR1+TW1'
    """
    parent = {unit_id: unit_id for unit_id in units["unit_id"]}

    def root(unit_id: str) -> str:
        """Representative id of a group. Input: unit id. Output: unit id. Example: root("TW1") -> "Q1"."""
        while parent[unit_id] != unit_id:
            unit_id = parent[unit_id]
        return unit_id

    station = units.set_index("unit_id")["home_station"].fillna(NO_STATION)
    for unit_id, flags in zip(units["unit_id"], units["possible_same_vehicle_as"]):
        for partner in re.findall(r"([A-Za-z]+[\w-]*) \(", flags):
            if station[partner] == station[unit_id]:
                parent[root(partner)] = root(unit_id)
    members = {}
    for unit_id in units["unit_id"]:
        members.setdefault(root(unit_id), []).append(unit_id)
    return {unit_id: "+".join(sorted(group)) for group in members.values() for unit_id in group}


def build_fleet_by_station(units: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Units per home station and category, counting ids flagged as one physical vehicle once.

    Input:  units.
    Output: DataFrame, one row per (home_station, category): home_station, category, n_unit_ids, n_vehicles (flagged
            groups counted once), unit_ids, merged_groups (groups with more than one id, e.g. "Q1+TR1+TW1"), notes.

    Example:
        >>> by_station = build_fleet_by_station(units, verbose=False)
        >>> by_station.query("home_station == 'GFR_01' and category == 'fire_suppression'")["n_vehicles"].item()   # 2
    """
    groups = group_same_vehicle_ids(units)
    table = units.assign(home_station=units["home_station"].fillna(NO_STATION), vehicle=units["unit_id"].map(groups))
    rows = []
    for (station, category), part in table.groupby(["home_station", "category"]):
        merged = sorted({group for group in part["vehicle"] if "+" in group})
        rows.append({"home_station": station, "category": category, "n_unit_ids": len(part),
                     "n_vehicles": part["vehicle"].nunique(), "unit_ids": ", ".join(sorted(part["unit_id"])),
                     "merged_groups": "; ".join(merged),
                     "notes": "ids flagged in units.csv as possibly one vehicle (same home, complementary days) count as one "
                              "vehicle; the flag is an inference"})
    by_station = pd.DataFrame(rows)
    if verbose:
        print(f"stations or 'none': {by_station['home_station'].nunique()} | unit ids {by_station['n_unit_ids'].sum()} | "
              f"vehicles after merging flagged ids {by_station['n_vehicles'].sum()}\n")
    show_table("A. fleet by station", by_station, verbose)
    return by_station


# =============================================================================================
# B. Unit hours
# =============================================================================================
def build_unit_hours_by_call_type(unit_responses: pd.DataFrame, call_types: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Hours committed (dispatch to cleared) by call type and unit category, with shares.

    Input:  unit_responses (category, committed_hours); call_types from assign_call_type (same index).
    Output: DataFrame, one row per (category, call type) plus "all" rows: category, call_type, n_responses,
            hours_committed, category_hours (denominator within the category), share_of_category_hours,
            all_hours (denominator over every unit), share_of_all_hours, notes.

    Example:
        >>> hours = build_unit_hours_by_call_type(unit_responses, call_types, verbose=False)
        >>> hours.query("category == 'fire_suppression' and call_type == 'Medical'")["share_of_category_hours"].round(2).item()
    """
    rows = unit_responses[["category", "committed_hours"]].assign(call_type=call_types["call_type"]).dropna(subset=["committed_hours"])
    rows = pd.concat([rows, rows.assign(category="all")])
    table = rows.groupby(["category", "call_type"]).agg(n_responses=("committed_hours", "size"),
                                                         hours_committed=("committed_hours", "sum")).reset_index()
    table["category_hours"] = table.groupby("category")["hours_committed"].transform("sum")
    table["share_of_category_hours"] = table["hours_committed"] / table["category_hours"]
    table["all_hours"] = table.loc[table["category"] == "all", "hours_committed"].sum()
    table["share_of_all_hours"] = table["hours_committed"] / table["all_hours"]
    table["call_type"] = pd.Categorical(table["call_type"], CALL_TYPE_ORDER, ordered=True)
    table = table.sort_values(["category", "call_type"]).reset_index(drop=True)
    excluded = int(unit_responses["committed_hours"].isna().sum())
    table["notes"] = (f"hours = cleared - dispatched per response, summed (a unit's overlapping commitments both count); "
                      f"{excluded} responses without a valid cleared time left out; call type from Appendix E, else the "
                      "protocol letter or the protocol's usual risk type (see assign_call_type)")
    show_table("B. unit hours by call type", table, verbose)
    return table


def merge_unit_intervals(unit_responses: pd.DataFrame) -> pd.DataFrame:
    """Each unit's committed intervals with overlaps merged, so a unit is never counted twice at one moment.

    Input:  unit_responses (unit_id, category, dispatched_at, cleared_at; rows with committed_hours missing are skipped).
    Output: DataFrame: unit_id, category, start, end (local datetimes), one row per merged interval.

    Example:
        >>> merged = merge_unit_intervals(unit_responses)
        >>> (merged["end"] > merged["start"]).all()                              # True
    """
    rows = unit_responses.dropna(subset=["committed_hours"]).sort_values(["unit_id", "dispatched_at"])
    merged = []
    for (unit_id, category), part in rows.groupby(["unit_id", "category"]):
        start, end = None, None
        for begin, finish in zip(part["dispatched_at"], part["cleared_at"]):
            if start is not None and begin <= end:
                end = max(end, finish)
                continue
            if start is not None:
                merged.append((unit_id, category, start, end))
            start, end = begin, finish
        merged.append((unit_id, category, start, end))
    return pd.DataFrame(merged, columns=["unit_id", "category", "start", "end"])


def build_unit_utilisation(unit_responses: pd.DataFrame, units: pd.DataFrame, merged: pd.DataFrame,
                           verbose: bool = VERBOSE) -> pd.DataFrame:
    """For every unit: hours committed divided by the hours between its first and last day seen, beside the audit.

    Committed hours are the union of the unit's intervals (overlaps merged). The denominator runs from midnight of the
    first day seen to midnight after the last day seen. ACFR units carry the audit's fiscal year 2022 figure
    (ACFR audit 2023, printed p. 27), and the difference in percentage points.

    Input:  unit_responses; units; merged from merge_unit_intervals.
    Output: DataFrame, one row per unit plus one row per joined pair of ids ("Q23+TR23"): unit_id, category, agency, home_station,
            n_responses, committed_hours (numerator), period_hours (denominator), utilisation_percent,
            summed_hours (without merging overlaps), audit_name, audit_fy2022_percent, difference_points
            (ours - audit), ratio (ours / audit), notes.

    Example:
        >>> utilisation = build_unit_utilisation(unit_responses, units, merged, verbose=False)
        >>> utilisation.loc[utilisation["unit_id"] == "E80", "audit_fy2022_percent"].item()      # 9.19
    """
    committed = merged.assign(hours=(merged["end"] - merged["start"]).dt.total_seconds() / 3600).groupby("unit_id")["hours"].sum()
    summed = unit_responses.groupby("unit_id")["committed_hours"].sum()
    table = units[["unit_id", "category", "agency", "home_station", "n_responses", "first_seen", "last_seen"]].copy()
    table["committed_hours"] = table["unit_id"].map(committed).fillna(0)
    table["summed_hours"] = table["unit_id"].map(summed).fillna(0)
    table["period_hours"] = ((table["last_seen"].dt.normalize() - table["first_seen"].dt.normalize()).dt.days + 1) * 24
    joined_rows = []
    for label, unit_ids in JOINED_UNIT_IDS.items():
        members = units[units["unit_id"].isin(unit_ids)]
        combined = merge_unit_intervals(unit_responses[unit_responses["unit_id"].isin(unit_ids)].assign(unit_id=label))
        joined_rows.append({
            "unit_id": label, "category": members["category"].iloc[0], "agency": members["agency"].iloc[0],
            "home_station": members["home_station"].iloc[0], "n_responses": int(members["n_responses"].sum()),
            "committed_hours": float(((combined["end"] - combined["start"]).dt.total_seconds() / 3600).sum()),
            "summed_hours": float(summed.reindex(unit_ids).sum()),
            "period_hours": ((members["last_seen"].max().normalize() - members["first_seen"].min().normalize()).days + 1) * 24})
    table = pd.concat([table, pd.DataFrame(joined_rows)], ignore_index=True)
    table["utilisation_percent"] = 100 * table["committed_hours"] / table["period_hours"]
    audit_names = {unit_id: name for name, (unit_id, _) in AUDIT_UTILISATION_FY2022.items()}
    audit_values = {unit_id: value for unit_id, value in AUDIT_UTILISATION_FY2022.values()}
    table["audit_name"] = table["unit_id"].map(audit_names).astype("string")
    table["audit_fy2022_percent"] = table["unit_id"].map(audit_values)
    table["difference_points"] = table["utilisation_percent"] - table["audit_fy2022_percent"]
    table["ratio"] = table["utilisation_percent"] / table["audit_fy2022_percent"]
    table["notes"] = ("numerator = union of dispatch-to-cleared intervals (overlaps merged); denominator = 24 h x days from "
                      "first to last day seen; audit = ACFR audit 2023 p. 27, FY2022, time dispatched to returned to service "
                      "over 24 h in service")
    table.loc[table["unit_id"].isin(list(JOINED_UNIT_IDS)), "notes"] += "; ids of one ladder company joined (TR23 replaces Q23 in February to May 2025)"
    table = table.drop(columns=["first_seen", "last_seen"])[
        ["unit_id", "category", "agency", "home_station", "n_responses", "committed_hours", "period_hours", "utilisation_percent",
         "summed_hours", "audit_name", "audit_fy2022_percent", "difference_points", "ratio", "notes"]]
    if verbose:
        print(table.dropna(subset=["audit_fy2022_percent"])[["unit_id", "audit_name", "utilisation_percent",
                                                              "audit_fy2022_percent", "difference_points"]].round(2).to_string(index=False), "\n")
    show_table("B. unit utilisation", table, verbose)
    return table



# =============================================================================================
# C. Activity by hour of day
# =============================================================================================
def committed_units_per_minute(merged: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """Number of units committed at every minute of the fiscal year, in total and per category.

    Input:  merged from merge_unit_intervals; categories, the category labels to keep.
    Output: DataFrame, 525,600 rows (one per minute from 1 October 2024 00:00): minute_start (datetime),
            hour_of_day, all, and one int column per category.

    Example:
        >>> per_minute = committed_units_per_minute(merged, ["fire_suppression"])
        >>> int(per_minute["all"].max())                                         # the busiest minute of the year
    """
    n_minutes = int((STUDY_PERIOD_END - STUDY_PERIOD_START).total_seconds() // 60)
    start = ((merged["start"] - STUDY_PERIOD_START).dt.total_seconds() // 60).clip(0, n_minutes).astype(int).to_numpy()
    end = np.ceil((merged["end"] - STUDY_PERIOD_START).dt.total_seconds() / 60).clip(0, n_minutes).astype(int).to_numpy()
    result = pd.DataFrame({"minute_start": pd.date_range(STUDY_PERIOD_START, periods=n_minutes, freq="min")})
    result["hour_of_day"] = result["minute_start"].dt.hour
    for label, selected in [("all", np.ones(len(merged), dtype=bool))] + [(c, (merged["category"] == c).to_numpy()) for c in categories]:
        steps = np.zeros(n_minutes + 1, dtype=int)
        np.add.at(steps, start[selected], 1)
        np.add.at(steps, end[selected], -1)
        result[label] = np.cumsum(steps)[:n_minutes]
    return result


def build_activity_by_hour(unit_responses: pd.DataFrame, merged: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Incidents by hour of day, and units committed at once by hour (mean, 95th percentile, maximum).

    Input:  unit_responses (incident_id, call_received_at); merged from merge_unit_intervals.
    Output: DataFrame, long format: quantity ("incidents" or "units committed"), category ("all" or a category),
            hour_of_day (0-23), n (incidents in that hour of the year, or minutes sampled: the denominator), n_days,
            mean (incidents per day, or units per minute), p95, max, notes.

    Example:
        >>> activity = build_activity_by_hour(unit_responses, merged, verbose=False)
        >>> activity.query("quantity == 'incidents' and hour_of_day == 14")["mean"].round(1).item()
    """
    calls = unit_responses.drop_duplicates("incident_id")["call_received_at"]
    n_days = (STUDY_PERIOD_END - STUDY_PERIOD_START).days
    daily = (pd.crosstab(calls.dt.date, calls.dt.hour)
             .reindex(index=pd.date_range(STUDY_PERIOD_START, STUDY_PERIOD_END, inclusive="left").date, columns=range(24), fill_value=0))
    rows = [{"quantity": "incidents", "category": "all", "hour_of_day": hour, "n": int(daily[hour].sum()), "n_days": n_days,
             "mean": daily[hour].mean(), "p95": daily[hour].quantile(HIGH_PERCENTILE), "max": daily[hour].max(),
             "notes": "incidents whose call was received in that hour; mean, p95 and max are per day over the 365 days"}
            for hour in range(24)]
    categories = sorted(merged["category"].unique())
    per_minute = committed_units_per_minute(merged, categories)
    for label in ["all"] + categories:
        grouped = per_minute.groupby("hour_of_day")[label]
        for hour, values in grouped:
            rows.append({"quantity": "units committed", "category": label, "hour_of_day": hour, "n": len(values), "n_days": n_days,
                         "mean": values.mean(), "p95": values.quantile(HIGH_PERCENTILE), "max": values.max(),
                         "notes": "units committed at each minute of that hour over the year (a unit's overlapping "
                                  "commitments merged); n = minutes sampled"})
    activity = pd.DataFrame(rows)
    show_table("C. activity by hour", activity, verbose)
    return activity


# =============================================================================================
# D and E. Structure fires
# =============================================================================================
def select_structure_fires(unit_responses: pd.DataFrame) -> pd.DataFrame:
    """One row per structure fire (problem text in the W1 structure-fire list), with its jurisdiction group.

    Input:  unit_responses (problem_text, jurisdiction, city, call_received_at).
    Output: DataFrame: incident_id, problem_text, call_received_at, jurisdiction_group ("GFR" / "outside GFR"),
            in_county_city (bool).

    Example:
        >>> fires = select_structure_fires(unit_responses)
        >>> fires["jurisdiction_group"].value_counts().to_dict()
    """
    first = unit_responses[unit_responses["problem_text"].isin(STRUCTURE_FIRE_TEXTS)].drop_duplicates("incident_id")
    return pd.DataFrame({"incident_id": first["incident_id"].values, "problem_text": first["problem_text"].values,
                         "call_received_at": first["call_received_at"].values,
                         "jurisdiction_group": np.where(first["jurisdiction"] == GFR_AGENCY, "GFR", "outside GFR"),
                         "in_county_city": (first["city"] == COUNTY_CITY).values})


def fires_in_group(fires: pd.DataFrame, group: str) -> pd.DataFrame:
    """The fires of one jurisdiction group: "GFR", "outside GFR" or "outside GFR, city COUNTY".

    Input:  fires from select_structure_fires; group.
    Output: the matching rows.

    Example:
        >>> len(fires_in_group(fires, "outside GFR, city COUNTY")) <= len(fires_in_group(fires, "outside GFR"))   # True
    """
    if group == "outside GFR, city COUNTY":
        return fires[(fires["jurisdiction_group"] == "outside GFR") & fires["in_county_city"]]
    return fires[fires["jurisdiction_group"] == group]


def committed_suppression_units_at(suppression: pd.DataFrame, call_time: pd.Timestamp, gfr_side: bool, incident_id: str) -> pd.DataFrame:
    """Suppression units of one side already committed at a moment, on incidents other than the given one.

    Input:  suppression, unit rows of suppression units with a valid cleared time (unit_id, agency, incident_id,
            dispatched_at, cleared_at, and call_type); call_time; gfr_side (True: GFR units, False: non-GFR units);
            incident_id of the fire itself.
    Output: DataFrame, one row per committed unit (its earliest such commitment), same columns as suppression.

    Example:
        >>> committed_suppression_units_at(suppression, pd.Timestamp("2025-03-26 17:14:16"), True, "032625-0754")["unit_id"].tolist()
    """
    side = suppression[(suppression["agency"] == GFR_AGENCY) == gfr_side]
    busy = side[(side["dispatched_at"] < call_time) & (side["cleared_at"] > call_time) & (side["incident_id"] != incident_id)]
    return busy.drop_duplicates("unit_id")


def suppression_rows_with_call_type(unit_responses: pd.DataFrame, call_types: pd.DataFrame) -> pd.DataFrame:
    """Rows of suppression units with a valid committed time, with the call type of their incident.

    Input:  unit_responses; call_types from assign_call_type (same index).
    Output: DataFrame: the matching unit_responses rows plus call_type.

    Example:
        >>> suppression = suppression_rows_with_call_type(unit_responses, call_types)
        >>> suppression["category"].unique().tolist()                     # ['fire_suppression']
    """
    suppression = unit_responses[(unit_responses["category"] == FIRE_SUPPRESSION) & unit_responses["committed_hours"].notna()]
    return suppression.assign(call_type=call_types.loc[suppression.index, "call_type"])


def build_structure_fire_units(unit_responses: pd.DataFrame, call_types: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Units sent to structure fires, and the suppression units of the same side already committed when the call came.

    "Same side": for a fire inside GFR jurisdiction, GFR suppression units; outside, non-GFR suppression units.
    Already committed: dispatched before the call was received and not yet cleared, on another incident.

    Input:  unit_responses; call_types from assign_call_type.
    Output: DataFrame, long format: jurisdiction_group, measure, label (category or call type), statistic, value,
            numerator, denominator, notes. Measures: "fires"; "units sent" (median and most frequent per fire, by
            category and in total); "suppression units already committed at the call" (mean, median, maximum,
            share of fires with at least one); "call types of those commitments" (count and share).

    Example:
        >>> table = build_structure_fire_units(unit_responses, call_types, verbose=False)
        >>> table.query("measure == 'fires'")[["jurisdiction_group", "value"]]
    """
    fires = select_structure_fires(unit_responses)
    sent = unit_responses[unit_responses["incident_id"].isin(fires["incident_id"])]
    counts = pd.crosstab(sent["incident_id"], sent["category"])
    counts["total"] = counts.sum(axis=1)
    suppression = suppression_rows_with_call_type(unit_responses, call_types)
    rows = []
    for group in JURISDICTION_GROUPS:
        selected = fires_in_group(fires, group)
        rows.append({"jurisdiction_group": group, "measure": "fires", "label": "all", "statistic": "count",
                     "value": len(selected), "numerator": len(selected), "denominator": np.nan})
        group_counts = counts.reindex(selected["incident_id"]).fillna(0)
        for label in group_counts.columns:
            for statistic, function in [("median", np.median), ("most frequent", most_frequent)]:
                rows.append({"jurisdiction_group": group, "measure": "units sent", "label": label, "statistic": statistic,
                             "value": float(function(group_counts[label])), "numerator": np.nan, "denominator": len(selected)})
        busy_counts, busy_types = [], []
        for incident_id, call_time in zip(selected["incident_id"], selected["call_received_at"]):
            busy = committed_suppression_units_at(suppression, call_time, group == "GFR", incident_id)
            busy_counts.append(len(busy))
            busy_types += list(busy["call_type"])
        busy_counts = pd.Series(busy_counts, dtype=float)
        for statistic, value, numerator in [("mean", busy_counts.mean(), busy_counts.sum()), ("median", busy_counts.median(), np.nan),
                                            ("max", busy_counts.max(), np.nan),
                                            ("share of fires with at least one", (busy_counts > 0).mean(), (busy_counts > 0).sum())]:
            rows.append({"jurisdiction_group": group, "measure": "suppression units already committed at the call", "label": "all",
                         "statistic": statistic, "value": value, "numerator": numerator, "denominator": len(selected)})
        type_counts = pd.Series(busy_types, dtype="string").value_counts()
        for call_type in CALL_TYPE_ORDER:
            rows.append({"jurisdiction_group": group, "measure": "call types of those commitments", "label": call_type,
                         "statistic": "share", "value": type_counts.get(call_type, 0) / max(len(busy_types), 1),
                         "numerator": type_counts.get(call_type, 0), "denominator": len(busy_types)})
    table = pd.DataFrame(rows)
    table["notes"] = ("structure fires = the W1 list of F69 problem texts; same side = GFR units for fires in GFR jurisdiction, "
                      "non-GFR units outside; committed = dispatched before the call and cleared after it, on another incident; "
                      "units sent counts every unit row, arrived or not")
    show_table("D. structure fire units", table, verbose)
    return table


def requirement_slots(response_matrix: pd.DataFrame, sub_type: str, modifiers: list[str]) -> list[str]:
    """The unit slots of a printed F69 row plus its modifiers, one entry per unit, as role names.

    Input:  response_matrix from response_matrix.csv; sub_type ("Residential (single-family), Chimney");
            modifiers, printed modifier rows to add (e.g. ["Any F69 - Trapped, On Fire or PI"]).
    Output: list of role names, e.g. ["E", "APU", "ARL", "SQ", "RO", "DC", "DC"].

    Example:
        >>> requirement_slots(response_matrix, "Residential (single-family), Chimney", [])
        ['E', 'APU', 'ARL', 'SQ', 'RO', 'DC', 'DC']
    """
    f69 = response_matrix[response_matrix["protocol"] == "F69"].set_index("sub_type")
    slots = []
    for row_name in [sub_type] + modifiers:
        row = f69.loc[row_name]
        for role in FIRE_MATRIX_ROLES:
            count = row[f"n_{role.lower()}"]
            slots += [role] * (0 if pd.isna(count) else int(count))
    return slots


def units_fill_slots(role_sets: list[set], slots: list[str]) -> bool:
    """Whether the units can fill every slot, each unit filling at most one (bipartite matching by augmenting paths).

    Input:  role_sets, one set of roles per unit, e.g. [{"E", "APU", "NT"}, {"APU", "ARL", "NT"}]; slots, e.g. ["E", "ARL"].
    Output: bool.

    Example:
        >>> units_fill_slots([{"APU", "ARL", "NT"}], ["APU", "ARL"])           # False: one quint, two slots
    """
    holder = {}

    def place(slot: int, tried: set) -> bool:
        """Find a unit for slot, moving earlier choices if needed. Input: slot index, visited units. Output: bool.
        Example: place(0, set()) -> True when some unit has the role slots[0]."""
        for unit, roles in enumerate(role_sets):
            if slots[slot] in roles and unit not in tried:
                tried.add(unit)
                if unit not in holder or place(holder[unit], tried):
                    holder[unit] = slot
                    return True
        return False

    return all(place(slot, set()) for slot in range(len(slots)))


def fire_requirement(problem_text: str, jurisdiction_group: str, response_matrix: pd.DataFrame) -> tuple[list[str], str]:
    """The slots a structure fire must assemble and their source.

    Inside GFR: the printed F69 row of the fire's sub-type (STRUCTURE_FIRE_PRINTED_ROWS) with its modifiers, filled by
    matrix roles. Outside GFR: the audit's Hydrant Area plan without the truck (2 engines, 1 chief, 1 rescue), filled
    by unit classes.

    Input:  problem_text ("F69 Resd Struc Fire"); jurisdiction_group ("GFR" or "outside GFR"); response_matrix.
    Output: (slots, source text).

    Example:
        >>> fire_requirement("F69 Resd Struc Fire", "outside GFR", response_matrix)[0]   # ['engine', 'engine', 'chief', 'rescue']
    """
    if jurisdiction_group == "GFR":
        sub_type, modifiers = STRUCTURE_FIRE_PRINTED_ROWS[problem_text]
        return requirement_slots(response_matrix, sub_type, modifiers), f"printed F69 row '{sub_type}'" + (
            f" + '{modifiers[0]}'" if modifiers else "")
    return list(HYDRANT_AREA_SLOTS), "ACFR audit Hydrant Area plan without the truck"


def unit_role_set(unit_type: str, category: str, matrix_role: str, jurisdiction_group: str) -> set:
    """The roles one arrived unit can fill: matrix roles inside GFR, plan classes outside.

    Input:  unit_type ("E"), category ("fire_suppression"), matrix_role ("E;APU;NT"), jurisdiction_group.
    Output: set of role names, e.g. {"E", "APU", "NT"} inside GFR, {"engine"} outside.

    Example:
        >>> unit_role_set("BC", "command", "DC", "outside GFR")                # {'chief'}
    """
    if jurisdiction_group == "GFR":
        return set(matrix_role.split(";")) if matrix_role else set()
    classes = set()
    if unit_type == "E":
        classes.add("engine")
    if unit_type in CHIEF_TYPES:
        classes.add("chief")
    if category == TRANSPORT_AMBULANCE:
        classes.add("rescue")
    return classes


def trace_assembly(fire_units: pd.DataFrame, call_time: pd.Timestamp, slots: list[str], jurisdiction_group: str) -> pd.DataFrame:
    """Follow one fire arrival by arrival: after each arrival, can the units on scene fill the required slots?

    This is the study's assembly outcome. Units that never arrived are ignored. The assembly time is the minutes from
    the call to the first arrival after which the requirement is met.

    Input:  fire_units, the unit rows of one fire (unit_id, unit_type, category, matrix_role, arrived_at); call_time
            (call received); slots from fire_requirement; jurisdiction_group.
    Output: DataFrame, one row per arrived unit in arrival order: unit_id, roles (text), arrived_at, minutes_after_call,
            requirement_met (bool, cumulative over the units arrived so far).

    Example:
        >>> trace = trace_assembly(fire_units, call_time, ["engine", "engine", "chief", "rescue"], "outside GFR")
        >>> trace["requirement_met"].any()
    """
    arrived = fire_units.dropna(subset=["arrived_at"]).sort_values("arrived_at")
    role_sets, rows = [], []
    for _, unit in arrived.iterrows():
        roles = unit_role_set(unit["unit_type"], unit["category"], unit["matrix_role"], jurisdiction_group)
        role_sets.append(roles)
        rows.append({"unit_id": unit["unit_id"], "roles": ";".join(sorted(roles)), "arrived_at": unit["arrived_at"],
                     "minutes_after_call": (unit["arrived_at"] - call_time).total_seconds() / 60,
                     "requirement_met": units_fill_slots(role_sets, slots)})
    return pd.DataFrame(rows, columns=["unit_id", "roles", "arrived_at", "minutes_after_call", "requirement_met"])


def assembly_minutes(trace: pd.DataFrame) -> float:
    """Minutes from the call until the required units are on scene, or NaN when they never are.

    Input:  trace from trace_assembly.
    Output: float minutes, e.g. 9.4; NaN when requirement_met is never True.

    Example:
        >>> assembly_minutes(trace)
    """
    met = trace[trace["requirement_met"]]
    return float(met["minutes_after_call"].iloc[0]) if len(met) else float("nan")


def build_structure_fire_arrivals(unit_responses: pd.DataFrame, response_matrix: pd.DataFrame,
                                  verbose: bool = VERBOSE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Call-to-arrival of the first three suppression units, and the time to assemble the required units.

    Input:  unit_responses (with category, unit_type, home info); response_matrix.
    Output: (summary, per_fire).
            summary, long format: jurisdiction_group, quantity ("first suppression arrival", "second ...", "third ...",
            "assembly of the required units"), requirement (source of the slots), n_with_value (numerator), n_fires
            (denominator), share_with_value, median_minutes, p90_minutes, notes.
            per_fire: one row per fire: incident_id, problem_text, jurisdiction_group, in_county_city, first/second/
            third_suppression_minutes, requirement, assembly_minutes.

    Example:
        >>> summary, per_fire = build_structure_fire_arrivals(unit_responses, response_matrix, verbose=False)
        >>> summary.query("quantity == 'assembly of the required units'")[["jurisdiction_group", "median_minutes"]]
    """
    fires = select_structure_fires(unit_responses)
    units_by_fire = dict(tuple(unit_responses[unit_responses["incident_id"].isin(fires["incident_id"])].groupby("incident_id")))
    records = []
    for _, fire in fires.iterrows():
        rows = units_by_fire[fire["incident_id"]]
        suppression = (rows.loc[rows["category"] == FIRE_SUPPRESSION, "arrived_at"].dropna().sort_values()
                       - fire["call_received_at"]).dt.total_seconds() / 60
        slots, source = fire_requirement(fire["problem_text"], fire["jurisdiction_group"], response_matrix)
        trace = trace_assembly(rows, fire["call_received_at"], slots, fire["jurisdiction_group"])
        records.append({"incident_id": fire["incident_id"], "problem_text": fire["problem_text"],
                        "jurisdiction_group": fire["jurisdiction_group"], "in_county_city": fire["in_county_city"],
                        **{f"{rank}_suppression_minutes": suppression.iloc[index] if len(suppression) > index else np.nan
                           for index, rank in enumerate(["first", "second", "third"])},
                        "requirement": source, "assembly_minutes": assembly_minutes(trace)})
    per_fire = pd.DataFrame(records)
    rows = []
    for group in JURISDICTION_GROUPS:
        selected = fires_in_group(per_fire, group)
        for quantity, column in [("first suppression arrival", "first_suppression_minutes"),
                                 ("second suppression arrival", "second_suppression_minutes"),
                                 ("third suppression arrival", "third_suppression_minutes"),
                                 ("assembly of the required units", "assembly_minutes")]:
            values = selected[column].dropna()
            rows.append({"jurisdiction_group": group, "quantity": quantity,
                         "requirement": "; ".join(sorted(selected["requirement"].unique())) if column == "assembly_minutes" else "",
                         "n_with_value": len(values), "n_fires": len(selected),
                         "share_with_value": len(values) / len(selected) if len(selected) else np.nan,
                         "median_minutes": quantile_or_nan(values, 0.5), "p90_minutes": quantile_or_nan(values, TAIL_PERCENTILE)})
    summary = pd.DataFrame(rows)
    summary["notes"] = ("minutes from call received to arrival; a fire without that arrival counts in n_fires but not in the "
                        "median; assembly = first arrival after which the arrived units fill every slot (each unit one slot); "
                        "inside GFR the printed F69 row of the text's sub-type, outside GFR the audit Hydrant Area plan with "
                        "the truck not required; units that never arrived do not count")
    show_table("E. structure fire arrivals", summary, verbose)
    return summary, per_fire


# =============================================================================================
# F. Travel by time of day
# =============================================================================================
def time_block(hours: pd.Series) -> pd.Series:
    """Block of the day for each hour: "0-5", "7-9", "10-15", "16-18" or "other".

    Input:  Series of int hours 0-23.
    Output: Series of block labels.

    Example:
        >>> time_block(pd.Series([3, 6, 17])).tolist()                       # ['0-5', 'other', '16-18']
    """
    labels = pd.Series(OTHER_BLOCK, index=hours.index, dtype="string")
    for label, block in TIME_BLOCKS.items():
        labels[hours.isin(list(block))] = label
    return labels


def select_home_departures(unit_responses: pd.DataFrame) -> pd.DataFrame:
    """Suppression responses that left from home on a weekday, with a usable travel time.

    Kept: suppression units whose position at dispatch is within 150 m of their home position, en route on Monday to
    Friday, travel above 0 s, and straight-line speed to the incident at most 130 km/h.

    Input:  unit_responses (with category, home_lon, home_lat).
    Output: the kept rows plus travel_seconds, block (of the en-route hour) and inside_city (incident inside the 2026
            city limits).

    Example:
        >>> departures = select_home_departures(unit_responses)
        >>> (departures["travel_seconds"] > 0).all()                          # True
    """
    rows = unit_responses[unit_responses["category"] == FIRE_SUPPRESSION].copy()
    position = to_metric_points(rows["unit_lon_at_dispatch"], rows["unit_lat_at_dispatch"])
    from_home = position.distance(to_metric_points(rows["home_lon"], rows["home_lat"])) <= AT_HOME_RADIUS_M
    travel = (rows["arrived_at"] - rows["enroute_at"]).dt.total_seconds()
    distance_km = position.distance(to_metric_points(rows["incident_lon"], rows["incident_lat"])) / 1000
    speed = distance_km / (travel.where(travel > 0) / 3600)
    keep = from_home & rows["enroute_at"].dt.dayofweek.isin(WEEKDAYS) & (travel > 0) & (speed <= MAX_PLAUSIBLE_SPEED_KMH)
    rows = rows[keep].assign(travel_seconds=travel[keep], block=time_block(rows.loc[keep, "enroute_at"].dt.hour))
    city = gpd.read_file(CITY_LIMITS_GPKG).to_crs(METRIC_CRS).union_all()
    rows["inside_city"] = to_metric_points(rows["incident_lon"], rows["incident_lat"]).within(city).to_numpy()
    return rows


def build_travel_by_time_of_day(unit_responses: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Travel time (en route to arrival) of suppression units leaving from home, on weekdays, by block of the day.

    Kept: suppression units whose position at dispatch is within 150 m of their home position, en route on Monday to
    Friday, travel above 0 s, and straight-line speed to the incident at most 130 km/h. Block = hour of en route.

    Input:  unit_responses (with category, home_lon, home_lat).
    Output: DataFrame: block, area ("all", "inside city limits", "outside city limits"), n_responses, median_seconds,
            p90_seconds, n_suppression_responses (denominator before the filters), notes.

    Example:
        >>> travel = build_travel_by_time_of_day(unit_responses, verbose=False)
        >>> travel.query("area == 'inside city limits'")[["block", "median_seconds"]]
    """
    total = int((unit_responses["category"] == FIRE_SUPPRESSION).sum())
    rows = select_home_departures(unit_responses)
    records = []
    for block in list(TIME_BLOCKS) + [OTHER_BLOCK]:
        for area, selected in [("all", rows["block"] == block), ("inside city limits", (rows["block"] == block) & rows["inside_city"]),
                               ("outside city limits", (rows["block"] == block) & ~rows["inside_city"])]:
            values = rows.loc[selected, "travel_seconds"]
            records.append({"block": block, "area": area, "n_responses": len(values), "median_seconds": quantile_or_nan(values, 0.5),
                            "p90_seconds": quantile_or_nan(values, TAIL_PERCENTILE), "n_suppression_responses": total})
    table = pd.DataFrame(records)
    table["notes"] = (f"kept {len(rows):,} of {total:,} suppression responses: dispatched within 150 m of home, en route Monday "
                      "to Friday (holidays not removed), travel > 0 s, straight-line speed <= 130 km/h; block by hour of en route; "
                      "city limits = 2026 polygon, by incident position")
    show_table("F. travel by time of day", table, verbose)
    return table


# =============================================================================================
# G. Cross-boundary responses
# =============================================================================================
def match_attachment_one(unit_responses: pd.DataFrame, automatic_aid: pd.DataFrame) -> pd.DataFrame:
    """Whether each response's call is an Attachment 1 call type, applying the determinant level when recorded.

    Input:  unit_responses (problem); automatic_aid from write_automatic_aid_call_types.
    Output: DataFrame, same index: in_attachment_one (bool), determinant_applied (bool: the record carried a determinant
            letter and it was checked against the listed levels).

    Example:
        >>> match_attachment_one(pd.DataFrame({"problem": ["E10D - CHEST PAIN", "E10B - X", "F69 Resd Struc Fire/"]}),
        ...                      automatic_aid).values.tolist()
        [[True, True], [False, True], [True, False]]
    """
    codes = split_problem_code(unit_responses["problem"])
    levels = automatic_aid.set_index("code")["levels"]
    listed = codes["protocol"].isin(levels.index)
    has_level = listed & codes["determinant_level"].notna()
    level_ok = pd.Series([level in levels.get(protocol, "") if isinstance(level, str) else True
                          for protocol, level in zip(codes["protocol"].fillna(""), codes["determinant_level"])], index=codes.index)
    return pd.DataFrame({"in_attachment_one": listed & level_ok, "determinant_applied": has_level}, index=unit_responses.index)


def cross_boundary_rows(unit_responses: pd.DataFrame, automatic_aid: pd.DataFrame) -> pd.DataFrame:
    """Arrived responses where the unit's agency differs from the incident's jurisdiction, with their direction.

    Directions: "GFR unit into outside GFR" (GFR unit, ACFR jurisdiction) and "other unit into GFR" (ACFR or non-GFR
    unit, GFR jurisdiction). Units of unknown agency are left out.

    Input:  unit_responses (agency, jurisdiction, arrived_at, problem); automatic_aid.
    Output: the crossing rows with added columns direction, in_attachment_one, determinant_applied, month ("2024-10").

    Example:
        >>> crossing = cross_boundary_rows(unit_responses, automatic_aid)
        >>> crossing["direction"].value_counts()
    """
    arrived = unit_responses[unit_responses["arrived_at"].notna() & (unit_responses["agency"] != UNKNOWN_AGENCY)]
    gfr_unit = arrived["agency"] == GFR_AGENCY
    gfr_area = arrived["jurisdiction"] == GFR_AGENCY
    crossing = arrived[gfr_unit != gfr_area].copy()
    crossing["direction"] = np.where(crossing["agency"] == GFR_AGENCY, "GFR unit into outside GFR", "other unit into GFR")
    crossing = crossing.join(match_attachment_one(crossing, automatic_aid))
    crossing["month"] = crossing["dispatched_at"].dt.strftime("%Y-%m")
    return crossing


def build_cross_boundary(unit_responses: pd.DataFrame, units: pd.DataFrame, automatic_aid: pd.DataFrame,
                         verbose: bool = VERBOSE) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cross-boundary responses by unit scope and call scope, the monthly series, and the crossing units.

    Input:  unit_responses; units; automatic_aid.
    Output: (responses, monthly, crossing_units).
            responses: one row per (unit scope, call scope): n_gfr_into_outside, n_other_into_gfr, difference (GFR into
            outside minus other into GFR), amount_gfr_into_outside, amount_other_into_gfr, net_amount (difference x
            $869.92), n_determinant_applied, n_responses (both directions), notes.
            monthly: scope (ii), both call scopes: month, call_scope, n_gfr_into_outside, n_other_into_gfr, difference,
            net_amount.
            crossing_units: every unit of scope (iii) with a crossing response (all call types): direction, rank,
            unit_id, unit_type, category, agency, home_station, home_inside_city_limits, n_responses, in_top_ten.

    Example:
        >>> responses, monthly, crossing_units = build_cross_boundary(unit_responses, units, automatic_aid, verbose=False)
        >>> responses[["unit_scope", "call_scope", "net_amount"]]
    """
    crossing = cross_boundary_rows(unit_responses, automatic_aid)
    excluded_unknown = int((unit_responses["arrived_at"].notna() & (unit_responses["agency"] == UNKNOWN_AGENCY)).sum())
    rows, monthly_rows = [], []
    for unit_scope, prefixes in UNIT_SCOPES.items():
        in_scope = crossing[crossing["unit_type"].isin(prefixes)]
        for call_scope, selected in [("all call types", in_scope), ("Attachment 1 codes", in_scope[in_scope["in_attachment_one"]])]:
            into_outside = int((selected["direction"] == "GFR unit into outside GFR").sum())
            into_gfr = int((selected["direction"] == "other unit into GFR").sum())
            rows.append({"unit_scope": unit_scope, "call_scope": call_scope, "n_gfr_into_outside": into_outside,
                         "n_other_into_gfr": into_gfr, "difference": into_outside - into_gfr,
                         "amount_gfr_into_outside": into_outside * AVERAGE_COST_PER_RESPONSE,
                         "amount_other_into_gfr": into_gfr * AVERAGE_COST_PER_RESPONSE,
                         "net_amount": (into_outside - into_gfr) * AVERAGE_COST_PER_RESPONSE,
                         "n_determinant_applied": int(selected["determinant_applied"].sum()) if call_scope != "all call types" else np.nan,
                         "n_responses": len(selected)})
            if unit_scope == MONTHLY_UNIT_SCOPE:
                by_month = pd.crosstab(selected["month"], selected["direction"]).reindex(
                    columns=["GFR unit into outside GFR", "other unit into GFR"], fill_value=0)
                for month, counts in by_month.iterrows():
                    difference = int(counts.iloc[0] - counts.iloc[1])
                    monthly_rows.append({"month": month, "call_scope": call_scope, "n_gfr_into_outside": int(counts.iloc[0]),
                                         "n_other_into_gfr": int(counts.iloc[1]), "difference": difference,
                                         "net_amount": difference * AVERAGE_COST_PER_RESPONSE})
    responses = pd.DataFrame(rows)
    responses["notes"] = (f"responses = arrived unit rows whose unit agency differs from the incident jurisdiction; {excluded_unknown} "
                          "arrived rows of units with unknown agency left out; amounts at $869.92 per response (agreement rate from "
                          "1 October 2019, not updated); Attachment 1: protocol listed, and the determinant letter in the listed "
                          "levels where the problem text carries one (fire texts carry none); 'stationed within the agreement "
                          "boundary' not applied; E80's home position lies outside the 2026 city limits, so it is counted")
    monthly = pd.DataFrame(monthly_rows)
    monthly["notes"] = f"unit scope {MONTHLY_UNIT_SCOPE}; month of dispatch; amounts at $869.92 per response"

    city = gpd.read_file(CITY_LIMITS_GPKG).to_crs(METRIC_CRS).union_all()
    inside = units.assign(inside=to_metric_points(units["home_lon"], units["home_lat"]).within(city).to_numpy()).set_index("unit_id")["inside"]
    scope_three = crossing[crossing["unit_type"].isin(SCOPE_FIRE_BASED_WITH_COMMAND)]
    counted = scope_three.groupby(["direction", "unit_id"]).size().rename("n_responses").reset_index()
    counted = counted.merge(units[["unit_id", "unit_type", "category", "agency", "home_station"]], on="unit_id")
    counted["home_station"] = counted["home_station"].fillna(NO_STATION)
    counted["home_inside_city_limits"] = counted["unit_id"].map(inside)
    counted = counted.sort_values(["direction", "n_responses"], ascending=[True, False])
    counted["rank"] = counted.groupby("direction").cumcount() + 1
    counted["in_top_ten"] = counted["rank"] <= TOP_CROSSING_UNITS
    crossing_units = counted[["direction", "rank", "unit_id", "unit_type", "category", "agency", "home_station",
                              "home_inside_city_limits", "n_responses", "in_top_ten"]].reset_index(drop=True)
    crossing_units["notes"] = "unit scope (iii), all call types; home inside city limits by the 2026 polygon"
    if verbose:
        print(responses.drop(columns="notes").round(0).to_string(index=False), "\n")
    show_table("G. cross-boundary monthly", monthly, verbose)
    show_table("G. crossing units", crossing_units, verbose)
    return responses, monthly, crossing_units


# =============================================================================================
# Main
# =============================================================================================
def run_self_checks() -> None:
    """Assert the small rules whose answer is known by hand.

    Input:  none.
    Output: None; raises AssertionError when a rule breaks.

    Example:
        >>> run_self_checks()          # silent when every rule holds
    """
    assert units_fill_slots([{"E", "APU"}, {"APU", "ARL"}], ["E", "ARL"])
    assert not units_fill_slots([{"APU", "ARL"}], ["APU", "ARL"])
    assert most_frequent(pd.Series([1, 2, 2, 1, 0])) == 1.0
    assert time_block(pd.Series([0, 6, 9, 15, 18, 23])).tolist() == ["0-5", "other", "7-9", "10-15", "16-18", "other"]
    trace = trace_assembly(pd.DataFrame({"unit_id": ["E1", "BC5", "E2", "R1"], "unit_type": ["E", "BC", "E", "R"],
                                         "category": [FIRE_SUPPRESSION, "command", FIRE_SUPPRESSION, TRANSPORT_AMBULANCE],
                                         "matrix_role": ["", "", "", ""],
                                         "arrived_at": pd.to_datetime(["2025-01-01 10:05", "2025-01-01 10:09",
                                                                       "2025-01-01 10:07", "2025-01-01 10:12"])}),
                           pd.Timestamp("2025-01-01 10:00"), HYDRANT_AREA_SLOTS, "outside GFR")
    assert trace["requirement_met"].tolist() == [False, False, False, True] and assembly_minutes(trace) == 12.0


def build_all_tables(verbose: bool = VERBOSE) -> dict:
    """Run tables A to G and return them (nothing is written).

    Input:  none.
    Output: dict name -> DataFrame: automatic_aid_call_types, fleet_inventory, fleet_by_station, unit_hours_by_call_type,
            unit_utilisation, activity_by_hour, structure_fire_units, structure_fire_arrivals, structure_fire_assembly_by_fire,
            travel_by_time_of_day, cross_boundary_responses, cross_boundary_monthly, cross_boundary_units.

    Example:
        >>> tables = build_all_tables(verbose=False)
    """
    inputs = read_inputs(verbose)
    unit_responses, units = inputs["unit_responses"], inputs["units"]
    automatic_aid = write_automatic_aid_call_types(verbose)
    call_types = assign_call_type(unit_responses["problem"], inputs["call_codes"], verbose)
    merged = merge_unit_intervals(unit_responses)
    arrivals, per_fire = build_structure_fire_arrivals(unit_responses, inputs["response_matrix"], verbose)
    responses, monthly, crossing_units = build_cross_boundary(unit_responses, units, automatic_aid, verbose)
    return {"automatic_aid_call_types": automatic_aid,
            "fleet_inventory": build_fleet_inventory(units, verbose), "fleet_by_station": build_fleet_by_station(units, verbose),
            "unit_hours_by_call_type": build_unit_hours_by_call_type(unit_responses, call_types, verbose),
            "unit_utilisation": build_unit_utilisation(unit_responses, units, merged, verbose),
            "activity_by_hour": build_activity_by_hour(unit_responses, merged, verbose),
            "structure_fire_units": build_structure_fire_units(unit_responses, call_types, verbose),
            "structure_fire_arrivals": arrivals, "structure_fire_assembly_by_fire": per_fire,
            "travel_by_time_of_day": build_travel_by_time_of_day(unit_responses, verbose),
            "cross_boundary_responses": responses, "cross_boundary_monthly": monthly, "cross_boundary_units": crossing_units}


def write_tables(tables: dict, verbose: bool = VERBOSE) -> None:
    """Write the tables A to G as CSV into the records_summary folder (Attachment 1 is written by its own function).

    Input:  tables from build_all_tables.
    Output: None (writes files and prints their sizes).

    Example:
        >>> write_tables(tables)
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name == "automatic_aid_call_types":
            continue
        path = OUTPUT_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        if verbose:
            print(f"wrote {path.name}: {table.shape[0]:,} rows x {table.shape[1]} columns")


if __name__ == "__main__":
    run_self_checks()
    write_tables(build_all_tables())
