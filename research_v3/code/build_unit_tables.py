"""Build the unit tables (W1) for fire-station planning in Gainesville and Alachua County.

One self-contained script. It reads the county unit responses for fiscal year 2025, the call-code table of
the GFR Standards of Cover 2024 (Appendix E) and the text of the GFR response matrix, and writes:

    unit_responses.parquet          one row per unit sent to one incident, all unit types
    units.csv                       one row per unit
    incidents.parquet               one row per incident, aggregated from unit_responses
    response_matrix.csv             fire part of the response matrix, one row per call type and sub-type
    response_matrix_medical.csv     medical part of the response matrix, one row per code and determinant level
    response_matrix_abbreviations.csv
    call_codes.csv                  one row per call code
    column_checks.csv               validity and independence of every column of every table
    recorded_vs_matrix.csv          units actually sent against the matrix, per fire protocol and jurisdiction
    engine_comparison.csv           the engine and quint rows of unit_responses against the earlier engine table

Run this file with Python to build and write everything; the W1 notebook imports its functions instead.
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
PROJECT_ROOT = Path(__file__).resolve().parents[2]                     # [DESIGN] this file lives in research_v3/code/
OUTPUT_DIR = PROJECT_ROOT / "research_v3" / "data"                     # [DESIGN] all outputs of the unit-table build (W1)
RAW_RESPONSES_PARQUET = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "acfr_gfr_unit_responses_fy2025.parquet"  # [SOURCE] A
COUNTY_BOUNDARY_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "alachua_county_boundary.gpkg"  # [SOURCE] county outline
EXISTING_ENGINE_DIR = PROJECT_ROOT / "data" / "derived" / "engine_dispatches_fy2025"  # [SOURCE] earlier engine/quint build
CALL_CODES_CSV = PROJECT_ROOT / "data" / "derived" / "gfr_soc_2024" / "dashboard" / "appendix_e_crosswalk.csv"  # [SOURCE] F
MATRIX_PAGE_DIR = (PROJECT_ROOT / "notes" / "meetings" / "work" / "20261021_protocol_review" / "gfr_guided_reading"
                   / "decision_structure_pages")                       # [SOURCE] G, one text file per PDF page

# --- Expected counts ---------------------------------------------------------------------------
EXPECTED_RAW_ROWS = 105_484        # [SOURCE] framework Section 5.1
EXPECTED_UNIT_COUNT = 141          # [SOURCE] framework Section 5.1
EXPECTED_PREFIX_COUNT = 30         # [SOURCE] framework Section 5.3
EXPECTED_ENGINE_ROWS = 37_194      # [SOURCE] rows of the earlier engine and quint table

# --- Cleaning (same rules as the earlier engine build) -------------------------------------------
COORDINATE_SCALE = 1e6             # [SOURCE] the *_At_Assign_Time columns are degrees x 1e6 with the minus sign dropped
MISSING_COORDINATE_VALUE = 0       # [SOURCE] a recorded 0 means no position
COORDINATE_TOLERANCE_DEG = 1e-9    # [DESIGN] two coordinates closer than this (~0.1 mm) count as equal
FLORIDA_ZIP_RANGE = (32000, 34999) # [STANDARD] Florida ZIP codes run 320xx-349xx
UNIT_PREFIX_PATTERN = r"^([A-Za-z]+)"  # [DESIGN] unit type = leading letters of the unit id ("CR6-1" -> "CR")
UNIT_NUMBER_PATTERN = r"(\d+)"     # [DESIGN] unit number = first run of digits ("CR6-1" -> 6, "SQ296" -> 296)
PROBLEM_CODE_PATTERN = r"^(?P<protocol>[EF]\d{2})(?P<determinant_level>[A-EO])?(?P<determinant_tail>\d*)"  # [SOURCE] CAD problem text starts with the card number
PRIORITY_WORDS = {"low": "Low", "mod": "Moderate", "moderate": "Moderate", "high": "High", "special": "Special"}  # [DESIGN] first level word of an Appendix E entry
PRIORITY_VALUES = ["Low", "Moderate", "High", "Special"]  # [DESIGN] allowed priority labels

# --- Geography -----------------------------------------------------------------------------------
METRIC_CRS = "EPSG:26917"          # [STANDARD] NAD83 / UTM zone 17N, metres
AT_STATION_RADIUS_M = 150.0        # [DESIGN] a position within this distance of a station counts as at that station
HOME_GRID_M = 100.0                # [DESIGN] grid cell used to find each unit's most frequent position at dispatch
COUNTY_BOX_MARGIN_DEG = 0.1        # [DESIGN] incident coordinates up to ~10 km outside the county box still count as in range
MAX_PLAUSIBLE_DISTANCE_KM = 50.0   # [DESIGN] the county is ~60 km across; a unit farther than this from the incident is an error
MAX_PLAUSIBLE_SPEED_KMH = 130.0    # [DESIGN] straight-line distance / travel time above this cannot be driven

# --- Time ------------------------------------------------------------------------------------------
STUDY_PERIOD_START = pd.Timestamp("2024-10-01 00:00:00")  # [SOURCE] fiscal year 2025 starts 1 October 2024
STUDY_PERIOD_END = pd.Timestamp("2025-10-01 00:00:00")    # [SOURCE] fiscal year 2025 ends 30 September 2025
TIME_RANGE_MARGIN_BEFORE = pd.Timedelta(days=1)  # [DESIGN] a timestamp may sit at most this long before the year starts
TIME_RANGE_MARGIN_AFTER = pd.Timedelta(days=7)   # [DESIGN] clearing and closing may run this long past the year end
DST_SWITCHES_LOCAL = ["2024-11-03 02:00", "2025-03-09 02:00"]  # [STANDARD] America/New_York clock changes in FY2025
DST_MARGIN = pd.Timedelta(hours=1)               # [STANDARD] wall-clock intervals touching this window may be off by one hour

# --- Unit categories (framework Section 5.3) -------------------------------------------------------
# Prefixes named in Section 5.3 are [SOURCE]. The unnamed ones ("and others") are [DESIGN]: they were placed so that
# the unit and row counts of every category equal the counts printed in Section 5.3.
UNIT_CATEGORY_BY_PREFIX = {
    "E": "fire_suppression", "Q": "fire_suppression", "TW": "fire_suppression", "L": "fire_suppression",
    "TR": "fire_suppression",
    "R": "transport_ambulance", "RCC": "transport_ambulance", "RACT": "transport_ambulance", "AMB": "transport_ambulance",
    "SQ": "non_transport_medical", "NEURO": "non_transport_medical", "UT": "non_transport_medical",
    "MRU": "non_transport_medical", "QR": "non_transport_medical",
    "DC": "command", "BC": "command",
    "BR": "brush_and_tanker", "TK": "brush_and_tanker",
    "HR": "special_rescue", "HZ": "special_rescue", "UAS": "special_rescue", "CR": "special_rescue", "Mar": "special_rescue",
    "MAT": "community_health", "MIH": "community_health", "CRP": "community_health",
    "TL": "unknown", "SE": "unknown", "MSU": "unknown", "CHT": "unknown",
}
PREFIXES_NAMED_IN_FRAMEWORK = ["E", "Q", "TW", "L", "TR", "R", "RCC", "RACT", "AMB", "SQ", "DC", "BC", "BR", "TK",
                               "HR", "HZ", "MAT", "MIH", "CRP", "TL", "SE"]  # [SOURCE] prefixes printed in Section 5.3
CATEGORY_ORDER = ["fire_suppression", "transport_ambulance", "non_transport_medical", "command", "brush_and_tanker",
                  "special_rescue", "community_health", "unknown"]  # [SOURCE] order of Section 5.3
FIRE_SUPPRESSION_CATEGORY = "fire_suppression"  # [SOURCE] the all-purpose units of the Standards of Cover
UNKNOWN_CATEGORY = "unknown"       # [SOURCE] units of unrelated types grouped as unknown in Section 5.3

# --- Agency --------------------------------------------------------------------------------------
GFR_MAX_UNIT_NUMBER = 9            # [SOURCE] GFR stations are numbered 1-9 (earlier engine build rule)
NUMBER_RULE_PREFIXES = ["E", "Q", "TW", "L", "TR", "SQ", "DC", "HZ", "BR", "TK"]  # [DESIGN] fire-service prefixes where unit number <= 9 means GFR
TRANSPORT_AGENCY = "ACFR"          # [SOURCE] framework Section 4: ACFR runs all ambulance transport countywide
AIRPORT_CRASH_PREFIX = "CR"        # [DESIGN] CR6-1..3 sit at GFR Station 6 (airport); read as the airport crash trucks

# --- Response matrix (GFR Standards of Cover 2024, printed pages 139-145) -------------------------
FIRE_MATRIX_PDF_PAGES = [145, 146, 147, 148, 149]   # [SOURCE] PDF pages holding F51-F77 (printed pages 139-143)
MEDICAL_MATRIX_PDF_PAGES = [149, 150, 151]          # [SOURCE] PDF pages holding E01-E32, MCF, HCF (printed 143-145)
PDF_TO_PRINTED_PAGE_OFFSET = 6                      # [SOURCE] printed page = PDF page - 6 (pdf-145 is printed page 139)
ABBREVIATION_PDF_PAGE = 145                         # [SOURCE] abbreviation list on printed page 139
MATRIX_DATE = "01/10/2020"                          # [SOURCE] date printed on the matrix
E29_PLAN_ROWS = ["E29EXT", "E29M", "E29HAZ"]        # [SOURCE] E29 rows that list units by agreement plan, p144
TRANSFER_ROWS = ["MCF", "HCF"]                      # [SOURCE] interfacility transfer rows, p145
ROLE_ALIASES = {"Hazmat": "HZ2"}                    # [SOURCE] p139: "Hazmat or HZ2 = HazMat"
FIRE_MATRIX_ROLES = ["E", "APU", "ARL", "SQ", "SQ1", "TW1", "R", "RO", "NT", "DC", "BR", "HZ2", "DOF", "St6N"]  # [SOURCE] every role that appears in the fire part
MEDICAL_MATRIX_ROLES = ["E", "SQ", "R", "DC", "TW", "H"]  # [SOURCE] roles in the E29 plan rows of the medical part
NO_UNIT_REQUIREMENTS = {"N/A": None, "As requested": None, "No response": 0, "No changes": 0}  # [SOURCE] requirement texts without a unit list; None = count unknown, 0 = no units
# Rows printed indented under another row without a "with"/"Any" prefix (read from the page images).
INDENTED_ROWS_WITHOUT_PREFIX = ["Large, Military or Cargo aircraft", "Multiple Vehicle Pile-up"]  # [SOURCE] page images p139, p143
INDENT_PREFIXES = ("Above with", "With ", "with ", "Any ")  # [SOURCE] every other indented row starts with one of these
ST6N_TRUCKS = 2                    # [SOURCE] p139: "St6N = 2 Airport Crash Trucks from Station 6"
ROLES_NOT_IN_RECORDS = ["DOF"]     # [SOURCE] Division of Forestry is a state agency, absent from the county records
MEDICAL_LEVELS = ["Initial response", "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Omega"]  # [SOURCE] column heads, p143
MEDICAL_CELL_PATTERN = (r"\*\* NT-Hot, R-(?:Hot|Cold)|[A-E]\d+(?:/\d+)* \([^)]*\)|NT-Hot, R-(?:Hot|Cold)"
                        r"|NT-(?:Hot|Cold)|R-(?:Hot|Cold)|xx|EMD|Tech Response|Poison Control")  # [SOURCE] every cell form seen on p143-145
# Rows of the medical table whose printed cells do not map one-to-one onto the seven columns (read from the page images).
# Each entry gives, per column, the index of the printed cell (in reading order), "blank" for a printed empty cell,
# or None when the cell cannot be read unambiguously (left empty and listed).
MEDICAL_PRINTED_LAYOUT = {         # [SOURCE] page images p144-145, checked by eye
    "E25": ([0, 1, 2, None, None, 5, 6], "Printed cells do not line up with the columns: the B5 cell sits in the Charlie "
            "column and the Delta column holds two unlabeled cells, 'xx' and 'NT-Hot, R-Hot'. Charlie and Delta left empty."),
    "E29": ([0, 1, 2, "blank", None, 5, 6], "Charlie is printed blank; the Delta column holds two unlabeled cells, 'xx' "
            "and 'NT-Hot, R-Hot'. Delta left empty."),
    "E30": ([0, 1, 2, "blank", 3, 4, 5], "As printed: Charlie blank, Delta 'xx', Echo 'NT-Hot, R-Hot'. Unusual (the only "
            "row with a hot response under Echo and none under Delta); confirm with GFR."),
    "E31": ([0, 1, 2, 2, 3, 4, 5], "One merged 'xx' cell spans Bravo and Charlie."),
    "E32": ([0, 1, 2, None, 3, 4, 5], "The B2 cell is printed in the Charlie column; Charlie has no cell of its own and is "
            "left empty. As printed, Delta is 'xx' and Echo carries 'NT-Hot, R-Cold'."),
}

# --- Matrix roles of each unit (abbreviations from printed page 139) ------------------------------
DOC = "document p139"
ROLES_BY_PREFIX = {                # [SOURCE] where the evidence says "document"; [DESIGN] where it says "inferred"
    "E": [("E", f"{DOC}: E = Engine Company"), ("APU", f"{DOC}: APU = Engine, Quint, Truck or Tower"),
          ("NT", "inferred: a non-transport unit (NT = Non-transport, key on p145)")],
    "Q": [("APU", f"{DOC}: APU includes Quint"), ("ARL", f"{DOC}: ARL = Quint, Tower, Truck"),
          ("NT", "inferred: a non-transport unit")],
    "TW": [("APU", f"{DOC}: APU includes Tower"), ("ARL", f"{DOC}: ARL includes Tower"),
           ("NT", "inferred: a non-transport unit")],
    "TR": [("APU", f"{DOC}: APU includes Truck"), ("ARL", f"{DOC}: ARL includes Truck"),
           ("NT", "inferred: a non-transport unit")],
    "L": [("APU", "inferred: L is not in the document; L9 replaces Q9 at Station 9, read as a ladder truck"),
          ("ARL", "inferred: read as a ladder truck"), ("NT", "inferred: a non-transport unit")],
    "SQ": [("SQ", f"{DOC}: 1SQ = Squad or Heavy Rescue Company"), ("NT", "inferred: a non-transport unit")],
    "R": [("R", f"{DOC}: R = Rescue or Critical Care Transport Company"), ("RO", f"{DOC}: RO = Rescue Transport Company")],
    "RCC": [("R", f"{DOC}: R includes Critical Care Transport; RCC read as rescue critical care (inferred from the "
                  "prefix); not given RO, which names a Rescue Transport Company")],
    "RACT": [("R", "inferred: transport ambulance (framework category); prefix not in the document"),
             ("RO", "inferred: transport ambulance")],
    "AMB": [("R", "inferred: transport ambulance (framework category); prefix not in the document"),
            ("RO", "inferred: transport ambulance")],
    "DC": [("DC", f"{DOC}: DC = District Chief")],
    "BC": [("DC", "inferred: BC read as battalion chief, the county counterpart of a district chief; not in the document")],
    "BR": [("BR", "inferred: BR is used on the matrix (F67) but not defined on p139; read as brush unit")],
    "CR": [("ARFF", "inferred: CR6-x units sit at Station 6 (airport) and answer F51; read as the airport crash trucks "
                    "of ARFF / St6N on p139")],
    "HR": [("SQ", "inferred: HR read as heavy rescue (framework category), which p139 counts as 1SQ; but HR23 answers "
                  "mostly medical calls and records a scene departure in 67% of rows, like a transport rescue")],
}
ROLES_BY_UNIT = {                  # [SOURCE] named units on page 139
    "TW1": [("TW1", f"{DOC}: TW1 = Tower 1 - Technical Rescue Team")],
    "SQ1": [("SQ1", f"{DOC}: SQ1 = Squad 1 - Technical Rescue Team")],
    "HZ2": [("HZ2", f"{DOC}: Hazmat or HZ2 = HazMat")],
}
NO_ROLE_EVIDENCE = "inferred: not on the matrix (prefix not in the document)"  # [DESIGN]

# --- Same-vehicle flag ---------------------------------------------------------------------------
MAX_SHARED_DAY_SHARE = 0.10        # [DESIGN] two ids at one home sharing at most this share of the smaller id's active days look like one vehicle

# --- Recorded against matrix ----------------------------------------------------------------------
MIN_INCIDENTS_PER_PROTOCOL = 20    # [DESIGN] fire protocols with fewer incidents are not compared
TOP_COMBINATIONS = 5               # [DESIGN] most frequent role combinations listed per protocol and jurisdiction
SUB_TYPE_LABEL_CHARS = 30          # [DESIGN] sub-type names are cut to this length in the problem-text cross-table
GFR_JURISDICTION = "GFR"           # [SOURCE] value of the Jurisdiction column for the city

# --- County response matrix ------------------------------------------------------------------------
INFERENCE_PERIOD = (pd.Timestamp("2024-10-01"), pd.Timestamp("2025-04-01"))  # [DESIGN] October 2024 to March 2025: requirements are read here
CHECK_PERIOD = (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-10-01"))      # [DESIGN] April to September 2025: requirements are checked here
MIN_INCIDENTS_FOR_INFERENCE = 20   # [DESIGN] a problem text needs this many incidents in a scope and period to get an inferred requirement
MIN_SPLIT_SHARE = 0.90             # [DESIGN] the suppression slots of a requirement read from the records carry vehicle types only when the most frequent (engines, aerials) split covers this share of the incidents with the typical suppression total; otherwise every suppression slot is all-purpose
MIN_GFR_INCIDENTS_FOR_MAPPING = 20 # [DESIGN] fire and rescue problem texts with this many GFR incidents (all months) get a proposed sub-type
COUNTY_CITY = "COUNTY"             # [SOURCE] city value of unincorporated Alachua County
SCOPES = ["GFR", "outside GFR", "outside GFR, city COUNTY"]  # [DESIGN] outside GFR = unincorporated county plus the municipalities; the last scope keeps the unincorporated part only
UNIT_CLASSES = ["engines", "aerials", "squads", "rescues", "chiefs", "tankers", "brush", "hazmat",
                "other_special_rescue", "other"]  # [DESIGN] classes in which requirements are counted
UNIT_CLASS_BY_PREFIX = {           # [DESIGN] prefixes not listed fall in "other"; HR23 stays with special rescue as in Section 5.3
    "E": "engines", "Q": "aerials", "TW": "aerials", "L": "aerials", "TR": "aerials", "SQ": "squads",
    "R": "rescues", "RCC": "rescues", "RACT": "rescues", "AMB": "rescues", "DC": "chiefs", "BC": "chiefs",
    "TK": "tankers", "BR": "brush", "HZ": "hazmat", "HR": "other_special_rescue", "UAS": "other_special_rescue",
    "CR": "other_special_rescue", "Mar": "other_special_rescue",
}
OTHER_CLASS = "other"              # [DESIGN]
CLASS_WORDS = {  # [DESIGN] singular and plural words for each class
               "engines": ("engine", "engines"), "aerials": ("aerial unit", "aerial units"), "squads": ("squad", "squads"),
               "rescues": ("rescue", "rescues"), "chiefs": ("chief", "chiefs"), "tankers": ("tanker", "tankers"),
               "brush": ("brush unit", "brush units"), "hazmat": ("hazmat unit", "hazmat units"),
               "other_special_rescue": ("other special-rescue unit", "other special-rescue units"),
               "other": ("other unit", "other units"), "all_purpose": ("all-purpose unit", "all-purpose units")}
CLASSES_COMPARED_WITH_PRINTED = ["suppression_total", "aerials", "squads", "rescues", "chiefs", "hazmat", "brush"]  # [DESIGN] aerials compared as "at least", the rest as "equal"
SOURCE_DOCUMENT = "document: ACFR audit 2023, printed p. 139, Figure 66"            # [SOURCE]
SOURCE_INFERRED = "inferred from records outside GFR, October 2024 to March 2025"   # [DESIGN]
SOURCE_ASSUMED = "assumed: GFR row with the squad removed and aerial units replaced by all-purpose units"  # [DESIGN]
SOURCE_PRINTED_GFR = "printed GFR matrix (Standards of Cover 2024, p. 139-143)"   # [SOURCE]
# ACFR Operational Performance Audit, Mauldin & Jenkins, November 2023, printed page 139 (PDF page 140), Figure 66,
# "ACFR maintains three response plans" (structure fires). Transcribed from the page image.
AUDIT_RESPONSE_PLANS = [           # [SOURCE]
    {"area": "Gainesville Area", "plan_text": "2 engines, 1 truck, 1 squad (GFR), 1 District Chief, 1 rescue",
     "personnel": "14 to 15", "counts": {"engines": 2, "aerials": 1, "squads": 1, "chiefs": 1, "rescues": 1},
     "conditional_units": ""},
    {"area": "Hydrant Area", "plan_text": "2 engines, 1 District Chief, 1 rescue, 1 truck (if available)",
     "personnel": "9 to 13", "counts": {"engines": 2, "aerials": 1, "chiefs": 1, "rescues": 1},
     "conditional_units": "aerials"},
    {"area": "Non-Hydrant Area", "plan_text": "2 engines, 2 tankers, 1 District Chief, 1 rescue, 1 truck (if available)",
     "personnel": "7 to 15", "counts": {"engines": 2, "tankers": 2, "chiefs": 1, "rescues": 1, "aerials": 1},
     "conditional_units": "aerials"},
]
AUDIT_NOTE = ("Audit footnote: GFR staffs trucks (aerials) with four and ACFR staffs its quint with three. Same page: "
              "the non-hydrant plan does not factor that an engine and a tanker sent from the same station are cross-staffed.")  # [SOURCE]
AUDIT_STRUCTURE_FIRE_TEXTS = [     # [DESIGN] problem texts treated as the structure fires of the audit plans (contained, odor and small non-dwelling texts left out)
    "F69 Resd Struc Fire", "F69 Resd Struc Fire/PI", "F69 Multi Res", "F69 Multi Res/PI", "F69 Com-Lg Struc",
    "F69 Com-Lg Struc/PI", "F69 Com-Lg Struc/HZ", "F69 High Life Haz", "F69 High Life Haz/PI", "F69 - Structure Fire",
    "F69 Lg Non-Dwelling",
]
# Proposed reading of every fire and rescue problem text with at least 20 GFR incidents (all months), for review:
# (printed protocol, printed sub-type, basis, reading of the text). Basis "text": the words name the sub-type;
# "units sent": only the units identify it; "none": no printed row. The build adds the units actually sent to the note.
PROBLEM_TEXT_MAPPING = {           # [DESIGN]
    "F52 Com Alarm": ("F52", "Commercial, High-Rise, Apartments", "text", "'Com Alarm' = commercial alarm."),
    "F52 High Life Hazard": ("F52", "High-life Hazard", "text", "The text names the row."),
    "F52 Sm Structure": ("F52", "Residential (single-family)", "text", "'Sm Structure' read as a small (single-family) "
                         "structure; 'Mobile home, non-dwelling, unknown' has the same requirement (1APU)."),
    "F52 Carbon Monox/Expl Gas": ("F52", "Carbon Monoxide Alarm", "text", "The text names a CO alarm; 'Expl Gas' could "
                                  "also call for the 'Industrial Gas Alarm' modifier (Add Hazmat)."),
    "F52 Carbon Monoxide": ("F52", "Carbon Monoxide Alarm", "text", "The text names the row."),
    "F53 Welfare Check": ("", "", "none", "No printed row names a welfare check. These calls go to community-health "
                          "units (MAT, MIH), which the 2020 matrix does not list; the nearest row, 'Citizen Assist, "
                          "Service Call, Animal Rescue' (1APU), is not what is sent."),
    "F53 - Citizen Assist": ("F53", "Citizen Assist, Service Call, Animal Rescue", "text", "The text names the row."),
    "F53 Citizen Assist": ("F53", "Citizen Assist, Service Call, Animal Rescue", "text", "The text names the row."),
    "F53 Salvage": ("F53", "Water Salvage", "text", "'Salvage' read as water salvage, the only salvage row."),
    "F53 Locked in Vehicle": ("F53", "Locked in vehicle", "text", "The text names the row."),
    "F55 Electrical Hazard": ("F55", "Electrical Hazard", "text", "The text names the row (not its '(unknown)' variant)."),
    "F56 Elevator Malfunction/Alm": ("F56", "Elevator Malfunction, Unknown situation", "text",
                                     "The text names an elevator malfunction or alarm."),
    "F56 - Elevator-Escalator Rescu": ("F56", "Elevator Malfunction, Unknown situation", "units sent",
                                       "The text is only the card name; the units sent decide between the malfunction "
                                       "row (1ARL) and the entrapment row (1APU + TW1 + SQ1 + 1R + 1DC)."),
    "F60 Outside Res Gas Line": ("F60", "Outside residential line", "text", "The text names the row."),
    "F60 Indoor Leak-Odor AA": ("F60", "Indoor leak or odor", "text", "The text names the row."),
    "F60 Outside Tank Leak-Odor": ("F60", "Outside commercial line, tank > 5 gallons", "units sent",
                                   "The text names an outside tank but not its size; HZ2 sent means the '> 5 gallons' "
                                   "row (1APU + HZ2), none means '< 5 gallons' (1APU)."),
    "F66 Odor Indoors": ("F66", "Odor Indoors", "text", "The text names the row."),
    "F67 Sm Outside": ("F67", "Small Outside Fire, Transformer Fire, Fire Out", "text", "The text names a small outside fire."),
    "F67 - Outside Fire": ("F67", "Small Outside Fire, Transformer Fire, Fire Out", "units sent",
                           "The text is only the card name; one suppression unit fits the 1APU rows ('Small Outside "
                           "Fire, ...', 'Small Brush Fire'), which share the requirement."),
    "F68 Smoke Investigation": ("F68", "Smoke Investigation", "text", "The text names the row."),
    "F69 Odor of Smoke Indoors AA": ("F69", "Any F69 - Odor only", "text", "Odor of smoke without a fire = 'Odor only'."),
    "F69 Multi Res": ("F69", "High Rise, Commercial, Industrial, Apartments", "text",
                      "'Multi Res' = multi-family residential, i.e. apartments."),
    "F69 Resd Struc Fire": ("F69", "Residential (single-family), Chimney", "text", "'Resd Struc Fire' = residential structure fire."),
    "F69 Com-Lg Struc": ("F69", "High Rise, Commercial, Industrial, Apartments", "text",
                         "'Com-Lg Struc' = commercial or large structure, read as commercial; the alternative "
                         "'Large Non-dwelling' asks 1E + 1APU + 1ARL + 1DC."),
    "F69 Appliance -- AA": ("F69", "Appliance Fire (contained)", "text", "The text names the row."),
    # Structure fires with fewer GFR incidents, linked to the printed rows that the line-1 requirement of "all units in place" uses
    "F69 Resd Struc Fire/PI": ("F69", "Residential (single-family), Chimney", "text",
                               "'Resd Struc Fire' = residential structure fire; the /PI marker names the printed modifier "
                               "'Any F69 - Trapped, On Fire or PI' (Add 1RO)."),
    "F69 Multi Res/PI": ("F69", "High Rise, Commercial, Industrial, Apartments", "text",
                         "'Multi Res' = apartments; the /PI marker names the printed modifier 'Any F69 - Trapped, On Fire or PI' (Add 1RO)."),
    "F69 Com-Lg Struc/PI": ("F69", "High Rise, Commercial, Industrial, Apartments", "text",
                            "'Com-Lg Struc' read as commercial; the /PI marker names the printed modifier "
                            "'Any F69 - Trapped, On Fire or PI' (Add 1RO)."),
    "F69 Com-Lg Struc/HZ": ("F69", "High Rise, Commercial, Industrial, Apartments", "text",
                            "'Com-Lg Struc' read as commercial; the printed F69 rows have no hazmat modifier, so /HZ adds nothing."),
    "F69 High Life Haz": ("F69", "High Life Hazard", "text", "The text names the row."),
    "F69 High Life Haz/PI": ("F69", "High Life Hazard", "text",
                             "The text names the row; the /PI marker names the printed modifier 'Any F69 - Trapped, On Fire or PI' (Add 1RO)."),
    "F69 - Structure Fire": ("F69", "Unknown building / structure", "text", "The text is only the card name: unknown building."),
    "F69 Lg Non-Dwelling": ("F69", "Large Non-dwelling", "text", "The text names the row."),
    "F71 Veh": ("F71", "Vehicle Fire", "text", "The text names the generic vehicle-fire row."),
    "F77 - MVA": ("", "", "none", "The text is only the card name, and one engine plus one rescue fits several "
                  "1NT + 1RO rows (High Mechanism; MVC involving Commercial Vehicle; MVC with injuries - with Fire); "
                  "no single row is identified."),
    "F77-02 MVA/PI": ("F77", "MVC with injuries", "text", "'PI' = personal injury."),
    "F77-26 Ped-Bike": ("F77", "High Mechanism, Ejection, vs pedestrian/bike/MC", "text", "'Ped-Bike' = vs pedestrian or bike."),
    "F77-01 MVA-Fire Unit Needed": ("F77", "MVC with Fuel/Fluid leak, no injuries", "units sent",
                                    "The text names no sub-type; one suppression unit and no rescue fit the 1APU rows "
                                    "('MVC with injuries', 'MVC with Fuel/Fluid leak, no injuries', 'MVC without "
                                    "injuries ... with Fire'); the no-injury row is picked because no rescue is sent."),
    "F77-14 High Mech": ("F77", "High Mechanism, Ejection, vs pedestrian/bike/MC", "text", "'High Mech' = high mechanism."),
    "F77-08 MVA/Ent": ("F77", "Extrication, Vehicle vs Building, Unstable vehicle", "text", "'Ent' = entrapment, i.e. extrication."),
    "F82 Small Brush": ("F67", "Small Brush Fire", "text", "F82 is not in the 2020 matrix; the text names a small brush "
                        "fire, printed under F67 as 'Small Brush Fire'."),
}

MISS_REASONS = {                   # [DESIGN] likely reason for each GFR text whose inferred requirement misses its printed row (judgment, for review)
    "F71 Veh": "GFR typically sends an engine and an aerial unit to a vehicle fire, two suppression units where the 2020 "
               "row asks 1APU; the CAD plan for vehicle fires has likely changed since 2020.",
    "F77-02 MVA/PI": "The printed fire row lists fire units only; the rescue comes from the medical side (injury calls get "
                     "a transport rescue, as in the medical matrix for E29), so the fire row does not count it.",
    "F82 Small Brush": "F82 is newer than the 2020 matrix; its FY2025 plan sends two engines, where the printed F67 "
                       "'Small Brush Fire' row asks 1APU.",
}

# --- Column checks -------------------------------------------------------------------------------
MAX_DETERMINANT_DISTINCT_SHARE = 0.5  # [DESIGN] a column with more distinct values than this share of its rows is near-unique and is not tested as a determinant

VERBOSE = True                     # [DESIGN] print intermediate tables and counts


# =============================================================================================
# Small helpers
# =============================================================================================
def show_table(name: str, table: pd.DataFrame, verbose: bool = VERBOSE) -> None:
    """Print a table's name, shape and first five rows.

    Used after every step so the reader sees what each function produced.

    Input:  name, a label; table, any DataFrame.
    Output: None (prints).

    Example:
        >>> show_table("demo", pd.DataFrame({"unit_id": ["E3", "R30"]}))   # prints "--- demo (2, 1)" and two rows
    """
    if verbose:
        print(f"--- {name} {table.shape}")
        print(table.head(5).to_string(), "\n")


def parse_local_time(column: pd.Series) -> pd.Series:
    """Parse source timestamps that carry a +00:00 label but hold Gainesville wall-clock time.

    The county file labels every time as UTC, yet the first and last records of the year fall at 00:06 on
    1 October and 23:53 on 30 September, so the clock is local. The label is dropped and the clock kept.

    Input:  Series of text, ISO 8601 with offset, e.g. "2024-10-01T00:18:45+00:00"; missing allowed.
    Output: Series of datetime64 without time zone, local wall clock, e.g. 2024-10-01 00:18:45; NaT where missing.

    Example:
        >>> parse_local_time(pd.Series(["2024-10-01T00:18:45+00:00", None])).tolist()
        [Timestamp('2024-10-01 00:18:45'), NaT]
    """
    return pd.to_datetime(column, format="ISO8601", utc=True, errors="coerce").dt.tz_localize(None)


def to_metric_points(lon: pd.Series, lat: pd.Series) -> gpd.GeoSeries:
    """Turn longitude and latitude columns into projected points in metres.

    Used for distances (unit to incident, unit to station) and for the 100 m home grid.

    Input:  lon, lat: Series of float, decimal degrees (WGS84), e.g. -82.3247, 29.6475; missing gives an empty point.
    Output: GeoSeries of points in NAD83 / UTM 17N metres, same index.

    Example:
        >>> to_metric_points(pd.Series([-82.32]), pd.Series([29.65])).x.round().tolist()   # [372240.0]
    """
    return gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326", index=lon.index).to_crs(METRIC_CRS)


def unit_prefix(unit_id: pd.Series) -> pd.Series:
    """Leading letters of each unit id: the unit type.

    Input:  Series of text unit ids, e.g. "E3", "CR6-1", "Mar-42".
    Output: Series of text, e.g. "E", "CR", "Mar".

    Example:
        >>> unit_prefix(pd.Series(["E3", "CR6-1", "Mar-42"])).tolist()      # ['E', 'CR', 'Mar']
    """
    return unit_id.str.extract(UNIT_PREFIX_PATTERN, expand=False).astype("string")


def unit_number(unit_id: pd.Series) -> pd.Series:
    """First run of digits in each unit id.

    Input:  Series of text unit ids, e.g. "E3", "CR6-1", "SQ296".
    Output: Series of Int64, e.g. 3, 6, 296.

    Example:
        >>> unit_number(pd.Series(["E3", "CR6-1", "SQ296"])).tolist()       # [3, 6, 296]
    """
    return unit_id.str.extract(UNIT_NUMBER_PATTERN, expand=False).astype("Int64")


# =============================================================================================
# Raw records
# =============================================================================================
def read_raw_unit_responses(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the county FY2025 unit responses and confirm the expected row, unit and prefix counts.

    The first step of the build; every other table starts from this one.

    Input:  none (reads the raw parquet).
    Output: DataFrame, 105,484 rows x 24 columns, one row per unit sent to an incident, columns as published
            (Incident_Number "100124-0008", Unit "R81", Problem "E17 - FALLS/BACK INJ (TRAUMA)", Time_Assigned
            "2024-10-01T00:18:45+00:00", Latitude_At_Assign_Time 29589052, GIS_LAT 29.600545, ...).

    Example:
        >>> raw = read_raw_unit_responses(verbose=False)
        >>> raw.shape, raw["Unit"].nunique()                       # ((105484, 24), 141)
    """
    raw = pd.read_parquet(RAW_RESPONSES_PARQUET)
    show_table("raw unit responses", raw, verbose)
    prefixes = unit_prefix(raw["Unit"])
    if verbose:
        print(f"rows {len(raw):,} (expected {EXPECTED_RAW_ROWS:,}) | units {raw['Unit'].nunique()} "
              f"(expected {EXPECTED_UNIT_COUNT}) | prefixes {prefixes.nunique()} (expected {EXPECTED_PREFIX_COUNT})")
        print("rows per prefix:", prefixes.value_counts().to_dict(), "\n")
    assert len(raw) == EXPECTED_RAW_ROWS, "raw row count differs from the framework"
    assert raw["Unit"].nunique() == EXPECTED_UNIT_COUNT, "unit count differs from the framework"
    assert prefixes.nunique() == EXPECTED_PREFIX_COUNT, "prefix count differs from the framework"
    assert not raw.duplicated(["Incident_Number", "Unit"]).any(), "a unit appears twice in one incident"
    return raw


# =============================================================================================
# Call codes and priority
# =============================================================================================
def normalize_code_text(text: pd.Series) -> pd.Series:
    """Uppercase, trim, drop a trailing slash and squeeze spaces, so CAD text and Appendix E codes compare equal.

    Input:  Series of text, e.g. "F52 Com Alarm/ ", "e06d".
    Output: Series of text, e.g. "F52 COM ALARM", "E06D".

    Example:
        >>> normalize_code_text(pd.Series(["F52 Com Alarm/ ", "e06d"])).tolist()     # ['F52 COM ALARM', 'E06D']
    """
    return (text.astype("string").str.upper().str.strip().str.rstrip("/").str.strip()
            .str.replace(r"\s+", " ", regex=True))


def build_call_code_table(verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per call code of Appendix E, with the priority label the build merges into unit_responses.

    The priority is the first level word of the Appendix E risk level, so "High/Special" becomes High and
    "High EMS D" becomes High (the determinant letter keeps the finer detail). This is the rule of the earlier
    engine build.

    Input:  none (reads the Appendix E crosswalk).
    Output: DataFrame, 642 rows: code (text as printed, e.g. "F69 Resd Struc Fire/" or "E10D"), description,
            risk_category ("Fire Risk Moderate"), risk_type ("Fire"), risk_level ("Moderate"),
            priority (Low / Moderate / High / Special, missing when the level has no level word), printed_page (int).

    Example:
        >>> call_codes = build_call_code_table(verbose=False)
        >>> call_codes.loc[call_codes["code"] == "E10D", "priority"].item()     # 'High'
    """
    crosswalk = pd.read_csv(CALL_CODES_CSV, dtype={"code": "string"})
    show_table("Appendix E crosswalk (input)", crosswalk, verbose)
    level_word = crosswalk["risk_level"].astype("string").str.lower().str.extract(
        r"(moderate|mod|low|high|special)", expand=False)
    call_codes = pd.DataFrame({
        "code": crosswalk["code"].astype("string"),
        "description": crosswalk["description"].astype("string"),
        "risk_category": crosswalk["risk_category"].astype("string"),
        "risk_type": crosswalk["risk_type"].astype("string"),
        "risk_level": crosswalk["risk_level"].astype("string"),
        "priority": level_word.map(PRIORITY_WORDS).astype("string"),
        "printed_page": crosswalk["printed_page"].astype("Int64"),
    })
    assert normalize_code_text(call_codes["code"]).is_unique, "normalized call codes must be unique"
    if verbose:
        print("priority from risk level:")
        print(pd.crosstab(call_codes["risk_level"].fillna("(blank)"), call_codes["priority"].fillna("(none)")), "\n")
    show_table("call codes", call_codes, verbose)
    return call_codes


def split_problem_code(problem: pd.Series) -> pd.DataFrame:
    """Split the CAD problem text into protocol (card number), determinant level letter and full determinant code.

    Input:  Series of text problems, e.g. "E17A4 - FALLS - LIFT ASSIST", "F52 Com Alarm/", "HCF TRANSFER".
    Output: DataFrame, same index, columns protocol ("E17"), determinant_level ("A"), determinant_code ("E17A4");
            missing when the text does not start with a card number.

    Example:
        >>> split_problem_code(pd.Series(["E17A4 - FALLS - LIFT ASSIST", "F52 Com Alarm/", "HCF TRANSFER"])).values.tolist()
        [['E17', 'A', 'E17A4'], ['F52', <NA>, 'F52'], [<NA>, <NA>, <NA>]]
    """
    parts = problem.str.extract(PROBLEM_CODE_PATTERN)
    determinant_code = parts["protocol"] + parts["determinant_level"].fillna("") + parts["determinant_tail"].fillna("")
    return pd.DataFrame({"protocol": parts["protocol"].astype("string"),
                         "determinant_level": parts["determinant_level"].astype("string"),
                         "determinant_code": determinant_code.astype("string")})


def match_priority(problem: pd.Series, call_codes: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Find each problem's Appendix E entry and return its priority.

    Candidates are tried in the order of the earlier engine build: the text before " - ", the full text, the
    determinant code, protocol + level letter, the protocol alone. The first candidate found in Appendix E wins.

    Input:  problem, Series of CAD problem text (e.g. "E10D - CHEST PAIN DELTA"); call_codes from build_call_code_table.
    Output: DataFrame, same index: matched_code (normalized Appendix E code, e.g. "E10D", missing when none matched),
            priority (Low / Moderate / High / Special or missing).

    Example:
        >>> match_priority(pd.Series(["E10D - CHEST PAIN DELTA"]), call_codes, verbose=False).values.tolist()
        [['E10D', 'High']]
    """
    lookup = call_codes.assign(code_key=normalize_code_text(call_codes["code"])).set_index("code_key")
    codes = split_problem_code(problem)
    candidates = [normalize_code_text(problem.str.split(" - ").str[0]), normalize_code_text(problem),
                  codes["determinant_code"], codes["protocol"] + codes["determinant_level"].fillna(""), codes["protocol"]]
    matched_code = pd.Series(pd.NA, index=problem.index, dtype="string")
    for candidate in candidates:
        found = matched_code.isna() & candidate.isin(lookup.index)
        matched_code[found] = candidate[found]
    priority = matched_code.map(lookup["priority"]).astype("string")
    if verbose:
        print(f"Appendix E match: {matched_code.notna().mean():.1%} of rows; with a priority: {priority.notna().mean():.1%}")
        print("unmatched problems (top 10):", problem[matched_code.isna()].value_counts().head(10).to_dict(), "\n")
    return pd.DataFrame({"matched_code": matched_code, "priority": priority})


# =============================================================================================
# Unit responses
# =============================================================================================
def build_unit_response_table(raw: pd.DataFrame, call_codes: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per unit sent to one incident, all unit types, with recorded facts only.

    Cleaning follows the earlier engine build: timestamps keep the local wall clock; unit positions are
    divided by 1e6 and given a minus sign on the longitude; a recorded 0 position becomes missing; the protocol is
    the card number at the start of the problem text; the priority comes from Appendix E. Nothing is dropped and no
    value is changed beyond this: rows that fail range checks are counted in the column checks.
    Left out on purpose: durations and units per incident (computable), a cancelled flag (it would be
    arrived_at missing, so computable), the integer Latitude/Longitude columns (exact copies of GIS_LAT/GIS_LONG).

    Input:  raw, the 105,484 x 24 table from read_raw_unit_responses; call_codes from build_call_code_table.
    Output: DataFrame, 105,484 rows x 24 columns. Key: (incident_id, unit_id). Columns and examples:
            unit_id "R81"; incident_id "100124-0008"; call_received_at 2024-10-01 00:18:27 (local);
            incident_lon -82.43169, incident_lat 29.600545 (degrees); protocol "E17"; priority "Moderate";
            problem "E17 - FALLS/BACK INJ (TRAUMA)"; jurisdiction "ACFR"; map_area "ACH601"; city "COUNTY";
            zip_code 32608; incident_created_at; incident_closed_at; dispatched_at; enroute_at; staged_at;
            arrived_at; departed_scene_at; arrived_destination_at; cleared_at (all local datetimes);
            unit_lon_at_dispatch -82.436345, unit_lat_at_dispatch 29.589052 (degrees); source_object_id 1.

    Example:
        >>> unit_responses = build_unit_response_table(raw, call_codes, verbose=False)
        >>> unit_responses.loc[0, ["unit_id", "incident_id", "protocol"]].tolist()     # ['R81', '100124-0008', 'E17']
    """
    times = {name: parse_local_time(raw[source]) for name, source in [
        ("call_received_at", "Time_FirstCallTakingKeystroke"), ("incident_created_at", "Response_Date"),
        ("incident_closed_at", "Time_CallClosed"), ("dispatched_at", "Time_Assigned"), ("enroute_at", "Time_Enroute"),
        ("staged_at", "Time_Staged"), ("arrived_at", "Time_Arrived_At_Scene"), ("departed_scene_at", "Time_Depart_Scene"),
        ("arrived_destination_at", "Time_Arrive_Destination"), ("cleared_at", "Time_Call_Cleared")]}
    codes = split_problem_code(raw["Problem"])
    priority = match_priority(raw["Problem"], call_codes, verbose)["priority"]

    no_incident_position = raw["GIS_LAT"].eq(MISSING_COORDINATE_VALUE) | raw["GIS_LONG"].eq(MISSING_COORDINATE_VALUE)
    no_unit_position = (raw["Latitude_At_Assign_Time"].eq(MISSING_COORDINATE_VALUE)
                        | raw["Longitude_At_Assign_Time"].eq(MISSING_COORDINATE_VALUE))
    unit_responses = pd.DataFrame({
        "unit_id": raw["Unit"].astype("string"),
        "incident_id": raw["Incident_Number"].astype("string"),
        "call_received_at": times["call_received_at"],
        "incident_lon": raw["GIS_LONG"].mask(no_incident_position),
        "incident_lat": raw["GIS_LAT"].mask(no_incident_position),
        "protocol": codes["protocol"],
        "priority": priority,
        "problem": raw["Problem"].astype("string"),
        "jurisdiction": raw["Jurisdiction"].astype("string"),
        "map_area": raw["Map_Area"].astype("string"),
        "city": raw["City"].astype("string"),
        "zip_code": raw["Zip_Code"].astype("Int64"),
        "incident_created_at": times["incident_created_at"],
        "incident_closed_at": times["incident_closed_at"],
        "dispatched_at": times["dispatched_at"],
        "enroute_at": times["enroute_at"],
        "staged_at": times["staged_at"],
        "arrived_at": times["arrived_at"],
        "departed_scene_at": times["departed_scene_at"],
        "arrived_destination_at": times["arrived_destination_at"],
        "cleared_at": times["cleared_at"],
        "unit_lon_at_dispatch": (-raw["Longitude_At_Assign_Time"].abs() / COORDINATE_SCALE).mask(no_unit_position),
        "unit_lat_at_dispatch": (raw["Latitude_At_Assign_Time"] / COORDINATE_SCALE).mask(no_unit_position),
        "source_object_id": raw["OBJECTID"].astype("Int64"),
    })
    if verbose:
        integer_copy = ((raw["Latitude"] / COORDINATE_SCALE - raw["GIS_LAT"]).abs().lt(COORDINATE_TOLERANCE_DEG)
                        & (-raw["Longitude"] / COORDINATE_SCALE - raw["GIS_LONG"]).abs().lt(COORDINATE_TOLERANCE_DEG))
        print(f"integer Latitude/Longitude equal GIS_LAT/GIS_LONG in {integer_copy.mean():.1%} of rows (left out)")
        print(f"incident position missing: {no_incident_position.sum()} rows | unit position missing: {no_unit_position.sum()} rows")
        print(f"incidents {unit_responses['incident_id'].nunique():,} | units {unit_responses['unit_id'].nunique()}\n")
    show_table("unit responses", unit_responses, verbose)
    return unit_responses


def compare_with_engine_table(unit_responses: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Compare the engine and quint rows of unit_responses with the earlier engine table, column by column.

    Used to show that the new build reproduces the earlier cleaning exactly for the units both tables cover.

    Input:  unit_responses from build_unit_response_table.
    Output: DataFrame, one row per compared column: column (name in unit_responses), earlier_column (name in the
            engine table), rows_matched (keys found in both), rows_missing_in_new, rows_missing_in_earlier,
            rows_differing (both present, values differ; missing on both sides counts as equal),
            example_differences (up to five "incident/unit: new | earlier" strings).

    Example:
        >>> comparison = compare_with_engine_table(unit_responses, verbose=False)
        >>> comparison["rows_differing"].sum()                      # 0 when the cleaning is identical
    """
    earlier = pd.read_parquet(EXISTING_ENGINE_DIR / "engine_dispatches.parquet")
    show_table("earlier engine table (input)", earlier, verbose)
    new_rows = unit_responses[unit_prefix(unit_responses["unit_id"]).isin(["E", "Q"])].copy()
    new_rows["staged_recorded"] = new_rows["staged_at"].notna()   # the earlier table stored only a staged flag
    keys = ["incident_id", "unit_id"]
    merged = new_rows.merge(earlier.rename(columns={"engine_id": "unit_id"}), on=keys, how="outer",
                            suffixes=("", "_earlier"), indicator=True)
    pairs = [("call_received_at", "call_received_at"), ("incident_lon", "incident_lon"), ("incident_lat", "incident_lat"),
             ("protocol", "protocol"), ("priority", "priority"), ("problem", "problem"), ("jurisdiction", "jurisdiction"),
             ("dispatched_at", "dispatched_at"), ("enroute_at", "enroute_at"), ("arrived_at", "arrived_at"),
             ("cleared_at", "cleared_at"), ("unit_lon_at_dispatch", "engine_lon_at_dispatch"),
             ("unit_lat_at_dispatch", "engine_lat_at_dispatch"), ("staged_recorded", "staged")]
    both = merged[merged["_merge"] == "both"]
    rows = []
    for new_column, earlier_column in pairs:
        right = both[earlier_column + "_earlier"] if earlier_column + "_earlier" in both else both[earlier_column]
        left = both[new_column]
        if pd.api.types.is_float_dtype(left):
            equal = np.isclose(left.astype(float), right.astype(float), rtol=0, atol=COORDINATE_TOLERANCE_DEG, equal_nan=True)
        else:
            equal = (left.astype("string").fillna("<NA>") == right.astype("string").fillna("<NA>")).to_numpy()
        differing = both[~equal]
        examples = [f"{row.incident_id}/{row.unit_id}: {row[new_column]} | {right.loc[index]}"
                    for index, row in differing.head(5).iterrows()]
        rows.append({"column": new_column, "earlier_column": earlier_column, "rows_matched": len(both),
                     "rows_missing_in_new": int((merged["_merge"] == "right_only").sum()),
                     "rows_missing_in_earlier": int((merged["_merge"] == "left_only").sum()),
                     "rows_differing": int((~equal).sum()), "example_differences": "; ".join(examples)})
    comparison = pd.DataFrame(rows)
    if verbose:
        print(f"earlier rows {len(earlier):,} (expected {EXPECTED_ENGINE_ROWS:,}) | new E/Q rows {len(new_rows):,}")
    show_table("comparison with the earlier engine table", comparison, verbose)
    return comparison


# =============================================================================================
# Units
# =============================================================================================
def read_station_table(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the fire-station table of the earlier engine build (GFR layer plus county layer).

    Input:  none.
    Output: DataFrame, 26 rows: station_id ("GFR_01", "CO_21", "CO_31S"), name, listed_jurisdiction, lon, lat
            (degrees), source_layer.

    Example:
        >>> read_station_table(verbose=False).loc[0, "station_id"]        # 'CO_12'
    """
    stations = pd.read_csv(EXISTING_ENGINE_DIR / "stations.csv")
    show_table("stations (input)", stations, verbose)
    return stations


def nearest_station_within(lon: pd.Series, lat: pd.Series, stations: pd.DataFrame, radius_m: float) -> pd.Series:
    """Id of the nearest station within radius_m of each point; missing when none is that close.

    Input:  lon, lat: Series of float degrees; stations from read_station_table; radius_m in metres (e.g. 150.0).
    Output: Series of text station ids (e.g. "GFR_01"), same index; missing when no station is within radius_m.

    Example:
        >>> nearest_station_within(pd.Series([-82.3245]), pd.Series([29.6475]), stations, 150.0).tolist()   # ['GFR_01']
    """
    usable = lon.notna() & lat.notna()
    points = gpd.GeoDataFrame(geometry=to_metric_points(lon[usable], lat[usable]))
    station_points = gpd.GeoDataFrame(stations[["station_id"]],
                                      geometry=to_metric_points(stations["lon"], stations["lat"]).values)
    joined = gpd.sjoin_nearest(points, station_points, how="left", max_distance=radius_m)
    joined = joined[~joined.index.duplicated(keep="first")]
    return joined["station_id"].reindex(lon.index).astype("string")


def locate_home_positions(unit_responses: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Each unit's home position: the mean of its dispatch positions inside its most frequent 100 m grid cell.

    The same rule the earlier build used for engines, applied to every unit. For units that roam (ambulances,
    chiefs) the modal cell holds a small share of dispatches, which is reported so the reader can judge.

    Input:  unit_responses (needs unit_id, unit_lon_at_dispatch, unit_lat_at_dispatch).
    Output: DataFrame, one row per unit with a position: unit_id ("E3"), home_lon, home_lat (degrees),
            home_cell_share (share of the unit's positioned dispatches inside the modal cell, 0-1, e.g. 0.71).

    Example:
        >>> homes = locate_home_positions(unit_responses, verbose=False)
        >>> homes.loc[homes["unit_id"] == "E3", "home_cell_share"].round(2).item()     # 0.82
    """
    usable = unit_responses["unit_lon_at_dispatch"].notna()
    points = to_metric_points(unit_responses.loc[usable, "unit_lon_at_dispatch"], unit_responses.loc[usable, "unit_lat_at_dispatch"])
    positions = pd.DataFrame({"unit_id": unit_responses.loc[usable, "unit_id"], "x": points.x, "y": points.y,
                              "cell_x": (points.x // HOME_GRID_M).astype(int), "cell_y": (points.y // HOME_GRID_M).astype(int)})
    cell_counts = positions.groupby(["unit_id", "cell_x", "cell_y"]).size().rename("dispatches").reset_index()
    modal_cells = cell_counts.sort_values("dispatches", ascending=False).drop_duplicates("unit_id")
    in_modal_cell = positions.merge(modal_cells[["unit_id", "cell_x", "cell_y"]], on=["unit_id", "cell_x", "cell_y"])
    centres = in_modal_cell.groupby("unit_id")[["x", "y"]].mean()
    centre_points = gpd.GeoSeries(gpd.points_from_xy(centres["x"], centres["y"]), crs=METRIC_CRS).to_crs("EPSG:4326")
    homes = pd.DataFrame({"unit_id": centres.index, "home_lon": centre_points.x.values, "home_lat": centre_points.y.values})
    homes["home_cell_share"] = (in_modal_cell.groupby("unit_id").size() / positions.groupby("unit_id").size()).reindex(homes["unit_id"]).values
    show_table("home positions (all units)", homes, verbose)
    return homes


def assign_matrix_roles(unit_ids: pd.Series) -> pd.DataFrame:
    """The response-matrix roles each unit can fill, with the evidence for each role.

    Roles come from the abbreviation list on printed page 139 where the unit type is named there ("document");
    otherwise they are inferred and the reason is given. A unit may fill several roles (a quint is APU and ARL).

    Input:  Series of text unit ids, e.g. "Q8", "TW1", "R30", "MAT1".
    Output: DataFrame, same index: matrix_role (roles joined by ";", e.g. "APU;ARL;NT"; empty text when none),
            role_evidence (one "role: evidence" entry per role joined by " | ").

    Example:
        >>> assign_matrix_roles(pd.Series(["TW1"])).loc[0, "matrix_role"]          # 'APU;ARL;NT;TW1'
    """
    roles, evidence = [], []
    for unit_id, prefix in zip(unit_ids, unit_prefix(unit_ids)):
        pairs = ROLES_BY_PREFIX.get(prefix, []) + ROLES_BY_UNIT.get(unit_id, [])
        roles.append(";".join(role for role, _ in pairs))
        evidence.append(" | ".join(f"{role}: {why}" for role, why in pairs) if pairs else NO_ROLE_EVIDENCE)
    return pd.DataFrame({"matrix_role": roles, "role_evidence": evidence}, index=unit_ids.index).astype("string")


def assign_agency(unit_ids: pd.Series, categories: pd.Series) -> pd.DataFrame:
    """The agency that runs each unit, with the rule that decided it.

    Rules, in order: transport ambulances are ACFR (framework Section 4); CR units are GFR (airport crash trucks of
    GFR Station 6); fire-service prefixes with unit number <= 9 are GFR, higher numbers non-GFR (the earlier engine
    rule; non-GFR covers ACFR and the municipal and contract departments, which the records do not separate); BC is
    non-GFR (inferred); any other prefix with number > 9 is non-GFR by the numbering rule; the rest is unknown.

    Input:  unit_ids, Series of text (e.g. "E3", "R30", "MAT1"); categories, Series of category labels, same index.
    Output: DataFrame, same index: agency ("GFR", "ACFR", "non-GFR" or "unknown"), agency_evidence (text).

    Example:
        >>> assign_agency(pd.Series(["E3", "R30"]), pd.Series(["fire_suppression", "transport_ambulance"]))["agency"].tolist()
        ['GFR', 'ACFR']
    """
    prefix, number = unit_prefix(unit_ids), unit_number(unit_ids)
    agency = pd.Series("unknown", index=unit_ids.index, dtype="string")
    evidence = pd.Series("inferred: no rule applies; to confirm with the agencies", index=unit_ids.index, dtype="string")
    fire_service = prefix.isin(NUMBER_RULE_PREFIXES)
    above_gfr_numbers = number.gt(GFR_MAX_UNIT_NUMBER).fillna(False)
    rules = [
        (~fire_service & above_gfr_numbers, "non-GFR", "inferred: numbering rule (number above 9) extended to this prefix"),
        (fire_service & above_gfr_numbers, "non-GFR", "numbering rule: unit number above 9"),
        (fire_service & ~above_gfr_numbers, "GFR", "numbering rule: GFR stations are numbered 1-9"),
        (prefix.eq("BC"), "non-GFR", "inferred: battalion chiefs; GFR uses district chiefs (DC), and BC calls are mostly "
                                     "outside GFR jurisdiction"),
        (prefix.eq(AIRPORT_CRASH_PREFIX), "GFR", "inferred: CR6-x units sit at GFR Station 6 (airport)"),
        (categories.eq("transport_ambulance"), TRANSPORT_AGENCY, "framework Section 4: ACFR runs all ambulance transport"),
    ]
    for selected, label, why in rules:      # later rules overwrite earlier ones
        agency[selected] = label
        evidence[selected] = why
    return pd.DataFrame({"agency": agency, "agency_evidence": evidence})


def find_same_vehicle_pairs(unit_responses: pd.DataFrame, units: pd.DataFrame, verbose: bool = VERBOSE) -> pd.Series:
    """Flag pairs of unit ids that look like one physical vehicle: same home, same category, complementary days.

    Two ids of one category whose home positions lie within 150 m and that share at most 10% of the smaller id's
    active days are flagged on both rows. Ids are not merged. The unknown category is skipped because its units are
    of unrelated types. Example: Q9 (66 days) and L9 (290 days) share 2 days. This is an inference, not a record.

    Input:  unit_responses (unit_id, dispatched_at); units (unit_id, category, home_lon, home_lat).
    Output: Series indexed like units: for each unit the flagged partner ids with the shared-day count, e.g.
            "inferred: L9 (2 of 66 days shared)"; empty text when none.

    Example:
        >>> flags = find_same_vehicle_pairs(unit_responses, units, verbose=False)
        >>> flags[units["unit_id"] == "Q9"].item()                         # 'inferred: L9 (2 of 66 days shared)'
    """
    active_days = unit_responses.groupby("unit_id")["dispatched_at"].apply(lambda times: set(times.dt.date))
    located = units[units["home_lon"].notna()].reset_index()
    points = to_metric_points(located["home_lon"], located["home_lat"])
    partners = {unit_id: [] for unit_id in units["unit_id"]}
    checked = []
    for first in range(len(located)):
        for second in range(first + 1, len(located)):
            a, b = located.loc[first], located.loc[second]
            if (a["category"] != b["category"] or a["category"] == UNKNOWN_CATEGORY
                    or points.iloc[first].distance(points.iloc[second]) > AT_STATION_RADIUS_M):
                continue
            days_a, days_b = active_days[a["unit_id"]], active_days[b["unit_id"]]
            shared, smaller = len(days_a & days_b), min(len(days_a), len(days_b))
            checked.append((a["unit_id"], b["unit_id"], len(days_a), len(days_b), shared, round(shared / smaller, 3)))
            if shared / smaller <= MAX_SHARED_DAY_SHARE:
                partners[a["unit_id"]].append(f"{b['unit_id']} ({shared} of {smaller} days shared)")
                partners[b["unit_id"]].append(f"{a['unit_id']} ({shared} of {smaller} days shared)")
    if verbose:
        pairs = pd.DataFrame(checked, columns=["unit_a", "unit_b", "days_a", "days_b", "days_shared", "shared_share"])
        print(f"same-home, same-category pairs checked: {len(pairs)}; flagged (shared share <= {MAX_SHARED_DAY_SHARE}):")
        print(pairs[pairs["shared_share"] <= MAX_SHARED_DAY_SHARE].to_string(index=False), "\n")
    return pd.Series([("inferred: " + "; ".join(partners[unit_id])) if partners[unit_id] else "" for unit_id in units["unit_id"]],
                     index=units.index, dtype="string")


def build_unit_table(unit_responses: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per unit: type, category, agency, home station, matrix roles with evidence, activity span.

    Home station for engines and quints is taken from the earlier engine table; for every other unit it is
    inferred as the station within 150 m of its most frequent position at dispatch (home_station_source says which).

    Input:  unit_responses from build_unit_response_table.
    Output: DataFrame, 141 rows: unit_id ("E3"), unit_type ("E"), category ("fire_suppression"), category_evidence,
            agency ("GFR"), agency_evidence, home_station ("GFR_03", missing when no station within 150 m), home_station_source,
            home_lon, home_lat (degrees), matrix_role ("E;APU;NT"), role_evidence, possible_same_vehicle_as
            ("inferred: L9 (2 of 66 days shared)"), first_seen, last_seen (local datetime of first and last dispatch),
            n_responses (rows in unit_responses, e.g. 4185).

    Example:
        >>> units = build_unit_table(unit_responses, verbose=False)
        >>> units.loc[units["unit_id"] == "E3", ["category", "agency", "home_station"]].values.tolist()
        [['fire_suppression', 'GFR', 'GFR_03']]
    """
    stations = read_station_table(verbose)
    earlier_engines = pd.read_csv(EXISTING_ENGINE_DIR / "engines.csv")
    show_table("earlier engine table of units (input)", earlier_engines, verbose)

    activity = unit_responses.groupby("unit_id").agg(first_seen=("dispatched_at", "min"), last_seen=("dispatched_at", "max"),
                                                     n_responses=("incident_id", "size")).reset_index()
    units = activity.assign(unit_type=unit_prefix(activity["unit_id"]))
    units["category"] = units["unit_type"].map(UNIT_CATEGORY_BY_PREFIX).astype("string")
    units["category_evidence"] = np.where(units["unit_type"].isin(PREFIXES_NAMED_IN_FRAMEWORK), "framework Section 5.3 (prefix named)",
                                          "inferred: prefix not named in Section 5.3; placed so that unit and row counts per category match Section 5.3")
    assert units["category"].notna().all(), "every prefix needs a category"

    homes = locate_home_positions(unit_responses, verbose)
    units = units.merge(homes, on="unit_id", how="left")
    units["home_station"] = nearest_station_within(units["home_lon"], units["home_lat"], stations, AT_STATION_RADIUS_M)
    units["home_station_source"] = ("inferred: most frequent position at dispatch (" + (units["home_cell_share"] * 100).round().astype("Int64").astype("string")
                                    + "% of dispatches in that 100 m cell); station within 150 m").astype("string")

    earlier = earlier_engines.set_index("engine_id")
    is_engine = units["unit_id"].isin(earlier.index)
    if verbose:
        same_station = (units.loc[is_engine, "home_station"].fillna("-").to_numpy(dtype=str)
                        == earlier.loc[units.loc[is_engine, "unit_id"], "home_station"].fillna("-").to_numpy(dtype=str))
        print(f"engines and quints: recomputed home station equals the earlier table for {same_station.sum()} of {is_engine.sum()}\n")
    for column in ["home_station", "home_lon", "home_lat"]:
        units.loc[is_engine, column] = earlier.loc[units.loc[is_engine, "unit_id"], column].values
    units.loc[is_engine, "home_station_source"] = "earlier engine table (same rule)"

    units = pd.concat([units, assign_agency(units["unit_id"], units["category"]), assign_matrix_roles(units["unit_id"])], axis=1)
    units["possible_same_vehicle_as"] = find_same_vehicle_pairs(unit_responses, units, verbose)
    units["category_order"] = units["category"].map({name: rank for rank, name in enumerate(CATEGORY_ORDER)})
    units = (units.assign(number=unit_number(units["unit_id"]))
             .sort_values(["category_order", "unit_type", "number", "unit_id"])
             [["unit_id", "unit_type", "category", "category_evidence", "agency", "agency_evidence", "home_station", "home_station_source",
               "home_lon", "home_lat", "matrix_role", "role_evidence", "possible_same_vehicle_as", "first_seen",
               "last_seen", "n_responses"]].reset_index(drop=True))
    if verbose:
        summary = units.groupby("category", sort=False).agg(prefixes=("unit_type", lambda s: ", ".join(s.unique())),
                                                            units=("unit_id", "size"), rows=("n_responses", "sum"))
        print("units and rows per category (compare framework Section 5.3):")
        print(summary.to_string(), "\n")
        print("agency:", units["agency"].value_counts().to_dict(), "\n")
    show_table("units", units, verbose)
    return units


# =============================================================================================
# Incidents
# =============================================================================================
def build_incident_table(unit_responses: pd.DataFrame, units: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per incident, built only by aggregating unit_responses (with each unit's category from units).

    Counts every unit sent, in total and per category, and the arrival times of the first unit and of the first,
    second and third fire-suppression units (engine, quint, truck, tower or ladder). Arrival times are timestamps,
    not durations, so the table holds no quantity computable from its own columns except the total, which equals
    the sum of the category counts and is kept because the framework asks for it.

    Input:  unit_responses (incident_id, unit_id, arrived_at); units (unit_id, category).
    Output: DataFrame, 55,038 rows: incident_id ("100124-0029"); n_units_sent (int, e.g. 2); one count per category,
            n_fire_suppression ... n_unknown (int); first_unit_arrived_at, first_suppression_arrived_at,
            second_suppression_arrived_at, third_suppression_arrived_at (local datetime, NaT when that unit never
            arrived or was never sent).

    Example:
        >>> incidents = build_incident_table(unit_responses, units, verbose=False)
        >>> incidents.loc[incidents["incident_id"] == "100124-0029", ["n_units_sent", "n_transport_ambulance"]].values.tolist()
        [[2, 1]]
    """
    rows = unit_responses[["incident_id", "unit_id", "arrived_at"]].merge(units[["unit_id", "category"]], on="unit_id", how="left")
    assert rows["category"].notna().all(), "every unit needs a category"
    counts = (pd.crosstab(rows["incident_id"], rows["category"]).reindex(columns=CATEGORY_ORDER, fill_value=0)
              .add_prefix("n_"))
    incidents = counts.sum(axis=1).rename("n_units_sent").to_frame().join(counts)
    incidents["first_unit_arrived_at"] = rows.groupby("incident_id")["arrived_at"].min()
    suppression = rows[rows["category"] == FIRE_SUPPRESSION_CATEGORY].dropna(subset=["arrived_at"])
    suppression = suppression.sort_values(["incident_id", "arrived_at"])
    suppression["arrival_rank"] = suppression.groupby("incident_id").cumcount() + 1
    for rank, label in [(1, "first"), (2, "second"), (3, "third")]:
        incidents[f"{label}_suppression_arrived_at"] = (suppression[suppression["arrival_rank"] == rank]
                                                        .set_index("incident_id")["arrived_at"])
    incidents = incidents.reset_index().rename_axis(columns=None)
    if verbose:
        print(f"incidents {len(incidents):,} | with a suppression unit sent {incidents['n_fire_suppression'].gt(0).sum():,}"
              f" | with three or more sent {incidents['n_fire_suppression'].ge(3).sum():,}"
              f" | with a third arrival {incidents['third_suppression_arrived_at'].notna().sum():,}\n")
    show_table("incidents", incidents, verbose)
    return incidents


# =============================================================================================
# Response matrix
# =============================================================================================
def read_matrix_page_lines(pdf_page: int) -> list[str]:
    """Lines of one extracted page of the Standards of Cover, without the running header and footer.

    Input:  pdf_page, int, the PDF page number of the extracted text (e.g. 147 for printed page 141).
    Output: list of text lines, stripped, empty lines and header lines removed, e.g. ["F61 - Hazmat",
            "GFR AA (CAD response plan)", "Hazmat in waterway", "1APU + 1E + 1ARL + 1SQ + 1R + HZ2 + 1DC", ...].

    Example:
        >>> read_matrix_page_lines(147)[:2]                       # ['F61 - Hazmat', 'GFR AA (CAD response plan)']
    """
    header = re.compile(r"^(Gainesville Fire Rescue Standards of Cover|Page \d+|Section [A-Z]:.*)$")
    text = (MATRIX_PAGE_DIR / f"pdf-{pdf_page:03d}.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip() and not header.match(line.strip())]


def parse_requirement_text(text: str, roles: list[str]) -> tuple[dict, bool]:
    """Count the units of each role in one response-matrix requirement, e.g. "1E + 2APU + 2ARL + 1SQ + 1RO + 2DC".

    A token without a number counts once ("DC", "TW1", "St6N"); "Hazmat" counts as HZ2 (page 139). "Add ..." rows
    are modifiers that add to another row. "N/A" and "As requested" carry no unit list (counts missing);
    "No response" and "No changes" mean zero units. An unknown role raises ValueError, so a misread line is caught.

    Input:  text, the requirement as printed; roles, the role names to count (e.g. FIRE_MATRIX_ROLES).
    Output: (counts, is_modifier): counts is a dict role -> int (or None when the row has no unit list);
            is_modifier is True for "Add ..." and "No changes" rows.

    Example:
        >>> parse_requirement_text("Add HZ2 and 1RO", ["HZ2", "RO", "E"])     # ({'HZ2': 1, 'RO': 1, 'E': 0}, True)
    """
    body = text.strip()
    if body in NO_UNIT_REQUIREMENTS:
        return {role: NO_UNIT_REQUIREMENTS[body] for role in roles}, body == "No changes"
    is_modifier = body.startswith("Add ")
    body = body.removeprefix("Add ")
    counts = {role: 0 for role in roles}
    for token in re.split(r"\s*\+\s*|\s+and\s+", body):
        match = re.fullmatch(r"(\d*)\s*([A-Za-z][A-Za-z0-9]*)", token.strip())
        role = ROLE_ALIASES.get(match.group(2), match.group(2)) if match else None
        if role not in counts:
            raise ValueError(f"unknown role token {token!r} in requirement {text!r}")
        counts[role] += int(match.group(1) or 1)
    return counts, is_modifier


def build_fire_response_matrix(verbose: bool = VERBOSE) -> pd.DataFrame:
    """The fire part of the GFR response matrix (F51-F77), one row per call type and sub-type, as printed.

    Parsed from the extracted page text: each protocol header is followed by its agreement tag and then by pairs of
    lines (sub-type, requirement). Rows printed indented under another row get the row above as parent_sub_type
    ("Any ..." rows apply to all sub-types). Indentation is not in the text; it comes from the page images.

    Input:  none (reads the page text of printed pages 139-143).
    Output: DataFrame, one row per printed row: protocol ("F69"), protocol_name ("Structure Fire"), agreement_tag
            ("GFR AA (CAD response plan)"), sub_type ("Residential (single-family), Chimney"), parent_sub_type
            (missing unless indented; "(all sub-types)" for "Any ..." rows), requirement_text verbatim
            ("1E + 1APU + 1ARL + 1SQ + 1RO + 2DC"), n_e ... n_st6n (int units per role; missing when the row has no
            unit list), is_modifier (bool, "Add ..." or "No changes"), printed_page (int, 139-143).

    Example:
        >>> fire_matrix = build_fire_response_matrix(verbose=False)
        >>> fire_matrix.loc[fire_matrix["sub_type"] == "Residential (single-family), Chimney", "n_dc"].item()   # 2
    """
    lines = [(line, page) for page in FIRE_MATRIX_PDF_PAGES for line in read_matrix_page_lines(page)]
    start = next(i for i, (line, _) in enumerate(lines) if line.startswith("Response Matrix"))
    stop = next(i for i, (line, _) in enumerate(lines) if line == "Code")      # the medical table begins
    lines = lines[start + 1:stop]
    rows, position = [], 0
    protocol = protocol_name = agreement_tag = None
    while position < len(lines):
        line, page = lines[position]
        header = re.match(r"^(F\d{2})\s*-?\s*(.*)$", line)
        if header:
            protocol, protocol_name = header.group(1), header.group(2)
            position += 1
            while not lines[position][0].startswith("GFR"):          # a protocol name printed over two lines
                protocol_name = join_wrapped_lines([protocol_name, lines[position][0]])
                position += 1
            agreement_tag = lines[position][0]
            position += 1
            continue
        requirement_text, requirement_page = lines[position + 1]
        counts, is_modifier = parse_requirement_text(requirement_text, FIRE_MATRIX_ROLES)
        rows.append({"protocol": protocol, "protocol_name": protocol_name, "agreement_tag": agreement_tag,
                     "sub_type": line, "requirement_text": requirement_text,
                     **{f"n_{role.lower()}": count for role, count in counts.items()},
                     "is_modifier": is_modifier, "printed_page": page - PDF_TO_PRINTED_PAGE_OFFSET})
        position += 2
    matrix = pd.DataFrame(rows)

    indented = matrix["sub_type"].str.startswith(INDENT_PREFIXES) | matrix["sub_type"].isin(INDENTED_ROWS_WITHOUT_PREFIX)
    parents = []
    for index, row in matrix.iterrows():
        if not indented[index]:
            parents.append(pd.NA)
        elif row["sub_type"].startswith("Any "):
            parents.append("(all sub-types)")
        else:   # nearest row above, in the same protocol, that is not itself a "with" variant
            above = matrix.loc[:index - 1]
            above = above[(above["protocol"] == row["protocol"]) & ~above["sub_type"].str.startswith(INDENT_PREFIXES)]
            parents.append(above["sub_type"].iloc[-1])
    matrix.insert(matrix.columns.get_loc("sub_type") + 1, "parent_sub_type", pd.Series(parents, dtype="string"))
    role_columns = [f"n_{role.lower()}" for role in FIRE_MATRIX_ROLES]
    matrix[role_columns] = matrix[role_columns].astype("Int64")
    if verbose:
        print(f"fire matrix: {matrix['protocol'].nunique()} protocols, {len(matrix)} rows, "
              f"{int(matrix['is_modifier'].sum())} modifier rows, {int(indented.sum())} indented rows; printed date {MATRIX_DATE}\n")
    show_table("fire response matrix", matrix, verbose)
    return matrix


def join_wrapped_lines(lines: list[str]) -> str:
    """Join lines of one table row, gluing a word that was broken after a hyphen ("R-" + "Cold" -> "R-Cold").

    Input:  list of text lines, e.g. ["NT-Hot, R-", "Cold", "xx"].
    Output: one text string, e.g. "NT-Hot, R-Cold xx".

    Example:
        >>> join_wrapped_lines(["Back Pain (non-", "traumatic)", "R-Cold"])      # 'Back Pain (non-traumatic) R-Cold'
    """
    text = ""
    for line in lines:
        text += line if text.endswith("-") or not text else " " + line
    return re.sub(r"\s+", " ", text).strip()


def response_modes(text: str) -> tuple[str, str]:
    """Hot or Cold response of the non-transport unit (NT) and of the rescue (R) named in a medical cell.

    Input:  text of one cell, e.g. "NT-Hot, R-Cold" or "R-Cold or both NT-Hot / R-Hot".
    Output: (non_transport_mode, rescue_mode): each "Hot", "Cold", "Cold or Hot" or "" when the unit is not named.

    Example:
        >>> response_modes("NT-Hot, R-Cold")                    # ('Hot', 'Cold')
    """
    def modes(pattern: str) -> str:
        """Distinct Hot/Cold words matched by pattern in the cell, joined by " or ".

        Input: a regex with one group capturing Hot or Cold. Output: text, e.g. "Cold or Hot", or "".
        Example: modes(r"NT\\s*-\\s*(Hot|Cold)") -> "Hot" for the cell "NT-Hot, R-Cold".
        """
        return " or ".join(dict.fromkeys(re.findall(pattern, text)))
    return modes(r"NT\s*-\s*(Hot|Cold)"), modes(r"(?<![A-Za-z])R\s*-\s*(Hot|Cold)")


def build_medical_response_matrix(verbose: bool = VERBOSE) -> pd.DataFrame:
    """The medical part of the GFR response matrix (E01-E32, MCF, HCF), one row per code and determinant level.

    Each printed cell gives the response of the non-transport unit (NT) and the rescue (R), Hot or Cold. Cells are
    read in printed order and assigned to the seven columns (Initial response, Alpha ... Omega). Cells split into
    sub-determinants ("A1 (NT-Hot, R-Cold)" and "A2/3 (NT-Cold)") stay in their letter's column as separate rows.
    Rows whose printed cells do not line up with the columns follow MEDICAL_PRINTED_LAYOUT, read from the page
    images; a cell that cannot be read unambiguously is left empty and explained in layout_note. The E29
    extrication, multiple-patient and hazmat rows list units by agreement plan instead of by level.

    Input:  none (reads the page text of printed pages 143-145).
    Output: DataFrame, one row per (code, level, sub-determinant or plan): protocol ("E16"), call_type_name
            ("Eye Injuries"), determinant_level ("Alpha"), determinant_codes ("A1", empty when the cell is whole),
            agreement_plan ("GFR FSAA" on E29 plan rows, else empty), response_text verbatim ("NT-Hot, R-Cold";
            "xx" = no response at that level as printed; missing when unreadable), non_transport_mode ("Hot"),
            rescue_mode ("Cold"), n_e, n_sq, n_r, n_dc, n_tw, n_h (units on E29 plan rows, else missing),
            layout_note (text, empty when the row printed cleanly), printed_page (143-145).

    Example:
        >>> medical = build_medical_response_matrix(verbose=False)
        >>> medical.query("protocol == 'E10' and determinant_level == 'Delta'")["response_text"].item()   # 'NT-Hot, R-Hot'
    """
    records, current = [], None
    for page in MEDICAL_MATRIX_PDF_PAGES:
        lines = read_matrix_page_lines(page)
        if page == MEDICAL_MATRIX_PDF_PAGES[0]:
            lines = lines[lines.index("Omega") + 1:]                    # after the column heads
        for line in lines:
            if line.startswith("PRI"):                                  # the response key below the table
                break
            if re.match(r"^(E\d{2}(?:EXT|M|HAZ)?|MCF|HCF)\b", line):
                current = {"lines": [line], "page": page}
                records.append(current)
            else:
                current["lines"].append(line)

    rows = []
    def add_row(protocol, name, level, codes, plan, text, note, page):
        """Append one output row (a cell, a sub-cell or a plan) to rows, parsing its modes and plan unit counts.

        Input: the output fields as plain values; text may be missing (unreadable cell). Output: None.
        Example: add_row("E10", "Chest Pain", "Delta", "", "", "NT-Hot, R-Hot", "", 149) appends one row.
        """
        nt_mode, r_mode = response_modes(text) if isinstance(text, str) else ("", "")
        counts = dict.fromkeys(MEDICAL_MATRIX_ROLES, None)
        if plan:
            counts, _ = parse_requirement_text(text, MEDICAL_MATRIX_ROLES)
        rows.append({"protocol": protocol, "call_type_name": name, "determinant_level": level, "determinant_codes": codes,
                     "agreement_plan": plan, "response_text": text, "non_transport_mode": nt_mode, "rescue_mode": r_mode,
                     **{f"n_{role.lower()}": count for role, count in counts.items()},
                     "layout_note": note, "printed_page": page - PDF_TO_PRINTED_PAGE_OFFSET})

    for record in records:
        text, page = join_wrapped_lines(record["lines"]), record["page"]
        protocol = re.match(r"^(\w+)", text).group(1)
        if protocol in E29_PLAN_ROWS:
            parts = re.match(r"^E29\w+\s*-\s*(?P<name>.+?)\s+(?P<initial>NT - Cold|\d)\s+(?P<plans>.*)$", text)
            plan_note = "Plan cells are printed across the determinant columns; read as responses by agreement plan."
            if parts["initial"] == "NT - Cold":
                add_row(protocol, parts["name"], MEDICAL_LEVELS[0], "", "", parts["initial"], "", page)
            else:
                plan_note += f" The Call-Type column shows '{parts['initial']}'."
            plan_pattern = r"((?:ACFR|GFR) FSAA|FSAA \(both\)|ACFR Rural \(both\)|All plans):\s*"
            pieces = re.split(plan_pattern, parts["plans"])[1:]
            for plan, plan_text in zip(pieces[0::2], pieces[1::2]):
                add_row(protocol, parts["name"], "All levels", "", plan, plan_text.strip(), plan_note, page)
            continue
        if protocol in TRANSFER_ROWS:
            name, response = re.match(r"^\w+\s+(.+?)\s+((?<![A-Za-z])R-.*)$", text).groups()
            add_row(protocol, name, "All levels", "", "", response, "", page)
            continue
        body = text[len(protocol):].strip()
        first_cell = re.search(MEDICAL_CELL_PATTERN, body)
        name, cells_text = body[:first_cell.start()].strip(), body[first_cell.start():]
        cells = []                                                      # each cell: list of (codes, response)
        for token in re.findall(MEDICAL_CELL_PATTERN, cells_text):
            sub = re.match(r"^([A-E](?:\d+(?:/\d+)*)) \((.*)\)$", token)
            if sub and cells and cells[-1][0][0][:1] == sub.group(1)[:1]:
                cells[-1].append((sub.group(1), sub.group(2)))
            else:
                cells.append([(sub.group(1), sub.group(2))] if sub else [("", token)])
        layout, note = MEDICAL_PRINTED_LAYOUT.get(protocol, (list(range(len(MEDICAL_LEVELS))), ""))
        assert protocol in MEDICAL_PRINTED_LAYOUT or len(cells) == len(MEDICAL_LEVELS), f"{protocol}: {len(cells)} cells"
        for level, entry in zip(MEDICAL_LEVELS, layout):
            if entry is None:
                add_row(protocol, name, level, "", "", pd.NA, note, page)
            elif entry == "blank":
                add_row(protocol, name, level, "", "", "", note, page)
            else:
                for codes, response in cells[entry]:
                    add_row(protocol, name, level, codes, "", response, note, page)
    medical = pd.DataFrame(rows)
    medical[[f"n_{role.lower()}" for role in MEDICAL_MATRIX_ROLES]] = medical[[f"n_{role.lower()}" for role in MEDICAL_MATRIX_ROLES]].astype("Int64")
    medical = medical.astype({column: "string" for column in ["protocol", "call_type_name", "determinant_level",
                                                              "determinant_codes", "agreement_plan", "response_text",
                                                              "non_transport_mode", "rescue_mode", "layout_note"]})
    if verbose:
        print(f"medical matrix: {medical['protocol'].nunique()} codes, {len(medical)} rows, "
              f"{medical['response_text'].isna().sum()} cells left empty (unreadable), "
              f"{medical['layout_note'].ne('').sum()} rows with a layout note\n")
    show_table("medical response matrix", medical, verbose)
    return medical


def build_abbreviation_table(fire_matrix: pd.DataFrame, medical_matrix: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """The abbreviation list of printed page 139, plus the role abbreviations the matrix uses without defining.

    Input:  fire_matrix and medical_matrix from the two build functions (to find roles used but not listed).
    Output: DataFrame, one row per abbreviation: abbreviation_as_printed ("1SQ"), role_column (the count column it
            maps to, e.g. "n_sq"; empty when the matrix never counts it), meaning (verbatim from p139, or from the
            response key on p145 for NT), in_printed_list (bool), note, printed_page.

    Example:
        >>> abbreviations = build_abbreviation_table(fire_matrix, medical_matrix, verbose=False)
        >>> abbreviations.loc[abbreviations["abbreviation_as_printed"] == "RO", "meaning"].item()   # 'Rescue Transport Company'
    """
    lines = read_matrix_page_lines(ABBREVIATION_PDF_PAGE)
    start = next(i for i, line in enumerate(lines) if line.startswith("type of units"))
    stop = next(i for i, line in enumerate(lines) if line.startswith("Response Matrix"))
    rows = []
    for line in lines[start + 1:stop]:
        printed, meaning = (part.strip() for part in line.split("=", 1))
        role = re.sub(r"^\d+", "", printed.split(" or ")[-1])
        used = role in FIRE_MATRIX_ROLES or role in MEDICAL_MATRIX_ROLES
        rows.append({"abbreviation_as_printed": printed, "role_column": f"n_{role.lower()}" if used else "",
                     "meaning": meaning, "in_printed_list": True,
                     "note": "" if used else "listed but never counted in a requirement (St6N is used instead)"
                     if role == "ARFF" else "", "printed_page": ABBREVIATION_PDF_PAGE - PDF_TO_PRINTED_PAGE_OFFSET})
    listed = {re.sub(r"^\d+", "", row["abbreviation_as_printed"].split(" or ")[-1]) for row in rows}
    used_columns = [column for column in list(fire_matrix.columns) + list(medical_matrix.columns) if column.startswith("n_")]
    role_by_column = {f"n_{role.lower()}": role for role in FIRE_MATRIX_ROLES + MEDICAL_MATRIX_ROLES}
    for column in dict.fromkeys(used_columns):
        role = role_by_column[column]
        if role in listed:
            continue
        in_key = role == "NT"
        rows.append({"abbreviation_as_printed": role, "role_column": column,
                     "meaning": "Non-transport" if in_key else "",
                     "in_printed_list": False,
                     "note": "defined by the Initial Response Key, printed page 145" if in_key
                     else "used in the matrix but not defined in the document",
                     "printed_page": ABBREVIATION_PDF_PAGE - PDF_TO_PRINTED_PAGE_OFFSET})
    abbreviations = pd.DataFrame(rows)
    show_table("response matrix abbreviations", abbreviations, verbose)
    return abbreviations


# =============================================================================================
# Recorded units against the matrix
# =============================================================================================
def requirement_slots(matrix_row: pd.Series) -> list[str]:
    """The unit slots one matrix row asks for, one entry per unit, as matrix-role names.

    St6N becomes two ARFF slots (page 139: two airport crash trucks from Station 6). DOF (state Division of Forestry)
    is skipped because the county records cannot contain it.

    Input:  one row of the fire matrix (needs the n_<role> columns).
    Output: list of role names, e.g. ["E", "APU", "ARL", "SQ", "RO", "DC", "DC"] for "1E + 1APU + 1ARL + 1SQ + 1RO + 2DC".

    Example:
        >>> requirement_slots(fire_matrix.iloc[0])     # F51 Alert III Crash -> ['E', 'APU', 'ARL', 'SQ', 'RO', 'DC', 'ARFF', 'ARFF']
    """
    slots = []
    for role in FIRE_MATRIX_ROLES:
        count = matrix_row[f"n_{role.lower()}"]
        if pd.isna(count) or count == 0 or role in ROLES_NOT_IN_RECORDS:
            continue
        slots += ["ARFF"] * (ST6N_TRUCKS * int(count)) if role == "St6N" else [role] * int(count)
    return slots


def units_satisfy_requirement(unit_role_sets: list[set], slots: list[str]) -> bool:
    """Whether the units sent can fill every slot, each unit filling at most one slot.

    A bipartite matching (augmenting paths): a quint can fill an APU or an ARL slot but not both at once, so
    "1E + 1APU + 1ARL" needs three units.

    Input:  unit_role_sets, one set of matrix roles per unit sent, e.g. [{"E", "APU", "NT"}, {"APU", "ARL", "NT"}];
            slots from requirement_slots, e.g. ["E", "ARL"].
    Output: bool.

    Example:
        >>> units_satisfy_requirement([{"E", "APU", "NT"}, {"APU", "ARL", "NT"}], ["E", "ARL"])      # True
    """
    unit_of_slot_holder = {}                                   # unit index -> slot index it fills

    def place(slot: int, tried: set) -> bool:
        """Give slot (an index into slots) a unit, moving earlier assignments if needed.

        Input: slot index, e.g. 0; tried, unit indices already visited in this search. Output: True when placed.
        Example: place(0, set()) -> True when some unit has the role slots[0].
        """
        for unit, roles in enumerate(unit_role_sets):
            if slots[slot] in roles and unit not in tried:
                tried.add(unit)
                if unit not in unit_of_slot_holder or place(unit_of_slot_holder[unit], tried):
                    unit_of_slot_holder[unit] = slot
                    return True
        return False

    return all(place(slot, set()) for slot in range(len(slots)))


def check_incident_requirements(unit_responses: pd.DataFrame, units: pd.DataFrame, fire_matrix: pd.DataFrame,
                                verbose: bool = VERBOSE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """For every fire incident, the combination of matrix roles sent and whether it satisfies each matrix sub-type.

    Used by build_recorded_vs_matrix and to cross-tabulate the problem text against the satisfied sub-types.
    Units sent = every unit row of the incident, whether or not it arrived. Modifier rows ("Add ..."), rows
    without a unit list and "No response" rows (nothing to satisfy) are not checked.

    Input:  unit_responses; units (unit_id, unit_type, matrix_role); fire_matrix from build_fire_response_matrix.
    Output: (fire_incidents, satisfaction).
            fire_incidents: one row per incident with an F protocol: incident_id, protocol ("F69"), jurisdiction_group
            ("GFR" or "outside GFR"), problem ("F69 Resd Struc Fire/"), role_combination ("1 APU;ARL;NT + 2 DC + ...";
            a unit with no matrix role shows as "(TK)").
            satisfaction: one row per (incident, checked matrix row): incident_id, matrix_row (index in fire_matrix),
            satisfied (bool).

    Example:
        >>> fire_incidents, satisfaction = check_incident_requirements(unit_responses, units, fire_matrix, verbose=False)
        >>> satisfaction["satisfied"].mean()                      # share of (incident, sub-type) pairs satisfied
    """
    fire_rows = unit_responses[unit_responses["protocol"].str.startswith("F", na=False)]
    fire_rows = fire_rows.merge(units[["unit_id", "unit_type", "matrix_role"]], on="unit_id", how="left")
    fire_rows["role_label"] = fire_rows["matrix_role"].where(fire_rows["matrix_role"] != "", "(" + fire_rows["unit_type"] + ")")
    grouped = fire_rows.groupby("incident_id")
    fire_incidents = grouped[["protocol", "jurisdiction", "problem"]].first()
    fire_incidents["jurisdiction_group"] = np.where(fire_incidents["jurisdiction"] == GFR_JURISDICTION, "GFR", "outside GFR")
    fire_incidents["role_combination"] = grouped["role_label"].apply(
        lambda labels: " + ".join(f"{count} {label}" for label, count in sorted(labels.value_counts().items())))
    fire_incidents = fire_incidents.drop(columns="jurisdiction").reset_index()

    role_sets = grouped["matrix_role"].apply(lambda roles: [set(r.split(";")) if r else set() for r in roles])
    checked_rows = fire_matrix[~fire_matrix["is_modifier"] & fire_matrix["n_e"].notna()]
    results = []
    for protocol, incident_ids in fire_incidents.groupby("protocol")["incident_id"]:
        for matrix_row, row in checked_rows[checked_rows["protocol"] == protocol].iterrows():
            slots = requirement_slots(row)
            if not slots:                                      # "No response": every incident would pass trivially
                continue
            for incident_id in incident_ids:
                results.append((incident_id, matrix_row, units_satisfy_requirement(role_sets[incident_id], slots)))
    satisfaction = pd.DataFrame(results, columns=["incident_id", "matrix_row", "satisfied"])
    if verbose:
        print(f"fire incidents {len(fire_incidents):,} | (incident, sub-type) checks {len(satisfaction):,}\n")
    show_table("fire incidents with role combinations", fire_incidents, verbose)
    return fire_incidents, satisfaction


def build_recorded_vs_matrix(unit_responses: pd.DataFrame, units: pd.DataFrame, fire_matrix: pd.DataFrame,
                             verbose: bool = VERBOSE) -> pd.DataFrame:
    """Units actually sent against the matrix, per fire protocol with at least 20 incidents, inside and outside GFR.

    For each protocol and jurisdiction group: the number of incidents; the five most frequent role combinations
    sent; the five most frequent problem texts (they often name the sub-type); and for each matrix sub-type the share
    of incidents whose sent units satisfy it. A sub-type satisfied by a large share only when its problem text says
    so would be inferable from what was sent; one satisfied by everyone or no one is not.

    Input:  unit_responses; units; fire_matrix.
    Output: DataFrame, long format: protocol ("F69"), protocol_name ("Structure Fire"; "(not in the 2020 matrix)" for
            F82 and other codes the matrix lacks), jurisdiction_group ("GFR" / "outside GFR"), n_incidents (int),
            row_kind ("sent_combination", "problem_text" or "matrix_sub_type"), rank (1-5 for the first two kinds,
            matrix order for sub-types), label (combination, problem text or sub-type; an indented sub-type shows its
            parent as "Above with PI [under: Small non-dwelling]"), requirement_text (sub-type rows only),
            n_incidents_matching (int), share_of_incidents (0-1).

    Example:
        >>> comparison = build_recorded_vs_matrix(unit_responses, units, fire_matrix, verbose=False)
        >>> comparison.query("protocol == 'F69' and jurisdiction_group == 'GFR' and row_kind == 'matrix_sub_type'").head()
    """
    fire_incidents, satisfaction = check_incident_requirements(unit_responses, units, fire_matrix, verbose)
    satisfaction = satisfaction.merge(fire_incidents[["incident_id", "jurisdiction_group"]], on="incident_id")
    counts = fire_incidents["protocol"].value_counts()
    names = fire_matrix.groupby("protocol")["protocol_name"].first()
    rows = []
    for protocol in sorted(counts[counts >= MIN_INCIDENTS_PER_PROTOCOL].index):
        for group in ["GFR", "outside GFR"]:
            selected = fire_incidents[(fire_incidents["protocol"] == protocol) & (fire_incidents["jurisdiction_group"] == group)]
            if selected.empty:
                continue
            base = {"protocol": protocol, "protocol_name": names.get(protocol, "(not in the 2020 matrix)"),
                    "jurisdiction_group": group, "n_incidents": len(selected)}
            for kind, column in [("sent_combination", "role_combination"), ("problem_text", "problem")]:
                for rank, (label, n) in enumerate(selected[column].value_counts().head(TOP_COMBINATIONS).items(), start=1):
                    rows.append({**base, "row_kind": kind, "rank": rank, "label": label, "requirement_text": "",
                                 "n_incidents_matching": n, "share_of_incidents": n / len(selected)})
            checked = satisfaction[(satisfaction["jurisdiction_group"] == group)
                                   & satisfaction["incident_id"].isin(selected["incident_id"])]
            for rank, (matrix_row, results) in enumerate(checked.groupby("matrix_row")["satisfied"], start=1):
                row = fire_matrix.loc[matrix_row]
                label = row["sub_type"] + (f" [under: {row['parent_sub_type']}]" if pd.notna(row["parent_sub_type"]) else "")
                rows.append({**base, "row_kind": "matrix_sub_type", "rank": rank, "label": label,
                             "requirement_text": row["requirement_text"], "n_incidents_matching": int(results.sum()),
                             "share_of_incidents": results.mean()})
            if protocol not in names.index:
                rows.append({**base, "row_kind": "matrix_sub_type", "rank": 1, "label": "(protocol not in the 2020 matrix)",
                             "requirement_text": "", "n_incidents_matching": pd.NA, "share_of_incidents": pd.NA})
    comparison = pd.DataFrame(rows)
    show_table("recorded against matrix", comparison, verbose)
    return comparison


def satisfaction_by_problem_text(fire_incidents: pd.DataFrame, satisfaction: pd.DataFrame, fire_matrix: pd.DataFrame,
                                 protocol: str, min_incidents: int = MIN_INCIDENTS_PER_PROTOCOL) -> pd.DataFrame:
    """Share of incidents satisfying each matrix sub-type, split by the problem text of the incident.

    Shows whether the sub-type the problem text names ("F69 Com-Lg Struc/" = commercial) is also the one the units
    sent satisfy, i.e. whether the sub-type can be read from the record or only inferred from the units.

    Input:  fire_incidents and satisfaction from check_incident_requirements; fire_matrix; protocol ("F69");
            min_incidents, problem texts with fewer incidents are dropped (default 20).
    Output: DataFrame, one row per problem text (index, with its incident count in brackets), one column per checked
            sub-type of the protocol (short sub-type name), values = share of incidents satisfying it (0-1).

    Example:
        >>> satisfaction_by_problem_text(fire_incidents, satisfaction, fire_matrix, "F69").round(2).iloc[:3, :3]
    """
    selected = fire_incidents[fire_incidents["protocol"] == protocol]
    joined = satisfaction.merge(selected[["incident_id", "problem"]], on="incident_id")
    joined["sub_type"] = joined["matrix_row"].map(fire_matrix["sub_type"].str.slice(0, SUB_TYPE_LABEL_CHARS))
    table = joined.pivot_table(index="problem", columns="sub_type", values="satisfied", aggfunc="mean", sort=False)
    sizes = selected["problem"].value_counts()
    table = table.loc[[text for text in sizes.index if sizes[text] >= min_incidents and text in table.index]]
    table.index = [f"{text} ({sizes[text]})" for text in table.index]
    return table


def incident_detail(incident_id: str, unit_responses: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """All units sent to one incident, in arrival order, with their category and matrix roles.

    Input:  incident_id ("100124-0029"); unit_responses; units.
    Output: DataFrame, one row per unit sent: unit_id, category, agency, matrix_role, dispatched_at, enroute_at,
            arrived_at, cleared_at, unit_lon_at_dispatch, unit_lat_at_dispatch.

    Example:
        >>> incident_detail("100124-0029", unit_responses, units)["unit_id"].tolist()     # ['R41', 'SQ42']
    """
    rows = unit_responses[unit_responses["incident_id"] == incident_id].merge(
        units[["unit_id", "category", "agency", "matrix_role"]], on="unit_id")
    return rows.sort_values(["arrived_at", "dispatched_at"])[
        ["unit_id", "category", "agency", "matrix_role", "dispatched_at", "enroute_at", "arrived_at", "cleared_at",
         "unit_lon_at_dispatch", "unit_lat_at_dispatch"]].reset_index(drop=True)


def unit_day(unit_id: str, day: str, unit_responses: pd.DataFrame) -> pd.DataFrame:
    """One unit's dispatches on one calendar day, in time order.

    Input:  unit_id ("E3"); day ("2025-03-14"); unit_responses.
    Output: DataFrame, one row per dispatch that day: incident_id, protocol, problem, dispatched_at, enroute_at,
            arrived_at, cleared_at, unit_lon_at_dispatch, unit_lat_at_dispatch.

    Example:
        >>> unit_day("E3", "2025-03-14", unit_responses).shape[1]          # 9
    """
    rows = unit_responses[(unit_responses["unit_id"] == unit_id)
                          & (unit_responses["dispatched_at"].dt.date == pd.Timestamp(day).date())]
    return rows.sort_values("dispatched_at")[
        ["incident_id", "protocol", "problem", "dispatched_at", "enroute_at", "arrived_at", "cleared_at",
         "unit_lon_at_dispatch", "unit_lat_at_dispatch"]].reset_index(drop=True)


# =============================================================================================
# County response matrix: problem text -> sub-type, requirements read from the units sent
# =============================================================================================
def normalize_problem_text(problem: pd.Series) -> pd.Series:
    """Problem text trimmed, with spaces collapsed and trailing slashes dropped; case and "/PI" variants kept.

    Input:  Series of CAD problem text, e.g. "F69 Resd Struc Fire/PI/", "F52  Com Alarm/".
    Output: Series of text, e.g. "F69 Resd Struc Fire/PI", "F52 Com Alarm".

    Example:
        >>> normalize_problem_text(pd.Series(["F69 Resd Struc Fire/PI/", "F52  Com Alarm/"])).tolist()
        ['F69 Resd Struc Fire/PI', 'F52 Com Alarm']
    """
    return problem.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.rstrip("/").str.strip()


def describe_class_counts(counts: dict) -> str:
    """Write unit counts per class in words, e.g. {"engines": 2, "chiefs": 1} -> "2 engines + 1 chief".

    Input:  dict class name (UNIT_CLASSES or "all_purpose") -> int.
    Output: text; "no units" when every count is 0.

    Example:
        >>> describe_class_counts({"engines": 2, "aerials": 1, "chiefs": 0})      # '2 engines + 1 aerial unit'
    """
    parts = [f"{count} {CLASS_WORDS[name][0 if count == 1 else 1]}" for name, count in counts.items() if count]
    return " + ".join(parts) if parts else "no units"


def count_units_by_class(unit_responses: pd.DataFrame, units: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per incident: normalized problem text, where it was, its period, and the units sent in each class.

    The working table of this step (not written to a file). Classes: engines (E), aerial units (Q, TW, L, TR),
    squads (SQ), rescues (transport ambulances), chiefs (DC, BC), tankers (TK), brush units (BR), hazmat units (HZ),
    other special rescue (HR, UAS, CR, Mar), other.

    Input:  unit_responses; units (unit_id, unit_type).
    Output: DataFrame, 55,038 rows: incident_id, problem_text ("F69 Resd Struc Fire"), protocol, outside_gfr (bool,
            jurisdiction not GFR), in_county_city (bool, city COUNTY), city, period ("inference" Oct 2024-Mar 2025,
            "check" Apr-Sep 2025), n_engines ... n_other (int units sent), n_suppression_total (engines + aerials).

    Example:
        >>> incident_classes = count_units_by_class(unit_responses, units, verbose=False)
        >>> incident_classes.loc[incident_classes["incident_id"] == "100124-0029", ["n_squads", "n_rescues"]].values.tolist()
        [[1, 1]]
    """
    rows = unit_responses[["incident_id", "unit_id"]].merge(units[["unit_id", "unit_type"]], on="unit_id", how="left")
    rows["unit_class"] = rows["unit_type"].map(UNIT_CLASS_BY_PREFIX).fillna(OTHER_CLASS)
    counts = (pd.crosstab(rows["incident_id"], rows["unit_class"]).reindex(columns=UNIT_CLASSES, fill_value=0)
              .add_prefix("n_"))
    first = unit_responses.drop_duplicates("incident_id").set_index("incident_id")
    received = first["call_received_at"]
    period = pd.Series(pd.NA, index=first.index, dtype="string")
    period[(received >= INFERENCE_PERIOD[0]) & (received < INFERENCE_PERIOD[1])] = "inference"
    period[(received >= CHECK_PERIOD[0]) & (received < CHECK_PERIOD[1])] = "check"
    incident_classes = pd.DataFrame({
        "problem_text": normalize_problem_text(first["problem"]), "protocol": first["protocol"],
        "outside_gfr": first["jurisdiction"] != GFR_JURISDICTION, "in_county_city": first["city"].eq(COUNTY_CITY).fillna(False),
        "city": first["city"], "period": period}).join(counts)
    incident_classes["n_suppression_total"] = incident_classes["n_engines"] + incident_classes["n_aerials"]
    incident_classes = incident_classes.rename_axis("incident_id").reset_index()
    if verbose:
        print("incidents per period and scope:")
        print(pd.crosstab(incident_classes["period"], [incident_classes["outside_gfr"], incident_classes["in_county_city"]]), "\n")
    show_table("units sent per class and incident (working table)", incident_classes, verbose)
    return incident_classes


def select_scope(incident_classes: pd.DataFrame, scope: str) -> pd.Series:
    """Rows of incident_classes inside a scope: "GFR", "outside GFR", or "outside GFR, city COUNTY".

    Input:  incident_classes from count_units_by_class; scope, one of SCOPES.
    Output: bool Series, same index.

    Example:
        >>> select_scope(incident_classes, "outside GFR, city COUNTY").sum()      # 18,130 unincorporated incidents
    """
    if scope == "GFR":
        return ~incident_classes["outside_gfr"]
    if scope == "outside GFR":
        return incident_classes["outside_gfr"]
    return incident_classes["outside_gfr"] & incident_classes["in_county_city"]


def typical_count(values: pd.Series) -> int:
    """The most frequent value of a count column; ties go to the smaller count.

    Input:  Series of int counts, e.g. [1, 2, 2, 1, 0].
    Output: int, e.g. 1 (1 and 2 both appear twice; the smaller wins).

    Example:
        >>> typical_count(pd.Series([1, 2, 2, 1, 0]))                     # 1
    """
    frequency = values.value_counts()
    return int(frequency[frequency == frequency.max()].index.min())


def typical_counts_by_class(incidents: pd.DataFrame) -> dict:
    """Typical units sent per class, for engines + aerials together, and the usual split of that suppression total.

    The split is the most frequent (engines, aerials) pair among the incidents whose suppression total equals the
    typical total (ties go to the pair with more engines); typical_to_requirement_counts turns it into vehicle types or
    all-purpose units by MIN_SPLIT_SHARE.

    Input:  rows of incident_classes (n_<class> and n_suppression_total columns).
    Output: dict with the keys of UNIT_CLASSES (int), "suppression_total" (int), "incidents_with_total" (int, incidents
            whose suppression total equals the typical one), "split_engines" and "split_aerials" (int, the most frequent
            split among them) and "split_share" (0-1, the share of those incidents with that split).

    Example:
        >>> typical_counts_by_class(incident_classes[incident_classes["problem_text"] == "F52 Com Alarm"])["suppression_total"]   # 2
    """
    typical = {name: typical_count(incidents[f"n_{name}"]) for name in UNIT_CLASSES}
    typical["suppression_total"] = typical_count(incidents["n_suppression_total"])
    with_total = incidents[incidents["n_suppression_total"] == typical["suppression_total"]]
    splits = with_total.groupby(["n_engines", "n_aerials"]).size().reset_index(name="incidents")
    split = splits.sort_values(["incidents", "n_engines"], ascending=False).iloc[0]
    typical.update({"incidents_with_total": len(with_total), "split_engines": int(split["n_engines"]),
                    "split_aerials": int(split["n_aerials"]), "split_share": float(split["incidents"] / len(with_total))})
    return typical


def printed_count(matrix_row: pd.Series, role: str) -> int:
    """Units of one role required by a printed matrix row (0 when the row has no unit list).

    Input:  one row of the fire matrix; role, one of FIRE_MATRIX_ROLES (e.g. "DC").
    Output: int, e.g. 2 for DC in "1E + 1APU + 1ARL + 1SQ + 1RO + 2DC".

    Example:
        >>> printed_count(find_printed_row(fire_matrix, "F69", "Residential (single-family), Chimney"), "DC")   # 2
    """
    value = matrix_row[f"n_{role.lower()}"]
    return 0 if pd.isna(value) else int(value)


def typical_to_requirement_counts(typical: dict) -> dict:
    """Turn typical counts per class into requirement counts: the reading rule of a requirement read from the records.

    The number of suppression slots is the typical suppression total (engines + aerials). When the most frequent
    (engines, aerials) split covers at least MIN_SPLIT_SHARE of the incidents with that total, the slots carry those
    vehicle types; otherwise every suppression slot is an all-purpose unit (any engine, quint, truck or tower), because
    the type that goes is whichever is closest. The other classes keep their typical counts.

    Input:  dict from typical_counts_by_class (UNIT_CLASSES, "suppression_total", "split_engines", "split_aerials",
            "split_share"), or the same values read from an inferred row.
    Output: dict with "engines", "aerials", "all_purpose" and the other classes, e.g. {"engines": 0, "aerials": 0,
            "all_purpose": 3, "squads": 0, ...}.

    Example:
        >>> typical_to_requirement_counts({**dict.fromkeys(UNIT_CLASSES, 0), "suppression_total": 2, "split_engines": 1,
        ...                                "split_aerials": 1, "split_share": 1.0})["aerials"]   # 1
    """
    total = int(typical["suppression_total"])
    typed = float(typical["split_share"]) >= MIN_SPLIT_SHARE
    counts = {"engines": int(typical["split_engines"]) if typed else 0, "aerials": int(typical["split_aerials"]) if typed else 0,
              "all_purpose": 0 if typed else total}
    counts.update({name: int(typical[name]) for name in UNIT_CLASSES[2:]})
    return counts


def printed_requirement_in_classes(matrix_row: pd.Series) -> dict:
    """A printed matrix row counted in the classes of this step.

    suppression_total = E + APU + ARL + TW1 + NT (NT, a non-transport unit, is usually an engine: an assumption);
    aerials = ARL + TW1 (an "at least" count); squads = SQ + SQ1; rescues = R + RO; chiefs = DC; hazmat = HZ2;
    brush = BR. St6N (airport crash trucks) and DOF (state forestry) are not counted.

    Input:  one row of the fire matrix with a unit list.
    Output: dict with the keys of CLASSES_COMPARED_WITH_PRINTED, e.g. {"suppression_total": 3, "aerials": 1, ...}.

    Example:
        >>> printed_requirement_in_classes(fire_matrix.loc[fire_matrix["sub_type"] == "Residential (single-family), Chimney"].iloc[0])
        {'suppression_total': 3, 'aerials': 1, 'squads': 1, 'rescues': 1, 'chiefs': 2, 'hazmat': 0, 'brush': 0}
    """
    count = {role: printed_count(matrix_row, role) for role in FIRE_MATRIX_ROLES}
    return {"suppression_total": count["E"] + count["APU"] + count["ARL"] + count["TW1"] + count["NT"],
            "aerials": count["ARL"] + count["TW1"], "squads": count["SQ"] + count["SQ1"], "rescues": count["R"] + count["RO"],
            "chiefs": count["DC"], "hazmat": count["HZ2"], "brush": count["BR"]}


def compare_with_printed(typical: dict, printed: dict) -> dict:
    """Class-by-class agreement of typical units sent with a printed row: aerials at least, the rest equal.

    Input:  typical, dict from typical_counts_by_class (or the typical_* values of an inferred row);
            printed, dict from printed_requirement_in_classes.
    Output: dict class -> bool for CLASSES_COMPARED_WITH_PRINTED.

    Example:
        >>> compare_with_printed({"suppression_total": 2, "aerials": 1, "squads": 0, "rescues": 1, "chiefs": 0,
        ...                       "hazmat": 0, "brush": 0},
        ...                      {"suppression_total": 2, "aerials": 1, "squads": 0, "rescues": 0, "chiefs": 0,
        ...                       "hazmat": 0, "brush": 0})["rescues"]          # False
    """
    return {name: typical[name] >= printed[name] if name == "aerials" else typical[name] == printed[name]
            for name in CLASSES_COMPARED_WITH_PRINTED}


def find_printed_row(fire_matrix: pd.DataFrame, protocol: str, sub_type: str) -> pd.Series:
    """The one printed row with this protocol and sub-type (error if absent or ambiguous).

    Input:  fire_matrix; protocol ("F69"); sub_type as printed ("Residential (single-family), Chimney").
    Output: that row (Series).

    Example:
        >>> find_printed_row(fire_matrix, "F67", "Small Brush Fire")["requirement_text"]      # '1APU'
    """
    found = fire_matrix[(fire_matrix["protocol"] == protocol) & (fire_matrix["sub_type"] == sub_type)]
    assert len(found) == 1, f"{protocol} / {sub_type}: {len(found)} printed rows"
    return found.iloc[0]


def printed_rows_matching_units(fire_matrix: pd.DataFrame, protocol: str, typical: dict) -> list[str]:
    """Printed rows of a protocol (with a unit list, not modifiers) that the typical units sent agree with.

    Input:  fire_matrix; protocol ("F77"); typical, dict as from typical_counts_by_class.
    Output: list of sub-type names, e.g. ["High Mechanism, Ejection, vs pedestrian/bike/MC", ...]; empty when none.

    Example:
        >>> printed_rows_matching_units(fire_matrix, "F56", {"suppression_total": 1, "aerials": 1, "squads": 0,
        ...                             "rescues": 0, "chiefs": 0, "hazmat": 0, "brush": 0})
        ['Elevator Malfunction, Unknown situation']
    """
    candidates = fire_matrix[(fire_matrix["protocol"] == protocol) & ~fire_matrix["is_modifier"] & fire_matrix["n_e"].notna()]
    return [row["sub_type"] + (f" [under: {row['parent_sub_type']}]" if pd.notna(row["parent_sub_type"]) else "")
            for _, row in candidates.iterrows()
            if requirement_slots(row) and all(compare_with_printed(typical, printed_requirement_in_classes(row)).values())]


def build_call_sub_types(incident_classes: pd.DataFrame, fire_matrix: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per normalized problem text, with the printed GFR sub-type it corresponds to and why.

    Every fire and rescue text with at least 20 GFR incidents (all months) gets the proposal in PROBLEM_TEXT_MAPPING,
    and so does every structure-fire text listed there with fewer. The note adds the units GFR typically sends for
    that text and whether they agree with the proposed row (a text with no GFR incident gets no such comparison);
    where they agree with a different row, the text-based row is kept and the note says so. Other texts are not mapped.

    Input:  incident_classes from count_units_by_class; fire_matrix.
    Output: DataFrame, one row per problem text: problem_text, protocol, n_incidents_gfr, n_incidents_outside_gfr
            (all months), matrix_protocol ("F67" for F82 texts), matrix_sub_type (printed row, empty if none),
            mapping_basis ("text", "units sent" or "none"), mapping_note.

    Example:
        >>> call_sub_types = build_call_sub_types(incident_classes, fire_matrix, verbose=False)
        >>> call_sub_types.set_index("problem_text").loc["F69 Multi Res", "matrix_sub_type"]
        'High Rise, Commercial, Industrial, Apartments'
    """
    grouped = incident_classes.groupby("problem_text")
    counts = pd.DataFrame({"protocol": grouped["protocol"].first(),
                           "n_incidents_gfr": grouped["outside_gfr"].apply(lambda flags: int((~flags).sum())),
                           "n_incidents_outside_gfr": grouped["outside_gfr"].sum().astype(int)})
    to_map = counts[counts["protocol"].str.startswith("F", na=False) & (counts["n_incidents_gfr"] >= MIN_GFR_INCIDENTS_FOR_MAPPING)]
    unmapped = sorted(set(to_map.index) - set(PROBLEM_TEXT_MAPPING))
    assert not unmapped, f"problem texts without a proposed mapping: {unmapped}"
    gfr_incidents = incident_classes[~incident_classes["outside_gfr"]]
    rows = []
    for text, row in counts.iterrows():
        if text in PROBLEM_TEXT_MAPPING and row["n_incidents_gfr"] == 0:   # nothing sent inside GFR to compare with
            matrix_protocol, sub_type, basis, reading = PROBLEM_TEXT_MAPPING[text]
            note = f"{reading} No GFR incident, so the units sent are not compared with the printed row."
        elif text in PROBLEM_TEXT_MAPPING:
            matrix_protocol, sub_type, basis, reading = PROBLEM_TEXT_MAPPING[text]
            typical = typical_counts_by_class(gfr_incidents[gfr_incidents["problem_text"] == text])
            sent = describe_class_counts(typical_to_requirement_counts(typical))
            note = f"{reading} GFR typically sends {sent} (most frequent count per class, all months)."
            lookup_protocol = matrix_protocol or row["protocol"]
            matching = printed_rows_matching_units(fire_matrix, lookup_protocol, typical)
            if sub_type:
                printed_row = find_printed_row(fire_matrix, matrix_protocol, sub_type)
                agreement = compare_with_printed(typical, printed_requirement_in_classes(printed_row))
                if all(agreement.values()):
                    note += f" This agrees with the printed row ({printed_row['requirement_text']})."
                else:
                    differing = ", ".join(name for name, agrees in agreement.items() if not agrees)
                    note += f" This differs from the printed row ({printed_row['requirement_text']}) in: {differing}."
                    if matching:
                        note += f" The units agree instead with: {'; '.join(matching)}. The text-based row is kept."
            elif matching:
                note += f" Printed rows that agree with the units: {'; '.join(matching)}."
        else:
            matrix_protocol, sub_type, basis = "", "", "none"
            if not str(row["protocol"]).startswith("F"):
                note = "Not mapped: medical or uncoded text (the medical matrix is keyed by determinant level)."
            else:
                note = f"Not reviewed: {row['n_incidents_gfr']} GFR incidents, fewer than {MIN_GFR_INCIDENTS_FOR_MAPPING}."
        rows.append({"problem_text": text, "protocol": row["protocol"], "n_incidents_gfr": row["n_incidents_gfr"],
                     "n_incidents_outside_gfr": row["n_incidents_outside_gfr"], "matrix_protocol": matrix_protocol,
                     "matrix_sub_type": sub_type, "mapping_basis": basis, "mapping_note": note})
    call_sub_types = pd.DataFrame(rows).astype({"problem_text": "string", "protocol": "string", "matrix_protocol": "string",
                                                "matrix_sub_type": "string", "mapping_basis": "string", "mapping_note": "string"})
    if verbose:
        print(f"problem texts {len(call_sub_types)} | proposed mappings {len(PROBLEM_TEXT_MAPPING)}:",
              call_sub_types["mapping_basis"].value_counts().to_dict(), "\n")
    show_table("call sub-types", call_sub_types, verbose)
    return call_sub_types


def build_inferred_requirements(incident_classes: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """The typical units sent per class for each problem text and scope, read from October 2024 to March 2025.

    Typical = the most frequent count (ties to the smaller). Only problem texts with at least 20 incidents in the
    scope and period get a row. share_meeting_typical tells how often the typical count was reached in every class.
    The suppression slots of the row follow the reading rule of typical_to_requirement_counts: as many as the typical
    suppression total, typed by the most frequent (engines, aerials) split when it covers MIN_SPLIT_SHARE of the
    incidents with that total, all-purpose otherwise.

    Input:  incident_classes from count_units_by_class.
    Output: DataFrame, one row per (problem text, scope): problem_text, protocol, scope ("GFR", "outside GFR",
            "outside GFR, city COUNTY"), n_incidents, typical_engines ... typical_other (int), typical_suppression_total
            (most frequent engines + aerials, which can differ from the sum of the two typical counts),
            incidents_with_total (incidents with that total), split_engines and split_aerials (the most frequent split
            among them), split_share (0-1), slot_engines, slot_aerials and slot_all_purpose (the suppression slots of
            the requirement), share_meeting_typical (0-1).

    Example:
        >>> inferred = build_inferred_requirements(incident_classes, verbose=False)
        >>> inferred.query("problem_text == 'F69 Multi Res' and scope == 'GFR'")["typical_aerials"].item()   # 2
    """
    inference = incident_classes[incident_classes["period"] == "inference"]
    rows = []
    for scope in SCOPES:
        selected = inference[select_scope(inference, scope)]
        for text, incidents in selected.groupby("problem_text"):
            if len(incidents) < MIN_INCIDENTS_FOR_INFERENCE:
                continue
            typical = typical_counts_by_class(incidents)
            slots = typical_to_requirement_counts(typical)
            reached = np.logical_and.reduce([incidents[f"n_{name}"] >= typical[name] for name in UNIT_CLASSES])
            rows.append({"problem_text": text, "protocol": incidents["protocol"].iloc[0], "scope": scope,
                         "n_incidents": len(incidents), **{f"typical_{name}": typical[name] for name in UNIT_CLASSES},
                         "typical_suppression_total": typical["suppression_total"],
                         **{name: typical[name] for name in ["incidents_with_total", "split_engines", "split_aerials", "split_share"]},
                         "slot_engines": slots["engines"], "slot_aerials": slots["aerials"], "slot_all_purpose": slots["all_purpose"],
                         "share_meeting_typical": reached.mean()})
    inferred = pd.DataFrame(rows).astype({"problem_text": "string", "protocol": "string", "scope": "string"})
    if verbose:
        print("inferred requirements per scope:", inferred["scope"].value_counts().to_dict(), "\n")
    show_table("inferred requirements", inferred, verbose)
    return inferred


def build_matrix_inference_check(inferred: pd.DataFrame, call_sub_types: pd.DataFrame, fire_matrix: pd.DataFrame,
                                 verbose: bool = VERBOSE) -> pd.DataFrame:
    """Calibration on GFR: does the requirement read from the units sent recover the printed row?

    For every GFR row of the inferred requirements whose problem text maps to a printed sub-type, the printed row is
    counted in classes and compared class by class: suppression total equal, aerials at least the printed number,
    squads, rescues, chiefs, hazmat and brush equal. Recovered = every class agrees. Misses get a likely reason.
    Mappings chosen by the units sent recover their row by construction; the rate is also given for text mappings.

    Input:  inferred from build_inferred_requirements; call_sub_types; fire_matrix.
    Output: DataFrame, one row per checked problem text: problem_text, matrix_protocol, matrix_sub_type,
            mapping_basis, requirement_text, n_incidents, printed_<class> and inferred_<class> (int) and <class>_agrees
            (bool) for each compared class, recovered (bool), differences (text, e.g. "rescues: printed 0, inferred 1"),
            likely_reason (text, empty when recovered).

    Example:
        >>> check = build_matrix_inference_check(inferred, call_sub_types, fire_matrix, verbose=False)
        >>> round(check["recovered"].mean(), 2)                   # share of GFR rows recovered
    """
    mapped = call_sub_types[call_sub_types["matrix_sub_type"].fillna("") != ""]
    gfr = inferred[inferred["scope"] == "GFR"].merge(mapped[["problem_text", "matrix_protocol", "matrix_sub_type", "mapping_basis"]],
                                                     on="problem_text")
    rows = []
    for _, row in gfr.iterrows():
        printed_row = find_printed_row(fire_matrix, row["matrix_protocol"], row["matrix_sub_type"])
        printed = printed_requirement_in_classes(printed_row)
        typical = {name: row[f"typical_{name}"] for name in CLASSES_COMPARED_WITH_PRINTED}
        agreement = compare_with_printed(typical, printed)
        differences = "; ".join(f"{name}: printed {'at least ' if name == 'aerials' else ''}{printed[name]}, inferred {typical[name]}"
                                for name, agrees in agreement.items() if not agrees)
        record = {"problem_text": row["problem_text"], "matrix_protocol": row["matrix_protocol"],
                  "matrix_sub_type": row["matrix_sub_type"], "mapping_basis": row["mapping_basis"],
                  "requirement_text": printed_row["requirement_text"], "n_incidents": row["n_incidents"]}
        for name in CLASSES_COMPARED_WITH_PRINTED:
            record.update({f"printed_{name}": printed[name], f"inferred_{name}": typical[name], f"{name}_agrees": agreement[name]})
        recovered = all(agreement.values())
        record.update({"recovered": recovered, "differences": differences,
                       "likely_reason": "" if recovered else MISS_REASONS.get(row["problem_text"], "not yet explained")})
        rows.append(record)
    check = pd.DataFrame(rows)
    if verbose:
        by_text = check[check["mapping_basis"] == "text"]
        print(f"GFR problem texts checked: {len(check)} | recovered {int(check['recovered'].sum())} ({check['recovered'].mean():.0%}); "
              f"text mappings only: {int(by_text['recovered'].sum())} of {len(by_text)} ({by_text['recovered'].mean():.0%})")
        print("class-by-class agreement:", {name: f"{check[f'{name}_agrees'].mean():.0%}" for name in CLASSES_COMPARED_WITH_PRINTED})
        print("misses:")
        for _, miss in check[~check["recovered"]].iterrows():
            print(f"  {miss['problem_text']} -> {miss['matrix_sub_type']} ({miss['requirement_text']}): {miss['differences']}. "
                  f"Likely reason: {miss['likely_reason']}")
        print()
    show_table("matrix inference check (GFR)", check, verbose)
    return check


def county_requirement_row(protocol: str, problem_text: str, sub_type: str, area: str, scope: str, counts: dict,
                           aerial_if_available: bool, requirement_text: str, source: str, n_incidents, note: str) -> dict:
    """One row of the county response matrix, with a count for every class plus all-purpose units.

    Input:  the row's fields; counts, dict class (UNIT_CLASSES or "all_purpose") -> int (missing classes count 0).
    Output: dict with keys protocol, problem_text, sub_type, area, scope, n_engines, n_aerials, n_all_purpose,
            n_squads ... n_other, aerial_if_available, requirement_text, source, n_incidents, note.

    Example:
        >>> county_requirement_row("F69", "", "Structure fire", "Hydrant Area", "outside GFR", {"engines": 2}, True,
        ...                        "2 engines", SOURCE_DOCUMENT, pd.NA, "")["n_engines"]       # 2
    """
    return {"protocol": protocol, "problem_text": problem_text, "sub_type": sub_type, "area": area, "scope": scope,
            "n_engines": counts.get("engines", 0), "n_aerials": counts.get("aerials", 0), "n_all_purpose": counts.get("all_purpose", 0),
            **{f"n_{name}": counts.get(name, 0) for name in UNIT_CLASSES if name not in ("engines", "aerials")},
            "aerial_if_available": aerial_if_available, "requirement_text": requirement_text, "source": source,
            "n_incidents": n_incidents, "note": note}


def build_county_response_matrix(inferred: pd.DataFrame, call_sub_types: pd.DataFrame, fire_matrix: pd.DataFrame,
                                 incident_classes: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Required units per call type outside GFR jurisdiction (the unincorporated county and the municipalities).

    Three sources, named in the source column: the ACFR audit's three structure-fire plans (one row per area);
    the units typically sent outside GFR from October 2024 to March 2025, for every problem text with at least 20
    incidents (also kept for structure fires, to compare with the plans); and, for texts mapped to a printed GFR
    sub-type but with fewer incidents outside GFR, the GFR row with the squad removed and aerial units turned into
    all-purpose units. Inferred rows take the suppression slots of the reading rule (typical_to_requirement_counts):
    the typical suppression total, typed by the usual (engines, aerials) split when it covers MIN_SPLIT_SHARE of the
    incidents with that total, all-purpose units otherwise ("3 all-purpose units" when three units are sent in changing
    mixes of engines and aerial units).

    Input:  inferred; call_sub_types; fire_matrix; incident_classes (for the incident counts of assumed rows).
    Output: DataFrame: protocol, problem_text (empty on audit rows), sub_type, area ("all" or an audit area), scope
            ("outside GFR" or "outside GFR, city COUNTY"), n_engines, n_aerials, n_all_purpose, n_squads, n_rescues,
            n_chiefs, n_tankers, n_brush, n_hazmat, n_other_special_rescue, n_other (int), aerial_if_available (bool,
            audit "1 truck (if available)"), requirement_text (verbatim on audit rows, else in words), source,
            n_incidents (inference-period incidents behind the row; missing on audit rows), note.

    Example:
        >>> county = build_county_response_matrix(inferred, call_sub_types, fire_matrix, incident_classes, verbose=False)
        >>> county["source"].value_counts()
    """
    sub_type_of = call_sub_types.set_index("problem_text")["matrix_sub_type"].fillna("")
    rows = []
    for plan in AUDIT_RESPONSE_PLANS:
        rows.append(county_requirement_row(
            "F69", "", "Structure fire", plan["area"], "outside GFR", plan["counts"], plan["conditional_units"] == "aerials",
            plan["plan_text"], SOURCE_DOCUMENT, pd.NA,
            f"Personnel {plan['personnel']}. Applied to the problem texts {', '.join(AUDIT_STRUCTURE_FIRE_TEXTS)}. {AUDIT_NOTE}"))
    for _, row in inferred[inferred["scope"] != "GFR"].iterrows():
        counts = typical_to_requirement_counts({**{name: row[f"typical_{name}"] for name in UNIT_CLASSES},
                                                "suppression_total": row["typical_suppression_total"],
                                                **{name: row[name] for name in ["split_engines", "split_aerials", "split_share"]}})
        note = "" if row["scope"] == "outside GFR" else "Unincorporated county only (city COUNTY)."
        note += (f" Suppression total {row['typical_suppression_total']}: split {row['split_engines']} engines + "
                 f"{row['split_aerials']} aerial units at {row['split_share']:.0%} of the {row['incidents_with_total']} incidents "
                 f"with that total.")
        if row["problem_text"] in AUDIT_STRUCTURE_FIRE_TEXTS:
            note += " Structure fire: kept beside the audit plans for comparison."
        rows.append(county_requirement_row(
            row["protocol"], row["problem_text"], sub_type_of.get(row["problem_text"], ""), "all", row["scope"], counts,
            False, describe_class_counts(counts), SOURCE_INFERRED, int(row["n_incidents"]), note.strip()))
    inferred_outside = set(inferred.loc[inferred["scope"] == "outside GFR", "problem_text"])
    inference_outside = incident_classes[(incident_classes["period"] == "inference") & incident_classes["outside_gfr"]]
    for _, row in call_sub_types[call_sub_types["matrix_sub_type"].fillna("") != ""].iterrows():
        if row["problem_text"] in inferred_outside or row["problem_text"] in AUDIT_STRUCTURE_FIRE_TEXTS:
            continue
        printed_row = find_printed_row(fire_matrix, row["matrix_protocol"], row["matrix_sub_type"])
        count = {role: printed_count(printed_row, role) for role in FIRE_MATRIX_ROLES}
        counts = {"engines": count["E"], "all_purpose": count["APU"] + count["ARL"] + count["TW1"] + count["NT"],
                  "rescues": count["R"] + count["RO"], "chiefs": count["DC"], "hazmat": count["HZ2"], "brush": count["BR"]}
        removed = [f"{count[role]} {role}" for role in ["SQ", "SQ1"] if count[role]]
        note = (f"Printed GFR row {row['matrix_protocol']} '{row['matrix_sub_type']}': {printed_row['requirement_text']}."
                f"{' Removed: ' + ', '.join(removed) + '.' if removed else ''} ARL, TW1 and NT counted as all-purpose units.")
        rows.append(county_requirement_row(
            row["protocol"], row["problem_text"], row["matrix_sub_type"], "all", "outside GFR", counts, False,
            describe_class_counts({name: counts.get(name, 0) for name in ["engines", "aerials", "all_purpose"] + UNIT_CLASSES[2:]}),
            SOURCE_ASSUMED, int((inference_outside["problem_text"] == row["problem_text"]).sum()), note))
    county = pd.DataFrame(rows)
    count_columns = [column for column in county.columns if column.startswith("n_")]
    county[count_columns] = county[count_columns].astype("Int64")
    county = county.astype({column: "string" for column in ["protocol", "problem_text", "sub_type", "area", "scope",
                                                            "requirement_text", "source", "note"]})
    if verbose:
        print("county matrix rows by source and scope:")
        print(pd.crosstab(county["source"], county["scope"]), "\n")
    show_table("county response matrix", county, verbose)
    return county


def meets_class_requirement(incidents: pd.DataFrame, requirement: pd.Series, include_conditional: bool) -> pd.Series:
    """Whether each incident's units meet a county requirement counted in classes.

    Engines and aerials must reach their own counts; the spare engines and aerials together must cover the
    all-purpose units; every other class must reach its count. A truck marked "(if available)" is required only
    when include_conditional is True.

    Input:  rows of incident_classes; one row of the county matrix; include_conditional (bool).
    Output: bool Series, same index as incidents.

    Example:
        >>> meets_class_requirement(incident_classes.head(3), county.iloc[1], include_conditional=False).tolist()
    """
    need = {name: int(requirement[f"n_{name}"]) for name in UNIT_CLASSES + ["all_purpose"]}
    if requirement["aerial_if_available"] and not include_conditional:
        need["aerials"] = 0
    spare_engines = incidents["n_engines"] - need["engines"]
    spare_aerials = incidents["n_aerials"] - need["aerials"]
    met = (spare_engines >= 0) & (spare_aerials >= 0) & (spare_engines + spare_aerials >= need["all_purpose"])
    for name in UNIT_CLASSES[2:]:
        met &= incidents[f"n_{name}"] >= need[name]
    return met


def build_recorded_vs_county_matrix(incident_classes: pd.DataFrame, county: pd.DataFrame, call_sub_types: pd.DataFrame,
                                    fire_matrix: pd.DataFrame, unit_responses: pd.DataFrame, units: pd.DataFrame,
                                    verbose: bool = VERBOSE) -> pd.DataFrame:
    """Check months only (April to September 2025): how often the units sent meet the requirement of their text.

    Outside GFR (and the unincorporated part alone), each county-matrix row is checked on the incidents of its
    problem text and scope; structure fires are checked against each of the three audit plans, per text and pooled,
    since an incident cannot yet be placed in an area. Inside GFR, each mapped text is checked against its printed
    row with the slot matching of check_incident_requirements (each unit fills one slot).

    Input:  incident_classes; county; call_sub_types; fire_matrix; unit_responses and units (matrix roles for GFR).
    Output: DataFrame: scope, protocol, problem_text ("all audit structure-fire texts" for pooled rows), requirement_source,
            area, requirement_text, n_incidents (denominator), n_met (numerator), share_met (0-1), n_met_with_truck and
            share_met_with_truck (audit rows whose truck is "if available": the truck counted as required; else missing).

    Example:
        >>> recorded = build_recorded_vs_county_matrix(incident_classes, county, call_sub_types, fire_matrix,
        ...                                            unit_responses, units, verbose=False)
        >>> recorded.query("problem_text == 'F69 Resd Struc Fire'")[["scope", "requirement_source", "area", "share_met"]]
    """
    check = incident_classes[incident_classes["period"] == "check"]
    rows = []

    def add(scope, protocol, text, requirement, incidents, source, area, requirement_text):
        """Append one result row. Input: labels, the county requirement row (or None), the incidents checked. Output: None.
        Example: add("outside GFR", "F69", "F69 Multi Res", county.iloc[0], incidents, SOURCE_DOCUMENT, "Hydrant Area", "...")."""
        met = meets_class_requirement(incidents, requirement, include_conditional=False)
        with_truck = meets_class_requirement(incidents, requirement, True) if requirement["aerial_if_available"] else None
        rows.append({"scope": scope, "protocol": protocol, "problem_text": text, "requirement_source": source, "area": area,
                     "requirement_text": requirement_text, "n_incidents": len(incidents), "n_met": int(met.sum()),
                     "share_met": met.mean() if len(incidents) else np.nan,
                     "n_met_with_truck": int(with_truck.sum()) if with_truck is not None else pd.NA,
                     "share_met_with_truck": with_truck.mean() if with_truck is not None and len(incidents) else np.nan})

    for _, requirement in county.iterrows():
        if requirement["source"] == SOURCE_DOCUMENT:
            for scope in SCOPES[1:]:
                in_scope = check[select_scope(check, scope)]
                structure = in_scope[in_scope["problem_text"].isin(AUDIT_STRUCTURE_FIRE_TEXTS)]
                add(scope, "F69", "all audit structure-fire texts", requirement, structure, SOURCE_DOCUMENT,
                    requirement["area"], requirement["requirement_text"])
                for text, incidents in structure.groupby("problem_text"):
                    add(scope, "F69", text, requirement, incidents, SOURCE_DOCUMENT, requirement["area"], requirement["requirement_text"])
            continue
        in_scope = check[select_scope(check, requirement["scope"])]
        incidents = in_scope[in_scope["problem_text"] == requirement["problem_text"]]
        add(requirement["scope"], requirement["protocol"], requirement["problem_text"], requirement, incidents,
            requirement["source"], requirement["area"], requirement["requirement_text"])

    gfr_check = check[~check["outside_gfr"]]
    role_rows = unit_responses[unit_responses["incident_id"].isin(gfr_check["incident_id"])].merge(
        units[["unit_id", "matrix_role"]], on="unit_id")
    role_sets = role_rows.groupby("incident_id")["matrix_role"].apply(
        lambda roles: [set(role.split(";")) if isinstance(role, str) and role else set() for role in roles])
    for _, mapping in call_sub_types[call_sub_types["matrix_sub_type"].fillna("") != ""].iterrows():
        incident_ids = gfr_check.loc[gfr_check["problem_text"] == mapping["problem_text"], "incident_id"]
        printed_row = find_printed_row(fire_matrix, mapping["matrix_protocol"], mapping["matrix_sub_type"])
        slots = requirement_slots(printed_row)
        met = pd.Series([units_satisfy_requirement(role_sets[incident_id], slots) for incident_id in incident_ids], dtype=bool)
        rows.append({"scope": "GFR", "protocol": mapping["protocol"], "problem_text": mapping["problem_text"],
                     "requirement_source": SOURCE_PRINTED_GFR, "area": "all",
                     "requirement_text": f"{mapping['matrix_sub_type']}: {printed_row['requirement_text']}",
                     "n_incidents": len(met), "n_met": int(met.sum()), "share_met": met.mean() if len(met) else np.nan,
                     "n_met_with_truck": pd.NA, "share_met_with_truck": np.nan})
    recorded = pd.DataFrame(rows)
    recorded[["n_met_with_truck"]] = recorded[["n_met_with_truck"]].astype("Int64")
    show_table("recorded against the county matrix (check months)", recorded, verbose)
    return recorded


def build_structure_fire_tankers_by_place(incident_classes: pd.DataFrame, unit_responses: pd.DataFrame,
                                          units: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Among structure fires outside GFR (all months), the share with at least one tanker sent, by place.

    Two groupings: the incident's city value, and the home station of the first-arriving suppression unit (engine,
    quint, truck, tower or ladder). No area is assigned; the table is meant to show whether hydrant and non-hydrant
    areas can be told apart from the records.

    Input:  incident_classes; unit_responses; units (unit_id, category, home_station).
    Output: DataFrame: grouping ("city" or "home station of first-arriving suppression unit"), place (city value or
            station id; "no station within 150 m (E40)" when the unit has no station; "no suppression unit arrived"),
            n_incidents, n_with_tanker, share_with_tanker (0-1).

    Example:
        >>> tankers = build_structure_fire_tankers_by_place(incident_classes, unit_responses, units, verbose=False)
        >>> tankers[tankers["grouping"] == "city"].head()
    """
    structure = incident_classes[incident_classes["outside_gfr"] & incident_classes["problem_text"].isin(AUDIT_STRUCTURE_FIRE_TEXTS)].copy()
    arrivals = unit_responses[unit_responses["incident_id"].isin(structure["incident_id"]) & unit_responses["arrived_at"].notna()]
    arrivals = arrivals.merge(units[["unit_id", "category", "home_station"]], on="unit_id")
    first = (arrivals[arrivals["category"] == FIRE_SUPPRESSION_CATEGORY].sort_values("arrived_at")
             .drop_duplicates("incident_id").set_index("incident_id"))
    station = first["home_station"].fillna("no station within 150 m (" + first["unit_id"] + ")")
    structure["first_arriving_home_station"] = structure["incident_id"].map(station).fillna("no suppression unit arrived")
    structure["with_tanker"] = structure["n_tankers"] > 0
    rows = []
    for grouping, column in [("city", "city"), ("home station of first-arriving suppression unit", "first_arriving_home_station")]:
        summary = structure.groupby(structure[column].fillna("(missing)"))["with_tanker"].agg(["size", "sum", "mean"])
        for place, values in summary.sort_values("size", ascending=False).iterrows():
            rows.append({"grouping": grouping, "place": place, "n_incidents": int(values["size"]),
                         "n_with_tanker": int(values["sum"]), "share_with_tanker": values["mean"]})
    tankers = pd.DataFrame(rows)
    if verbose:
        print(f"structure fires outside GFR (all months): {len(structure)}, with a tanker: {structure['with_tanker'].mean():.0%}\n")
    show_table("structure fires with a tanker, by place", tankers, verbose)
    return tankers


def count_engine_tanker_same_home(unit_responses: pd.DataFrame, units: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Engines and tankers with the same home sent to the same incident, and whether both then arrived.

    Bears on the audit's remark that an engine and a tanker of one station are cross-staffed: if they are, both
    should rarely show an arrival at one incident. Same home = home positions within 150 m.

    Input:  unit_responses; units (unit_id, unit_type, home_station, home_lon, home_lat).
    Output: DataFrame, one row per engine-tanker pair with a shared home: engine_id, tanker_id, home_station,
            n_incidents_both_sent, n_both_arrived, n_engine_only_arrived, n_tanker_only_arrived, n_neither_arrived.

    Example:
        >>> pairs = count_engine_tanker_same_home(unit_responses, units, verbose=False)
        >>> pairs[["n_incidents_both_sent", "n_both_arrived"]].sum()
    """
    located = units[units["home_lon"].notna()].reset_index(drop=True)
    points = to_metric_points(located["home_lon"], located["home_lat"])
    engines = located.index[located["unit_type"] == "E"]
    tankers = located.index[located["unit_type"] == "TK"]
    arrived = unit_responses.set_index(["incident_id", "unit_id"])["arrived_at"].notna()
    sent_by_unit = unit_responses.groupby("unit_id")["incident_id"].apply(set)
    rows = []
    for engine in engines:
        for tanker in tankers:
            if points.iloc[engine].distance(points.iloc[tanker]) > AT_STATION_RADIUS_M:
                continue
            engine_id, tanker_id = located.loc[engine, "unit_id"], located.loc[tanker, "unit_id"]
            shared = sent_by_unit.get(engine_id, set()) & sent_by_unit.get(tanker_id, set())
            engine_arrived = [arrived[(incident, engine_id)] for incident in shared]
            tanker_arrived = [arrived[(incident, tanker_id)] for incident in shared]
            pairs = list(zip(engine_arrived, tanker_arrived))
            rows.append({"engine_id": engine_id, "tanker_id": tanker_id, "home_station": located.loc[engine, "home_station"],
                         "n_incidents_both_sent": len(shared), "n_both_arrived": pairs.count((True, True)),
                         "n_engine_only_arrived": pairs.count((True, False)), "n_tanker_only_arrived": pairs.count((False, True)),
                         "n_neither_arrived": pairs.count((False, False))})
    pairs = pd.DataFrame(rows)
    if verbose:
        totals = pairs.drop(columns=["engine_id", "tanker_id", "home_station"]).sum()
        print("engine-tanker pairs with a shared home:", len(pairs), "| totals:", totals.to_dict(), "\n")
    show_table("engine and tanker of one home sent together", pairs, verbose)
    return pairs


# =============================================================================================
# Column checks
# =============================================================================================
TIME = "local wall-clock datetime (America/New_York, no zone)"
DEG = "decimal degrees, WGS84"
COLUMN_DICTIONARY = {   # (unit or format, meaning) for every column of every table
    "unit_responses": {
        "unit_id": ("text", "Unit radio name as recorded (source Unit), e.g. E3, R30, CR6-1"),
        "incident_id": ("text MMDDYY-NNNN", "CAD incident number (source Incident_Number)"),
        "call_received_at": (TIME, "First call-taking keystroke (source Time_FirstCallTakingKeystroke)"),
        "incident_lon": (DEG, "Incident longitude (source GIS_LONG); a recorded 0 is set missing"),
        "incident_lat": (DEG, "Incident latitude (source GIS_LAT); a recorded 0 is set missing"),
        "protocol": ("text E## or F##", "Card number at the start of the problem text: E = medical (EMD), F = fire (EFD)"),
        "priority": ("Low / Moderate / High / Special", "First level word of the Appendix E risk level of the matched call code; merged from call codes"),
        "problem": ("text", "CAD problem text verbatim (source Problem); carries the determinant and, for many fire codes, the sub-type"),
        "jurisdiction": ("GFR / ACFR", "Jurisdiction of the incident location (source Jurisdiction), not the unit's agency"),
        "map_area": ("text code", "CAD map area of the incident (source Map_Area)"),
        "city": ("text", "City recorded for the incident (source City); COUNTY = unincorporated"),
        "zip_code": ("5-digit ZIP", "ZIP code recorded for the incident (source Zip_Code)"),
        "incident_created_at": (TIME, "Source Response_Date; inferred to be the creation time of the CAD incident (median 29 s after the first keystroke); meaning not documented"),
        "incident_closed_at": (TIME, "Incident closed in CAD (source Time_CallClosed)"),
        "dispatched_at": (TIME, "Unit assigned to the incident (source Time_Assigned)"),
        "enroute_at": (TIME, "Unit en route (source Time_Enroute)"),
        "staged_at": (TIME, "Unit staged short of the scene (source Time_Staged); missing for most rows"),
        "arrived_at": (TIME, "Unit arrived at the scene (source Time_Arrived_At_Scene); missing when it never arrived"),
        "departed_scene_at": (TIME, "Unit left the scene (source Time_Depart_Scene), mostly transports"),
        "arrived_destination_at": (TIME, "Unit arrived at its destination, e.g. a hospital (source Time_Arrive_Destination)"),
        "cleared_at": (TIME, "Unit cleared, available again (source Time_Call_Cleared)"),
        "unit_lon_at_dispatch": (DEG, "Unit longitude when assigned (source Longitude_At_Assign_Time / 1e6, sign restored)"),
        "unit_lat_at_dispatch": (DEG, "Unit latitude when assigned (source Latitude_At_Assign_Time / 1e6)"),
        "source_object_id": ("integer", "Row id of the published feature service (source OBJECTID), for tracing a row back"),
    },
    "units": {
        "unit_id": ("text", "Unit radio name"),
        "unit_type": ("text", "Leading letters of unit_id (E, Q, TW, ...)"),
        "category": ("one of 8 labels", "Unit category of framework Section 5.3"),
        "category_evidence": ("text", "Whether the prefix is named in Section 5.3 or placed by matching its counts (inferred)"),
        "agency": ("GFR / ACFR / non-GFR / unknown", "Agency running the unit; non-GFR = ACFR or a municipal or contract department"),
        "agency_evidence": ("text", "Rule or inference behind agency"),
        "home_station": ("station id", "Station within 150 m of the unit's home position; missing when none"),
        "home_station_source": ("text", "Where home_station comes from (earlier engine table, or inferred with the share of dispatches in the modal cell)"),
        "home_lon": (DEG, "Home position: mean dispatch position in the unit's most frequent 100 m cell"),
        "home_lat": (DEG, "Home position latitude, as home_lon"),
        "matrix_role": ("roles joined by ;", "Response-matrix roles the unit can fill (abbreviations of printed page 139)"),
        "role_evidence": ("text", "Per role: 'document p139' with the definition, or 'inferred' with the reason"),
        "possible_same_vehicle_as": ("text", "Ids at the same home and of the same category that share <= 10% of active days; inferred, not merged"),
        "first_seen": (TIME, "First dispatch of the unit in FY2025"),
        "last_seen": (TIME, "Last dispatch of the unit in FY2025"),
        "n_responses": ("count", "Rows of the unit in unit_responses"),
    },
    "incidents": {
        "incident_id": ("text MMDDYY-NNNN", "CAD incident number"),
        "n_units_sent": ("count", "Units sent (rows in unit_responses); equals the sum of the eight category counts"),
        **{f"n_{category}": ("count", f"Units of category {category} sent") for category in CATEGORY_ORDER},
        "first_unit_arrived_at": (TIME, "Earliest arrival of any unit"),
        "first_suppression_arrived_at": (TIME, "Arrival of the first fire-suppression unit (E, Q, TW, L, TR)"),
        "second_suppression_arrived_at": (TIME, "Arrival of the second fire-suppression unit"),
        "third_suppression_arrived_at": (TIME, "Arrival of the third fire-suppression unit"),
    },
    "response_matrix": {
        "protocol": ("text F##", "Fire call type (EFD card)"),
        "protocol_name": ("text", "Call-type name as printed"),
        "agreement_tag": ("text", "Agreement / plan named in the protocol header, e.g. GFR AA (CAD response plan)"),
        "sub_type": ("text", "Sub-type as printed (left column)"),
        "parent_sub_type": ("text", "For a row printed indented: the row it belongs to; '(all sub-types)' for 'Any ...' rows"),
        "requirement_text": ("text", "Units required, verbatim (right column)"),
        **{f"n_{role.lower()}": ("count", f"Units of role {role} required (parsed from requirement_text); missing when the row has no unit list")
           for role in FIRE_MATRIX_ROLES},
        "is_modifier": ("bool", "True for rows that add to another row ('Add ...') or change nothing ('No changes')"),
        "printed_page": ("integer", "Printed page of the Standards of Cover 2024"),
    },
    "response_matrix_medical": {
        "protocol": ("text", "Medical call type (EMD card) or transfer code (MCF, HCF); E29EXT/E29M/E29HAZ are E29 plan rows"),
        "call_type_name": ("text", "Call-type name as printed"),
        "determinant_level": ("Initial response / Alpha ... Omega / All levels", "Column of the printed table"),
        "determinant_codes": ("text", "Sub-determinants when a cell is split, e.g. A1, A2/3, B5; empty for a whole cell"),
        "agreement_plan": ("text", "Plan named on E29 plan rows (ACFR FSAA, GFR FSAA, ACFR Rural (both), FSAA (both), All plans)"),
        "response_text": ("text", "Cell verbatim; 'xx' as printed (no response at that level); empty = printed blank; missing = unreadable"),
        "non_transport_mode": ("Hot / Cold / empty", "Response mode of the non-transport unit (NT), parsed from response_text"),
        "rescue_mode": ("Hot / Cold / empty", "Response mode of the rescue (R), parsed from response_text"),
        **{f"n_{role.lower()}": ("count", f"Units of role {role} on E29 plan rows (parsed); missing elsewhere") for role in MEDICAL_MATRIX_ROLES},
        "layout_note": ("text", "How a misaligned printed row was read; empty when it printed cleanly"),
        "printed_page": ("integer", "Printed page of the Standards of Cover 2024"),
    },
    "response_matrix_abbreviations": {
        "abbreviation_as_printed": ("text", "Abbreviation as printed, e.g. 1SQ, Hazmat or HZ2"),
        "role_column": ("column name", "Count column of the matrix tables it maps to; empty when never counted"),
        "meaning": ("text", "Definition verbatim from printed page 139 (NT from the response key on page 145)"),
        "in_printed_list": ("bool", "True when listed on printed page 139"),
        "note": ("text", "Remark on abbreviations not listed or not used"),
        "printed_page": ("integer", "Printed page of the list"),
    },
    "call_codes": {
        "code": ("text", "Call code as printed in Appendix E (NFIRS number, EMD determinant or EFD code text)"),
        "description": ("text", "Description as printed"),
        "risk_category": ("text", "Risk category as printed, e.g. Fire Risk Moderate"),
        "risk_type": ("text", "Risk type (Fire, Medical, Rescue, Special Hazard, Other, Not applicable), from the earlier crosswalk"),
        "risk_level": ("text", "Risk level as split from risk_category by the earlier crosswalk"),
        "priority": ("Low / Moderate / High / Special", "First level word of risk_level; the label merged into unit_responses"),
        "printed_page": ("integer", "Printed page of Appendix E"),
    },
    "call_sub_types": {
        "problem_text": ("text", "Problem text, trimmed, spaces collapsed, trailing '/' dropped; '/PI' variants kept"),
        "protocol": ("text E## or F##", "Card number at the start of the problem text"),
        "n_incidents_gfr": ("count", "Incidents with this text in GFR jurisdiction, all months"),
        "n_incidents_outside_gfr": ("count", "Incidents with this text outside GFR jurisdiction (unincorporated county and municipalities), all months"),
        "matrix_protocol": ("text F##", "Protocol of the printed row (F67 for the F82 brush texts)"),
        "matrix_sub_type": ("text", "Printed GFR sub-type the text corresponds to; empty when none (proposal, for review)"),
        "mapping_basis": ("text / units sent / none", "What identifies the sub-type: the words of the text, only the units sent, or nothing"),
        "mapping_note": ("text", "Reading of the text, units GFR typically sends, and agreement with the printed row"),
    },
    "inferred_requirements": {
        "problem_text": ("text", "Normalized problem text"),
        "protocol": ("text", "Card number"),
        "scope": ("GFR / outside GFR / outside GFR, city COUNTY", "Where the incidents were; the last is the unincorporated part of outside GFR"),
        "n_incidents": ("count", "Incidents in the scope, October 2024 to March 2025"),
        **{f"typical_{name}": ("count", f"Most frequent number of {CLASS_WORDS[name][1]} sent (ties to the smaller)") for name in UNIT_CLASSES},
        "typical_suppression_total": ("count", "Most frequent number of engines + aerial units sent"),
        "share_meeting_typical": ("share 0-1", "Share of incidents sending at least the typical count in every class"),
    },
    "response_matrix_county": {
        "protocol": ("text", "Card number"),
        "problem_text": ("text", "Normalized problem text; empty on the audit rows, which cover the structure-fire texts named in the note"),
        "sub_type": ("text", "Printed GFR sub-type of the text, or 'Structure fire' on audit rows"),
        "area": ("all / Gainesville Area / Hydrant Area / Non-Hydrant Area", "Audit area of the plan; 'all' for other rows"),
        "scope": ("outside GFR / outside GFR, city COUNTY", "Incidents the row applies to"),
        "n_engines": ("count", "Engines required"),
        "n_aerials": ("count", "Aerial units required (quint, tower, truck, ladder)"),
        "n_all_purpose": ("count", "Further units that may be engines or aerial units"),
        **{f"n_{name}": ("count", f"{CLASS_WORDS[name][1].capitalize()} required") for name in UNIT_CLASSES[2:]},
        "aerial_if_available": ("bool", "True when the audit lists the truck as '(if available)'"),
        "requirement_text": ("text", "Audit plan verbatim, or the counts in words"),
        "source": ("one of three texts", "Document, inferred from records, or assumed from the GFR row"),
        "n_incidents": ("count", "Incidents outside GFR (October 2024 to March 2025) behind an inferred or assumed row; missing on audit rows"),
        "note": ("text", "Audit personnel and remarks, or how the row was built"),
    },
}
GRAIN_KEYS = {"unit_responses": "incident_id", "response_matrix": "protocol", "response_matrix_medical": "protocol"}  # [DESIGN] attributes of these keys repeat on every row by design
KEEP_REASONS = {   # why a column that is not independent stays in its table
    ("unit_responses", "protocol"): "core column of the framework (the task)",
    ("unit_responses", "priority"): "merged from call codes; core column of the framework",
    ("units", "unit_type"): "requested",
    ("units", "category"): "requested (a lookup of unit_type)",
    ("units", "agency"): "requested; agency_evidence names the rule, so the label follows from it",
    ("units", "matrix_role"): "requested; role_evidence lists each role, so the label follows from it",
    ("response_matrix_abbreviations", "in_printed_list"): "a stated fact; the note explains the unlisted rows",
    ("response_matrix_abbreviations", "role_column"): "maps each abbreviation to its count column",
    ("units", "agency_evidence"): "evidence text, requested",
    ("units", "category_evidence"): "evidence text",
    ("units", "role_evidence"): "evidence text, requested",
    ("units", "home_station_source"): "evidence text, requested",
    ("incidents", "n_units_sent"): "requested",
    ("response_matrix", "is_modifier"): "requested",
    ("call_codes", "risk_type"): "requested (framework: risk type)",
    ("call_codes", "risk_level"): "requested (framework: risk level)",
    ("call_codes", "priority"): "the label merged into unit_responses",
    ("response_matrix_county", "requirement_text"): "requested: the requirement in words",
    ("response_matrix_county", "protocol"): "the card number of problem_text, kept for filtering",
    ("response_matrix_county", "sub_type"): "the printed sub-type of problem_text (from call_sub_types), kept for reading",
    ("response_matrix_county", "area"): "requested",
    ("response_matrix_county", "scope"): "requested; the note repeats it in words",
    ("response_matrix_county", "aerial_if_available"): "the audit's condition on the truck, needed by the check",
    ("inferred_requirements", "protocol"): "the card number of problem_text, kept for filtering",
    ("call_sub_types", "matrix_protocol"): "needed: sub-type names repeat across protocols in the printed matrix",
    ("call_sub_types", "mapping_basis"): "requested; mapping_note explains it in words",
    ("inferred_requirements", "typical_tankers"): "not derived: the typical tanker count happens to be equal in every scope for each text",
    ("response_matrix_county", "source"): "requested; the note repeats it in words",
}


def find_range_failures(table_name: str, table: pd.DataFrame, county_box: tuple) -> tuple[dict, dict]:
    """Rows of each column that fail a range rule, and notes that are reported but do not fail the column.

    Rules: timestamps inside the fiscal year (1 day before, 7 days after); events in order (dispatch after call,
    en route after dispatch, arrival after en route, ...); coordinates inside the county box plus ~10 km; a unit no
    farther than 50 km from its incident and no faster than 130 km/h straight-line; labels inside their allowed set;
    counts not negative. Rows are never changed; failing rows are only counted.

    Input:  table_name (a key of COLUMN_DICTIONARY), table, county_box (min_lon, min_lat, max_lon, max_lat).
    Output: (failures, notes): dicts column -> list of text, e.g. {"enroute_at": ["before dispatched_at: 3 rows"]}.

    Example:
        >>> failures, notes = find_range_failures("incidents", incidents, county_box)
        >>> failures.get("third_suppression_arrived_at", [])      # [] when no third arrival precedes a second
    """
    failures, notes = {}, {}

    def fail(column: str, label: str, mask: pd.Series, as_note: bool = False) -> None:
        """Record "label: N rows" for column when mask flags any row; as a note instead of a failure if as_note.

        Input: column name; rule label; boolean Series (missing = not flagged). Output: None.
        Example: fail("enroute_at", "before dispatched_at", table["enroute_at"] < table["dispatched_at"]).
        """
        count = int(mask.fillna(False).astype(bool).sum())
        if count:
            (notes if as_note else failures).setdefault(column, []).append(f"{label}: {count} rows")

    for column in table.columns:
        values = table[column]
        if pd.api.types.is_datetime64_any_dtype(values):
            fail(column, "outside the fiscal year (1 day before, 7 days after)",
                 (values < STUDY_PERIOD_START - TIME_RANGE_MARGIN_BEFORE) | (values >= STUDY_PERIOD_END + TIME_RANGE_MARGIN_AFTER))
        elif column.startswith(("n_", "typical_")) and pd.api.types.is_numeric_dtype(values):
            fail(column, "negative count", values < 0)
        elif column.startswith("share_"):
            fail(column, "outside 0-1", (values < 0) | (values > 1))
        if column.endswith("_lon"):
            fail(column, "outside the county box", (values < county_box[0] - COUNTY_BOX_MARGIN_DEG) | (values > county_box[2] + COUNTY_BOX_MARGIN_DEG))
        if column.endswith("_lat"):
            fail(column, "outside the county box", (values < county_box[1] - COUNTY_BOX_MARGIN_DEG) | (values > county_box[3] + COUNTY_BOX_MARGIN_DEG))

    if table_name == "unit_responses":
        for later, earlier in [("dispatched_at", "call_received_at"), ("enroute_at", "dispatched_at"), ("staged_at", "dispatched_at"),
                               ("arrived_at", "enroute_at"), ("departed_scene_at", "arrived_at"),
                               ("arrived_destination_at", "departed_scene_at"), ("cleared_at", "dispatched_at"),
                               ("incident_closed_at", "call_received_at")]:
            fail(later, f"before {earlier}", table[later] < table[earlier])
        distance_km = to_metric_points(table["unit_lon_at_dispatch"], table["unit_lat_at_dispatch"]).distance(
            to_metric_points(table["incident_lon"], table["incident_lat"])) / 1000
        travel_hours = (table["arrived_at"] - table["enroute_at"]).dt.total_seconds() / 3600
        for column in ["unit_lon_at_dispatch", "unit_lat_at_dispatch"]:
            fail(column, f"more than {MAX_PLAUSIBLE_DISTANCE_KM:.0f} km from the incident", distance_km > MAX_PLAUSIBLE_DISTANCE_KM)
            fail(column, f"implies more than {MAX_PLAUSIBLE_SPEED_KMH:.0f} km/h to the scene (position or travel time wrong)",
                 (distance_km / travel_hours.where(travel_hours > 0)) > MAX_PLAUSIBLE_SPEED_KMH)
            fail(column, "equals the incident position (unit already there)", distance_km.eq(0), as_note=True)
        fail("protocol", "not E## or F##", table["protocol"].notna() & ~table["protocol"].str.fullmatch(r"[EF]\d{2}", na=False))
        fail("protocol", "problem text without a card number", table["protocol"].isna(), as_note=True)
        fail("priority", "outside the allowed labels", table["priority"].notna() & ~table["priority"].isin(PRIORITY_VALUES))
        fail("priority", "problem not matched in Appendix E (left missing)", table["priority"].isna(), as_note=True)
        fail("jurisdiction", "not GFR or ACFR", ~table["jurisdiction"].isin(["GFR", "ACFR"]))
        fail("zip_code", f"not a Florida ZIP ({FLORIDA_ZIP_RANGE[0]}-{FLORIDA_ZIP_RANGE[1]})",
             ~table["zip_code"].between(*FLORIDA_ZIP_RANGE) & table["zip_code"].notna())
        switches = pd.to_datetime(DST_SWITCHES_LOCAL)
        near_switch = pd.Series(False, index=table.index)
        for switch in switches:
            near_switch |= (table["dispatched_at"] <= switch + DST_MARGIN) & (table["cleared_at"] >= switch - DST_MARGIN)
        fail("dispatched_at", "dispatch-to-clear interval touches a clock change (may be off by one hour)", near_switch, as_note=True)
    elif table_name == "units":
        fail("n_responses", "below 1", table["n_responses"] < 1)
        fail("last_seen", "before first_seen", table["last_seen"] < table["first_seen"])
        fail("category", "not a Section 5.3 category", ~table["category"].isin(CATEGORY_ORDER))
        fail("agency", "outside the allowed labels", ~table["agency"].isin(["GFR", "ACFR", "non-GFR", "unknown"]))
        fail("agency", "agency unknown", table["agency"].eq("unknown"), as_note=True)
        fail("home_station", "no station within 150 m of the home position", table["home_station"].isna(), as_note=True)
    elif table_name == "incidents":
        fail("n_units_sent", "below 1", table["n_units_sent"] < 1)
        fail("second_suppression_arrived_at", "before the first", table["second_suppression_arrived_at"] < table["first_suppression_arrived_at"])
        fail("third_suppression_arrived_at", "before the second", table["third_suppression_arrived_at"] < table["second_suppression_arrived_at"])
        fail("first_unit_arrived_at", "after the first suppression arrival", table["first_unit_arrived_at"] > table["first_suppression_arrived_at"])
    elif table_name == "response_matrix":
        pages = [page - PDF_TO_PRINTED_PAGE_OFFSET for page in FIRE_MATRIX_PDF_PAGES]
        fail("printed_page", f"outside {pages[0]}-{pages[-1]}", ~table["printed_page"].between(pages[0], pages[-1]))
    elif table_name == "response_matrix_medical":
        pages = [page - PDF_TO_PRINTED_PAGE_OFFSET for page in MEDICAL_MATRIX_PDF_PAGES]
        fail("printed_page", f"outside {pages[0]}-{pages[-1]}", ~table["printed_page"].between(pages[0], pages[-1]))
        fail("determinant_level", "not a printed column", ~table["determinant_level"].isin(MEDICAL_LEVELS + ["All levels"]))
        fail("response_text", "unreadable cell left empty", table["response_text"].isna(), as_note=True)
    elif table_name == "call_codes":
        fail("priority", "outside the allowed labels", table["priority"].notna() & ~table["priority"].isin(PRIORITY_VALUES))
        fail("priority", "risk level without a level word (left missing)", table["priority"].isna(), as_note=True)
    return failures, notes


def find_dependencies(table: pd.DataFrame, grain_key: str | None = None) -> dict:
    """Exact duplicates and single-column functional dependencies between the columns of one table.

    B depends on A when every value of A comes with exactly one value of B (missing counts as a value). A column
    with more distinct values than half its rows is near-unique and is not used as A, since it would determine
    everything by chance. With a grain key (incident_id in unit_responses), columns constant within the key are
    tested among themselves on one row per key value, and their dependence on the key is reported as by design.

    Input:  table; grain_key, a column name or None.
    Output: dict column -> {"duplicates": [names], "determined_by": [names], "grain_attribute": bool}.

    Example:
        >>> find_dependencies(units)["category"]["determined_by"]          # ['unit_type']
    """
    as_text = {column: table[column].astype("string").fillna("<NA>") for column in table.columns}
    result = {column: {"duplicates": [], "determined_by": [], "grain_attribute": False} for column in table.columns}
    for a in table.columns:
        for b in table.columns:
            if a < b and as_text[a].equals(as_text[b]):
                result[a]["duplicates"].append(b)
                result[b]["duplicates"].append(a)

    def dependencies(frame: pd.DataFrame, columns: list[str], determinants: list[str]) -> None:
        """Add to result every column in columns that one column of determinants fixes on frame.

        Input: frame (the table, or one row per grain key); candidate dependent columns; candidate determinants.
        Output: None (fills result[column]["determined_by"]).
        Example: dependencies(units, ["category"], ["unit_type"]) records category <- unit_type.
        """
        text = {column: frame[column].astype("string").fillna("<NA>") for column in frame.columns}
        for a in determinants:
            rows_with_value = frame[a].notna().sum()
            n_distinct = text[a].nunique()
            if n_distinct < 2 or n_distinct > MAX_DETERMINANT_DISTINCT_SHARE * max(rows_with_value, 1):
                continue
            for b in columns:
                if b == a or text[b].nunique() < 2 or b in result[a]["duplicates"]:
                    continue
                if pd.DataFrame({"a": text[a], "b": text[b]}).groupby("a")["b"].nunique().max() == 1:
                    result[b]["determined_by"].append(a)

    columns = [column for column in table.columns if column != grain_key]
    if grain_key is None:
        dependencies(table, columns, columns)
        return result
    per_key = pd.DataFrame({column: as_text[column] for column in columns}).groupby(as_text[grain_key].values).nunique()
    grain_columns = [column for column in columns if per_key[column].max() <= 1]
    row_columns = [column for column in columns if column not in grain_columns]
    for column in grain_columns:
        result[column]["grain_attribute"] = True
    dependencies(table.drop_duplicates(grain_key), grain_columns, grain_columns)
    dependencies(table, row_columns, columns)
    return result


def verify_known_derivations(tables: dict) -> dict:
    """Recompute every column that the build derives from another column and check the stored values agree.

    These derivations cannot always be seen by the dependency test (the source may be a near-unique column, or
    the derivation may use several columns), so they are stated and verified here.

    Input:  tables, dict table name -> DataFrame (the outputs of the build).
    Output: dict (table, column) -> text, e.g. ("incidents", "n_units_sent") -> "sum of the eight category counts
            (verified on all rows)"; the text says "FAILS" when the recomputation disagrees.

    Example:
        >>> verify_known_derivations(tables)[("units", "unit_type")]      # 'letter prefix of unit_id (verified on all rows)'
    """
    def status(holds: bool) -> str:
        """Verification label. Input: bool. Output: text. Example: status(True) -> "(verified on all rows)"."""
        return "(verified on all rows)" if holds else "(FAILS on some rows)"

    out = {}
    unit_responses, units, incidents = tables["unit_responses"], tables["units"], tables["incidents"]
    fire_matrix, medical = tables["response_matrix"], tables["response_matrix_medical"]
    recomputed = split_problem_code(unit_responses["problem"])["protocol"]
    out[("unit_responses", "protocol")] = "card number at the start of problem " + status(
        recomputed.fillna("<NA>").equals(unit_responses["protocol"].fillna("<NA>")))
    priority = match_priority(unit_responses["problem"], tables["call_codes"], verbose=False)["priority"]
    out[("unit_responses", "priority")] = "merged from call codes through problem " + status(
        priority.fillna("<NA>").equals(unit_responses["priority"].fillna("<NA>")))
    out[("units", "unit_type")] = "letter prefix of unit_id " + status(unit_prefix(units["unit_id"]).equals(units["unit_type"]))
    category_sum = incidents[[f"n_{category}" for category in CATEGORY_ORDER]].sum(axis=1)
    out[("incidents", "n_units_sent")] = "sum of the eight category counts " + status(category_sum.equals(incidents["n_units_sent"]))
    reparsed = fire_matrix["requirement_text"].map(lambda text: parse_requirement_text(text, FIRE_MATRIX_ROLES))
    for role in FIRE_MATRIX_ROLES:
        column = f"n_{role.lower()}"
        values = pd.Series([counts[role] for counts, _ in reparsed], index=fire_matrix.index, dtype="Int64")
        out[("response_matrix", column)] = "parsed from requirement_text " + status(values.fillna(-1).equals(fire_matrix[column].fillna(-1)))
    out[("response_matrix", "is_modifier")] = "parsed from requirement_text " + status(
        pd.Series([flag for _, flag in reparsed], index=fire_matrix.index).equals(fire_matrix["is_modifier"]))
    modes = medical["response_text"].map(lambda text: response_modes(text) if isinstance(text, str) else ("", ""))
    for position, column in enumerate(["non_transport_mode", "rescue_mode"]):
        out[("response_matrix_medical", column)] = "parsed from response_text " + status(
            pd.Series([pair[position] for pair in modes], index=medical.index, dtype="string").equals(medical[column]))
    for role in MEDICAL_MATRIX_ROLES:
        out[("response_matrix_medical", f"n_{role.lower()}")] = "parsed from response_text on E29 plan rows (stated)"
    out[("response_matrix_abbreviations", "role_column")] = "mapped from abbreviation_as_printed (stated)"
    if "response_matrix_county" in tables:
        county = tables["response_matrix_county"]
        written = county["source"] != SOURCE_DOCUMENT
        rewritten = county[written].apply(lambda row: describe_class_counts(
            {name: int(row[f"n_{name}"]) for name in ["engines", "aerials", "all_purpose"] + UNIT_CLASSES[2:]}), axis=1)
        out[("response_matrix_county", "requirement_text")] = (
            "written from the count columns on inferred and assumed rows, verbatim on audit rows "
            + status(rewritten.astype("string").equals(county.loc[written, "requirement_text"])))
    return out


def build_column_checks(tables: dict, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per column of every table: type, meaning, coverage, range, validity and independence.

    Valid = the column has a stated meaning and unit, and no row fails its range rules. Independent = the column is
    not an exact copy of another column, not determined by another column (single-column functional dependency),
    and not a stated derivation. Attributes of a grain key (an incident's call time on each unit row, a protocol's
    name on each matrix row) are independent by design and say so.

    Input:  tables, dict table name -> DataFrame, keys as in COLUMN_DICTIONARY.
    Output: DataFrame, one row per (table, column): table, column, dtype, unit_or_format, meaning, rows_with_value,
            rows_missing, min, max (numbers and times; text min/max left empty), n_distinct, valid (bool),
            valid_reason (failing rules; notes that do not fail the column follow 'notes:'), independent (bool),
            independence_note (duplicates, determinants, derivation, and why a dependent column is kept).

    Example:
        >>> checks = build_column_checks(tables, verbose=False)
        >>> checks.query("table == 'unit_responses' and column == 'priority'")["independent"].item()     # False
    """
    county_box = tuple(gpd.read_file(COUNTY_BOUNDARY_GPKG).total_bounds)
    derivations = verify_known_derivations(tables)
    rows = []
    for table_name, table in tables.items():
        failures, notes = find_range_failures(table_name, table, county_box)
        dependencies = find_dependencies(table, GRAIN_KEYS.get(table_name))
        dictionary = COLUMN_DICTIONARY.get(table_name, {})
        for column in table.columns:
            values = table[column]
            unit_or_format, meaning = dictionary.get(column, ("", ""))
            numeric_or_time = (pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)) \
                or pd.api.types.is_datetime64_any_dtype(values)
            reasons = list(failures.get(column, [])) + ([] if meaning else ["no stated meaning"])
            valid_reason = "; ".join(reasons)
            if notes.get(column):
                valid_reason = (valid_reason + " | " if valid_reason else "") + "notes: " + "; ".join(notes[column])
            found = dependencies[column]
            findings = []
            if found["duplicates"]:
                findings.append("exact duplicate of " + ", ".join(found["duplicates"]))
            if found["determined_by"]:
                findings.append("determined by " + ", ".join(found["determined_by"]))
            if (table_name, column) in derivations:
                findings.append(derivations[(table_name, column)])
            independent = not findings
            if found["grain_attribute"]:
                findings.insert(0, f"constant within {GRAIN_KEYS[table_name]} (an attribute of it, repeated on each row by design)")
            parsed_column = table_name.startswith("response_matrix") and (column.startswith("n_") or column.endswith("_mode"))
            if not independent and ((table_name, column) in KEEP_REASONS or parsed_column):
                findings.append("kept: " + KEEP_REASONS.get((table_name, column), "requested: one parsed column per role or mode"))
            rows.append({"table": table_name, "column": column, "dtype": str(values.dtype),
                         "unit_or_format": unit_or_format, "meaning": meaning,
                         "rows_with_value": int(values.notna().sum()), "rows_missing": int(values.isna().sum()),
                         "min": str(values.min()) if numeric_or_time and values.notna().any() else "",
                         "max": str(values.max()) if numeric_or_time and values.notna().any() else "",
                         "n_distinct": int(values.nunique()),
                         "valid": not failures.get(column) and bool(meaning), "valid_reason": valid_reason,
                         "independent": independent, "independence_note": "; ".join(findings)})
    checks = pd.DataFrame(rows)
    if verbose:
        print(f"columns checked {len(checks)} | not valid {int((~checks['valid']).sum())} | not independent {int((~checks['independent']).sum())}")
        print(checks.loc[~checks["valid"] | ~checks["independent"], ["table", "column", "valid", "independent"]].to_string(index=False), "\n")
    show_table("column checks", checks, verbose)
    return checks


# =============================================================================================
# Main
# =============================================================================================
def build_all_tables(verbose: bool = VERBOSE) -> dict:
    """Run every step and return all tables (nothing is written).

    Input:  none.
    Output: dict name -> DataFrame with keys unit_responses, units, incidents, response_matrix,
            response_matrix_medical, response_matrix_abbreviations, call_codes, call_sub_types, inferred_requirements,
            response_matrix_county, column_checks, recorded_vs_matrix, matrix_inference_check,
            recorded_vs_county_matrix, structure_fire_tankers_by_place, engine_comparison.

    Example:
        >>> tables = build_all_tables(verbose=False)
        >>> tables["unit_responses"].shape                       # (105484, 24)
    """
    raw = read_raw_unit_responses(verbose)
    call_codes = build_call_code_table(verbose)
    unit_responses = build_unit_response_table(raw, call_codes, verbose)
    units = build_unit_table(unit_responses, verbose)
    fire_matrix = build_fire_response_matrix(verbose)
    medical_matrix = build_medical_response_matrix(verbose)
    incident_classes = count_units_by_class(unit_responses, units, verbose)
    call_sub_types = build_call_sub_types(incident_classes, fire_matrix, verbose)
    inferred = build_inferred_requirements(incident_classes, verbose)
    county = build_county_response_matrix(inferred, call_sub_types, fire_matrix, incident_classes, verbose)
    tables = {"unit_responses": unit_responses, "units": units, "incidents": build_incident_table(unit_responses, units, verbose),
              "response_matrix": fire_matrix, "response_matrix_medical": medical_matrix,
              "response_matrix_abbreviations": build_abbreviation_table(fire_matrix, medical_matrix, verbose),
              "call_codes": call_codes, "call_sub_types": call_sub_types, "inferred_requirements": inferred,
              "response_matrix_county": county}
    tables["column_checks"] = build_column_checks(tables, verbose)
    tables["recorded_vs_matrix"] = build_recorded_vs_matrix(unit_responses, units, fire_matrix, verbose)
    tables["matrix_inference_check"] = build_matrix_inference_check(inferred, call_sub_types, fire_matrix, verbose)
    tables["recorded_vs_county_matrix"] = build_recorded_vs_county_matrix(incident_classes, county, call_sub_types, fire_matrix,
                                                                          unit_responses, units, verbose)
    tables["structure_fire_tankers_by_place"] = build_structure_fire_tankers_by_place(incident_classes, unit_responses, units, verbose)
    tables["engine_comparison"] = compare_with_engine_table(unit_responses, verbose)
    return tables


def write_tables(tables: dict, verbose: bool = VERBOSE) -> None:
    """Write every table to the output folder: parquet for the two large tables, CSV for the rest.

    Input:  tables from build_all_tables.
    Output: None (writes one file per table and prints each file's size).

    Example:
        >>> write_tables(tables)                 # writes unit_responses.parquet, units.csv, ... into the output folder
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        path = OUTPUT_DIR / (f"{name}.parquet" if name in ("unit_responses", "incidents") else f"{name}.csv")
        if path.suffix == ".parquet":
            table.to_parquet(path, index=False)
        else:
            table.to_csv(path, index=False)
        if verbose:
            print(f"wrote {path.name}: {table.shape[0]:,} rows x {table.shape[1]} columns ({path.stat().st_size / 1024:,.0f} KB)")


def run_self_checks() -> None:
    """Assert that the parsers and the matching rule behave on small cases whose answer is known by hand.

    Run before every build; a failure stops the build before any file is written.

    Input:  none.
    Output: None; raises AssertionError when a rule breaks.

    Example:
        >>> run_self_checks()          # silent when every rule holds
    """
    assert parse_requirement_text("1E + 2APU + St6N + DC", FIRE_MATRIX_ROLES)[0]["APU"] == 2
    assert parse_requirement_text("Add Hazmat + 1R", FIRE_MATRIX_ROLES) == (
        {**dict.fromkeys(FIRE_MATRIX_ROLES, 0), "HZ2": 1, "R": 1}, True)
    assert parse_requirement_text("As requested", FIRE_MATRIX_ROLES)[0]["E"] is None
    engine, quint, rescue = {"E", "APU", "NT"}, {"APU", "ARL", "NT"}, {"R", "RO"}
    assert units_satisfy_requirement([engine, quint], ["E", "ARL"])
    assert not units_satisfy_requirement([quint], ["APU", "ARL"]), "one quint cannot fill two slots"
    assert units_satisfy_requirement([quint, engine], ["APU", "ARL"]), "the engine takes APU, the quint ARL"
    assert not units_satisfy_requirement([engine, rescue], ["E", "APU"])
    assert join_wrapped_lines(["NT-Hot, R-", "Cold", "xx"]) == "NT-Hot, R-Cold xx"
    assert response_modes("R-Cold or both NT-Hot / R-Hot") == ("Hot", "Cold or Hot")
    assert typical_count(pd.Series([1, 2, 2, 1, 0])) == 1, "ties go to the smaller count"
    mixed = {**dict.fromkeys(UNIT_CLASSES, 0), "suppression_total": 3, "split_engines": 3, "split_aerials": 0, "split_share": 0.5}
    assert typical_to_requirement_counts(mixed)["all_purpose"] == 3, "a split below MIN_SPLIT_SHARE gives all-purpose slots"
    assert typical_to_requirement_counts({**mixed, "split_share": 1.0})["engines"] == 3, "a fixed split keeps its vehicle types"
    requirement = pd.Series({**{f"n_{name}": 0 for name in UNIT_CLASSES + ["all_purpose"]}, "n_engines": 1,
                             "n_all_purpose": 1, "n_aerials": 1, "aerial_if_available": True})
    sent = pd.DataFrame({f"n_{name}": [0, 0, 0] for name in UNIT_CLASSES}).assign(n_engines=[2, 1, 1], n_aerials=[0, 0, 1])
    assert meets_class_requirement(sent, requirement, include_conditional=False).tolist() == [True, False, True]
    assert meets_class_requirement(sent, requirement, include_conditional=True).tolist() == [False, False, False]


if __name__ == "__main__":
    run_self_checks()
    write_tables(build_all_tables())
