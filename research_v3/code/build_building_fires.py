"""Build the table of structure fires in Alachua County, 2012-2025, each joined to the building it happened in.

One self-contained script. It reads the raw files downloaded by the source-fetch script (federal fire incident
records of the Alachua County departments, county address points, the state parcel tax roll and its field guide,
the Gainesville city limits, and the historic structures of the Florida Master Site File) and writes:

    parcel_code_labels.csv                       labels of the parcel use, construction class and quality codes
    building_fires.parquet                       one row per structure fire, with location, building and material
    building_fires_columns.csv                   meaning, unit, source and an example of every column
    building_fires_checks.csv                    every check of the build as (check, group, value)
    building_fires_steps.csv                     one row per processing step, for a diagram
    building_fires_first_rows.csv                the first five rows for display, house numbers replaced by ***
    building_fires_first_rows_with_material.csv  the first five rows with a material whose record matches the building

Steps: county records -> structure fire series -> located (address points) -> one row per fire (records of
different departments on the same date and parcel merged) -> building attributes (parcel roll) -> material, where
recorded (historic structures) -> final table (city limits, building age). Everything printed replaces house
numbers with ***.
Run this file with Python to build and write everything; the building-fire notebook imports its functions instead.
"""
from __future__ import annotations

import re
from pathlib import Path

import fitz
import geopandas as gpd
import numpy as np
import pandas as pd

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]                     # [DESIGN] this file lives in research_v3/code/
NFIRS_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "nfirs_alachua"        # [SOURCE] A, Alachua rows per table and year
PARCEL_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "alachua_parcels"     # [SOURCE] B, C and D
ADDRESS_POINTS_CSV = PARCEL_RAW_DIR / "address_points.csv"             # [SOURCE] B
PARCELS_CSV = PARCEL_RAW_DIR / "parcels.csv"                           # [SOURCE] C
FIELD_GUIDE_PDF = PARCEL_RAW_DIR / "2026_NAL_SDF_NAP_Users_Guide.pdf"  # [SOURCE] D
CITY_LIMITS_GPKG = PROJECT_ROOT / "data" / "raw" / "gnv_alachua" / "gainesville_city_limits_2026.gpkg"  # [SOURCE] E
FGDL_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fgdl_geoplan"          # [SOURCE] F, county extracts of the FGDL layers
HISTORIC_STRUCTURES_GPKG = FGDL_RAW_DIR / "shpo_structures_alachua.gpkg"  # [SOURCE] F, Florida Master Site File structures
YEAR_BUILT_DECADES_GPKG = FGDL_RAW_DIR / "yb_decades_2024_alachua.gpkg"   # [SOURCE] F, 2024 parcels dissolved by decade built
NFIRS_DOWNLOAD_LOG_CSV = NFIRS_RAW_DIR / "download_log.csv"            # [SOURCE] national row counts written by the fetch
OUTPUT_DIR = PROJECT_ROOT / "research_v3" / "data"                     # [DESIGN]
PARCEL_CODE_LABELS_CSV = OUTPUT_DIR / "parcel_code_labels.csv"         # [DESIGN]
BUILDING_FIRES_PARQUET = OUTPUT_DIR / "building_fires.parquet"         # [DESIGN]
BUILDING_FIRES_COLUMNS_CSV = OUTPUT_DIR / "building_fires_columns.csv" # [DESIGN]
BUILDING_FIRES_CHECKS_CSV = OUTPUT_DIR / "building_fires_checks.csv"   # [DESIGN]
BUILDING_FIRES_FIRST_ROWS_CSV = OUTPUT_DIR / "building_fires_first_rows.csv"  # [DESIGN]
BUILDING_FIRES_FIRST_ROWS_WITH_MATERIAL_CSV = OUTPUT_DIR / "building_fires_first_rows_with_material.csv"  # [DESIGN]
BUILDING_FIRES_STEPS_CSV = OUTPUT_DIR / "building_fires_steps.csv"     # [DESIGN]

# --- Fire incident records (NFIRS) ---------------------------------------------------------------
NFIRS_YEARS = list(range(2012, 2026))  # [DESIGN] study period, calendar years 2012-2025
NFIRS_TABLES = ["basicincident", "incidentaddress", "fireincident", "fdheader", "basicaid"]  # [SOURCE] tables kept by the fetch
INCIDENT_KEY_FIELDS = ["STATE", "FDID", "INC_DATE", "INC_NO", "EXP_NO"]  # [SOURCE] the five fields that identify a record (2012 has no INCIDENT_KEY)
INCIDENT_DATE_DIGITS = 8           # [SOURCE] INC_DATE is MMDDYYYY; some years drop the leading zero
DATE_TIME_DIGITS = 12              # [SOURCE] ALARM, ARRIVAL, LU_CLEAR are MMDDYYYYhhmm
STRUCTURE_FIRE_TYPES = ["111", "112", "113", "114", "115", "116", "117", "118", "120", "121", "122", "123"]  # [SOURCE] NFIRS 5.0 series 11 (structure fire) and 12 (mobile property used as a fixed structure)
FIRE_CLASS_BY_TYPE = {"111": "building fire",                          # [DESIGN]
                      **{code: "confined fire" for code in ["113", "114", "115", "116", "117", "118"]},
                      **{code: "other structure fire" for code in ["112", "120", "121", "122", "123"]}}
BUILDING_FIRE_TYPE = "111"         # [SOURCE] NFIRS incident type "Building fires"
FIRST_EXPOSURE = 0                 # [SOURCE] EXP_NO 0 is the original fire; 1, 2, ... are exposure fires it caused
# "NFIRS 5.0 Fire Data Analysis Guidelines and Issues" (USFA, July 2011), printed page 7, "Mutual Aid": records with
# AID = 3 (mutual aid given) or AID = 4 (automatic aid given) are aid provided to another department; "Mutual-aid
# given incidents (AID = 3 or 4) should always be excluded from all queries" except firefighter casualty counts.
AID_GIVEN_CODES = ["3", "4"]       # [SOURCE] Guidelines p. 7
AID_RECEIVED_CODES = ["1", "2"]    # [SOURCE] codelookup AID: 1 mutual aid received, 2 automatic aid received
# Which record of a fire reported by several departments is kept (lower rank first). [DESIGN]
KEPT_RECORD_RANK_AID_RECEIVED = 0  # [DESIGN] the department that received aid owns the fire
KEPT_RECORD_RANK_NOT_GIVEN = 1     # [DESIGN] no aid (N) and every other code that is not aid given
KEPT_RECORD_RANK_GIVEN_TO_ITSELF = 2  # [DESIGN] aid given whose receiver in basicaid is the reporting department itself
KEPT_RECORD_RANK_GIVEN_TO_OTHER = 3   # [DESIGN] any other aid given
GFR_FDID = "11012"                 # [SOURCE] Gainesville Fire Rescue
ACFR_FDID = "11062"                # [SOURCE] Alachua County Fire Rescue
LARGE_DEPARTMENTS = [GFR_FDID, ACFR_FDID]  # [DESIGN] departments reported year by year
REFERENCE_BUILDING_FIRES_ALL_EXPOSURES = {GFR_FDID: 647, ACFR_FDID: 566}  # [SOURCE] lead's exploration: type 111, aid 3/4 removed, all exposures, 2012-2025
CODE_LABEL_FIELDS = {"incident_type": "INC_TYPE", "aid": "AID", "property_use": "PROP_USE",  # [SOURCE] output column -> NFIRS field in codelookup
                     "fire_spread": "FIRE_SPRD", "structure_type": "STRUC_TYPE",
                     "detector_presence": "DETECTOR", "sprinkler_presence": "AES_PRES"}
ONE_TWO_FAMILY_PROPERTY_USE = "419"  # [SOURCE] NFIRS property use "1 or 2 family dwelling"
MULTIFAMILY_PROPERTY_USE = "429"   # [SOURCE] NFIRS property use "Multifamily dwellings"

# --- Address normalization ---------------------------------------------------------------------
PUNCTUATION_DELETED = r"['.]"      # [DESIGN] apostrophes and periods are deleted ("ST. JOHN'S" -> "ST JOHNS")
PUNCTUATION_TO_SPACE = r"[^A-Z0-9 ]"  # [DESIGN] any other character that is not a letter, digit or space becomes a space
DIRECTION_ABBREVIATIONS = {        # [STANDARD] USPS Publication 28 directionals
    "N": "N", "S": "S", "E": "E", "W": "W", "NE": "NE", "NW": "NW", "SE": "SE", "SW": "SW",
    "NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W",
    "NORTHEAST": "NE", "NORTHWEST": "NW", "SOUTHEAST": "SE", "SOUTHWEST": "SW"}
# USPS Publication 28, Appendix C1 "Street Suffix Abbreviations": every listed form of the suffixes used by the county
# address points (ROADTYPE domain) plus HWY, LOOP and TRL, which occur in the fire records.
STREET_TYPE_ABBREVIATIONS = {      # [SOURCE] USPS Pub 28 Appendix C1
    "AV": "AVE", "AVE": "AVE", "AVEN": "AVE", "AVENU": "AVE", "AVENUE": "AVE", "AVN": "AVE", "AVNUE": "AVE",
    "BLVD": "BLVD", "BOUL": "BLVD", "BOULEVARD": "BLVD", "BOULV": "BLVD",
    "CIR": "CIR", "CIRC": "CIR", "CIRCL": "CIR", "CIRCLE": "CIR", "CRCL": "CIR", "CRCLE": "CIR",
    "COURT": "CT", "CT": "CT",
    "DR": "DR", "DRIV": "DR", "DRIVE": "DR", "DRV": "DR",
    "HIGHWAY": "HWY", "HIGHWY": "HWY", "HIWAY": "HWY", "HIWY": "HWY", "HWAY": "HWY", "HWY": "HWY",
    "LANE": "LN", "LN": "LN",
    "LOOP": "LOOP", "LOOPS": "LOOP",
    "PARKWAY": "PKWY", "PARKWY": "PKWY", "PKWAY": "PKWY", "PKWY": "PKWY", "PKY": "PKWY",
    "PL": "PL", "PLACE": "PL",
    "RD": "RD", "ROAD": "RD",
    "ROW": "ROW", "RUN": "RUN",
    "ST": "ST", "STR": "ST", "STREET": "ST", "STRT": "ST",
    "TER": "TER", "TERR": "TER", "TERRACE": "TER",
    "TRACE": "TRCE", "TRACES": "TRCE", "TRCE": "TRCE",
    "TRAIL": "TRL", "TRAILS": "TRL", "TRL": "TRL", "TRLS": "TRL",
    "WAY": "WAY", "WAYS": "WAY", "WY": "WAY"}
# USPS Publication 28, Appendix F "Address Standardization - County, State, Local Highways": SR 220 -> STATE ROAD 220,
# ST RD 86 -> STATE ROAD 86, CR 1185 -> COUNTY ROAD 1185, COUNTY RD 441 -> COUNTY ROAD 441, CNTY RD 33 -> COUNTY ROAD 33,
# US HWY 44 -> US HIGHWAY 44, US 41 SW -> US HIGHWAY 41 SW. Applied to fire records and address points alike, when the
# street name starts with one of these words followed by a road number.
NUMBERED_ROAD_ALIASES = {          # [SOURCE] USPS Pub 28 Appendix F, except where marked
    "STATE ROAD": "STATE ROAD", "STATE RD": "STATE ROAD", "ST ROAD": "STATE ROAD", "ST RD": "STATE ROAD",
    "SR": "STATE ROAD", "S R": "STATE ROAD",
    "STATE HIGHWAY": "STATE ROAD", "STATE HWY": "STATE ROAD", "ST HIGHWAY": "STATE ROAD", "ST HWY": "STATE ROAD",  # [DESIGN] Appendix F keeps STATE HIGHWAY apart; Florida numbers its state highways as state roads
    "COUNTY ROAD": "COUNTY ROAD", "COUNTY RD": "COUNTY ROAD", "CNTY RD": "COUNTY ROAD", "CO RD": "COUNTY ROAD",
    "CR": "COUNTY ROAD", "C R": "COUNTY ROAD",
    "US HIGHWAY": "US HIGHWAY", "US HWY": "US HIGHWAY", "U S HIGHWAY": "US HIGHWAY", "U S HWY": "US HIGHWAY",
    "US": "US HIGHWAY", "U S": "US HIGHWAY"}
ORDINAL_TEEN_ENDING = "TH"         # [STANDARD] 11, 12, 13 (and 111, 112, ...) take TH
ORDINAL_ENDINGS = {"1": "ST", "2": "ND", "3": "RD"}  # [STANDARD] other numbers ending in 1, 2, 3; all else TH
HOUSE_NUMBER_MASK = "***"          # [DESIGN] printed in place of a house number

# --- Address point matching ----------------------------------------------------------------------
MATCH_LEVEL_KEYS = {1: ["street_number", "street_prefix", "street_name", "street_type"],  # [DESIGN] first hit wins
                    2: ["street_number", "street_prefix", "street_name"],
                    3: ["street_number", "street_name", "zip_code"]}
# A match may not contradict the fire's own address: on these levels a point is used only when each listed field is
# empty on one side or equal on both. [DESIGN]
MATCH_LEVEL_NO_CONFLICT_FIELDS = {2: ["street_type"], 3: ["street_prefix", "street_type"]}

# --- Historic structures (building material) ---------------------------------------------------------
METRIC_CRS = "EPSG:3087"           # [STANDARD] Florida GDL Albers, metres (native CRS of the FGDL layers)
NEAREST_POINT_MAX_DISTANCE_M = 25.0  # [DESIGN] on-screen digitized structure points sit on the building
HISTORIC_YEAR_PATTERN = r"(\d{4})" # [SOURCE] YEARBUILT is text: four digits with "C" (circa), "+" (earliest) or "-" (latest)
EARLIEST_PLAUSIBLE_YEAR_BUILT = 1565  # [DESIGN] founding of St. Augustine, the oldest European settlement in Florida; earlier years (e.g. "0000") are unknown
LATEST_PLAUSIBLE_YEAR_BUILT = 2026    # [SOURCE] the historic-structures layer is the October 2026 release
NOT_DESTROYED = "NO"               # [SOURCE] DESTROYED is "YES" or "NO"
YEAR_AGREEMENT_TOLERANCE_YEARS = 5 # [DESIGN] the historic record describes the parcel's building when the years built differ by at most this
NO_VALUE_DECADE = "PARCELS WITH NO VALUES"  # [SOURCE] YB_DECADE of parcels without a year built

# --- Parcel field guide ----------------------------------------------------------------------------
USE_CODE_PDF_PAGES = [8, 9, 10]    # [SOURCE] PDF pages of the use-code table (printed pages 5-7)
QUALITY_AND_CLASS_PDF_PAGE = 18    # [SOURCE] PDF page of the improvement quality and construction class tables (printed 15)
PDF_TO_PRINTED_PAGE_OFFSET = 3     # [SOURCE] printed page = PDF page - 3
USE_CODE_GROUPS = ["Residential", "Commercial", "Industrial", "Agricultural", "Institutional", "Governmental",
                   "Miscellaneous", "Centrally Assessed", "Non-Agricultural Acreage"]  # [SOURCE] group headings, printed pp. 5-7
USE_CODE_TABLE_START = "Use Code"  # [SOURCE] heading line of the use-code table on each page
USE_CODE_TABLE_END = "Field 9"     # [SOURCE] the next field description ends the table on printed page 7
USE_CODE_COUNT = 100               # [SOURCE] codes 000-099
CONSTRUCTION_CLASS_CODES = ["1", "2", "3", "4", "5"]  # [SOURCE] printed page 15
IMPROVEMENT_QUALITY_CODES = ["1", "2", "3", "4", "5", "6"]  # [SOURCE] printed page 15
BLANK_NUMERIC_CODE = 0             # [SOURCE] the layer returns 0 where the roll leaves a numeric field blank
RESIDENTIAL_GROUP = "Residential"  # [SOURCE] group heading
SINGLE_FAMILY_USE_CODE = "001"     # [SOURCE] "Single Family"
MULTIFAMILY_TEN_PLUS_USE_CODE = "003"  # [SOURCE] "Multi-family - 10 units or more", printed under Commercial
UNKNOWN_DECADE = "unknown"         # [DESIGN] label for fires without a usable year built
VERBOSE = True                     # [DESIGN] print inputs and outputs of each step
UNMATCHED_PATTERNS_SHOWN = 25      # [DESIGN] most frequent unmatched address patterns listed
FIRST_ROWS_SHOWN = 5               # [DESIGN] rows written to the display file
COORDINATE_DECIMALS = 3            # [DESIGN] display rounding of longitude and latitude (~100 m)
STEP_NAMES = ["Federal fire record", "Structure fires", "Located", "One row per fire", "Building attributes",
              "Material, where recorded", "Final table"]  # [DESIGN] step names of the diagram, in order


# =============================================================================================
# Display helpers
# =============================================================================================
def mask_leading_house_number(text: pd.Series) -> pd.Series:
    """Replace a house number at the start of an address string by *** (ordinal street names stay).

    A house number is a leading run of digits, optionally a range ("12-14") and one letter ("12A"), followed by a
    space. "34TH ST" is a street name and is not masked.

    Input:  text (Series of str or missing).
    Output: Series of str, e.g. ["1000 SW 134TH", "34TH ST", "12A MAIN ST"] -> ["*** SW 134TH", "34TH ST", "*** MAIN ST"].

    Example:
        >>> mask_leading_house_number(pd.Series(["1000 SW 134TH", "34TH ST"])).tolist()   # ['*** SW 134TH', '34TH ST']
    """
    return text.astype("string").str.replace(r"^\s*\d+(?:\s*-\s*\d+)?[A-Za-z]?(?=\s)", HOUSE_NUMBER_MASK, regex=True)


def mask_house_numbers(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a table with every house number replaced by *** (for printing only).

    Columns that are house numbers (whole value masked): street_number, NUM_MILE, ADDRNUM, APT_NO, UNIT, PHY_ADDR2.
    Address strings that may start with a house number (leading number masked): PHY_ADDR1, ADDRESS, street,
    STREETNAME, street_name, normalized_address (some fire records write the number inside the street name).

    Input:  table (DataFrame, any columns).
    Output: DataFrame, same shape; e.g. street_number "1234" shows "***", PHY_ADDR1 "1234 NW 5TH AVE" shows
            "*** NW 5TH AVE", street_name "1000 SW 134TH" shows "*** SW 134TH".

    Example:
        >>> mask_house_numbers(pd.DataFrame({"street_number": ["1234", ""]}))["street_number"].tolist()   # ['***', '']
    """
    masked = table.copy()
    for column in ["street_number", "NUM_MILE", "ADDRNUM", "APT_NO", "UNIT", "PHY_ADDR2"]:
        if column in masked.columns:
            value = masked[column].astype("string")
            masked[column] = value.where(value.isna() | (value.str.strip() == ""), HOUSE_NUMBER_MASK)
    for column in ["PHY_ADDR1", "ADDRESS", "street", "STREETNAME", "street_name", "normalized_address"]:
        if column in masked.columns:
            masked[column] = mask_leading_house_number(masked[column])
    return masked


def show_table(name: str, table: pd.DataFrame, verbose: bool = VERBOSE, rows: int = 5) -> None:
    """Print a table's name, shape and first rows with house numbers masked.

    Input:  name (str), table (DataFrame), rows (int, rows printed).
    Output: none (prints).

    Example:
        >>> show_table("parcels", parcels)    # --- parcels (118526, 19) + five rows
    """
    if verbose:
        print(f"--- {name} {table.shape}")
        print(mask_house_numbers(table.head(rows)).to_string(), "\n")


# =============================================================================================
# Parcel code labels (field guide)
# =============================================================================================
def parse_use_codes(document: fitz.Document) -> pd.DataFrame:
    """Read the land use codes 000-099 and their group headings from the field guide text.

    On each page the table starts after the line "Use Code"; a group heading line sets the group, a three-digit
    line starts a code, and the following lines up to the next code or heading form its label.

    Input:  document (fitz.Document, the field guide).
    Output: DataFrame, 100 rows, columns field ("DOR_UC"), code ("001"), label ("Single Family"),
            group ("Residential"), guide_page (printed page, 5-7).

    Example:
        >>> codes = parse_use_codes(fitz.open(FIELD_GUIDE_PDF))
        >>> codes.set_index("code").loc["003", ["label", "group"]].tolist()   # ['Multi-family - 10 units or more', 'Commercial']
    """
    rows, group = [], None
    for pdf_page in USE_CODE_PDF_PAGES:
        lines = [line.strip() for line in document[pdf_page - 1].get_text().splitlines() if line.strip()]
        lines = lines[lines.index(USE_CODE_TABLE_START) + 1:]
        for line in lines:
            if line.startswith(USE_CODE_TABLE_END):
                break
            if line in USE_CODE_GROUPS:
                group = line
            elif re.fullmatch(r"\d{3}", line):
                rows.append(dict(field="DOR_UC", code=line, label="", group=group,
                                 guide_page=pdf_page - PDF_TO_PRINTED_PAGE_OFFSET))
            else:
                rows[-1]["label"] = (rows[-1]["label"] + " " + line).strip()
    codes = pd.DataFrame(rows)
    codes["label"] = codes["label"].str.replace(r"\s+", " ", regex=True)
    assert sorted(codes["code"]) == [f"{number:03d}" for number in range(USE_CODE_COUNT)], "use codes are not 000-099 once each"
    assert codes["group"].notna().all() and (codes["label"] != "").all(), "a use code has no group or no label"
    return codes


def parse_quality_and_class_codes(document: fitz.Document) -> pd.DataFrame:
    """Read the improvement quality codes 1-6 and construction class codes 1-5 from printed page 15.

    Improvement quality is printed as label lines each followed by a code line; construction class as label,
    Marshall Valuation letter, code.

    Input:  document (fitz.Document, the field guide).
    Output: DataFrame, 11 rows, columns field ("IMP_QUAL" or "CONST_CLAS"), code ("1"), label
            ("Minimum/Low Cost", "Fireproof Steel", ...), group (""), guide_page (15).

    Example:
        >>> labels = parse_quality_and_class_codes(fitz.open(FIELD_GUIDE_PDF))
        >>> labels.query("field == 'CONST_CLAS'")["label"].tolist()[3]     # 'Wood (include steel studs)'
    """
    text = document[QUALITY_AND_CLASS_PDF_PAGE - 1].get_text()
    quality_text = text[text.index("Improvement Quality Codes"):text.index("Field 47")]
    class_text = text[text.index("Construction Class Codes"):text.index("Field 48")]
    quality = re.findall(r"\n([A-Za-z][^\n]*?)\s*\n\s*([1-6])\s*(?=\n|$)", quality_text)
    construction = re.findall(r"\n([A-Za-z][^\n]*?)\s*\n\s*[A-DS]\s*\n\s*([1-5])\s*(?=\n|$)", class_text)
    page = QUALITY_AND_CLASS_PDF_PAGE - PDF_TO_PRINTED_PAGE_OFFSET
    rows = ([dict(field="IMP_QUAL", code=code, label=label.strip(), group="", guide_page=page) for label, code in quality]
            + [dict(field="CONST_CLAS", code=code, label=label.strip(), group="", guide_page=page) for label, code in construction])
    labels = pd.DataFrame(rows)
    assert labels.query("field == 'IMP_QUAL'")["code"].tolist() == IMPROVEMENT_QUALITY_CODES, "quality codes not 1-6"
    assert labels.query("field == 'CONST_CLAS'")["code"].tolist() == CONSTRUCTION_CLASS_CODES, "class codes not 1-5"
    return labels


def build_parcel_code_labels(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Build and write the label table of the parcel codes used in the building-fire table.

    Input:  none (reads the field guide PDF).
    Output: DataFrame, 111 rows (100 use codes, 6 quality codes, 5 construction classes), columns field, code,
            label, group, guide_page; also written to parcel_code_labels.csv.

    Example:
        >>> labels = build_parcel_code_labels(verbose=False)
        >>> labels["field"].value_counts().to_dict()      # {'DOR_UC': 100, 'IMP_QUAL': 6, 'CONST_CLAS': 5}
    """
    document = fitz.open(FIELD_GUIDE_PDF)
    labels = pd.concat([parse_use_codes(document), parse_quality_and_class_codes(document)], ignore_index=True)
    labels.to_csv(PARCEL_CODE_LABELS_CSV, index=False)
    if verbose:
        show_table("parcel code labels", labels, verbose)
        print("codes per group:", labels.query("field == 'DOR_UC'")["group"].value_counts(sort=False).to_dict())
        print(labels.query("field != 'DOR_UC'").to_string(index=False), "\n")
    return labels


# =============================================================================================
# Fire incident records
# =============================================================================================
def read_nfirs_table(table: str, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read one NFIRS table for all years, as text, with a source_year column and a full incident key.

    INC_DATE is padded to eight digits. Where a year has no INCIDENT_KEY (2012) it is built as
    STATE_FDID_INCDATE_INCNO_EXPNO from the padded date, the form later years publish.

    Input:  table (str), one of NFIRS_TABLES.
    Output: DataFrame, one row per local record, all published columns as str, plus source_year (int);
            e.g. basicincident: INCIDENT_KEY "FL_11012_01052025_2500123_0", FDID "11012", INC_TYPE "111", AID "N".

    Example:
        >>> basic = read_nfirs_table("basicincident", verbose=False)
        >>> basic["source_year"].min(), basic["source_year"].max()      # (2012, 2025)
    """
    parts = []
    for year in NFIRS_YEARS:
        part = pd.read_csv(NFIRS_RAW_DIR / f"{year}_{table}.csv", dtype=str, keep_default_na=False)
        part = part.apply(lambda column: column.str.strip())
        part["source_year"] = year
        if "INC_DATE" in part.columns:
            part["INC_DATE"] = part["INC_DATE"].str.zfill(INCIDENT_DATE_DIGITS)
            if "INCIDENT_KEY" not in part.columns:
                part["INCIDENT_KEY"] = part[INCIDENT_KEY_FIELDS].agg("_".join, axis=1)
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    show_table(f"raw {table}, all years", frame, verbose)
    return frame


def read_code_lookup(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the NFIRS code list (code labels for every coded field), without the field-title rows.

    Input:  none.
    Output: DataFrame, one row per field and code, columns fieldid ("INC_TYPE"), code_value ("111"),
            code_descr ("Building fires").

    Example:
        >>> lookup = read_code_lookup(verbose=False)
        >>> lookup.query("fieldid == 'AID' and code_value == '4'")["code_descr"].item()    # 'Automatic aid given'
    """
    lookup = pd.read_csv(NFIRS_RAW_DIR / "codelookup.txt", sep="^", dtype=str, encoding="latin-1", keep_default_na=False)
    lookup = lookup.apply(lambda column: column.str.strip())
    lookup = lookup[lookup["code_value"] != ""].reset_index(drop=True)
    show_table("NFIRS code list", lookup, verbose)
    return lookup


def label_codes(codes: pd.Series, field: str, lookup: pd.DataFrame) -> pd.Series:
    """Return the NFIRS label of each code of one field (empty where the code is blank or unknown).

    Input:  codes (Series of str codes, e.g. ["111", "113"]), field (str, NFIRS field id, e.g. "INC_TYPE"),
            lookup (DataFrame from read_code_lookup).
    Output: Series of str labels, same index, e.g. ["Building fires", "Cooking fire, confined to container"].

    Example:
        >>> label_codes(pd.Series(["3", "N"]), "AID", lookup).tolist()      # ['Mutual aid given', 'None']
    """
    labels = lookup[lookup["fieldid"] == field].drop_duplicates("code_value").set_index("code_value")["code_descr"]
    return codes.map(labels).fillna("")


def read_department_names(fdheader: pd.DataFrame) -> pd.Series:
    """Return the department name of each department id, as last published.

    Input:  fdheader (DataFrame of the fdheader table, all years, columns FDID, FD_NAME, source_year).
    Output: Series, index FDID (str), value name (str), e.g. "11012" -> "Gainesville Fire Rescue".

    Example:
        >>> read_department_names(fdheader).loc["11062"]
    """
    latest = fdheader[fdheader["FD_NAME"] != ""].sort_values("source_year").drop_duplicates("FDID", keep="last")
    return latest.set_index("FDID")["FD_NAME"]


def select_structure_fires(basic: pd.DataFrame, lookup: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Keep the records of the structure fire series (incident types 111-118, 120-123) and add the fire class.

    Input:  basic (DataFrame of basicincident, all years), lookup (code list).
    Output: DataFrame, the kept records with all basicincident columns plus incident_type (label) and
            fire_class ("building fire", "confined fire" or "other structure fire").

    Example:
        >>> structure = select_structure_fires(basic, lookup, verbose=False)
        >>> structure["fire_class"].value_counts().index.tolist()     # ['confined fire', 'building fire', 'other structure fire']
    """
    structure = basic[basic["INC_TYPE"].isin(STRUCTURE_FIRE_TYPES)].copy()
    structure["incident_type"] = label_codes(structure["INC_TYPE"], "INC_TYPE", lookup)
    structure["fire_class"] = structure["INC_TYPE"].map(FIRE_CLASS_BY_TYPE)
    assert structure["INCIDENT_KEY"].is_unique, "an incident key appears twice"
    if verbose:
        show_table("structure fire series", structure[["INCIDENT_KEY", "FDID", "INC_DATE", "EXP_NO", "INC_TYPE",
                                                       "incident_type", "fire_class", "AID"]], verbose)
        print(f"local records {len(basic):,} -> structure fire series {len(structure):,}")
        print(structure.groupby(["INC_TYPE", "incident_type", "fire_class"]).size().to_string(), "\n")
    return structure


# =============================================================================================
# Address normalization
# =============================================================================================
def clean_address_text(text: pd.Series) -> pd.Series:
    """Upper-case, delete apostrophes and periods, turn other punctuation into spaces, collapse spaces.

    Input:  text (Series of str or missing values).
    Output: Series of str, e.g. ["  nw 13th st. ", "Martin-Luther King Jr"] -> ["NW 13TH ST", "MARTIN LUTHER KING JR"].

    Example:
        >>> clean_address_text(pd.Series(["st. john's", None])).tolist()   # ['ST JOHNS', '']
    """
    text = text.fillna("").astype(str).str.upper()
    text = text.str.replace(PUNCTUATION_DELETED, "", regex=True).str.replace(PUNCTUATION_TO_SPACE, " ", regex=True)
    return text.str.replace(r"\s+", " ", regex=True).str.strip()


def add_ordinal_ending(name: pd.Series) -> pd.Series:
    """Give a purely numeric street name its English ordinal ending (34 -> 34TH, 1 -> 1ST, 12 -> 12TH).

    Input:  name (Series of cleaned str street names).
    Output: Series of str, numeric names with ending, other names unchanged; leading zeros dropped ("02" -> "2ND").

    Example:
        >>> add_ordinal_ending(pd.Series(["34", "1", "112", "22", "MAIN"])).tolist()  # ['34TH', '1ST', '112TH', '22ND', 'MAIN']
    """
    def ordinal(number_text: str) -> str:
        number = str(int(number_text))
        if number[-2:] in ("11", "12", "13"):
            return number + ORDINAL_TEEN_ENDING
        return number + ORDINAL_ENDINGS.get(number[-1], ORDINAL_TEEN_ENDING)
    numeric = name.str.fullmatch(r"\d+")
    return name.where(~numeric, name[numeric].map(ordinal))


def move_house_number_from_name(street_number: pd.Series, street_name: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Move a house number written at the start of the street name into the number when the number is empty.

    Only a purely numeric first word followed by more words moves ("1000 SW 134TH"); "34TH ST" and a bare road
    number ("441") stay in the name.

    Input:  street_number, street_name (Series of cleaned str, same index), e.g. ("", "1000 SW 134TH").
    Output: (street_number, street_name), e.g. ("1000", "SW 134TH").

    Example:
        >>> move_house_number_from_name(pd.Series(["", ""]), pd.Series(["1000 SW 134TH", "34TH ST"]))
        ... # (['1000', ''], ['SW 134TH', '34TH ST'])
    """
    parts = street_name.str.extract(r"^(\d+) (\S.*)$")
    moves = (street_number == "") & parts[0].notna()
    return street_number.where(~moves, parts[0]), street_name.where(~moves, parts[1])


def apply_numbered_road_aliases(street_name: pd.Series) -> pd.Series:
    """Write numbered state, county and US roads in the USPS Publication 28 Appendix F form.

    Input:  street_name (Series of cleaned str), e.g. ["SR 45", "COUNTY RD 235", "US 301", "US HWY 441", "MAIN"].
    Output: Series of str, e.g. ["STATE ROAD 45", "COUNTY ROAD 235", "US HIGHWAY 301", "US HIGHWAY 441", "MAIN"].

    Example:
        >>> apply_numbered_road_aliases(pd.Series(["SR 45", "CR1493"])).tolist()   # ['STATE ROAD 45', 'COUNTY ROAD 1493']
    """
    alternatives = "|".join(re.escape(alias) for alias in sorted(NUMBERED_ROAD_ALIASES, key=len, reverse=True))
    parts = street_name.str.extract(rf"^({alternatives}) ?(\d+[A-Z]?\b.*)$")
    found = parts[0].notna()
    return street_name.where(~found, parts[0].map(NUMBERED_ROAD_ALIASES) + " " + parts[1])


def move_street_type_from_name(street_name: pd.Series, street_type: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Move a street-type word at the end of the street name into the type when the type is empty.

    The name must keep at least one word ("PARKWAY" alone stays a name).

    Input:  street_name, street_type (Series of cleaned str, same index), e.g. ("25TH PL", "").
    Output: (street_name, street_type), the type as USPS abbreviation, e.g. ("25TH", "PL").

    Example:
        >>> move_street_type_from_name(pd.Series(["25TH PL", "PARKWAY"]), pd.Series(["", ""]))
        ... # (['25TH', 'PARKWAY'], ['PL', ''])
    """
    parts = street_name.str.extract(r"^(.*\S) (\S+)$")
    moves = (street_type == "") & parts[1].isin(list(STREET_TYPE_ABBREVIATIONS))
    return street_name.where(~moves, parts[0]), street_type.where(~moves, parts[1])


def normalize_street_parts(number: pd.Series, prefix: pd.Series, name: pd.Series, street_type: pd.Series,
                           zip_code: pd.Series) -> pd.DataFrame:
    """Normalize the parts of a street address so that fire records and address points compare equal.

    Rules, in order: clean the text (upper case, punctuation removed, spaces collapsed); house number = leading
    digits; when the number is empty, a house number at the start of the street name moves into it; direction long
    forms -> N, S, E, W, NE, NW, SE, SW, and when the prefix is blank a leading direction word of the name moves to
    the prefix; numbered roads take the Publication 28 Appendix F form (SR 45 -> STATE ROAD 45); when the type is
    empty, a street-type word at the end of the name moves into the type; a purely numeric street name gets its
    ordinal ending; street types -> USPS abbreviation (Pub 28 Appendix C1); ZIP code = first five digits. Leading
    zeros of the house number are dropped.

    Input:  number, prefix, name, street_type, zip_code (Series of str, same index), e.g. one row
            ("", "", "1234 nw 34 Street", "", "32605").
    Output: DataFrame, same index, columns street_number ("1234"), street_prefix ("NW"), street_name ("34TH"),
            street_type ("ST"), zip_code ("32605"); blanks as "".

    Example:
        >>> normalize_street_parts(pd.Series(["0100"]), pd.Series([""]), pd.Series(["nw 34"]), pd.Series(["Street"]),
        ...                        pd.Series(["32605-1234"])).iloc[0].tolist()   # ['100', 'NW', '34TH', 'ST', '32605']
    """
    street_number = clean_address_text(number).str.extract(r"^(\d+)", expand=False).fillna("")
    street_name = clean_address_text(name)
    street_number, street_name = move_house_number_from_name(street_number, street_name)
    street_number = street_number.where(street_number == "", street_number.str.lstrip("0").replace("", "0"))
    street_prefix = clean_address_text(prefix).replace(DIRECTION_ABBREVIATIONS)
    first_word = street_name.str.extract(r"^(\S+) \S", expand=False).fillna("")
    moves = (street_prefix == "") & first_word.isin(list(DIRECTION_ABBREVIATIONS))
    street_prefix = street_prefix.where(~moves, first_word.map(DIRECTION_ABBREVIATIONS))
    street_name = street_name.where(~moves, street_name.str.split(" ", n=1).str[1])
    street_name = apply_numbered_road_aliases(street_name)
    street_name, street_type = move_street_type_from_name(street_name, clean_address_text(street_type))
    street_name = add_ordinal_ending(street_name)
    street_type = street_type.replace(STREET_TYPE_ABBREVIATIONS)
    zip_five = clean_address_text(zip_code).str.extract(r"^(\d{5})", expand=False).fillna("")
    return pd.DataFrame({"street_number": street_number, "street_prefix": street_prefix, "street_name": street_name,
                         "street_type": street_type, "zip_code": zip_five})


def normalize_fire_addresses(addresses: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Normalize the street address of every local fire record (incidentaddress table).

    Input:  addresses (DataFrame of incidentaddress, all years; columns used INCIDENT_KEY, LOC_TYPE, NUM_MILE,
            STREET_PRE, STREETNAME, STREETTYPE, CITY, ZIP5).
    Output: DataFrame, one row per record, columns INCIDENT_KEY, street_number, street_prefix, street_name,
            street_type, zip_code, city ("GAINESVILLE"), location_type_code ("1" street address, "2" intersection, ...),
            normalized_address ("<number> NW 34TH ST", "" when number or name is blank).

    Example:
        >>> normalized = normalize_fire_addresses(addresses, verbose=False)
        >>> normalized.loc[0, ["street_prefix", "street_name", "street_type"]].tolist()
    """
    assert addresses["INCIDENT_KEY"].is_unique, "an incident has two address rows"
    parts = normalize_street_parts(addresses["NUM_MILE"], addresses["STREET_PRE"], addresses["STREETNAME"],
                                   addresses["STREETTYPE"], addresses["ZIP5"])
    normalized = pd.concat([addresses[["INCIDENT_KEY"]], parts], axis=1)
    normalized["city"] = clean_address_text(addresses["CITY"])
    normalized["location_type_code"] = addresses["LOC_TYPE"]
    complete = (normalized["street_number"] != "") & (normalized["street_name"] != "")
    joined = normalized[["street_number", "street_prefix", "street_name", "street_type"]].agg(" ".join, axis=1)
    normalized["normalized_address"] = joined.str.replace(r"\s+", " ", regex=True).str.strip().where(complete, "")
    if verbose:
        raw_columns = ["INCIDENT_KEY", "LOC_TYPE", "NUM_MILE", "STREET_PRE", "STREETNAME", "STREETTYPE", "CITY", "ZIP5"]
        show_table("fire addresses (input)", addresses[raw_columns], verbose)
        show_table("fire addresses (normalized)", normalized.drop(columns="normalized_address"), verbose)
        raw_number_empty = clean_address_text(addresses["NUM_MILE"]).str.extract(r"^(\d+)", expand=False).isna()
        counts = {"house number moved from name": int((raw_number_empty & (normalized["street_number"] != "")).sum()),
                  "direction moved from name": int(((clean_address_text(addresses["STREET_PRE"]) == "")
                                                    & (normalized["street_prefix"] != "")).sum()),
                  "numbered-road form applied": int(normalized["street_name"].str.match(r"^(STATE ROAD|COUNTY ROAD|US HIGHWAY) ").sum()),
                  "type moved from name": int(((clean_address_text(addresses["STREETTYPE"]) == "")
                                               & (normalized["street_type"] != "")).sum()),
                  "numeric name given ordinal": int(clean_address_text(addresses["STREETNAME"]).str.fullmatch(r"[0-9]+").sum())}
        print(f"records {len(normalized):,} | with number and name {complete.sum():,} | {counts}\n")
    return normalized


def normalize_address_points(points: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Normalize the county address points with the same rules as the fire addresses.

    Input:  points (DataFrame of the address points; columns used ADDRNUM, ROADPREDIR, ROADNAME, ROADTYPE, ZIP5,
            PARCEL, STATUS, Xlongitude, Ylatitude).
    Output: DataFrame, one row per address point, columns street_number, street_prefix, street_name, street_type,
            zip_code, parcel_id ("11285-000-000", "" if none), point_status (1 active, 2 retired, 3 planned,
            4 parcel centroid), longitude, latitude (WGS 84 degrees).

    Example:
        >>> normalized_points = normalize_address_points(points, verbose=False)
        >>> len(normalized_points)                                          # 153636
    """
    parts = normalize_street_parts(points["ADDRNUM"].astype("string"), points["ROADPREDIR"], points["ROADNAME"],
                                   points["ROADTYPE"], points["ZIP5"].astype("string"))
    normalized = parts.assign(parcel_id=points["PARCEL"].fillna("").astype(str).str.strip(), point_status=points["STATUS"],
                              longitude=points["Xlongitude"], latitude=points["Ylatitude"])
    if verbose:
        show_table("address points (input)", points, verbose)
        show_table("address points (normalized)", normalized, verbose)
        print("street types:", normalized["street_type"].value_counts().to_dict())
        print("point status:", normalized["point_status"].value_counts().to_dict(),
              "| without parcel:", int((normalized["parcel_id"] == "").sum()), "\n")
    return normalized


# =============================================================================================
# One row per fire
# =============================================================================================
def assign_fire_events(structure: pd.DataFrame, normalized_addresses: pd.DataFrame, matches: pd.DataFrame,
                       basic_aid: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Group the structure-fire records into fire events and mark the one record kept per event.

    Event key: incident date + parcel id when the record is located; incident date + normalized address (number,
    direction, name, type) when it is not; a record without a usable address is its own event, and so is every
    exposure record (exposure > 0). Only records of different departments are merged: within one date and place,
    the first record of each department (by alarm time, then incident key) forms one event, the second record of
    each department another, and so on, so two incidents of one department stay apart. Kept record per event:
    aid received (AID 1, 2) first, then no aid and other codes that are not aid given, then aid given whose receiver
    in basicaid is the reporting department itself, then any other aid given; ties go to more suppression apparatus,
    then the smaller incident key. An aid-given record alone in its event is kept.

    Input:  structure (structure fire series), normalized_addresses (from normalize_fire_addresses), matches (from
            match_to_address_points, one row per structure record), basic_aid (basicaid table).
    Output: DataFrame, one row per structure record: INCIDENT_KEY, FDID, INC_DATE, EXP_NO, AID, SUP_APP,
            aid_receiver_department_id ("11012", "" when none), parcel_id, event_id ("01052024|parcel 06440-018-000|0"),
            kept_rank (0-3), is_kept_record (bool), records_of_this_fire (int), reporting_department_ids ("11012+11062").

    Example:
        >>> events = assign_fire_events(structure, normalized_addresses, matches, basic_aid, verbose=False)
        >>> events["is_kept_record"].sum()                                 # one row per fire
    """
    # ponytail: the same calendar date is the time test, so a response that crosses midnight is not merged;
    # within a date and place, records are paired by their order in the day, not by alarm-time distance.
    receiver = structure["INCIDENT_KEY"].map(basic_aid.drop_duplicates("INCIDENT_KEY").set_index("INCIDENT_KEY")["FDIDRECAID"])
    events = structure[["INCIDENT_KEY", "FDID", "INC_DATE", "EXP_NO", "AID", "SUP_APP", "ALARM"]].copy()
    events["aid_receiver_department_id"] = receiver.fillna("").str.strip()
    events["parcel_id"] = events["INCIDENT_KEY"].map(matches.set_index("INCIDENT_KEY")["parcel_id"])
    address = events["INCIDENT_KEY"].map(normalized_addresses.set_index("INCIDENT_KEY")["normalized_address"]).fillna("")
    place = np.where(events["parcel_id"].notna(), "parcel " + events["parcel_id"].astype("string").fillna(""),
                     np.where(address != "", "address " + address, "record " + events["INCIDENT_KEY"]))
    place = np.where(events["EXP_NO"] != "0", "record " + events["INCIDENT_KEY"], place)
    events["alarm_time"] = parse_nfirs_time(events["ALARM"])
    events = events.assign(place=place).sort_values(["INC_DATE", "place", "FDID", "alarm_time", "INCIDENT_KEY"])
    order_in_department = events.groupby(["INC_DATE", "place", "FDID"]).cumcount().astype(str)
    events["event_id"] = events["INC_DATE"] + "|" + events["place"] + "|" + order_in_department
    given = events["AID"].isin(AID_GIVEN_CODES)
    events["kept_rank"] = np.select(
        [events["AID"].isin(AID_RECEIVED_CODES), given & (events["aid_receiver_department_id"] == events["FDID"]), given],
        [KEPT_RECORD_RANK_AID_RECEIVED, KEPT_RECORD_RANK_GIVEN_TO_ITSELF, KEPT_RECORD_RANK_GIVEN_TO_OTHER],
        KEPT_RECORD_RANK_NOT_GIVEN)
    events["apparatus"] = pd.to_numeric(events["SUP_APP"], errors="coerce").fillna(-1)
    events = events.sort_values(["event_id", "kept_rank", "apparatus", "INCIDENT_KEY"], ascending=[True, True, False, True])
    events["is_kept_record"] = ~events.duplicated("event_id")
    events["records_of_this_fire"] = events.groupby("event_id")["INCIDENT_KEY"].transform("size")
    events["reporting_department_ids"] = events.groupby("event_id")["FDID"].transform(lambda ids: "+".join(sorted(ids)))
    events = events.drop(columns=["ALARM", "alarm_time", "place", "apparatus"]).sort_index()
    if verbose:
        merged = events[events["records_of_this_fire"] > 1]
        show_table("fire events (input: records with their place)", events, verbose)
        print(f"records {len(events):,} -> fires {int(events['is_kept_record'].sum()):,} | events with more than one record "
              f"{merged['event_id'].nunique():,} ({len(merged):,} records) | records merged into another "
              f"{int((~events['is_kept_record']).sum()):,}")
        print("merged events by departments:",
              merged.drop_duplicates("event_id")["reporting_department_ids"].value_counts().head(10).to_dict())
        print("kept record by rank (0 aid received, 1 not given, 2 given to itself, 3 given to other):",
              events.loc[events["is_kept_record"], "kept_rank"].value_counts().sort_index().to_dict(), "\n")
    return events


def apply_one_row_per_fire_rule(structure: pd.DataFrame, events: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Keep one record per fire event and attach the event columns.

    Input:  structure (structure fire series), events (from assign_fire_events).
    Output: DataFrame, one row per fire, columns of structure plus kept_from_aid_given_record (bool, the kept record
            is aid given, AID 3 or 4), aid_receiver_department_id, records_of_this_fire, reporting_department_ids.

    Example:
        >>> kept = apply_one_row_per_fire_rule(structure, events, verbose=False)
        >>> kept["records_of_this_fire"].value_counts().to_dict()          # {1: ..., 2: ...}
    """
    kept_events = events.loc[events["is_kept_record"], ["INCIDENT_KEY", "aid_receiver_department_id",
                                                        "records_of_this_fire", "reporting_department_ids"]]
    kept = structure.merge(kept_events, on="INCIDENT_KEY", how="inner")
    kept["kept_from_aid_given_record"] = kept["AID"].isin(AID_GIVEN_CODES)
    if verbose:
        show_table("one row per fire (output)", kept[["INCIDENT_KEY", "FDID", "INC_DATE", "INC_TYPE", "AID",
                                                      "aid_receiver_department_id", "records_of_this_fire",
                                                      "reporting_department_ids", "kept_from_aid_given_record"]], verbose)
        print(f"structure records {len(structure):,} -> fires {len(kept):,} | kept rows that are aid given "
              f"{int(kept['kept_from_aid_given_record'].sum()):,}\n")
    return kept


def describe_aid_given_records(structure: pd.DataFrame, normalized_addresses: pd.DataFrame, basic_aid: pd.DataFrame,
                               basic: pd.DataFrame, fdid: str, year: int, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Describe the aid-given structure-fire records of one department and year: who received the aid, and whether
    the receiving department filed its own record of the same fire.

    The basicaid table lists, for an aid-given record, the department that received the aid (FDIDRECAID) and that
    department's incident number (INC_NOFDID). A receiving record is looked up by department and incident number,
    and separately by date and normalized address.

    Input:  structure, normalized_addresses, basic_aid (basicaid table, all years), basic (all local records),
            fdid (str, e.g. "11012"), year (int, e.g. 2024).
    Output: DataFrame, one row per aid-given record, columns INCIDENT_KEY, INC_DATE, INC_TYPE, AID, PROP_USE,
            receiving_department, receiving_incident_number, receiver_record_by_number (bool),
            receiver_record_by_date_and_address (bool), city, zip_code.

    Example:
        >>> details = describe_aid_given_records(structure, normalized, basic_aid, basic, "11012", 2024, verbose=False)
        >>> details["receiving_department"].value_counts().head(1)
    """
    records = structure[(structure["FDID"] == fdid) & (structure["source_year"] == year)
                        & structure["AID"].isin(AID_GIVEN_CODES)]
    aid = basic_aid.drop_duplicates("INCIDENT_KEY").set_index("INCIDENT_KEY")
    details = records[["INCIDENT_KEY", "INC_DATE", "INC_TYPE", "AID", "PROP_USE"]].copy()
    details["receiving_department"] = details["INCIDENT_KEY"].map(aid["FDIDRECAID"]).fillna("")
    details["receiving_incident_number"] = details["INCIDENT_KEY"].map(aid["INC_NOFDID"]).fillna("")
    local_numbers = set(zip(basic["FDID"], basic["INC_NO"].str.lstrip("0")))
    details["receiver_record_by_number"] = [
        (department, number.lstrip("0")) in local_numbers
        for department, number in zip(details["receiving_department"], details["receiving_incident_number"])]
    address_of = normalized_addresses.set_index("INCIDENT_KEY")
    details["city"] = details["INCIDENT_KEY"].map(address_of["city"]).fillna("")
    details["zip_code"] = details["INCIDENT_KEY"].map(address_of["zip_code"]).fillna("")
    details["normalized_address"] = details["INCIDENT_KEY"].map(address_of["normalized_address"]).fillna("")
    others = basic[basic["FDID"] != fdid].assign(normalized_address=basic["INCIDENT_KEY"].map(address_of["normalized_address"]))
    other_fires = set(zip(others["INC_DATE"], others["normalized_address"]))
    details["receiver_record_by_date_and_address"] = [
        address != "" and (date, address) in other_fires for date, address in zip(details["INC_DATE"], details["normalized_address"])]
    details = details.drop(columns="normalized_address")
    if verbose:
        print(f"aid-given structure-fire records, department {fdid}, {year}: {len(details)}")
        print("aid code:", details["AID"].value_counts().to_dict())
        print("incident type:", details["INC_TYPE"].value_counts().to_dict())
        print("receiving department:", details["receiving_department"].value_counts().to_dict())
        print("receiver filed a record (by its incident number):", details["receiver_record_by_number"].value_counts().to_dict())
        print("another local department filed a record with the same date and address:",
              details["receiver_record_by_date_and_address"].value_counts().to_dict())
        print("city:", details["city"].value_counts().head(8).to_dict())
        print("month:", pd.to_datetime(details["INC_DATE"], format="%m%d%Y").dt.month.value_counts().sort_index().to_dict(), "\n")
    return details


# =============================================================================================
# Address point matching
# =============================================================================================
def summarize_matched_points(pairs: pd.DataFrame, id_column: str) -> pd.DataFrame:
    """Collapse the address points matched to one record into one row: most common parcel, mean coordinates.

    Ties in the parcel count are broken by the smaller parcel id; points without a parcel id do not vote.

    Input:  pairs (DataFrame, one row per record and matched point, columns id_column, parcel_id, longitude,
            latitude), id_column (str).
    Output: DataFrame, one row per record, columns id_column, parcel_id, longitude, latitude (mean of the points),
            address_points_matched (int), e.g. an apartment block with 24 points on one parcel -> 24.

    Example:
        >>> summarize_matched_points(pairs, "INCIDENT_KEY")["address_points_matched"].max()
    """
    summary = pairs.groupby(id_column).agg(longitude=("longitude", "mean"), latitude=("latitude", "mean"),
                                           address_points_matched=("longitude", "size")).reset_index()
    votes = (pairs[pairs["parcel_id"] != ""].groupby([id_column, "parcel_id"]).size().rename("votes").reset_index()
             .sort_values([id_column, "votes", "parcel_id"], ascending=[True, False, True]).drop_duplicates(id_column))
    return summary.merge(votes[[id_column, "parcel_id"]], on=id_column, how="left")


def match_to_address_points(addresses: pd.DataFrame, normalized_points: pd.DataFrame, id_column: str = "INCIDENT_KEY",
                            verbose: bool = VERBOSE) -> pd.DataFrame:
    """Match each address to the county address points in three levels; the first level that hits wins.

    Level 1: number, direction, name and type. Level 2: number, direction and name, using only points whose street
    type does not contradict the record's (empty on one side or equal). Level 3: number, name and ZIP, using only
    points whose direction and type do not contradict the record's. A record that carries a suffix direction (column
    street_suffix, historic structures only) uses only points whose direction equals that suffix, because the
    county points carry their direction only as a prefix. A record without house number or street name is not
    matched; level 3 needs a ZIP code. Used for the fire records and for the historic structures (which have no ZIP,
    so they can only match on levels 1 and 2).

    Input:  addresses (DataFrame, one row per record, columns id_column and the normalized street parts),
            normalized_points (from normalize_address_points), id_column (str, "INCIDENT_KEY" or "SITEID").
    Output: DataFrame, one row per record, columns id_column, address_match_level (1, 2, 3 or <NA>),
            address_points_matched (Int64, points used), parcel_id (str or <NA>), longitude, latitude (WGS 84 or NaN).

    Example:
        >>> matches = match_to_address_points(fire_addresses, normalized_points, verbose=False)
        >>> matches["address_match_level"].value_counts(dropna=False).to_dict()
    """
    result = addresses[[id_column]].copy()
    result["address_match_level"] = pd.array([pd.NA] * len(result), dtype="Int64")
    result["address_points_matched"] = pd.array([pd.NA] * len(result), dtype="Int64")
    result["parcel_id"], result["longitude"], result["latitude"] = pd.NA, np.nan, np.nan
    usable_points = normalized_points[(normalized_points["street_number"] != "") & (normalized_points["street_name"] != "")]
    usable_points = usable_points.assign(point_direction=usable_points["street_prefix"])
    suffix_column = ["street_suffix"] if "street_suffix" in addresses.columns else []
    open_rows = ((addresses["street_number"] != "") & (addresses["street_name"] != "")).values
    for level, key_columns in MATCH_LEVEL_KEYS.items():
        checked = MATCH_LEVEL_NO_CONFLICT_FIELDS.get(level, [])
        candidates = addresses.loc[open_rows, [id_column] + key_columns + checked + suffix_column]
        if "zip_code" in key_columns:
            candidates = candidates[candidates["zip_code"] != ""]
        pairs = candidates.merge(usable_points[key_columns + checked + ["point_direction", "parcel_id", "longitude", "latitude"]],
                                 on=key_columns, suffixes=("", "_point"))
        for field in checked:
            record_value, point_value = pairs[field], pairs[f"{field}_point"]
            pairs = pairs[(record_value == "") | (point_value == "") | (record_value == point_value)]
        if suffix_column:
            pairs = pairs[(pairs["street_suffix"] == "") | (pairs["street_suffix"] == pairs["point_direction"])]
        hits = summarize_matched_points(pairs, id_column).set_index(id_column)
        rows = result[id_column].isin(hits.index)
        for column in ["address_points_matched", "parcel_id", "longitude", "latitude"]:
            result.loc[rows, column] = result.loc[rows, id_column].map(hits[column]).values
        result.loc[rows, "address_match_level"] = level
        open_rows = open_rows & ~addresses[id_column].isin(hits.index).values
        if verbose:
            print(f"level {level} ({', '.join(key_columns)}): {rows.sum():,} matched, {open_rows.sum():,} still open")
    if verbose:
        print(f"not matched (incl. no number or name): {result['address_match_level'].isna().sum():,} of {len(result):,}")
        show_table("address point matches", result, verbose)
    return result


# =============================================================================================
# Historic structures (building material)
# =============================================================================================
def split_one_line_address(address: pd.Series) -> pd.DataFrame:
    """Split one-string addresses ("1234 NW 6TH STREET") into number, direction, name, type and suffix direction,
    then normalize them.

    Words are read from both ends: a leading word starting with a digit is the house number (a range "1234-1236"
    keeps its first number); a following direction word is the prefix; a trailing direction word is the suffix
    direction; a trailing street-type word is the type; the rest is the name. The prefix, suffix and type are taken
    only while at least one word remains for the name. The county address points carry no suffix direction, only a
    prefix, so a suffix stands in for the prefix when the prefix is empty ("ARCHER RD SW" -> SW ARCHER RD), and the
    matcher requires the suffix to equal the point's direction ("MAIN ST E" and "MAIN ST W" no longer share a key).

    Input:  address (Series of str, e.g. ["1234 NW 6TH STREET", "1234 S MAIN ST W", "1234 ARCHER RD SW"]).
    Output: DataFrame from normalize_street_parts plus street_suffix, same index, e.g. rows
            ("1234", "NW", "6TH", "ST", "", ""), ("1234", "S", "MAIN", "ST", "", "W"), ("1234", "SW", "ARCHER", "RD", "", "SW").

    Example:
        >>> split_one_line_address(pd.Series(["10 NW 18TH TERR"])).iloc[0].tolist()   # ['10', 'NW', '18TH', 'TER', '', '']
    """
    def split_words(text: str) -> tuple[str, str, str, str, str]:
        words = text.split()
        number = words.pop(0) if words and words[0][0].isdigit() else ""
        prefix = words.pop(0) if len(words) > 1 and words[0] in DIRECTION_ABBREVIATIONS else ""
        suffix = words.pop() if len(words) > 1 and words[-1] in DIRECTION_ABBREVIATIONS else ""
        street_type = words.pop() if len(words) > 1 and words[-1] in STREET_TYPE_ABBREVIATIONS else ""
        return number, prefix or suffix, " ".join(words), street_type, suffix

    first_of_range = address.fillna("").str.replace(r"^\s*(\d+)\s*-\s*\d+", r"\1", regex=True)
    parts = pd.DataFrame(clean_address_text(first_of_range).map(split_words).tolist(), index=address.index,
                         columns=["number", "prefix", "name", "type", "suffix"])
    normalized = normalize_street_parts(parts["number"], parts["prefix"], parts["name"], parts["type"],
                                        pd.Series("", index=address.index))
    return normalized.assign(street_suffix=parts["suffix"].replace(DIRECTION_ABBREVIATIONS))


def read_historic_structures(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the historic structures of the county and parse their address and year built.

    The year built is the four digits of YEARBUILT; a year outside 1565-2026 (such as "0000") is unknown and left
    missing, so it can neither choose a structure nor produce a year gap.

    Input:  none (reads the county extract of the Florida Master Site File structures).
    Output: DataFrame, one row per structure (5,814), columns SITEID ("AL00123"), ADDRESS, YEARBUILT ("C1930"),
            historic_year_built (Int64, 1930), DESTROYED ("NO"/"YES"), STRUCSYS1 ("WOOD FRAME"), EXTFABRIC1
            ("DROP SIDING"), STRUCUSE1, PLOTMTHD ("D" digitized, "M" address matched, "X" external), the normalized
            street parts with street_suffix, longitude, latitude (WGS 84).

    Example:
        >>> historic = read_historic_structures(verbose=False)
        >>> historic["STRUCSYS1"].notna().sum()                            # 4033
    """
    layer = gpd.read_file(HISTORIC_STRUCTURES_GPKG)
    historic = pd.DataFrame(layer.drop(columns="geometry"))
    historic["longitude"], historic["latitude"] = layer.geometry.x, layer.geometry.y
    for column in ["STRUCSYS1", "EXTFABRIC1", "YEARBUILT", "DESTROYED", "ADDRESS"]:
        historic[column] = historic[column].astype("string").str.strip().replace("", pd.NA)
    year = pd.to_numeric(historic["YEARBUILT"].str.extract(HISTORIC_YEAR_PATTERN, expand=False), errors="coerce").astype("Int64")
    plausible = (year >= EARLIEST_PLAUSIBLE_YEAR_BUILT) & (year <= LATEST_PLAUSIBLE_YEAR_BUILT)
    historic["historic_year_built"] = year.where(plausible.fillna(False))
    parts = split_one_line_address(historic["ADDRESS"].fillna(""))
    historic = pd.concat([historic[["SITEID", "ADDRESS", "YEARBUILT", "historic_year_built", "DESTROYED", "STRUCSYS1",
                                    "EXTFABRIC1", "STRUCUSE1", "PLOTMTHD", "longitude", "latitude"]], parts], axis=1)
    assert historic["SITEID"].is_unique, "a historic site id appears twice"
    if verbose:
        show_table("historic structures (parsed)", historic.rename(columns={"ADDRESS": "PHY_ADDR1"}), verbose)
        print(f"structures {len(historic):,} | structural system {historic['STRUCSYS1'].notna().sum():,} | exterior "
              f"{historic['EXTFABRIC1'].notna().sum():,} | plausible year built {historic['historic_year_built'].notna().sum():,} "
              f"(four digits outside {EARLIEST_PLAUSIBLE_YEAR_BUILT}-{LATEST_PLAUSIBLE_YEAR_BUILT}: {int((year.notna() & ~plausible.fillna(False)).sum())}) "
              f"| destroyed {int((historic['DESTROYED'] == 'YES').sum())} | with number and name "
              f"{int(((historic['street_number'] != '') & (historic['street_name'] != '')).sum()):,} "
              f"| with a suffix direction {int((historic['street_suffix'] != '').sum())}\n")
    return historic


def assign_parcels_to_historic_structures(historic: pd.DataFrame, normalized_points: pd.DataFrame,
                                          verbose: bool = VERBOSE) -> pd.DataFrame:
    """Give each historic structure a parcel: (A) by address match to the address points, else (B) the parcel of
    the nearest address point with a parcel when it lies within 25 m, else none.

    Input:  historic (from read_historic_structures), normalized_points (from normalize_address_points).
    Output: DataFrame, one row per structure, columns SITEID, parcel_id (str or <NA>), parcel_method
            ("address level 1", "address level 2", "nearest address point", "none"), nearest_point_distance_m
            (float, method B only).

    Example:
        >>> assigned = assign_parcels_to_historic_structures(historic, normalized_points, verbose=False)
        >>> assigned["parcel_method"].value_counts().to_dict()
    """
    matches = match_to_address_points(historic, normalized_points, id_column="SITEID", verbose=False)
    assigned = matches[["SITEID", "parcel_id"]].copy()
    assigned["parcel_method"] = ("address level " + matches["address_match_level"].astype("string")).where(
        matches["parcel_id"].notna(), "none")
    assigned["nearest_point_distance_m"] = np.nan
    open_rows = assigned["parcel_id"].isna()
    structures = gpd.GeoDataFrame(historic.loc[open_rows.values, ["SITEID"]],
                                  geometry=gpd.points_from_xy(historic.loc[open_rows.values, "longitude"],
                                                              historic.loc[open_rows.values, "latitude"]), crs=4326).to_crs(METRIC_CRS)
    with_parcel = normalized_points[normalized_points["parcel_id"] != ""]
    points = gpd.GeoDataFrame(with_parcel[["parcel_id"]], geometry=gpd.points_from_xy(with_parcel["longitude"], with_parcel["latitude"]),
                              crs=4326).to_crs(METRIC_CRS)
    nearest = gpd.sjoin_nearest(structures, points, max_distance=NEAREST_POINT_MAX_DISTANCE_M, distance_col="distance_m")
    nearest = nearest.sort_values(["SITEID", "distance_m", "parcel_id"]).drop_duplicates("SITEID").set_index("SITEID")
    rows = assigned["SITEID"].isin(nearest.index)
    assigned.loc[rows, "parcel_id"] = assigned.loc[rows, "SITEID"].map(nearest["parcel_id"]).values
    assigned.loc[rows, "nearest_point_distance_m"] = assigned.loc[rows, "SITEID"].map(nearest["distance_m"]).values
    assigned.loc[rows, "parcel_method"] = "nearest address point"
    if verbose:
        print("historic structures by parcel method:", assigned["parcel_method"].value_counts().to_dict())
        print("method by plotting method:")
        print(pd.crosstab(historic["PLOTMTHD"].values, assigned["parcel_method"].values).to_string())
        print(f"nearest-point distance (m): median {assigned['nearest_point_distance_m'].median():.1f}, "
              f"max {assigned['nearest_point_distance_m'].max():.1f}")
        show_table("historic structure parcels", assigned, verbose)
    return assigned


def choose_historic_structure_per_parcel(historic: pd.DataFrame, assigned: pd.DataFrame, parcels: pd.DataFrame,
                                         verbose: bool = VERBOSE) -> pd.DataFrame:
    """Pick one historic structure per parcel: not destroyed first, then year built closest to the parcel's.

    Ties after both rules go to the smaller site id. The number of structures on the parcel is kept.

    Input:  historic (from read_historic_structures), assigned (from assign_parcels_to_historic_structures),
            parcels (from read_parcels, for the parcel's actual year built).
    Output: DataFrame, one row per parcel with a structure, columns parcel_id, historic_site_id, structural_system,
            exterior_material, historic_record_year_built (Int64), historic_record_destroyed (bool),
            historic_structures_on_parcel (int), e.g. ("12345-000-000", "AL01234", "WOOD FRAME", "DROP SIDING",
            1925, False, 1).

    Example:
        >>> chosen = choose_historic_structure_per_parcel(historic, assigned, parcels, verbose=False)
        >>> chosen["historic_structures_on_parcel"].max()
    """
    placed = historic.merge(assigned[["SITEID", "parcel_id"]], on="SITEID").dropna(subset=["parcel_id"])
    placed = placed.merge(parcels[["parcel_id", "actual_year_built"]], on="parcel_id", how="left")
    placed["destroyed_rank"] = (placed["DESTROYED"] != NOT_DESTROYED).astype(int)
    placed["year_gap"] = (placed["historic_year_built"] - placed["actual_year_built"]).abs().astype("Float64").fillna(np.inf)
    placed["structures_on_parcel"] = placed.groupby("parcel_id")["SITEID"].transform("size")
    chosen = placed.sort_values(["parcel_id", "destroyed_rank", "year_gap", "SITEID"]).drop_duplicates("parcel_id")
    chosen = pd.DataFrame({
        "parcel_id": chosen["parcel_id"], "historic_site_id": chosen["SITEID"].astype("string"),
        "structural_system": chosen["STRUCSYS1"], "exterior_material": chosen["EXTFABRIC1"],
        "historic_record_year_built": chosen["historic_year_built"],
        "historic_record_destroyed": (chosen["DESTROYED"] == "YES").astype("boolean").where(chosen["DESTROYED"].notna()),
        "historic_structures_on_parcel": chosen["structures_on_parcel"].astype("Int64")}).reset_index(drop=True)
    if verbose:
        print(f"structures with a parcel {len(placed):,} on {len(chosen):,} parcels | parcels with more than one structure "
              f"{int((chosen['historic_structures_on_parcel'] > 1).sum()):,} (max {chosen['historic_structures_on_parcel'].max()})")
        show_table("one historic structure per parcel", chosen, verbose)
    return chosen


def read_year_built_decades(longitude: pd.Series, latitude: pd.Series) -> pd.Series:
    """Return the decade label of the 2024 year-built polygon under each point ("1970 - 1979", no-value, or <NA>).

    Input:  longitude, latitude (Series of WGS 84 degrees, NaN where unknown).
    Output: Series of str, same index, YB_DECADE of the polygon containing the point, <NA> outside every polygon.

    Example:
        >>> read_year_built_decades(pd.Series([-82.3473]), pd.Series([29.6470])).iloc[0]
    """
    decades = gpd.read_file(YEAR_BUILT_DECADES_GPKG)[["YB_DECADE", "geometry"]]
    known = longitude.notna() & latitude.notna()
    points = gpd.GeoDataFrame(geometry=gpd.points_from_xy(longitude[known], latitude[known]), index=longitude[known].index, crs=4326)
    hits = gpd.sjoin(points, decades, predicate="within", how="left")
    hits = hits[~hits.index.duplicated(keep="first")]
    return hits["YB_DECADE"].reindex(longitude.index).astype("string")


# =============================================================================================
# Parcels, city limits, building age
# =============================================================================================
def read_parcels(labels: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Read the Alachua parcels and label their use code, construction class and improvement quality.

    Blank codes (0 for numbers, a space for quality) become missing. Year built 0 becomes missing. The layer has
    one row per polygon; a parcel made of several polygons repeats with identical attributes and is kept once.

    Input:  labels (DataFrame from build_parcel_code_labels).
    Output: DataFrame, one row per parcel (108,929 parcels from 118,526 polygons), columns parcel_id,
            parcel_use_code ("001"), parcel_use
            ("Single Family"), parcel_use_group ("Residential"), actual_year_built (Int64, 1987),
            effective_year_built, construction_class_code ("4" or <NA>), construction_class,
            improvement_quality_code ("3" or <NA>), improvement_quality, living_area_sqft, building_count,
            residential_unit_count, census_block_group ("120010019081"), PHY_ADDR1, PHY_CITY.

    Example:
        >>> parcels = read_parcels(labels, verbose=False)
        >>> parcels["construction_class_code"].notna().sum()               # 30
    """
    raw = pd.read_csv(PARCELS_CSV, dtype={"PARCEL_ID": str, "DOR_UC": str, "PA_UC": str, "IMP_QUAL": str, "CENSUS_BK": str},
                      keep_default_na=False, na_values={"ACT_YR_BLT": [""], "EFF_YR_BLT": [""], "CONST_CLAS": [""]})
    show_table("parcels (input)", raw, verbose)
    # A parcel drawn as several polygons appears once per polygon with identical roll attributes; keep one row.
    attributes = [column for column in raw.columns if column not in ("OBJECTID", "centroid_longitude", "centroid_latitude")]
    assert raw.duplicated("PARCEL_ID").sum() == raw.duplicated(attributes).sum(), "copies of a parcel id differ in attributes"
    if verbose:
        print(f"polygons {len(raw):,} -> parcels {raw['PARCEL_ID'].nunique():,} "
              f"({int(raw['PARCEL_ID'].duplicated(keep=False).sum()):,} polygons share an id with another polygon)")
    raw = raw.drop_duplicates("PARCEL_ID").reset_index(drop=True)

    def label_of(field: str) -> pd.Series:
        return labels[labels["field"] == field].set_index("code")["label"]

    def blank_to_missing(values: pd.Series) -> pd.Series:
        numbers = pd.to_numeric(values, errors="coerce").astype("Int64")
        return numbers.where(numbers != BLANK_NUMERIC_CODE)

    use_code = raw["DOR_UC"].str.strip().str.zfill(3)
    construction = blank_to_missing(raw["CONST_CLAS"]).astype("string")
    quality = raw["IMP_QUAL"].str.strip().replace("", pd.NA).astype("string")
    use_labels = labels[labels["field"] == "DOR_UC"].set_index("code")
    parcels = pd.DataFrame({
        "parcel_id": raw["PARCEL_ID"].str.strip(),
        "parcel_use_code": use_code, "parcel_use": use_code.map(use_labels["label"]),
        "parcel_use_group": use_code.map(use_labels["group"]),
        "actual_year_built": blank_to_missing(raw["ACT_YR_BLT"]), "effective_year_built": blank_to_missing(raw["EFF_YR_BLT"]),
        "construction_class_code": construction, "construction_class": construction.map(label_of("CONST_CLAS")),
        "improvement_quality_code": quality, "improvement_quality": quality.map(label_of("IMP_QUAL")),
        "living_area_sqft": pd.to_numeric(raw["TOT_LVG_AR"], errors="coerce").astype("Int64"),
        "building_count": pd.to_numeric(raw["NO_BULDNG"], errors="coerce").astype("Int64"),
        "residential_unit_count": pd.to_numeric(raw["NO_RES_UNT"], errors="coerce").astype("Int64"),
        "census_block_group": raw["CENSUS_BK"].str.strip(),
        "PHY_ADDR1": raw["PHY_ADDR1"], "PHY_CITY": raw["PHY_CITY"]})
    if verbose:
        show_table("parcels (labelled)", parcels, verbose)
        print("use codes without a label:", sorted(parcels.loc[parcels["parcel_use"].isna(), "parcel_use_code"].unique()))
        print("quality codes without a label:", sorted(parcels.loc[parcels["improvement_quality_code"].notna()
                                                                   & parcels["improvement_quality"].isna(), "improvement_quality_code"].unique()))
        print("construction class filled:", int(parcels["construction_class_code"].notna().sum()), "of", f"{len(parcels):,}", "\n")
    return parcels


def flag_city_limits(longitude: pd.Series, latitude: pd.Series) -> pd.Series:
    """Tell for each point whether it lies inside the Gainesville city limits (missing where no point).

    Input:  longitude, latitude (Series of WGS 84 degrees, NaN where unknown).
    Output: Series of nullable bool, same index, e.g. a point on the UF campus -> True, Newberry -> False, NaN -> <NA>.

    Example:
        >>> flag_city_limits(pd.Series([-82.3473, -82.6060]), pd.Series([29.6470, 29.6460])).tolist()   # [True, False]
    """
    city = gpd.read_file(CITY_LIMITS_GPKG).to_crs(4326).union_all()
    points = gpd.GeoSeries(gpd.points_from_xy(longitude, latitude), index=longitude.index, crs=4326)
    inside = pd.Series(points.within(city), index=longitude.index).astype("boolean")
    return inside.where(longitude.notna() & latitude.notna())


def parse_nfirs_time(values: pd.Series) -> pd.Series:
    """Parse NFIRS date-times written as MMDDYYYYhhmm (leading zero sometimes dropped).

    Input:  values (Series of str, e.g. ["010420250403", "10420250403", ""]).
    Output: Series of datetime64, NaT where blank, e.g. [2025-01-04 04:03, 2025-01-04 04:03, NaT].

    Example:
        >>> parse_nfirs_time(pd.Series(["10420250403"])).iloc[0]           # Timestamp('2025-01-04 04:03:00')
    """
    text = values.fillna("").str.strip()
    return pd.to_datetime(text.where(text == "", text.str.zfill(DATE_TIME_DIGITS)), format="%m%d%Y%H%M", errors="coerce")


# =============================================================================================
# Assembly
# =============================================================================================
OUTPUT_COLUMNS = [
    "incident_key", "incident_date", "incident_year", "department_id", "department_name", "exposure_number",
    "incident_type_code", "incident_type", "fire_class", "aid_code", "aid", "kept_from_aid_given_record",
    "aid_receiver_department_id", "records_of_this_fire", "reporting_department_ids", "property_use_code", "property_use", "fire_spread_code", "fire_spread", "structure_type_code", "structure_type",
    "stories_above_ground", "detector_presence", "sprinkler_presence", "suppression_apparatus_count",
    "suppression_personnel_count", "alarm_time", "arrival_time", "last_unit_cleared_time", "property_loss_usd",
    "contents_loss_usd", "street_number", "street_prefix", "street_name", "street_type", "city", "zip_code",
    "location_type_code", "address_match_level", "address_points_matched", "parcel_id", "longitude", "latitude",
    "in_gainesville_city_limits", "parcel_use_code", "parcel_use", "parcel_use_group", "actual_year_built",
    "effective_year_built", "construction_class_code", "construction_class", "historic_site_id", "structural_system",
    "exterior_material", "historic_record_year_built", "historic_record_destroyed", "historic_structures_on_parcel",
    "historic_record_year_gap_years", "historic_record_matches_building", "improvement_quality_code",
    "improvement_quality", "living_area_sqft", "building_count", "residential_unit_count", "census_block_group",
    "building_age_at_fire_years", "built_after_fire"]  # [DESIGN] column order of the output table


def assemble_building_fire_table(kept: pd.DataFrame, fire_incidents: pd.DataFrame, normalized_addresses: pd.DataFrame,
                                 matches: pd.DataFrame, parcels: pd.DataFrame, historic_by_parcel: pd.DataFrame,
                                 department_names: pd.Series, lookup: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Join the kept fire records with their fire module, address, match, parcel and historic structure, and
    compute building age.

    Input:  kept (one record per fire, from apply_one_row_per_fire_rule), fire_incidents (fireincident table),
            normalized_addresses, matches (from match_to_address_points), parcels (from read_parcels),
            historic_by_parcel (from choose_historic_structure_per_parcel), department_names (FDID -> name),
            lookup (NFIRS code list).
    Output: DataFrame, one row per fire, columns OUTPUT_COLUMNS, sorted by incident_date then incident_key.
            historic_structures_on_parcel is 0 for a fire with a parcel but no historic structure on it;
            historic_record_year_gap_years is |historic year built - parcel actual year built| and
            historic_record_matches_building is True when that gap is at most 5 years (both empty when a year is missing).

    Example:
        >>> table = assemble_building_fire_table(kept, fire_incidents, normalized, matches, parcels, chosen, names, lookup, False)
        >>> table.columns.tolist() == OUTPUT_COLUMNS                       # True
    """
    fire = fire_incidents.drop_duplicates("INCIDENT_KEY").set_index("INCIDENT_KEY")
    address = normalized_addresses.set_index("INCIDENT_KEY")
    match = matches.set_index("INCIDENT_KEY")
    keys = kept["INCIDENT_KEY"]

    def from_fire(field: str) -> pd.Series:
        return keys.map(fire[field]).fillna("")

    table = pd.DataFrame({
        "incident_key": keys,
        "incident_date": pd.to_datetime(kept["INC_DATE"], format="%m%d%Y"),
        "department_id": kept["FDID"], "department_name": kept["FDID"].map(department_names),
        "exposure_number": pd.to_numeric(kept["EXP_NO"]).astype("Int64"),
        "incident_type_code": kept["INC_TYPE"], "incident_type": kept["incident_type"], "fire_class": kept["fire_class"],
        "aid_code": kept["AID"], "aid": label_codes(kept["AID"], "AID", lookup),
        "kept_from_aid_given_record": kept["kept_from_aid_given_record"],
        "aid_receiver_department_id": kept["aid_receiver_department_id"],
        "records_of_this_fire": kept["records_of_this_fire"].astype("Int64"),
        "reporting_department_ids": kept["reporting_department_ids"],
        "property_use_code": kept["PROP_USE"], "property_use": label_codes(kept["PROP_USE"], "PROP_USE", lookup),
        "fire_spread_code": from_fire("FIRE_SPRD"), "structure_type_code": from_fire("STRUC_TYPE"),
        "stories_above_ground": pd.to_numeric(from_fire("BLDG_ABOVE"), errors="coerce").astype("Int64"),
        "detector_presence": label_codes(from_fire("DETECTOR"), "DETECTOR", lookup),
        "sprinkler_presence": label_codes(from_fire("AES_PRES"), "AES_PRES", lookup),
        "suppression_apparatus_count": pd.to_numeric(kept["SUP_APP"], errors="coerce").astype("Int64"),
        "suppression_personnel_count": pd.to_numeric(kept["SUP_PER"], errors="coerce").astype("Int64"),
        "alarm_time": parse_nfirs_time(kept["ALARM"]), "arrival_time": parse_nfirs_time(kept["ARRIVAL"]),
        "last_unit_cleared_time": parse_nfirs_time(kept["LU_CLEAR"]),
        "property_loss_usd": pd.to_numeric(kept["PROP_LOSS"], errors="coerce").astype("Int64"),
        "contents_loss_usd": pd.to_numeric(kept["CONT_LOSS"], errors="coerce").astype("Int64")})
    table["incident_year"] = table["incident_date"].dt.year
    table["fire_spread"] = label_codes(table["fire_spread_code"], "FIRE_SPRD", lookup)
    table["structure_type"] = label_codes(table["structure_type_code"], "STRUC_TYPE", lookup)
    for column in ["street_number", "street_prefix", "street_name", "street_type", "city", "zip_code", "location_type_code"]:
        table[column] = keys.map(address[column]).fillna("")
    for column in ["address_match_level", "address_points_matched", "parcel_id", "longitude", "latitude"]:
        table[column] = keys.map(match[column])
    table["address_match_level"] = table["address_match_level"].astype("Int64")
    table["address_points_matched"] = table["address_points_matched"].astype("Int64")
    table["in_gainesville_city_limits"] = flag_city_limits(table["longitude"].astype(float), table["latitude"].astype(float))
    parcel_columns = [column for column in OUTPUT_COLUMNS if column in parcels.columns and column != "parcel_id"]
    table = table.merge(parcels[["parcel_id"] + parcel_columns], on="parcel_id", how="left")
    table = table.merge(historic_by_parcel, on="parcel_id", how="left")
    on_parcel = table["historic_structures_on_parcel"]
    table["historic_structures_on_parcel"] = on_parcel.where(on_parcel.notna() | table["parcel_use_code"].isna(), 0).astype("Int64")
    table["historic_record_year_gap_years"] = (table["historic_record_year_built"] - table["actual_year_built"]).abs().astype("Int64")
    gap = table["historic_record_year_gap_years"]
    table["historic_record_matches_building"] = (gap <= YEAR_AGREEMENT_TOLERANCE_YEARS).astype("boolean").where(gap.notna())
    built = table["actual_year_built"]
    usable = built.notna() & (built > 0) & (built <= table["incident_year"])
    table["building_age_at_fire_years"] = (table["incident_year"] - built).where(usable).astype("Int64")
    table["built_after_fire"] = (built > table["incident_year"]).astype("boolean").where(built.notna())
    text_columns = [column for column in OUTPUT_COLUMNS if table[column].dtype == object or str(table[column].dtype) in ("str", "string")]
    table[text_columns] = table[text_columns].replace("", pd.NA).astype("string")
    table = table[OUTPUT_COLUMNS].sort_values(["incident_date", "incident_key"]).reset_index(drop=True)
    if verbose:
        show_table("building fire table", table, verbose)
        print(table.dtypes.to_string(), "\n")
    return table


# =============================================================================================
# Checks
# =============================================================================================
def is_building_fire(table: pd.DataFrame) -> pd.Series:
    """Tell which rows are building fires (incident type 111) of the original fire (exposure 0).

    Input:  table (DataFrame with incident_type_code and exposure_number).
    Output: Series of bool, same index.

    Example:
        >>> is_building_fire(table).sum()
    """
    return (table["incident_type_code"] == BUILDING_FIRE_TYPE) & (table["exposure_number"] == FIRST_EXPOSURE)


def check_funnel(basic: pd.DataFrame, structure: pd.DataFrame, matches: pd.DataFrame, table: pd.DataFrame,
                 verbose: bool = VERBOSE) -> pd.DataFrame:
    """Count the records left after each step, for all records and for building fires (type 111, exposure 0).

    Steps: county records; structure fire series; located at level 1, 2, 3 (structure records); one row per fire;
    located, building attributes, year built, construction class, historic record, material and material with
    matching years (rows of the final table).

    Input:  basic (all local records), structure (structure fire series), matches (one row per structure record),
            table (final table).
    Output: DataFrame, columns check ("funnel"), group (e.g. "all records | located level 1"), value (int).

    Example:
        >>> check_funnel(basic, structure, matches, table, verbose=False).head(3)
    """
    building_record = (structure["INC_TYPE"] == BUILDING_FIRE_TYPE) & (structure["EXP_NO"] == "0")
    level = structure["INCIDENT_KEY"].map(matches.set_index("INCIDENT_KEY")["address_match_level"])
    rows = [("county records", len(basic), None), ("structure fire series", len(structure), int(building_record.sum()))]
    for value in [1, 2, 3]:
        rows.append((f"structure records located, level {value}", int((level == value).sum()),
                     int((level[building_record] == value).sum())))
    rows.append(("structure records located, any level", int(level.notna().sum()), int(level[building_record].notna().sum())))
    material = lambda frame: frame["structural_system"].notna() | frame["exterior_material"].notna()
    steps = {
        "one row per fire": lambda frame: len(frame),
        "fires located": lambda frame: int(frame["address_match_level"].notna().sum()),
        "building attributes joined": lambda frame: int(frame["parcel_use_code"].notna().sum()),
        "year built present": lambda frame: int(frame["actual_year_built"].notna().sum()),
        "construction class present": lambda frame: int(frame["construction_class_code"].notna().sum()),
        "historic record": lambda frame: int(frame["historic_site_id"].notna().sum()),
        "material (structural system or exterior)": lambda frame: int(material(frame).sum()),
        "material with matching years": lambda frame: int((material(frame) & frame["historic_record_matches_building"].fillna(False)).sum())}
    building = table[is_building_fire(table)]
    for name, count in steps.items():
        rows.append((name, count(table), count(building)))
    funnel = pd.DataFrame(rows, columns=["step", "all records", "building fires (111, exposure 0)"])
    if verbose:
        print("funnel:")
        print(funnel.to_string(index=False), "\n")
    long = funnel.melt(id_vars="step", var_name="subset", value_name="value").dropna()
    return pd.DataFrame({"check": "funnel", "group": long["subset"] + " | " + long["step"], "value": long["value"].astype(int)})


def check_building_fires_by_year(structure: pd.DataFrame, table: pd.DataFrame, basic: pd.DataFrame,
                                 verbose: bool = VERBOSE) -> pd.DataFrame:
    """Count building fires (111, exposure 0) per year for GFR and ACFR under the base rule (aid-given records
    dropped, NFIRS guidelines) and the event rule (one row per fire), and list the months without any record.

    The base rule is also the reference check: type 111, aid 3/4 removed, all exposures must give 647 (GFR) and 566
    (ACFR) records over 2012-2025.

    Input:  structure (structure fire series), table (final table), basic (all local records).
    Output: DataFrame, columns check, group ("GFR 11012 | 2024"), value (count, or month list as text).

    Example:
        >>> check_building_fires_by_year(structure, table, basic, verbose=False).query("check == 'months without records'")
    """
    building = structure[(structure["INC_TYPE"] == BUILDING_FIRE_TYPE) & (structure["EXP_NO"] == "0")]
    base = building[~building["AID"].isin(AID_GIVEN_CODES)].groupby(["FDID", "source_year"]).size()
    final = table[is_building_fire(table)].groupby(["department_id", "incident_year"]).size()
    all_exposures = structure[(structure["INC_TYPE"] == BUILDING_FIRE_TYPE) & ~structure["AID"].isin(AID_GIVEN_CODES)]
    reference = all_exposures[all_exposures["FDID"].isin(LARGE_DEPARTMENTS)].groupby("FDID").size().to_dict()
    assert reference == REFERENCE_BUILDING_FIRES_ALL_EXPOSURES, f"reference count not reproduced: {reference}"
    months = pd.to_datetime(basic["INC_DATE"], format="%m%d%Y").dt.month
    rows = []
    for fdid in LARGE_DEPARTMENTS:
        for year in NFIRS_YEARS:
            group = f"{fdid} | {year}"
            rows.append(("building fires, base rule", group, int(base.get((fdid, year), 0))))
            rows.append(("building fires, event rule", group, int(final.get((fdid, year), 0))))
            present = set(months[(basic["FDID"] == fdid) & (basic["source_year"] == year)])
            missing = [month for month in range(1, 13) if month not in present]
            rows.append(("months without records", group, ",".join(map(str, missing)) if missing else "none"))
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        print("reference (type 111, aid 3/4 removed, all exposures):", reference, "expected", REFERENCE_BUILDING_FIRES_ALL_EXPOSURES)
        wide = checks.assign(department=checks["group"].str[:5], year=checks["group"].str[-4:]).pivot(
            index="year", columns=["department", "check"], values="value")
        print(wide.to_string(), "\n")
        totals = checks[checks["check"] != "months without records"].assign(department=checks["group"].str[:5])
        print("totals 2012-2025:", totals.groupby(["department", "check"])["value"].sum().to_dict(), "\n")
    return checks


def check_fire_events(events: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Describe how records became fires: merged events by pair of departments, records per fire, and per
    department and year how many aid-given records were kept as the fire's row or merged into another record.

    Input:  events (from assign_fire_events, one row per structure record).
    Output: DataFrame, columns check, group, value (int).

    Example:
        >>> check_fire_events(events, verbose=False).query("check == 'merged events by departments'")
    """
    fires = events[events["is_kept_record"]]
    merged = fires[fires["records_of_this_fire"] > 1]
    rows = [("fire events", "structure records", len(events)), ("fire events", "fires", len(fires)),
            ("fire events", "fires merged from more than one record", len(merged)),
            ("fire events", "records merged into another record", int((~events["is_kept_record"]).sum()))]
    rows += [("merged events by departments", ids, int(count)) for ids, count in merged["reporting_department_ids"].value_counts().items()]
    rows += [("fires by records merged", str(count), int(number)) for count, number in fires["records_of_this_fire"].value_counts().sort_index().items()]
    given = events[events["AID"].isin(AID_GIVEN_CODES)]
    department = given["FDID"].where(given["FDID"].isin(LARGE_DEPARTMENTS), "other departments")
    summary = given.groupby([department, given["INC_DATE"].str[-4:]]).agg(
        records=("INCIDENT_KEY", "size"), kept_as_the_fire=("is_kept_record", "sum"))
    summary["merged_into_another_record"] = summary["records"] - summary["kept_as_the_fire"]
    for (fdid, year), values in summary.iterrows():
        for measure, value in values.items():
            rows.append((f"aid-given records, {measure.replace('_', ' ')}", f"{fdid} | {year}", int(value)))
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        print(checks[checks["check"].isin(["fire events", "merged events by departments", "fires by records merged"])]
              .to_string(index=False))
        print("aid-given records per department and year (records / kept as the fire / merged into another record):")
        print(summary.unstack(0).to_string(), "\n")
    return checks


def check_kept_aid_given(table: pd.DataFrame, basic: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Split the fire rows kept from an aid-given record by who the aid table names as receiver, per department,
    with the share of each group that is located.

    Receiver groups: the reporting department itself; another department in the county data (an FDID that reports
    in the county rows); a receiver not in the county data; no receiver named.

    Input:  table (final table), basic (all local records, for the departments present in the county data).
    Output: DataFrame, columns check ("kept aid-given rows" or "kept aid-given rows, located share"),
            group ("11012 | receiver = itself"), value.

    Example:
        >>> check_kept_aid_given(table, basic, verbose=False)
    """
    kept = table[table["kept_from_aid_given_record"]]
    receiver = kept["aid_receiver_department_id"].fillna("")
    county_departments = set(basic["FDID"])
    group = np.select([receiver == kept["department_id"], receiver.isin(county_departments), receiver != ""],
                      ["receiver = itself", "receiver = another department in the county data",
                       "receiver not in the county data"], "no receiver named")
    summary = (kept.assign(receiver_group=group, located=kept["address_match_level"].notna())
               .groupby(["department_id", "receiver_group"]).agg(rows=("incident_key", "size"), located_share=("located", "mean")))
    rows = []
    for (fdid, receiver_group), values in summary.iterrows():
        rows.append(("kept aid-given rows", f"{fdid} | {receiver_group}", int(values["rows"])))
        rows.append(("kept aid-given rows, located share", f"{fdid} | {receiver_group}", round(float(values["located_share"]), 4)))
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        print(f"fire rows kept from an aid-given record: {len(kept):,}")
        print(summary.round(3).to_string(), "\n")
    return checks


def check_address_matching(table: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Report the address match rate by department, year and location type, the most frequent unmatched patterns,
    and how many fires lie inside the Gainesville city limits.

    Rates are over all rows of the table. Unmatched patterns show prefix, name and type with the house number as ***.

    Input:  table (final table).
    Output: DataFrame, columns check, group, value (rates as fractions 0-1, counts as int).

    Example:
        >>> check_address_matching(table, verbose=False).query("check == 'match rate by department'")
    """
    matched = table["address_match_level"].notna()
    rows = []
    for check, column in [("match rate by department", "department_id"), ("match rate by year", "incident_year"),
                          ("match rate by location type", "location_type_code")]:
        rate = matched.groupby(table[column].astype("string").fillna("blank")).agg(["mean", "size"])
        for group, values in rate.iterrows():
            rows.append((check, f"{group} (n={int(values['size'])})", round(float(values["mean"]), 4)))
    building = is_building_fire(table)
    rows.append(("match rate, building fires", "all departments", round(float(matched[building].mean()), 4)))
    unmatched = table[~matched]
    number_part = np.where(unmatched["street_number"].notna(), HOUSE_NUMBER_MASK, "(no number)")
    street = unmatched[["street_prefix", "street_name", "street_type"]].fillna("").agg(" ".join, axis=1)
    street = mask_leading_house_number(street.str.replace(r"\s+", " ", regex=True).str.strip())
    pattern = pd.Series(number_part, index=unmatched.index) + " " + street + " | " + unmatched["city"].fillna("")
    top = pattern.value_counts().head(UNMATCHED_PATTERNS_SHOWN)
    rows += [("most frequent unmatched address patterns", group, int(count)) for group, count in top.items()]
    city = table["in_gainesville_city_limits"]
    rows += [("Gainesville city limits", "inside", int(city.fillna(False).sum())),
             ("Gainesville city limits", "outside", int((~city.fillna(True)).sum())),
             ("Gainesville city limits", "not located", int(city.isna().sum()))]
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        for check, part in checks.groupby("check", sort=False):
            print(f"{check}:")
            print(part[["group", "value"]].to_string(index=False), "\n")
    return checks


def check_property_use_against_parcel(table: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Independent test of the match: compare the NFIRS property use of matched building fires with the parcel use.

    For property use 419 (1 or 2 family dwelling) and 429 (multifamily), the share of matched building fires
    (111, exposure 0, with a parcel use) whose parcel is single family (001), another residential code (group
    Residential), multi-family 10+ units (003, printed under Commercial), or anything else.

    Input:  table (final table).
    Output: DataFrame, columns check, group ("419 | single family 001"), value (share 0-1); also n per use.

    Example:
        >>> check_property_use_against_parcel(table, verbose=False)
    """
    building = table[is_building_fire(table) & table["parcel_use_code"].notna()]
    category = np.select([building["parcel_use_code"] == SINGLE_FAMILY_USE_CODE,
                          building["parcel_use_group"] == RESIDENTIAL_GROUP,
                          building["parcel_use_code"] == MULTIFAMILY_TEN_PLUS_USE_CODE],
                         ["single family 001", "other residential code", "multi-family 10+ units 003"], "other parcel use")
    rows = []
    for property_use in [ONE_TWO_FAMILY_PROPERTY_USE, MULTIFAMILY_PROPERTY_USE]:
        part = pd.Series(category, index=building.index)[building["property_use_code"] == property_use]
        rows.append(("property use vs parcel use", f"{property_use} | n matched building fires", len(part)))
        for name, share in part.value_counts(normalize=True).items():
            rows.append(("property use vs parcel use", f"{property_use} | {name}", round(float(share), 4)))
        top = building.loc[part.index, "parcel_use"].value_counts().head(5)
        rows += [("property use vs parcel use, top parcel uses", f"{property_use} | {use}", int(count)) for use, count in top.items()]
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        print(checks[["check", "group", "value"]].to_string(index=False), "\n")
    return checks


def check_parcel_fill(parcels: pd.DataFrame, table: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Share of parcels with year built, improvement quality and construction class, by parcel use group,
    for all parcels and for the parcels of matched fires (all rows of the table with a parcel use).

    Input:  parcels (from read_parcels), table (final table).
    Output: DataFrame, columns check ("parcel fill, all parcels" or "parcel fill, matched fires"),
            group ("Residential | year built"), value (share 0-1, or count for "| n").

    Example:
        >>> check_parcel_fill(parcels, table, verbose=False)
    """
    rows = []
    for check, frame in [("parcel fill, all parcels", parcels),
                         ("parcel fill, matched fires", table[table["parcel_use_code"].notna()])]:
        filled = pd.DataFrame({"n": 1, "year built": frame["actual_year_built"].notna(),
                               "improvement quality": frame["improvement_quality_code"].notna(),
                               "construction class": frame["construction_class_code"].notna()})
        summary = filled.groupby(frame["parcel_use_group"].fillna("unlabelled")).agg(
            {"n": "sum", "year built": "mean", "improvement quality": "mean", "construction class": "mean"})
        summary.loc["all groups"] = [len(frame), filled["year built"].mean(), filled["improvement quality"].mean(),
                                     filled["construction class"].mean()]
        for group, values in summary.iterrows():
            rows.append((check, f"{group} | n", int(values["n"])))
            for field in ["year built", "improvement quality", "construction class"]:
                rows.append((check, f"{group} | {field}", round(float(values[field]), 4)))
        if verbose:
            print(f"{check}:")
            print(summary.round(4).to_string(), "\n")
    return pd.DataFrame(rows, columns=["check", "group", "value"])


def decade_label(year_built: pd.Series) -> pd.Series:
    """Return the decade of each year built as text ("1970s"), "unknown" where the year is missing.

    Input:  year_built (Series of Int64 years, e.g. [1974, <NA>, 2001]).
    Output: Series of str, same index, e.g. ["1970s", "unknown", "2000s"].

    Example:
        >>> decade_label(pd.Series([1974, None, 2001], dtype="Int64")).tolist()   # ['1970s', 'unknown', '2000s']
    """
    decade = (year_built // 10 * 10).astype("string") + "s"
    return decade.fillna(UNKNOWN_DECADE)


def check_year_built_by_fire_class(table: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Count kept fires (exposure 0) by decade of year built and fire class, and the share built after the fire.

    Input:  table (final table).
    Output: DataFrame, columns check, group ("1970s | building fire"), value (count; share 0-1 for built after fire).

    Example:
        >>> check_year_built_by_fire_class(table, verbose=False)
    """
    originals = table[table["exposure_number"] == FIRST_EXPOSURE]
    decade = decade_label(originals["actual_year_built"])
    counts = pd.crosstab(decade, originals["fire_class"], margins=True, margins_name="all")
    rows = [("fires by decade built and fire class", f"{row} | {column}", int(counts.loc[row, column]))
            for row in counts.index for column in counts.columns]
    for fire_class, part in originals.groupby("fire_class"):
        known = part["built_after_fire"].dropna()
        rows.append(("share built after fire", f"{fire_class} (n with year built={len(known)})",
                     round(float(known.mean()), 4) if len(known) else np.nan))
    known = originals["built_after_fire"].dropna()
    rows.append(("share built after fire", f"all classes (n with year built={len(known)})", round(float(known.mean()), 4)))
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        print("kept fires (exposure 0) by decade of year built and fire class:")
        print(counts.to_string(), "\n")
        print(checks[checks["check"] == "share built after fire"][["group", "value"]].to_string(index=False), "\n")
    return checks


def check_historic_structures(assigned: pd.DataFrame, table: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Report how the historic structures got a parcel, and what the fires gain from them.

    Parts: structures by parcel method; fires (exposure 0) with a historic record by fire class and by decade of the
    parcel's year built; rows with a historic record, with a material, and with a material and matching years, for
    all fires and for building fires (111, exposure 0); the structural system and exterior material distributions of
    building fires; agreement of historic and parcel year built (within 5 years).

    Input:  assigned (from assign_parcels_to_historic_structures), table (final table).
    Output: DataFrame, columns check, group, value.

    Example:
        >>> check_historic_structures(assigned, table, verbose=False).query("check == 'historic structures'")
    """
    rows = [("historic structures", "total in the county", len(assigned))]
    rows += [("historic structures", f"parcel by {method}", int(count))
             for method, count in assigned["parcel_method"].value_counts().items()]
    originals = table[table["exposure_number"] == FIRST_EXPOSURE]
    has_record = originals["historic_site_id"].notna()
    for check, column in [("fires with a historic record, by fire class", originals["fire_class"]),
                          ("fires with a historic record, by decade built", decade_label(originals["actual_year_built"]))]:
        summary = has_record.groupby(column.values).agg(["sum", "size"])
        rows += [(check, f"{group} (n={int(values['size'])})", int(values["sum"])) for group, values in summary.iterrows()]
    building = table[is_building_fire(table)]
    for subset, frame in [("all fires", table), ("building fires", building)]:
        material = frame["structural_system"].notna() | frame["exterior_material"].notna()
        matching = material & frame["historic_record_matches_building"].fillna(False)
        rows += [("material counts", f"{subset} | rows", len(frame)),
                 ("material counts", f"{subset} | with a historic record", int(frame["historic_site_id"].notna().sum())),
                 ("material counts", f"{subset} | with a material", int(material.sum())),
                 ("material counts", f"{subset} | with a material and matching years", int(matching.sum()))]
    rows.append(("building fires with material", "with a structural system", int(building["structural_system"].notna().sum())))
    rows.append(("building fires with material", "with an exterior material", int(building["exterior_material"].notna().sum())))
    rows += [("building fires by structural system", value, int(count))
             for value, count in building["structural_system"].value_counts().items()]
    rows += [("building fires by exterior material", value, int(count))
             for value, count in building["exterior_material"].value_counts().items()]
    both = table.dropna(subset=["historic_record_year_built", "actual_year_built"])
    gap = (both["historic_record_year_built"] - both["actual_year_built"]).abs()
    rows.append(("historic vs parcel year built", "rows with both", len(both)))
    rows.append(("historic vs parcel year built", f"share within {YEAR_AGREEMENT_TOLERANCE_YEARS} years",
                 round(float((gap <= YEAR_AGREEMENT_TOLERANCE_YEARS).mean()), 4) if len(both) else np.nan))
    rows.append(("historic vs parcel year built", "median absolute gap (years)", float(gap.median()) if len(both) else np.nan))
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        for check, part in checks.groupby("check", sort=False):
            print(f"{check}:")
            print(part[["group", "value"]].to_string(index=False), "\n")
    return checks


def check_year_built_against_decade_polygons(table: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Independent test of the year built: does the parcel's decade built equal the decade of the 2024
    year-built polygon at the fire's location?

    Input:  table (final table; rows with a location are tested).
    Output: DataFrame, columns check, group, value: located fires, fires in a decade polygon, in a no-value polygon,
            outside every polygon, fires with both decades, and the share where they are equal.

    Example:
        >>> check_year_built_against_decade_polygons(table, verbose=False)
    """
    located = table[table["longitude"].notna()]
    polygon_decade = read_year_built_decades(located["longitude"].astype(float), located["latitude"].astype(float))
    polygon_start = pd.to_numeric(polygon_decade.str.extract(r"^(\d{4})", expand=False), errors="coerce")
    parcel_start = (located["actual_year_built"] // 10 * 10).astype("Float64")
    both = polygon_start.notna() & parcel_start.notna()
    rows = [("parcel decade vs decade polygon", "located rows", len(located)),
            ("parcel decade vs decade polygon", "in a decade polygon", int(polygon_start.notna().sum())),
            ("parcel decade vs decade polygon", "in a no-value polygon", int((polygon_decade == NO_VALUE_DECADE).sum())),
            ("parcel decade vs decade polygon", "outside every polygon", int(polygon_decade.isna().sum())),
            ("parcel decade vs decade polygon", "rows with both decades", int(both.sum())),
            ("parcel decade vs decade polygon", "share equal", round(float((polygon_start[both] == parcel_start[both]).mean()), 4))]
    checks = pd.DataFrame(rows, columns=["check", "group", "value"])
    if verbose:
        print(checks[["group", "value"]].to_string(index=False))
        unequal = located[both & (polygon_start != parcel_start)]
        print("examples of unequal decades (parcel year built -> polygon decade):",
              list(zip(unequal["actual_year_built"].head(8).tolist(), polygon_decade[unequal.index].head(8).tolist())), "\n")
    return checks


# =============================================================================================
# Column dictionary and display rows
# =============================================================================================
COLUMN_MEANINGS = {  # [DESIGN] column -> (meaning, unit, source table and field)
    "incident_key": ("Record identifier: state, department, date, incident number, exposure", "", "basicincident.INCIDENT_KEY (2012: built from the five key fields)"),
    "incident_date": ("Date of the incident", "date", "basicincident.INC_DATE"),
    "incident_year": ("Calendar year of the incident", "year", "basicincident.INC_DATE"),
    "department_id": ("NFIRS fire department identifier", "", "basicincident.FDID"),
    "department_name": ("Fire department name, as last published", "", "fdheader.FD_NAME"),
    "exposure_number": ("0 = the original fire; 1, 2, ... = fires it spread to (exposures)", "count", "basicincident.EXP_NO"),
    "incident_type_code": ("NFIRS incident type", "code", "basicincident.INC_TYPE"),
    "incident_type": ("Label of the incident type", "", "codelookup INC_TYPE"),
    "fire_class": ("building fire (111), confined fire (113-118), other structure fire (112, 120-123)", "", "derived from INC_TYPE"),
    "aid_code": ("Aid given or received", "code", "basicincident.AID"),
    "aid": ("Label of the aid code", "", "codelookup AID"),
    "kept_from_aid_given_record": ("True if the record kept for this fire is aid given (AID 3 or 4)", "", "derived from basicincident.AID"),
    "aid_receiver_department_id": ("Department named as receiving the aid, for the kept record (empty when none)", "", "basicaid.FDIDRECAID"),
    "records_of_this_fire": ("Records of different departments merged into this fire (1 = reported once)", "count", "derived, fire events"),
    "reporting_department_ids": ("Departments that reported this fire, sorted and joined by +", "", "derived, basicincident.FDID"),
    "property_use_code": ("NFIRS property use", "code", "basicincident.PROP_USE"),
    "property_use": ("Label of the property use", "", "codelookup PROP_USE"),
    "fire_spread_code": ("How far the fire spread (structure fires)", "code", "fireincident.FIRE_SPRD"),
    "fire_spread": ("Label of the fire spread", "", "codelookup FIRE_SPRD"),
    "structure_type_code": ("Type of structure", "code", "fireincident.STRUC_TYPE"),
    "structure_type": ("Label of the structure type", "", "codelookup STRUC_TYPE"),
    "stories_above_ground": ("Building stories at or above grade", "stories", "fireincident.BLDG_ABOVE"),
    "detector_presence": ("Presence of smoke detectors", "", "fireincident.DETECTOR with codelookup"),
    "sprinkler_presence": ("Presence of automatic extinguishing system", "", "fireincident.AES_PRES with codelookup"),
    "suppression_apparatus_count": ("Suppression apparatus that responded", "vehicles", "basicincident.SUP_APP"),
    "suppression_personnel_count": ("Suppression personnel who responded", "persons", "basicincident.SUP_PER"),
    "alarm_time": ("Alarm date and time", "local date-time", "basicincident.ALARM"),
    "arrival_time": ("First arrival date and time", "local date-time", "basicincident.ARRIVAL"),
    "last_unit_cleared_time": ("Last unit cleared date and time", "local date-time", "basicincident.LU_CLEAR"),
    "property_loss_usd": ("Estimated property loss", "US dollars", "basicincident.PROP_LOSS"),
    "contents_loss_usd": ("Estimated contents loss", "US dollars", "basicincident.CONT_LOSS"),
    "street_number": ("House number, normalized (leading digits)", "", "incidentaddress.NUM_MILE"),
    "street_prefix": ("Street direction prefix, normalized", "", "incidentaddress.STREET_PRE (or moved from STREETNAME)"),
    "street_name": ("Street name, normalized", "", "incidentaddress.STREETNAME"),
    "street_type": ("Street type, USPS abbreviation", "", "incidentaddress.STREETTYPE"),
    "city": ("City as written on the record, upper case", "", "incidentaddress.CITY"),
    "zip_code": ("Five-digit ZIP code", "", "incidentaddress.ZIP5"),
    "location_type_code": ("1 street address, 2 intersection, 3 in front of, 4 rear of, 5 adjacent to, 6 directions, 7 US National Grid", "code", "incidentaddress.LOC_TYPE"),
    "address_match_level": ("1 number+direction+name+type, 2 number+direction+name (type not contradicting), 3 number+name+ZIP (direction and type not contradicting); empty = not matched", "level", "derived, county address points"),
    "address_points_matched": ("County address points used for the match", "count", "derived, county address points"),
    "parcel_id": ("Parcel carried by most of the matched address points", "", "address points PARCEL"),
    "longitude": ("Mean longitude of the matched address points", "degrees (WGS 84)", "address points Xlongitude"),
    "latitude": ("Mean latitude of the matched address points", "degrees (WGS 84)", "address points Ylatitude"),
    "in_gainesville_city_limits": ("Point inside the 2026 Gainesville city limits", "", "derived, city limits layer"),
    "parcel_use_code": ("Department of Revenue land use code", "code", "parcel roll DOR_UC"),
    "parcel_use": ("Label of the land use code", "", "field guide pp. 5-7"),
    "parcel_use_group": ("Group heading of the land use code", "", "field guide pp. 5-7"),
    "actual_year_built": ("Year the parcel's primary structure was built (roll of assessment year 2026)", "year", "parcel roll ACT_YR_BLT"),
    "effective_year_built": ("Year built adjusted for renovation", "year", "parcel roll EFF_YR_BLT"),
    "construction_class_code": ("Construction class 1-5 (required only for commercial, industrial, governmental, institutional)", "code", "parcel roll CONST_CLAS"),
    "construction_class": ("Label of the construction class", "", "field guide p. 15"),
    "historic_site_id": ("Florida Master Site File structure chosen for the parcel (not destroyed first, then year built closest to the parcel's)", "", "historic structures SITEID"),
    "structural_system": ("Major structural system of that historic structure", "", "historic structures STRUCSYS1"),
    "exterior_material": ("Main exterior fabric of that historic structure", "", "historic structures EXTFABRIC1"),
    "historic_record_year_built": ("Year built in the historic record (the four digits; circa and bounds dropped)", "year", "historic structures YEARBUILT"),
    "historic_record_destroyed": ("True if the Site File documents the structure as destroyed or demolished", "", "historic structures DESTROYED"),
    "historic_structures_on_parcel": ("Historic structures placed on the parcel (0 = parcel has none)", "count", "derived, historic structures"),
    "historic_record_year_gap_years": ("Absolute difference between the historic record's year built and the parcel's actual year built", "years", "derived"),
    "historic_record_matches_building": ("True when that gap is at most 5 years (the historic record likely describes the building that burned)", "", "derived"),
    "improvement_quality_code": ("Improvement quality 1-6", "code", "parcel roll IMP_QUAL"),
    "improvement_quality": ("Label of the improvement quality", "", "field guide p. 15"),
    "living_area_sqft": ("Total living or usable area of all improvements", "square feet", "parcel roll TOT_LVG_AR"),
    "building_count": ("Number of buildings on the parcel", "count", "parcel roll NO_BULDNG"),
    "residential_unit_count": ("Number of residential units on the parcel", "count", "parcel roll NO_RES_UNT"),
    "census_block_group": ("Census block group of the parcel centre (state, county, tract, block group)", "", "parcel roll CENSUS_BK"),
    "building_age_at_fire_years": ("Incident year minus actual year built, when year built is positive and not after the fire", "years", "derived"),
    "built_after_fire": ("True if the parcel's year built is later than the fire (the building standing now is not the one that burned)", "", "derived"),
}


def describe_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Build the column dictionary: meaning, unit, source and one example value per column.

    The example is the first non-missing value; the house number column shows "(withheld)".

    Input:  table (final table).
    Output: DataFrame, one row per column, columns column, meaning, unit, source, example.

    Example:
        >>> describe_columns(table).set_index("column").loc["fire_class", "example"]       # 'building fire'
    """
    rows = []
    for column in OUTPUT_COLUMNS:
        meaning, unit, source = COLUMN_MEANINGS[column]
        present = table[column].dropna()
        example = "(withheld)" if column == "street_number" else (str(present.iloc[0]) if len(present) else "")
        rows.append(dict(column=column, meaning=meaning, unit=unit, source=source, example=example))
    return pd.DataFrame(rows)


def build_first_rows(table: pd.DataFrame, include_year_gap: bool = False) -> pd.DataFrame:
    """Return the literal first five rows of a table in the display layout, house numbers as ***.

    Called on the whole table, and on the rows that have a material and a historic record whose year built matches
    the building (then with the year gap column after the exterior material).

    Input:  table (final table, sorted, or a row subset of it), include_year_gap (bool).
    Output: DataFrame, 5 rows, columns incident_date, department_name, incident_type, property_use, fire_spread,
            suppression_apparatus_count, street ("*** NW 34TH ST"), city, address_match_level,
            in_gainesville_city_limits, parcel_use, actual_year_built, building_age_at_fire_years,
            improvement_quality, construction_class, structural_system, exterior_material,
            [historic_record_year_gap_years,] residential_unit_count, living_area_sqft, longitude, latitude (3 decimals).

    Example:
        >>> build_first_rows(table).shape                                  # (5, 21)
    """
    head = table.head(FIRST_ROWS_SHOWN).copy()
    street = head[["street_prefix", "street_name", "street_type"]].fillna("").agg(" ".join, axis=1)
    number = np.where(head["street_number"].notna(), HOUSE_NUMBER_MASK + " ", "")
    street = mask_leading_house_number(street.str.replace(r"\s+", " ", regex=True).str.strip())
    head["street"] = (pd.Series(number, index=head.index) + street).str.strip()
    head["incident_date"] = head["incident_date"].dt.strftime("%Y-%m-%d")
    head["longitude"] = head["longitude"].astype(float).round(COORDINATE_DECIMALS)
    head["latitude"] = head["latitude"].astype(float).round(COORDINATE_DECIMALS)
    columns = ["incident_date", "department_name", "incident_type", "property_use", "fire_spread",
               "suppression_apparatus_count", "street", "city", "address_match_level", "in_gainesville_city_limits",
               "parcel_use", "actual_year_built", "building_age_at_fire_years", "improvement_quality",
               "construction_class", "structural_system", "exterior_material", "residential_unit_count",
               "living_area_sqft", "longitude", "latitude"]
    if include_year_gap:
        columns.insert(columns.index("exterior_material") + 1, "historic_record_year_gap_years")
    return head[columns]


def build_steps_table(basic: pd.DataFrame, structure: pd.DataFrame, matches: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Describe each processing step for a diagram: number, name, kind, sources, rule, rows in, out and matched.

    For a filter, rows_out is what remains and rows_matched is empty. For a join, rows_out equals rows_in and
    rows_matched is the number of rows that found a partner (for the final step: rows inside the city limits).

    Input:  basic (all local records), structure (structure fire series), matches (one row per structure record),
            table (final table).
    Output: DataFrame, 7 rows, columns step_number, step_name, kind ("filter"/"join"), sources, rule, rows_in,
            rows_out, rows_matched; e.g. step 1 reads the national rows of 2012-2025 and keeps the county's.

    Example:
        >>> build_steps_table(basic, structure, matches, table)[["step_name", "rows_out"]]
    """
    national = int(pd.read_csv(NFIRS_DOWNLOAD_LOG_CSV).query("table == 'basicincident'")["national_rows"].sum())
    located = int(matches["address_match_level"].notna().sum())
    fires = len(table)
    steps = [
        ("filter", "NFIRS Public Data Release 2012-2025 (basicincident)",
         "keep rows with state FL and a department id starting with 110", national, len(basic), None),
        ("filter", "NFIRS basicincident, codelookup",
         "keep incident types 111-118 and 120-123 and label the fire class", len(basic), len(structure), None),
        ("join", "NFIRS incidentaddress, county address points",
         "match number, direction, name and type; then number, direction and name; then number, name and ZIP "
         "(no contradicting direction or type)", len(structure), len(structure), located),
        ("filter", "NFIRS basicincident, basicaid",
         "merge records of different departments with the same date and parcel (or address when not located); keep "
         "aid received, then not given, then given to itself, then given to another", len(structure), fires, None),
        ("join", "state parcel tax roll, field guide",
         "join the parcel carried by most matched address points and label its codes", fires, fires,
         int(table["parcel_use_code"].notna().sum())),
        ("join", "Florida Master Site File historic structures",
         "join the historic structure on the same parcel (by address, else nearest address point within 25 m)",
         fires, fires, int(table["historic_site_id"].notna().sum())),
        ("join", "Gainesville city limits",
         "flag the city limits and compute building age; every fire kept with whatever location it got",
         fires, fires, int(table["in_gainesville_city_limits"].fillna(False).sum()))]
    frame = pd.DataFrame(steps, columns=["kind", "sources", "rule", "rows_in", "rows_out", "rows_matched"])
    frame.insert(0, "step_name", STEP_NAMES)
    frame.insert(0, "step_number", range(1, len(frame) + 1))
    frame["rows_matched"] = frame["rows_matched"].astype("Int64")
    return frame


# =============================================================================================
# Tracing single fires
# =============================================================================================
def trace_fire(incident_key: str, stages: dict, verbose: bool = VERBOSE) -> None:
    """Print one fire through every step: raw record, raw and normalized address, address points used, the fire
    event (all records merged into this fire and which one was kept), parcel, historic structures, final row.

    Input:  incident_key (str, the kept record of the fire), stages (dict returned by build_building_fires).
    Output: none (prints, house numbers as ***).

    Example:
        >>> trace_fire(stages["table"].loc[0, "incident_key"], stages)
    """
    if not verbose:
        return
    print(f"==================== {incident_key}")
    basic = stages["basic"]
    print("1. raw record:")
    print(basic.loc[basic["INCIDENT_KEY"] == incident_key, ["FDID", "INC_DATE", "INC_NO", "EXP_NO", "INC_TYPE", "AID",
                                                             "PROP_USE", "SUP_APP", "ALARM"]].to_string(index=False))
    addresses = stages["addresses"]
    print("2. raw address:")
    print(mask_house_numbers(addresses.loc[addresses["INCIDENT_KEY"] == incident_key,
                                           ["LOC_TYPE", "NUM_MILE", "STREET_PRE", "STREETNAME", "STREETTYPE", "CITY", "ZIP5"]]).to_string(index=False))
    normalized = stages["normalized_addresses"]
    row = normalized[normalized["INCIDENT_KEY"] == incident_key].iloc[0]
    print("3. normalized address:")
    print(mask_house_numbers(normalized[normalized["INCIDENT_KEY"] == incident_key].drop(columns=["INCIDENT_KEY", "normalized_address"])).to_string(index=False))
    final = stages["table"].set_index("incident_key").loc[incident_key]
    level = final["address_match_level"]
    print(f"4. address points used (match level {level if pd.notna(level) else 'none'}):")
    if pd.notna(level):
        points = stages["normalized_points"]
        key_columns = MATCH_LEVEL_KEYS[int(level)]
        used = np.logical_and.reduce([points[column] == row[column] for column in key_columns])
        for field in MATCH_LEVEL_NO_CONFLICT_FIELDS.get(int(level), []):
            used &= (points[field] == "") | (row[field] == "") | (points[field] == row[field])
        print(mask_house_numbers(points[used]).to_string(index=False))
    events = stages["events"]
    event_id = events.loc[events["INCIDENT_KEY"] == incident_key, "event_id"].iloc[0]
    print("5. fire event (records merged into this fire; rank 0 aid received, 1 not given, 2 given to itself, 3 given to other):")
    print(events.loc[events["event_id"] == event_id, ["INCIDENT_KEY", "FDID", "AID", "aid_receiver_department_id", "SUP_APP",
                                                      "kept_rank", "is_kept_record"]].to_string(index=False))
    print("6. parcel:")
    if pd.notna(final["parcel_id"]):
        parcels = stages["parcels"]
        print(mask_house_numbers(parcels[parcels["parcel_id"] == final["parcel_id"]]).T.to_string(header=False))
    else:
        print("   (none)")
    print("7. historic structures on the parcel:")
    if pd.notna(final["parcel_id"]):
        placed = stages["historic_parcels"]
        sites = placed.loc[placed["parcel_id"] == final["parcel_id"], ["SITEID", "parcel_method", "nearest_point_distance_m"]]
        details = stages["historic"].merge(sites, on="SITEID")[["SITEID", "parcel_method", "nearest_point_distance_m", "YEARBUILT",
                                                                "DESTROYED", "STRUCSYS1", "EXTFABRIC1"]]
        print(details.to_string(index=False) if len(details) else "   (none)")
    else:
        print("   (none)")
    print("8. final row:")
    print(mask_house_numbers(final.to_frame().T.reset_index(names="incident_key")).T.to_string(header=False), "\n")


# =============================================================================================
# Self checks and main
# =============================================================================================
def run_self_checks() -> None:
    """Assert the address rules and date parsing on hand-made cases (no data files needed).

    Input:  none.
    Output: none; raises AssertionError if a rule is broken.

    Example:
        >>> run_self_checks()
    """
    parts = normalize_street_parts(pd.Series(["0100", "25", "7B", ""]), pd.Series(["", "", "north", "SW"]),
                                   pd.Series(["nw 34", "Main", "university", "13"]),
                                   pd.Series(["Street", "AV", "avenue", "Terr."]), pd.Series(["32605-1234", "", "3260", "32608"]))
    assert parts.values.tolist() == [["100", "NW", "34TH", "ST", "32605"], ["25", "", "MAIN", "AVE", ""],
                                     ["7", "N", "UNIVERSITY", "AVE", ""], ["", "SW", "13TH", "TER", "32608"]], parts.values.tolist()
    assert add_ordinal_ending(pd.Series(["1", "2", "3", "4", "11", "12", "13", "21", "102", "113"])).tolist() == \
        ["1ST", "2ND", "3RD", "4TH", "11TH", "12TH", "13TH", "21ST", "102ND", "113TH"]
    assert parse_nfirs_time(pd.Series(["10420250403"])).iloc[0] == pd.Timestamp("2025-01-04 04:03")
    assert mask_house_numbers(pd.DataFrame({"street": ["12 NW 1ST ST"]}))["street"].iloc[0] == "*** NW 1ST ST"
    assert mask_leading_house_number(pd.Series(["1000 SW 134TH", "34TH ST", "12-14 MAIN ST", "7B ELM"])).tolist() == \
        ["*** SW 134TH", "34TH ST", "*** MAIN ST", "*** ELM"]
    one_line = split_one_line_address(pd.Series(["10-12 NW 18th Terr", "5 S MAIN ST W", "7 STADIUM RD", "9 PARKWAY",
                                                 "3 ARCHER RD SW", "4 MAIN ST E"]))
    assert one_line.drop(columns="zip_code").values.tolist() == [
        ["10", "NW", "18TH", "TER", ""], ["5", "S", "MAIN", "ST", "W"], ["7", "", "STADIUM", "RD", ""],
        ["9", "", "PARKWAY", "", ""], ["3", "SW", "ARCHER", "RD", "SW"], ["4", "E", "MAIN", "ST", "E"]], one_line.values.tolist()
    # a suffix direction must equal the point's direction: "4 MAIN ST E" may not use an undirected "4 MAIN ST"
    points = pd.DataFrame({"street_number": ["3", "4"], "street_prefix": ["SW", ""], "street_name": ["ARCHER", "MAIN"],
                           "street_type": ["RD", "ST"], "zip_code": "", "parcel_id": ["P1", "P2"], "longitude": 0.0, "latitude": 0.0})
    suffix_matches = match_to_address_points(one_line.assign(SITEID=range(len(one_line))), points, id_column="SITEID", verbose=False)
    assert suffix_matches["parcel_id"].iloc[4] == "P1" and pd.isna(suffix_matches["parcel_id"].iloc[5])
    assert set(FIRE_CLASS_BY_TYPE) == set(STRUCTURE_FIRE_TYPES)
    new_rules = normalize_street_parts(pd.Series(["", "", "", "12"]), pd.Series(["", "NW", "", ""]),
                                       pd.Series(["1000 SW 134TH", "SR 45", "25th Pl", "US HWY 441"]),
                                       pd.Series(["", "", "", ""]), pd.Series(["", "", "", ""]))
    assert new_rules.drop(columns="zip_code").values.tolist() == [["1000", "SW", "134TH", ""], ["", "NW", "STATE ROAD 45", ""],
                                                                  ["", "", "25TH", "PL"], ["12", "", "US HIGHWAY 441", ""]], new_rules.values.tolist()
    # event rule: A (GFR, aid given to itself) and B (ACFR, no aid) on one parcel and date merge, B is kept;
    # C (second GFR record that day on the parcel), E (exposure) and F (no address) stay single fires.
    keys = ["A", "B", "C", "E", "F"]
    structure = pd.DataFrame({"INCIDENT_KEY": keys, "FDID": ["11012", "11062", "11012", "11012", "11062"],
                              "INC_DATE": "01022024", "EXP_NO": ["0", "0", "0", "1", "0"], "AID": ["4", "N", "N", "N", "N"],
                              "SUP_APP": ["3", "1", "1", "1", "1"],
                              "ALARM": ["010220240100", "010220240105", "010220240900", "010220240100", "010220240100"]})
    events = assign_fire_events(structure, pd.DataFrame({"INCIDENT_KEY": keys, "normalized_address": ["", "", "", "", ""]}),
                                pd.DataFrame({"INCIDENT_KEY": keys, "parcel_id": ["P", "P", "P", "P", pd.NA]}),
                                pd.DataFrame({"INCIDENT_KEY": ["A"], "FDIDRECAID": ["11012"]}), verbose=False)
    kept = events[events["is_kept_record"]].set_index("INCIDENT_KEY")
    assert sorted(kept.index) == ["B", "C", "E", "F"], sorted(kept.index)
    assert kept.loc["B", "records_of_this_fire"] == 2 and kept.loc["B", "reporting_department_ids"] == "11012+11062"


def build_building_fires(verbose: bool = VERBOSE) -> dict:
    """Run every step, write the outputs, and return the intermediate tables (for the notebook and tracing).

    Input:  none (reads the raw files).
    Steps: county records -> structure fire series -> located (address points) -> one row per fire (events) ->
    building attributes (parcel roll) -> material, where recorded (historic structures) -> final table.

    Output: dict with keys basic, addresses, fire_incidents, fdheader, basic_aid, lookup, labels, structure,
            normalized_addresses, points, normalized_points, matches, events, kept, parcels, historic,
            historic_parcels, historic_by_parcel, table, checks, steps (DataFrames).

    Example:
        >>> stages = build_building_fires(verbose=False)
        >>> len(stages["table"])
    """
    run_self_checks()
    stages = {"labels": build_parcel_code_labels(verbose), "lookup": read_code_lookup(verbose)}
    for table in NFIRS_TABLES:
        stages[{"basicincident": "basic", "incidentaddress": "addresses", "fireincident": "fire_incidents",
                "fdheader": "fdheader", "basicaid": "basic_aid"}[table]] = read_nfirs_table(table, verbose)
    stages["structure"] = select_structure_fires(stages["basic"], stages["lookup"], verbose)
    stages["normalized_addresses"] = normalize_fire_addresses(stages["addresses"], verbose)
    stages["points"] = read_address_points()
    stages["normalized_points"] = normalize_address_points(stages["points"], verbose)
    structure_addresses = stages["normalized_addresses"][stages["normalized_addresses"]["INCIDENT_KEY"]
                                                         .isin(stages["structure"]["INCIDENT_KEY"])].reset_index(drop=True)
    stages["matches"] = match_to_address_points(structure_addresses, stages["normalized_points"], verbose=verbose)
    stages["events"] = assign_fire_events(stages["structure"], stages["normalized_addresses"], stages["matches"],
                                          stages["basic_aid"], verbose)
    stages["kept"] = apply_one_row_per_fire_rule(stages["structure"], stages["events"], verbose)
    stages["parcels"] = read_parcels(stages["labels"], verbose)
    stages["historic"] = read_historic_structures(verbose)
    stages["historic_parcels"] = assign_parcels_to_historic_structures(stages["historic"], stages["normalized_points"], verbose)
    stages["historic_by_parcel"] = choose_historic_structure_per_parcel(stages["historic"], stages["historic_parcels"],
                                                                        stages["parcels"], verbose)
    names = read_department_names(stages["fdheader"])
    stages["table"] = assemble_building_fire_table(stages["kept"], stages["fire_incidents"], stages["normalized_addresses"],
                                                   stages["matches"], stages["parcels"], stages["historic_by_parcel"],
                                                   names, stages["lookup"], verbose)
    stages["checks"] = run_checks(stages, verbose)
    write_outputs(stages, verbose)
    return stages


def read_address_points() -> pd.DataFrame:
    """Read the county address points as downloaded (house numbers as nullable integers).

    Input:  none.
    Output: DataFrame, one row per address point (153,636), columns OBJECTID, ADDRNUM (Int64), ROADPREDIR, ROADNAME,
            ROADTYPE, UNIT, ADDRTYPE, PARCEL ("11285-000-000"), MUNICIPALITY, ZIP5 ("32641"), STATUS, Xlongitude, Ylatitude.

    Example:
        >>> read_address_points()["STATUS"].unique().tolist()           # [1]
    """
    points = pd.read_csv(ADDRESS_POINTS_CSV, dtype={"PARCEL": str, "ZIP5": str, "UNIT": str}, keep_default_na=False,
                         na_values={"ADDRNUM": [""], "Xlongitude": [""], "Ylatitude": [""]})
    points["ADDRNUM"] = points["ADDRNUM"].astype("Int64")
    return points


def run_checks(stages: dict, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Run every check on the built table and return them as one long table (check, group, value as text).

    Input:  stages (dict with basic, structure, matches, events, parcels, historic_parcels, table).
    Output: DataFrame, columns check, group, value (str), one row per number.

    Example:
        >>> checks = run_checks(stages, verbose=False)
        >>> checks["check"].unique()[:3]
    """
    table = stages["table"]
    checks = pd.concat([
        check_funnel(stages["basic"], stages["structure"], stages["matches"], table, verbose),
        check_building_fires_by_year(stages["structure"], table, stages["basic"], verbose),
        check_fire_events(stages["events"], verbose),
        check_kept_aid_given(table, stages["basic"], verbose),
        check_address_matching(table, verbose),
        check_property_use_against_parcel(table, verbose),
        check_parcel_fill(stages["parcels"], table, verbose),
        check_year_built_by_fire_class(table, verbose),
        check_historic_structures(stages["historic_parcels"], table, verbose),
        check_year_built_against_decade_polygons(table, verbose)], ignore_index=True)
    # counts that pandas turned into floats while mixing them with shares print as whole numbers again
    checks["value"] = [str(int(value)) if isinstance(value, float) and value.is_integer()
                       else ("" if isinstance(value, float) and np.isnan(value) else str(value)) for value in checks["value"]]
    return checks


def write_outputs(stages: dict, verbose: bool = VERBOSE) -> None:
    """Write the table, the column dictionary, the checks, the steps and the two five-row display files.

    The material display file holds the first five rows with a structural system or exterior material whose historic
    record matches the building (year built within 5 years).

    Input:  stages (dict with basic, structure, matches, table, checks).
    Output: none (files in the output folder).

    Example:
        >>> write_outputs(stages)
    """
    table = stages["table"]
    stages["steps"] = build_steps_table(stages["basic"], stages["structure"], stages["matches"], table)
    table.to_parquet(BUILDING_FIRES_PARQUET, index=False)
    describe_columns(table).to_csv(BUILDING_FIRES_COLUMNS_CSV, index=False)
    stages["checks"].to_csv(BUILDING_FIRES_CHECKS_CSV, index=False)
    stages["steps"].to_csv(BUILDING_FIRES_STEPS_CSV, index=False)
    build_first_rows(table).to_csv(BUILDING_FIRES_FIRST_ROWS_CSV, index=False)
    has_material = table["structural_system"].notna() | table["exterior_material"].notna()
    with_material = table[has_material & table["historic_record_matches_building"].fillna(False)]
    build_first_rows(with_material, include_year_gap=True).to_csv(BUILDING_FIRES_FIRST_ROWS_WITH_MATERIAL_CSV, index=False)
    if verbose:
        print(f"wrote {len(table):,} rows to {BUILDING_FIRES_PARQUET.name}, {len(stages['checks']):,} checks, "
              f"{len(stages['steps'])} steps")


def pick_traced_fires(table: pd.DataFrame) -> dict[str, str]:
    """Pick five building fires to follow through every step: the first (by date) of five kinds.

    Kinds: located at level 1 with a historic record matching the building, located at level 3, not located,
    reported by two departments and merged, kept from an aid-given record. Literal first of each kind.

    Input:  table (final table, sorted by date).
    Output: dict, kind -> incident_key of the kept record, e.g. {"level 1 with matching historic record": "FL_...", ...}.

    Example:
        >>> pick_traced_fires(table)
    """
    building = table[is_building_fire(table)]
    kinds = {"level 1 with matching historic record": (building["address_match_level"] == 1)
             & building["historic_record_matches_building"].fillna(False),
             "level 3": building["address_match_level"] == 3,
             "not located": building["address_match_level"].isna(),
             "two departments merged": building["records_of_this_fire"] > 1,
             "kept from an aid-given record": building["kept_from_aid_given_record"]}
    return {kind: building.loc[rows.fillna(False).astype(bool), "incident_key"].iloc[0] for kind, rows in kinds.items()}


if __name__ == "__main__":
    build_building_fires()
