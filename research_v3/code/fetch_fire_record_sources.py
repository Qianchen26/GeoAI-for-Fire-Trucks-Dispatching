"""Download the raw sources for the building-fire table of Alachua County, Florida.

One self-contained script. It fetches four public sources and keeps only what the building-fire build needs:

    A. Federal fire incident file (NFIRS Public Data Release), 2012-2025: the rows of the Alachua County
       departments (Florida, department id starting with 110), one CSV per table and year, plus the code list
       and two documents of the latest year. The national files are deleted right after use.
    B. County address points (Alachua County GIS): street address parts, parcel id and coordinates.
    C. State parcel tax roll (Florida Department of Revenue statewide cadastral layer), Alachua parcels only:
       use code, year built, construction class, quality, living area and the parcel centroid; in a separate file the
       land square footage of the same parcels. No owner fields.
    D. The Department of Revenue field guide (PDF) that defines the codes of C.
    F. Three Florida Geographic Data Library (UF GeoPlan) layers the user downloaded as zips: historic structures
       of the Florida Master Site File, generalized land use 2024, parcels dissolved by decade built 2024. The
       zips are moved into their own folder and the Alachua County part of each is written as a GeoPackage.

Each raw folder gets an English README with source, URL, download time, row counts and terms.
Run this file with Python to download everything; the building-fire notebook imports its functions instead.
"""
from __future__ import annotations

import shutil
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]                     # [DESIGN] this file lives in research_v3/code/
NFIRS_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "nfirs_alachua"        # [DESIGN] source A
PARCEL_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "alachua_parcels"     # [DESIGN] sources B, C and D
NATIONAL_WORK_DIR_NAME = "national_download_in_progress"               # [DESIGN] temporary folder, deleted after each year

# --- Source A: NFIRS Public Data Release -----------------------------------------------------------
NFIRS_BASE_URL = "https://www.fema.gov/about/reports-and-data/openfema/nfirs/"  # [SOURCE] OpenFEMA NFIRS download page
NFIRS_FIRST_YEAR = 2012            # [DESIGN] first year of the study period
NFIRS_LAST_YEAR = 2025             # [SOURCE] latest released year (checked 2026-11-24)
NFIRS_FIRE_HAZMAT_FIRST_YEAR = 2020  # [SOURCE] from 2020 the file is named nfirs_fire_hazmat_pdr_{year}.zip
NFIRS_HAZMAT_NAME_FIRST_YEAR = 2013  # [SOURCE] 2013-2019 the file is named usfa_nfirs_{year}_hazmat.zip; 2012 usfa_nfirs_2012.zip
NFIRS_TABLES_TO_KEEP = ["basicincident", "incidentaddress", "fireincident", "fdheader", "basicaid"]  # [DESIGN] basicaid names the department that received aid
NFIRS_CODE_LIST_FILE = "codelookup.txt"                                # [SOURCE] code labels for every coded NFIRS field
NFIRS_DOCUMENTS_TO_KEEP = ["Public Data Release Format", "NFIRS 5.0 Fire Data Analysis Guidelines and Issues"]  # [DESIGN] file-name starts of the PDFs kept from the latest year
NFIRS_SEPARATOR = "^"              # [SOURCE] field separator of the text tables
NFIRS_QUOTE = '"'                  # [SOURCE] quote character of the text tables
NFIRS_ENCODING = "latin-1"         # [SOURCE] text encoding of the text tables
NFIRS_READ_CHUNK_ROWS = 500_000    # [DESIGN] rows read at a time from a national table
ALACHUA_STATE = "FL"               # [SOURCE] state code of the Alachua County departments
ALACHUA_FDID_PREFIX = "110"        # [SOURCE] Alachua County block of Florida department ids (11012 GFR, 11062 ACFR, ...)
PACKAGER_STUB_MARKERS = ("__MACOSX", "._")  # [SOURCE] resource-fork stubs inside older zips, not zip files

# --- Sources B and C: ArcGIS feature layers ---------------------------------------------------------
ADDRESS_POINTS_URL = ("https://services1.arcgis.com/MiBZ4u97DWldovjI/arcgis/rest/services/"
                      "AddressPointsPublic/FeatureServer/0")           # [SOURCE] B
ADDRESS_POINT_FIELDS = ["OBJECTID", "ADDRNUM", "ROADPREDIR", "ROADNAME", "ROADTYPE", "UNIT", "ADDRTYPE", "PARCEL",
                        "MUNICIPALITY", "ZIP5", "STATUS", "Xlongitude", "Ylatitude"]  # [DESIGN] no owner or mailing fields
ADDRESS_POINTS_FILE = "address_points.csv"                             # [DESIGN]
PARCELS_URL = ("https://services9.arcgis.com/Gh9awoU677aKree0/arcgis/rest/services/"
               "Florida_Statewide_Cadastral/FeatureServer/0")          # [SOURCE] C
PARCEL_WHERE = "CO_NO = 11"        # [SOURCE] county number 11 = Alachua in the Department of Revenue numbering
PARCEL_FIELDS = ["OBJECTID", "PARCEL_ID", "ASMNT_YR", "DOR_UC", "PA_UC", "ACT_YR_BLT", "EFF_YR_BLT", "CONST_CLAS",
                 "IMP_QUAL", "TOT_LVG_AR", "NO_BULDNG", "NO_RES_UNT", "PHY_ADDR1", "PHY_ADDR2", "PHY_CITY",
                 "PHY_ZIPCD", "CENSUS_BK"]                             # [DESIGN] no owner fields
PARCELS_FILE = "parcels.csv"                                           # [DESIGN]
PARCEL_LAND_AREA_FIELDS = ["OBJECTID", "PARCEL_ID", "LND_SQFOOT"]      # [SOURCE] LND_SQFOOT = land square footage of the site (field guide, field 44)
PARCEL_LAND_AREA_FILE = "parcel_land_area.csv"                         # [DESIGN] kept apart so parcels.csv stays as first downloaded
ARCGIS_PAGE_SIZE = 2000            # [SOURCE] largest page both layers return
ARCGIS_OUTPUT_CRS = 4326           # [STANDARD] WGS 84 longitude and latitude
EXPECTED_ADDRESS_POINTS = 153_636  # [SOURCE] server count on 2026-11-24 (the layer is updated weekly)
EXPECTED_PARCELS = 118_526         # [SOURCE] server count on 2026-11-24 for CO_NO = 11

# --- Source D: field guide of C ---------------------------------------------------------------------
FIELD_GUIDE_URL = ("https://floridarevenue.com/property/dataportal/Documents/PTO%20Data%20Portal/User%20Guides/"
                   "2026%20Users%20guide%20and%20quick%20reference/2026_NAL_SDF_NAP_Users_Guide.pdf")  # [SOURCE] D
FIELD_GUIDE_FILE = "2026_NAL_SDF_NAP_Users_Guide.pdf"                  # [SOURCE] file name as published

# --- Source F: FGDL (UF GeoPlan) layers downloaded by the user -------------------------------------
RAW_ROOT = PROJECT_ROOT / "data" / "raw"                               # [SOURCE] where the user saved the three zips
FGDL_RAW_DIR = RAW_ROOT / "fgdl_geoplan"                               # [DESIGN] the zips and their county extracts
FGDL_LAYERS = {                    # [SOURCE] zip stem -> (dataset inside the zip, county extract written)
    "shpo_structures_oct26": ("shpo_structures_oct26.shp", "shpo_structures_alachua.gpkg"),
    "lu_gen_2024": ("lu_gen_2024.shp", "lu_gen_2024_alachua.gpkg"),
    "yb_decades_2024": ("yb_decades_2024.gdb", "yb_decades_2024_alachua.gpkg")}
FGDL_METADATA_URL = "https://fgdl.org/zips/metadata/xml/{layer}.xml"   # [SOURCE] FGDL metadata, layer name in lower case
FGDL_CATALOG_URL = "https://fgdl.org/ords/r/prod/fgdl-current/catalog" # [SOURCE] FGDL current data catalog
FGDL_USER_DOWNLOAD_DATE = "2026-11-24"                                 # [SOURCE] date the user downloaded the zips
COUNTY_BOUNDARY_GPKG = RAW_ROOT / "gnv_alachua" / "alachua_county_boundary.gpkg"  # [SOURCE] county outline, EPSG:4326

# --- Network ------------------------------------------------------------------------------------------
HTTP_TIMEOUT_S = 600               # [DESIGN] the largest national zip (184 MB) downloads well within this
ARCGIS_TIMEOUT_S = 120             # [DESIGN] one page of 2,000 records normally answers in seconds; a stalled page is retried
HTTP_RETRIES = 3                   # [DESIGN] retries on connection errors and 5xx answers
HTTP_BACKOFF_S = 2.0               # [DESIGN] wait factor between retries
DOWNLOAD_BLOCK_BYTES = 1 << 20     # [DESIGN] 1 MB blocks when streaming a file to disk
VERBOSE = True                     # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Helpers
# =============================================================================================
def open_http_session() -> requests.Session:
    """Return a requests session that retries failed connections and server errors.

    Every download in this script goes through one such session.

    Input:  none.
    Output: requests.Session with HTTP_RETRIES retries on 429/500/502/503/504 for GET.

    Example:
        >>> session = open_http_session()
        >>> session.get("https://www.fema.gov", timeout=30).status_code      # 200
    """
    retry = Retry(total=HTTP_RETRIES, backoff_factor=HTTP_BACKOFF_S, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"])
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def utc_now_text() -> str:
    """Return the current UTC time as text, used to stamp each download.

    Input:  none.
    Output: str, ISO time to the second with a Z suffix, e.g. "2026-11-24T19:40:02Z".

    Example:
        >>> utc_now_text()            # '2026-11-24T19:40:02Z'
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def download_file(session: requests.Session, url: str, target: Path, verbose: bool = VERBOSE) -> int:
    """Stream one URL to a file on disk and return its size in bytes.

    Used for the national NFIRS zips (107-184 MB) and the field-guide PDF.

    Input:  session (requests.Session), url (str), target (Path of the file to write).
    Output: int, bytes written, e.g. 150_079_480 for the 2025 zip. Raises on an HTTP error.

    Example:
        >>> download_file(open_http_session(), FIELD_GUIDE_URL, PARCEL_RAW_DIR / FIELD_GUIDE_FILE)   # 283728
    """
    with session.get(url, stream=True, timeout=HTTP_TIMEOUT_S) as response:
        response.raise_for_status()
        with open(target, "wb") as handle:
            for block in response.iter_content(DOWNLOAD_BLOCK_BYTES):
                handle.write(block)
    size = target.stat().st_size
    if verbose:
        print(f"downloaded {size / 1e6:.1f} MB from {url}")
    return size


# =============================================================================================
# Source A: NFIRS Public Data Release
# =============================================================================================
def nfirs_zip_url(year: int) -> str:
    """Return the download URL of the yearly NFIRS fire and hazmat zip.

    The file name changed twice over the study period; this picks the name for the year.

    Input:  year (int), 2012-2025.
    Output: str, the URL.

    Example:
        >>> nfirs_zip_url(2012)   # 'https://www.fema.gov/.../nfirs/usfa_nfirs_2012.zip'
        >>> nfirs_zip_url(2016)   # '.../usfa_nfirs_2016_hazmat.zip'
        >>> nfirs_zip_url(2024)   # '.../nfirs_fire_hazmat_pdr_2024.zip'
    """
    if year >= NFIRS_FIRE_HAZMAT_FIRST_YEAR:
        return f"{NFIRS_BASE_URL}nfirs_fire_hazmat_pdr_{year}.zip"
    if year >= NFIRS_HAZMAT_NAME_FIRST_YEAR:
        return f"{NFIRS_BASE_URL}usfa_nfirs_{year}_hazmat.zip"
    return f"{NFIRS_BASE_URL}usfa_nfirs_{year}.zip"


def is_packager_stub(path: Path) -> bool:
    """Tell whether a path is a macOS resource-fork stub left inside older zips.

    Input:  path (Path) of an extracted file.
    Output: bool, True for paths under __MACOSX or names starting with "._".

    Example:
        >>> is_packager_stub(Path("x/__MACOSX/._NFIRS_2015.zip"))   # True
        >>> is_packager_stub(Path("x/NFIRS_2015.zip"))              # False
    """
    return any(part == PACKAGER_STUB_MARKERS[0] or part.startswith(PACKAGER_STUB_MARKERS[1]) for part in path.parts)


def unpack_nested_zips(folder: Path, verbose: bool = VERBOSE) -> dict[str, Path]:
    """Unpack every zip inside a folder (deleting each zip once unpacked) and list the files found.

    The yearly NFIRS download is a zip holding documents and a second zip with the tables. Each zip is removed
    right after it is unpacked so that only one national copy of the tables sits on disk.

    Input:  folder (Path) holding the downloaded outer zip.
    Output: dict, lower-case file name -> Path, e.g. {"basicincident.txt": Path(...), "codelookup.txt": Path(...),
            "public data release format v1_8.pdf": Path(...), ...}.

    Example:
        >>> files = unpack_nested_zips(work_dir, verbose=False)
        >>> sorted(name for name in files if name.endswith(".txt"))[:3]   # ['arson.txt', 'arsonagencyreferal.txt', ...]
    """
    while True:
        zips = [path for path in folder.rglob("*") if path.suffix.lower() == ".zip" and not is_packager_stub(path)]
        if not zips:
            break
        for zip_path in zips:
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(zip_path.parent / (zip_path.stem + "_unzipped"))
            zip_path.unlink()
            if verbose:
                print(f"unpacked and deleted {zip_path.name}")
    return {path.name.lower(): path for path in folder.rglob("*") if path.is_file() and not is_packager_stub(path)}


def read_alachua_rows(table_path: Path, verbose: bool = VERBOSE) -> tuple[pd.DataFrame, int, int]:
    """Read one national NFIRS table and keep the rows of the Alachua County departments.

    Kept rows: STATE == "FL" and FDID starting with "110". All columns are kept as text, as published,
    with names upper-cased and stripped. Malformed lines are skipped by pandas and counted.

    Input:  table_path (Path) of a national "^"-separated table such as basicincident.txt.
    Output: (kept, national_rows, skipped_lines)
            kept: DataFrame, one row per Alachua record, all published columns as str
                  (STATE "FL", FDID "11012", INC_DATE "01052025", INC_NO "2500123", EXP_NO "0", INC_TYPE "111", ...);
            national_rows: int, rows read from the national table, e.g. 2_105_588 for basicincident 2025;
            skipped_lines: int, malformed lines pandas skipped (0 in 2025).

    Example:
        >>> kept, national_rows, skipped = read_alachua_rows(path_to_basicincident_2025, verbose=False)
        >>> kept["FDID"].str[:3].unique().tolist(), national_rows, skipped     # (['110'], 2105588, 0)
    """
    with open(table_path, "r", encoding=NFIRS_ENCODING) as handle:
        header = handle.readline()
    assert NFIRS_SEPARATOR in header, f"{table_path.name}: header is not '{NFIRS_SEPARATOR}'-separated"
    kept_chunks, national_rows = [], 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pd.errors.ParserWarning)
        for chunk in pd.read_csv(table_path, sep=NFIRS_SEPARATOR, quotechar=NFIRS_QUOTE, dtype=str,
                                 encoding=NFIRS_ENCODING, keep_default_na=False, chunksize=NFIRS_READ_CHUNK_ROWS,
                                 on_bad_lines="warn"):
            chunk.columns = [column.strip().upper() for column in chunk.columns]
            national_rows += len(chunk)
            in_alachua = (chunk["STATE"].str.strip() == ALACHUA_STATE) & chunk["FDID"].str.strip().str.startswith(ALACHUA_FDID_PREFIX)
            kept_chunks.append(chunk[in_alachua])
    # each ParserWarning lists one "Skipping line N" entry per malformed line
    skipped_lines = sum(str(item.message).count("Skipping line") for item in caught
                        if issubclass(item.category, pd.errors.ParserWarning))
    kept = pd.concat(kept_chunks, ignore_index=True)
    if verbose:
        print(f"  {table_path.name}: national rows {national_rows:,}, kept {len(kept):,}, malformed lines skipped {skipped_lines}")
    return kept, national_rows, skipped_lines


def fetch_nfirs_year(year: int, keep_code_list_and_documents: bool, session: requests.Session,
                     verbose: bool = VERBOSE) -> list[dict]:
    """Download one NFIRS year, save the Alachua rows of each kept table, and delete the national files.

    Steps: download the zip into a temporary folder, unpack the nested zips (each zip deleted once unpacked),
    read each table in NFIRS_TABLES_TO_KEEP and save its Alachua rows as {year}_{table}.csv, optionally copy the
    code list and the two documents, then delete the temporary folder.

    Input:  year (int); keep_code_list_and_documents (bool, True for the latest year only); session.
    Output: list of dicts, one per table, e.g. {"year": 2025, "table": "basicincident", "national_rows": 2105588,
            "alachua_rows": 1817, "malformed_lines_skipped": 0, "zip_url": "...", "zip_bytes": 150079480,
            "downloaded_at": "2026-11-24T19:40:02Z"}.

    Example:
        >>> log = fetch_nfirs_year(2025, True, open_http_session(), verbose=False)
        >>> [(row["table"], row["alachua_rows"]) for row in log][:2]     # [('basicincident', 1817), ('incidentaddress', 1817)]
    """
    work_dir = NFIRS_RAW_DIR / NATIONAL_WORK_DIR_NAME
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True)
    url = nfirs_zip_url(year)
    if verbose:
        print(f"\n===== NFIRS {year}")
    downloaded_at = utc_now_text()
    zip_bytes = download_file(session, url, work_dir / f"nfirs_{year}.zip", verbose)
    files = unpack_nested_zips(work_dir, verbose)
    log = []
    for table in NFIRS_TABLES_TO_KEEP:
        kept, national_rows, skipped = read_alachua_rows(files[f"{table}.txt"], verbose)
        kept.to_csv(NFIRS_RAW_DIR / f"{year}_{table}.csv", index=False)
        log.append(dict(year=year, table=table, national_rows=national_rows, alachua_rows=len(kept),
                        malformed_lines_skipped=skipped, zip_url=url, zip_bytes=zip_bytes, downloaded_at=downloaded_at))
    if keep_code_list_and_documents:
        shutil.copy(files[NFIRS_CODE_LIST_FILE], NFIRS_RAW_DIR / NFIRS_CODE_LIST_FILE)
        for name, path in files.items():
            if any(name.startswith(start.lower()) for start in NFIRS_DOCUMENTS_TO_KEEP) and name.endswith(".pdf"):
                shutil.copy(path, NFIRS_RAW_DIR / path.name)
                if verbose:
                    print(f"  kept document {path.name}")
    shutil.rmtree(work_dir)
    return log


def fetch_nfirs_all_years(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Fetch every NFIRS year of the study period and return the download log.

    Input:  none.
    Output: DataFrame, one row per year and table (14 years x 5 tables = 70 rows), columns year, table,
            national_rows, alachua_rows, malformed_lines_skipped, zip_url, zip_bytes, downloaded_at.

    Example:
        >>> log = fetch_nfirs_all_years(verbose=False)
        >>> log.pivot(index="year", columns="table", values="alachua_rows").loc[2025, "basicincident"]   # 1817
    """
    NFIRS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = open_http_session()
    rows = []
    for year in range(NFIRS_FIRST_YEAR, NFIRS_LAST_YEAR + 1):
        rows += fetch_nfirs_year(year, year == NFIRS_LAST_YEAR, session, verbose)
    log = pd.DataFrame(rows)
    log.to_csv(NFIRS_RAW_DIR / "download_log.csv", index=False)
    if verbose:
        print("\nAlachua rows kept per year and table:")
        print(log.pivot(index="year", columns="table", values="alachua_rows").to_string())
        print("malformed lines skipped (all years and tables):", int(log["malformed_lines_skipped"].sum()))
    return log


# =============================================================================================
# Sources B and C: ArcGIS feature layers
# =============================================================================================
def fetch_arcgis_records(layer_url: str, where: str, out_fields: list[str], with_centroid: bool,
                         session: requests.Session, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Download every record of an ArcGIS feature layer that satisfies a where clause, page by page.

    Pages of ARCGIS_PAGE_SIZE records ordered by OBJECTID, each page asking for OBJECTID above the last one seen
    (deep result offsets on the parcel layer take 30 s or more per page; this takes about 3 s). With with_centroid
    the polygon centroid is requested in WGS 84 and stored as centroid_longitude and centroid_latitude. When the
    server answers a page with an error (seen once on the parcel layer), the page is split in halves until the
    failing record is isolated, and that record is fetched without a centroid (centroid left missing, its OBJECTID
    printed). The result must hold exactly as many records as the server count and no OBJECTID twice.

    Input:  layer_url (str), where (str, e.g. "CO_NO = 11"), out_fields (list of field names),
            with_centroid (bool), session.
    Output: DataFrame, one row per record, the requested fields (+ centroid columns), e.g. for parcels
            PARCEL_ID "07702-000-000", DOR_UC "052", ACT_YR_BLT 2000, centroid_longitude -82.2898, ...

    Example:
        >>> parcels = fetch_arcgis_records(PARCELS_URL, PARCEL_WHERE, PARCEL_FIELDS, True, open_http_session(), False)
        >>> len(parcels)                                                    # 118526
    """
    count_answer = session.get(f"{layer_url}/query", params=dict(where=where, returnCountOnly="true", f="json"),
                               timeout=ARCGIS_TIMEOUT_S).json()
    server_count = count_answer["count"]
    base_params = dict(outFields=",".join(out_fields), returnGeometry="false", orderByFields="OBJECTID", f="json")

    def fetch_page(after_id: int, count: int, centroid: bool) -> list[dict]:
        """Return up to count records with OBJECTID > after_id, splitting the page when the server answers an error."""
        params = {**base_params, "where": f"({where}) AND OBJECTID > {after_id}", "resultRecordCount": count}
        if centroid:
            params.update(returnCentroid="true", outSR=ARCGIS_OUTPUT_CRS)
        answer = session.get(f"{layer_url}/query", params=params, timeout=ARCGIS_TIMEOUT_S).json()
        if "error" in answer:
            if count > 1:
                first = fetch_page(after_id, count // 2, centroid)
                if len(first) < count // 2:
                    return first
                return first + fetch_page(first[-1]["OBJECTID"], count - len(first), centroid)
            assert centroid, f"server error after OBJECTID {after_id} even without centroid: {answer['error']}"
            rows = fetch_page(after_id, 1, False)
            if verbose:
                print(f"  no centroid for OBJECTID {rows[0]['OBJECTID']}; fetched without it")
            return rows
        rows = []
        for feature in answer["features"]:
            row = dict(feature["attributes"])
            if with_centroid:
                point = feature.get("centroid") or {}
                row["centroid_longitude"], row["centroid_latitude"] = point.get("x"), point.get("y")
            rows.append(row)
        return rows

    records, last_id = [], -1
    while len(records) < server_count:
        page = fetch_page(last_id, ARCGIS_PAGE_SIZE, with_centroid)
        if not page:
            break
        records += page
        last_id = page[-1]["OBJECTID"]
        if verbose and (len(records) // ARCGIS_PAGE_SIZE) % 10 == 0:
            print(f"  {len(records):,} of {server_count:,} records")
    table = pd.DataFrame(records)
    assert len(table) == server_count, f"downloaded {len(table)} records, server count {server_count}"
    assert table["OBJECTID"].is_unique, "a record was returned twice (layer changed during paging?)"
    if verbose:
        print(f"downloaded {len(table):,} records (server count {server_count:,}) from {layer_url}")
    return table


def fetch_address_points(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Download the county address points (source B) and save them as address_points.csv.

    Input:  none.
    Output: DataFrame, 153,636 rows (on 2026-11-24), one row per address point, columns ADDRESS_POINT_FIELDS,
            e.g. ROADPREDIR "SE", ROADNAME "26TH", ROADTYPE "ST", PARCEL "11285-000-000", ZIP5 "32641",
            STATUS 1 (1 active, 2 retired, 3 planned, 4 parcel centroid), Xlongitude -82.2907, Ylatitude 29.6517.

    Example:
        >>> points = fetch_address_points(verbose=False)
        >>> points["STATUS"].value_counts().to_dict()                      # {1: ..., 2: ..., ...}
    """
    PARCEL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    points = fetch_arcgis_records(ADDRESS_POINTS_URL, "1=1", ADDRESS_POINT_FIELDS, False, open_http_session(), verbose)
    points.to_csv(PARCEL_RAW_DIR / ADDRESS_POINTS_FILE, index=False)
    if len(points) != EXPECTED_ADDRESS_POINTS and verbose:
        print(f"note: {len(points):,} address points, {EXPECTED_ADDRESS_POINTS:,} on 2026-11-24 (layer updated weekly)")
    return points


def fetch_parcels(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Download the Alachua parcels of the state tax roll layer (source C) and save them as parcels.csv.

    Input:  none.
    Output: DataFrame, 118,526 rows (on 2026-11-24), one row per parcel, columns PARCEL_FIELDS plus
            centroid_longitude and centroid_latitude (WGS 84), e.g. PARCEL_ID "07702-000-000", ASMNT_YR 2026,
            DOR_UC "052", ACT_YR_BLT 2000, CONST_CLAS 0 (0 = blank), IMP_QUAL "2", TOT_LVG_AR 825.

    Example:
        >>> parcels = fetch_parcels(verbose=False)
        >>> (parcels["CONST_CLAS"] > 0).sum()                              # 30
    """
    PARCEL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    parcels = fetch_arcgis_records(PARCELS_URL, PARCEL_WHERE, PARCEL_FIELDS, True, open_http_session(), verbose)
    parcels.to_csv(PARCEL_RAW_DIR / PARCELS_FILE, index=False)
    if len(parcels) != EXPECTED_PARCELS and verbose:
        print(f"note: {len(parcels):,} parcels, {EXPECTED_PARCELS:,} on 2026-11-24")
    return parcels


def fetch_parcel_land_area(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Download the land square footage of the Alachua parcels (source C) and save it as parcel_land_area.csv.

    One row per polygon of the layer, like parcels.csv (a parcel drawn as several polygons repeats with the same
    value). The roll leaves the field blank for condominiums, cooperatives and homeowners' association property.

    Input:  none.
    Output: DataFrame, 118,526 rows (on 2026-11-25), columns PARCEL_ID ("07702-000-000") and LND_SQFOOT (float, square
            feet, e.g. 217800.0 for a 5-acre site; 0 or missing where the roll has none).

    Example:
        >>> land = fetch_parcel_land_area(verbose=False)
        >>> (land["LND_SQFOOT"] > 0).mean()
    """
    PARCEL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    land = fetch_arcgis_records(PARCELS_URL, PARCEL_WHERE, PARCEL_LAND_AREA_FIELDS, False, open_http_session(), verbose)
    land = land[["PARCEL_ID", "LND_SQFOOT"]]
    land.to_csv(PARCEL_RAW_DIR / PARCEL_LAND_AREA_FILE, index=False)
    if verbose:
        print(land.head(5).to_string(), f"\nwith a land area > 0: {(land['LND_SQFOOT'] > 0).mean():.1%}\n")
    return land


def fetch_field_guide(verbose: bool = VERBOSE) -> int:
    """Download the Department of Revenue field guide (source D) into the parcel raw folder.

    Input:  none.
    Output: int, bytes written (283,728 on 2026-11-24).

    Example:
        >>> fetch_field_guide(verbose=False)                               # 283728
    """
    PARCEL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    return download_file(open_http_session(), FIELD_GUIDE_URL, PARCEL_RAW_DIR / FIELD_GUIDE_FILE, verbose)


# =============================================================================================
# Source F: FGDL layers
# =============================================================================================
def extract_fgdl_county_layer(zip_stem: str, verbose: bool = VERBOSE) -> dict:
    """Move one FGDL zip into its folder (if still at the raw root) and write its Alachua County part.

    The zip is read in place through GDAL's /vsizip path with the county bounding box; a feature is kept when its
    representative point lies inside the county outline. The extract is written in WGS 84. The layer's metadata XML
    is downloaded next to it.

    Input:  zip_stem (str), a key of FGDL_LAYERS, e.g. "shpo_structures_oct26".
    Output: dict, e.g. {"layer": "shpo_structures_oct26", "title": "Historical Structure Locations in Florida -
            October 2026", "statewide_rows": 232678, "county_rows": 5814, "extract": "shpo_structures_alachua.gpkg"}.

    Example:
        >>> extract_fgdl_county_layer("shpo_structures_oct26", verbose=False)["county_rows"]     # 5814
    """
    FGDL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    dataset, extract_name = FGDL_LAYERS[zip_stem]
    zip_path = FGDL_RAW_DIR / f"{zip_stem}.zip"
    if (RAW_ROOT / f"{zip_stem}.zip").exists():
        shutil.move(RAW_ROOT / f"{zip_stem}.zip", zip_path)
        if verbose:
            print(f"moved {zip_stem}.zip into {FGDL_RAW_DIR.name}/")
    source = f"/vsizip/{zip_path}/{dataset}"
    statewide_rows = pyogrio.read_info(source)["features"]
    county = gpd.read_file(COUNTY_BOUNDARY_GPKG)
    layer = gpd.read_file(source, bbox=county)
    outline = county.to_crs(layer.crs).union_all()
    in_county = layer[layer.geometry.representative_point().within(outline)].to_crs(4326)
    in_county.to_file(FGDL_RAW_DIR / extract_name, driver="GPKG")
    metadata = open_http_session().get(FGDL_METADATA_URL.format(layer=zip_stem.lower()), timeout=HTTP_TIMEOUT_S)
    metadata.raise_for_status()
    (FGDL_RAW_DIR / f"{zip_stem.lower()}.xml").write_bytes(metadata.content)
    title = metadata.text.split("<resTitle>")[1].split("</resTitle>")[0].strip() if "<resTitle>" in metadata.text else ""
    if verbose:
        print(f"{zip_stem}: statewide {statewide_rows:,}, in the bounding box {len(layer):,}, in the county {len(in_county):,} "
              f"-> {extract_name} ({title})")
        print(in_county.drop(columns="geometry").head(5).to_string(), "\n")
    return dict(layer=zip_stem, title=title, statewide_rows=statewide_rows, county_rows=len(in_county),
                extract=extract_name, metadata_downloaded_at=utc_now_text())


def write_fgdl_readme(log: pd.DataFrame, verbose: bool = VERBOSE) -> str:
    """Write the README of the FGDL folder and return its text.

    Input:  log (DataFrame, one row per layer from extract_fgdl_county_layer).
    Output: str, the Markdown text written to README.md.

    Example:
        >>> text = write_fgdl_readme(pd.DataFrame([extract_fgdl_county_layer(stem) for stem in FGDL_LAYERS]))
    """
    table = log[["layer", "title", "statewide_rows", "county_rows", "extract"]].to_markdown(index=False)
    text = f"""# Florida Geographic Data Library (UF GeoPlan) layers, Alachua County extracts

Source: Florida Geographic Data Library (FGDL), UF GeoPlan Center, current data catalog {FGDL_CATALOG_URL}.
The three zips were downloaded by the user on {FGDL_USER_DOWNLOAD_DATE} and are kept here unchanged.
County extracts: features whose representative point lies inside the Alachua County outline, reprojected from
EPSG:3087 (Florida GDL Albers) to EPSG:4326. Metadata XML from {FGDL_METADATA_URL.format(layer="<layer>")},
downloaded {log["metadata_downloaded_at"].iloc[0]} (UTC).

{table}

Layers:
- `shpo_structures_oct26`: historic structures of the Florida Master Site File (Division of Historical Resources),
  points. Fields used: SITEID, ADDRESS (one string), YEARBUILT (text; "C" circa, "+" earliest possible year, "-" latest
  possible year), DESTROYED, STRUCSYS1-3 (structural system), EXTFABRIC1-4 (exterior fabric), STRUCUSE1-3, PLOTMTHD
  (M address matched by DHR, D on-screen digitized by DHR, X automated by an external organization).
- `lu_gen_2024`: generalized land use derived from 2024 parcels (18 classes collapsed from the 99 DOR codes), polygons.
- `yb_decades_2024`: 2024 parcels dissolved by decade of actual year built (YB_DECADE "1970 - 1979" or
  "PARCELS WITH NO VALUES"), polygons.

Terms (metadata use limitation): FGDL compiles data from state, federal and other agencies, which remain the data
stewards; FGDL data may not be the most current version of the source data.
"""
    (FGDL_RAW_DIR / "README.md").write_text(text)
    if verbose:
        print(text)
    return text


def fetch_fgdl_layers(verbose: bool = VERBOSE) -> pd.DataFrame:
    """Organize the three FGDL zips, write their county extracts and metadata, and write the README.

    Works whether the zips are still at the raw root or already in the FGDL folder.

    Input:  none.
    Output: DataFrame, one row per layer (layer, title, statewide_rows, county_rows, extract, metadata_downloaded_at).

    Example:
        >>> fetch_fgdl_layers(verbose=False)["county_rows"].tolist()       # [5814, ..., ...]
    """
    log = pd.DataFrame([extract_fgdl_county_layer(stem, verbose) for stem in FGDL_LAYERS])
    write_fgdl_readme(log, verbose)
    return log


# =============================================================================================
# READMEs
# =============================================================================================
def write_nfirs_readme(log: pd.DataFrame, verbose: bool = VERBOSE) -> str:
    """Write the README of the NFIRS raw folder from the download log and return its text.

    Input:  log (DataFrame from fetch_nfirs_all_years, one row per year and table).
    Output: str, the Markdown text written to README.md (source, URLs, download times, rows per year and table, terms).

    Example:
        >>> text = write_nfirs_readme(pd.read_csv(NFIRS_RAW_DIR / "download_log.csv"), verbose=False)
        >>> text.splitlines()[0]                    # '# NFIRS Public Data Release, Alachua County departments, 2012-2025'
    """
    rows = log.pivot(index="year", columns="table", values="alachua_rows")[NFIRS_TABLES_TO_KEEP]
    downloads = log.drop_duplicates("year").set_index("year")[["zip_url", "zip_bytes", "downloaded_at"]]
    text = f"""# NFIRS Public Data Release, Alachua County departments, {NFIRS_FIRST_YEAR}-{NFIRS_LAST_YEAR}

Source: U.S. Fire Administration (FEMA), National Fire Incident Reporting System (NFIRS) Public Data Release,
fire and hazmat file, one zip per year from {NFIRS_BASE_URL}
Kept: rows with STATE = "{ALACHUA_STATE}" and FDID starting with "{ALACHUA_FDID_PREFIX}" (the Alachua County block:
11012 Gainesville Fire Rescue, 11062 Alachua County Fire Rescue, and the municipal and volunteer departments),
for the tables {", ".join(NFIRS_TABLES_TO_KEEP)}. Columns as published, all as text. 2012 has no INCIDENT_KEY column.
The national files were deleted after the rows were kept.

Files:
- `{{year}}_{{table}}.csv`: Alachua rows of one table and year.
- `{NFIRS_CODE_LIST_FILE}`: NFIRS code labels ({NFIRS_LAST_YEAR} release), "^"-separated.
- The "Public Data Release Format" PDF and "NFIRS 5.0 Fire Data Analysis Guidelines and Issues" (July 2011) PDF,
  copied from the {NFIRS_LAST_YEAR} zip.
- `download_log.csv`: per year and table the national rows, the rows kept, malformed lines skipped, URL, zip size
  and download time.

Malformed lines skipped by the reader, all years and tables: {int(log["malformed_lines_skipped"].sum())}.

Rows kept per year and table:

{rows.to_markdown()}

Downloads (time in UTC):

{downloads.to_markdown()}

Terms: the Public Data Release is released annually into the public domain ("NFIRS and PDR Overview 2025", a PDF
in the {NFIRS_LAST_YEAR} zip, not kept here).
Names and other personally identifying fields are excluded from the release; street addresses are included.
USFA disclaimer (release notes): NFIRS is a voluntary system and holds only incidents reported by participating
departments; it is not a repository of all incidents in the United States.
"""
    (NFIRS_RAW_DIR / "README.md").write_text(text)
    if verbose:
        print(text)
    return text


def write_parcel_readme(points: pd.DataFrame, parcels: pd.DataFrame, guide_bytes: int, downloaded_at: str,
                        land_area: pd.DataFrame, land_area_downloaded_at: str, verbose: bool = VERBOSE) -> str:
    """Write the README of the address-point and parcel raw folder and return its text.

    Input:  points (DataFrame of source B), parcels (DataFrame of source C), guide_bytes (int, size of the PDF),
            downloaded_at (str, UTC time the downloads started), land_area (DataFrame from fetch_parcel_land_area),
            land_area_downloaded_at (str, UTC time of that download).
    Output: str, the Markdown text written to README.md.

    Example:
        >>> text = write_parcel_readme(points, parcels, 283728, "2026-11-24T19:55:00Z", land, "2026-11-25T03:00:00Z", False)
    """
    text = f"""# Alachua County address points and parcel tax roll

Downloaded {downloaded_at} (UTC).

## `{ADDRESS_POINTS_FILE}`: county address points
Source: Alachua County GIS, layer "AddressPointsPublic" ({ADDRESS_POINTS_URL}), derived from the E911 address
points maintained by the county Fire Rescue Department, updated weekly.
Rows: {len(points):,}. Fields: {", ".join(ADDRESS_POINT_FIELDS)}. Owner, mailing and other fields were not downloaded.
STATUS codes (layer domain): 1 active, 2 retired, 3 planned, 4 parcel centroid; rows per STATUS in this download:
{points["STATUS"].value_counts().to_dict()} (the public layer serves active points only). Coordinates: Xlongitude and Ylatitude
in WGS 84 degrees. PARCEL has the format of the tax roll PARCEL_ID (e.g. 11285-000-000).
Terms: the layer item carries no licence text; it is a public county layer.

## `{PARCELS_FILE}`: state parcel tax roll, Alachua parcels
Source: Florida Department of Revenue, Property Tax Oversight, layer "Florida Statewide Parcels" / CADASTRAL_DOR
({PARCELS_URL}), where {PARCEL_WHERE}. The parcel polygons are joined with the real property roll (NAL file);
assessment year {int(parcels["ASMNT_YR"].mode()[0])}. This is the layer UF GeoPlan now points to.
Rows: {len(parcels):,} polygons, {parcels["PARCEL_ID"].nunique():,} distinct parcel ids (a parcel drawn as several
polygons repeats with the same roll attributes and its own centroid). Fields: {", ".join(PARCEL_FIELDS)}, plus
centroid_longitude and centroid_latitude (polygon centroid returned by the server in WGS 84). Owner and fiduciary
fields were not downloaded.
Codes are defined in the field guide below. CONST_CLAS 0 and blank IMP_QUAL mean not filled.
Terms (layer licence text): the Department does not generate or maintain the data and does not guarantee its
accuracy or completeness; the data are owned and maintained by each county property appraiser (here the Alachua
County Property Appraiser) and should not replace a professional survey.

## `{PARCEL_LAND_AREA_FILE}`: land square footage of the same parcels
Same layer and filter as `{PARCELS_FILE}`, downloaded {land_area_downloaded_at} (UTC), one row per polygon:
{len(land_area):,} rows, fields PARCEL_ID and LND_SQFOOT (land square footage of the site, field 44 of the field guide;
blank for condominiums, cooperatives and homeowners' association property). {(land_area["LND_SQFOOT"] > 0).mean():.1%}
of the rows have a value above 0. Kept as its own file so that `{PARCELS_FILE}` stays as first downloaded.

## `{FIELD_GUIDE_FILE}`: field guide of the tax roll
Source: Florida Department of Revenue, "2026 NAL, SDF and NAP Users Guide" ({FIELD_GUIDE_URL}), 47 pages,
{guide_bytes:,} bytes. Use codes on printed pages 5-7, improvement quality and construction class on printed page 15.
"""
    (PARCEL_RAW_DIR / "README.md").write_text(text)
    if verbose:
        print(text)
    return text


# =============================================================================================
# Main
# =============================================================================================
def fetch_all_sources(verbose: bool = VERBOSE) -> None:
    """Download sources A to D, organize source F, and write the READMEs.

    Input:  none.
    Output: none (files in the three raw folders).

    Example:
        >>> fetch_all_sources()
    """
    nfirs_log = fetch_nfirs_all_years(verbose)
    write_nfirs_readme(nfirs_log, verbose)
    downloaded_at = utc_now_text()
    guide_bytes = fetch_field_guide(verbose)
    points = fetch_address_points(verbose)
    parcels = fetch_parcels(verbose)
    land_area_downloaded_at = utc_now_text()
    land_area = fetch_parcel_land_area(verbose)
    write_parcel_readme(points, parcels, guide_bytes, downloaded_at, land_area, land_area_downloaded_at, verbose)
    fetch_fgdl_layers(verbose)


if __name__ == "__main__":
    fetch_all_sources()
