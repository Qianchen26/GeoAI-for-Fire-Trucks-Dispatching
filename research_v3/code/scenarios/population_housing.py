"""Population and housing of the scenario generator (links 1 to 3): the state of every 2020 census block at the stage
years 2025, 2030, 2035, 2040 and 2045 for one row of the scenario table.

Run from research_v3/code with: python -m scenarios.population_housing

Rules (the coordinator's, numbered as in the design):
  1  real 2025 residents = 2020 census residents + the block's share of the county's growth to the 2025 estimate,
     shares proportional to dwellings built 2020-2025 x tract persons per dwelling (clipped); existing dwellings =
     the housing stock as it is;
  2  the scenario's present: present_shift_to_west, then present_shift_to_edge move residents into the zone (both
     sides scaled, total unchanged), then everything x population_2025_factor; the block's multiplier is its
     existing_stock_weight;
  3  county totals: 2045 = present x (1 + growth_20yr), 2035 = present x (1 + share x growth_20yr), 2030 and 2040 by
     geometric interpolation; real rows take the official series;
  4  every resident of a positive increment lives in a new dwelling: new dwellings = increment x
     DWELLINGS_PER_ADDED_RESIDENT, and a block that receives a share of the new dwellings receives the same share of
     the increment's residents; a negative increment is removed in proportion to residents and no dwelling is removed;
  5  the new dwellings are split into the core, west-corridor and edge parts and the rest; inside each part they go to
     blocks in proportion to the learned surface's potential on the block state at the start of the stage, within a
     capacity of undeveloped acres x the 90th percentile of realised density of the block's zone group plus a
     rebuilding allowance (dwellings at the start of the stage x the rebuilding rate x 5). A block may thus be built up
     to the 90th-percentile density, while the dwellings placed on land use land at the median density until the
     land is used up (undeveloped acres are cut at zero); dwellings beyond what the land holds use the allowance and
     no land. The four parts are filled in the order core, west corridor, edge, all blocks; they share one capacity per
     block, and what a full part cannot place goes to all blocks. Zone groups with fewer than MIN_DENSITY_BLOCKS blocks
     that built use the county densities, tracts that built fewer than KIND_MIN_UNITS units the county kind mix (the
     counts are written to population_housing_checks.csv);
  6  the kind of the new dwellings follows the tract's 2011-2025 mix (county mix below KIND_MIN_UNITS);
  7  no randomness: all allocations are expected values.
Outputs in research_v3/data/scenarios: population_housing.parquet (one row per block, stage year and scenario),
population_housing_summary.csv, population_housing_checks.csv; landing_files.csv is updated. The notebook
research_v3/notebooks/W3_population_housing.ipynb imports these functions.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse
from sklearn.neighbors import KDTree

from scenarios import landing, scenario_table
from scenarios.fire_rates import RATE_GROUP_BY_DWELLING_KIND

# =============================================================================================
# Constants
# =============================================================================================
# --- Locations ---------------------------------------------------------------------------------
OUTPUT_DIR = landing.OUTPUT_DIR                                        # [DESIGN] research_v3/data/scenarios
POPULATION_HOUSING_PARQUET = OUTPUT_DIR / "population_housing.parquet"   # [DESIGN]
SUMMARY_CSV = OUTPUT_DIR / "population_housing_summary.csv"            # [DESIGN]
CHECKS_CSV = OUTPUT_DIR / "population_housing_checks.csv"              # [DESIGN]

# --- Stages and rules -------------------------------------------------------------------------------
STAGE_YEARS = [2025, 2030, 2035, 2040, 2045]   # [DESIGN] stage years; 2025 is the present
STAGE_LENGTH_YEARS = 5                         # [DESIGN] a stage's synthetic dwellings are spread evenly over its 5 years
LAST_RECORD_YEAR = 2025                        # [DESIGN] the housing stock records dwellings built up to this year
RULE1_BUILT_YEARS = (2020, 2025)               # [DESIGN] rule 1: growth 2020-2025 goes where these dwellings were built
PERSONS_PER_DWELLING_CLIP = (1.5, 3.5)         # [DESIGN] tract POP100 / HU100 clipped to this range
DWELLINGS_PER_ADDED_RESIDENT = 24_534 / 51_149   # [SOURCE] dwelling units with year built 2010-2025 in the housing stock /
                                               # (county residents 2025 estimate 298,485 - census 2010 247,336)
DWELLINGS_PER_RESIDENT_YEARS = (2010, 2025)    # [SOURCE] years built counted in DWELLINGS_PER_ADDED_RESIDENT
CENSUS_YEARS = (2010, 2020)                    # [SOURCE] census years of the sub-period values
REBUILD_MIN_DWELLINGS = 20                     # [DESIGN] blocks with fewer dwellings are left out of the rebuilding rate
REBUILD_RATE_QUANTILE = 0.90                   # [DESIGN] rebuilding allowance uses this quantile of the block rates
REALISED_DENSITY_YEARS = (2011, 2025)          # [DESIGN] realised density: dwellings per acre of parcels built in these years
CAPACITY_DENSITY_QUANTILE = 0.90               # [DESIGN] capacity = undeveloped acres x this quantile of realised density
LAND_USE_DENSITY_QUANTILE = 0.50               # [DESIGN] land used = dwellings / this quantile of realised density
MIN_DENSITY_BLOCKS = 10                        # [DESIGN] a zone group with fewer blocks that built uses the county densities
KIND_MIX_YEARS = (2011, 2025)                  # [DESIGN] the kind mix of new dwellings follows the units built in these years
KIND_MIN_UNITS = 50                            # [DESIGN] a tract that built fewer units uses the county mix
KINDS = ["house", "multi_family", "mobile_home"]   # [DESIGN] kinds of new dwellings (rate groups of fire_rates.py)
PARTS = {"core": ("zone_core", "landing_core_infill"),                 # [DESIGN] allocation order: core, west, edge,
         "west corridor": ("zone_west_corridor", "landing_west_corridor"),   # then all blocks with every overflow
         "edge": ("zone_edge", "landing_edge")}
ZONE_COLUMNS = ["zone_core", "zone_west_corridor", "zone_edge"]        # [DESIGN]
ALLOCATION_TOLERANCE = 1e-9                    # [DESIGN] residents left unallocated below this are treated as zero
CHECK_TOLERANCE = 1e-6                         # [DESIGN] relative tolerance of the checks
UNPLACED_DWELLINGS_TOLERANCE = 1e-6            # [DESIGN] dwellings of an increment left unplaced above this raise an error
EXAMPLE_SCENARIOS_RULE = "real_medium_ageing; the training row with the largest growth_20yr; the training row with the " \
                         "largest landing_edge"   # [DESIGN]
REAL_REFERENCE_SCENARIO = "real_medium_ageing"  # [DESIGN] scenario of the zone-share and surface-share checks
VERBOSE = True                                 # [DESIGN] print inputs and outputs of each step


# =============================================================================================
# Static inputs (the same for every scenario)
# =============================================================================================
def tract_persons_per_dwelling(blocks: pd.DataFrame, verbose: bool = VERBOSE) -> pd.Series:
    """Persons per dwelling of each tract in 2020 (POP100 / HU100 over its blocks), clipped to PERSONS_PER_DWELLING_CLIP.

    Input:  blocks (from landing.read_blocks).
    Output: Series, index census_tract (58), values persons per dwelling, e.g. 2.31.

    Example:
        >>> tract_persons_per_dwelling(blocks, verbose=False).describe()
    """
    sums = blocks.groupby("census_tract")[["pop_2020", "housing_units_2020"]].sum()
    raw = sums["pop_2020"] / sums["housing_units_2020"]
    clipped = raw.clip(*PERSONS_PER_DWELLING_CLIP)
    if verbose:
        print(f"tract persons per dwelling 2020: {raw.min():.2f} to {raw.max():.2f}; clipped to {PERSONS_PER_DWELLING_CLIP}: "
              f"{int((raw != clipped).sum())} tracts changed ({raw[raw != clipped].round(2).to_dict()})")
    return clipped


def real_2025_residents(blocks: pd.DataFrame, stock: pd.DataFrame, persons_per_dwelling: pd.Series, estimate_2025: float,
                        verbose: bool = VERBOSE) -> pd.Series:
    """Rule 1: 2020 residents plus the block's share of the county's growth to the 2025 estimate, shares proportional to
    dwellings built 2020-2025 x tract persons per dwelling.

    Input:  blocks (landing.read_blocks), stock (landing.read_housing_stock), persons_per_dwelling (by tract),
            estimate_2025 (county residents, e.g. 298,485).
    Output: Series, one value per block (block order), residents in 2025.

    Example:
        >>> real_2025_residents(blocks, stock, ppd, 298485, verbose=False).sum()    # 298,485
    """
    built = stock["dating_year"].between(*RULE1_BUILT_YEARS).fillna(False).to_numpy(dtype=bool)
    units = stock.loc[built].groupby("census_block")["dwelling_units"].sum().reindex(blocks["census_block"]).fillna(0)
    weights = units.to_numpy() * blocks["census_tract"].map(persons_per_dwelling).to_numpy()
    growth = estimate_2025 - blocks["pop_2020"].sum()
    residents = blocks["pop_2020"].to_numpy() + growth * landing.to_shares(weights)
    if verbose:
        print(f"rule 1: residents 2020 {blocks['pop_2020'].sum():,} -> 2025 {residents.sum():,.0f} (growth {growth:,.0f}); "
              f"dwellings built {RULE1_BUILT_YEARS[0]}-{RULE1_BUILT_YEARS[1]}: {units.sum():,.0f} in {int((units > 0).sum()):,} blocks")
    return pd.Series(residents, index=blocks.index, name="residents_real_2025")


def dwellings_per_added_resident(blocks: pd.DataFrame, stock: pd.DataFrame, estimate_2025: float,
                                 verbose: bool = VERBOSE) -> dict:
    """Dwelling units built per added resident: 2010-2025 overall (must equal DWELLINGS_PER_ADDED_RESIDENT) and the two
    sub-periods (2010-2019 against the census change 2010-2020; 2020-2025 against the change 2020-2025 estimate).

    Input:  blocks (2020 residents), stock (year built, units), estimate_2025 (county residents 2025).
    Output: dict with overall, first_period, second_period (dwellings per added resident) and the counts behind them.

    Example:
        >>> dwellings_per_added_resident(blocks, stock, 298485, verbose=False)["overall"]     # 0.4797
    """
    residents_2010 = float(pd.read_csv(landing.BLOCKS_2010_CSV)["POP100"].sum())
    residents_2020 = float(blocks["pop_2020"].sum())
    built = lambda first, last: float(stock.loc[stock["dating_year"].between(first, last).fillna(False).to_numpy(dtype=bool),
                                                "dwelling_units"].sum())
    first_last = CENSUS_YEARS[1] - 1
    values = {"units_2010_2025": built(*DWELLINGS_PER_RESIDENT_YEARS), "residents_change_2010_2025": estimate_2025 - residents_2010,
              "units_2010_2019": built(DWELLINGS_PER_RESIDENT_YEARS[0], first_last),
              "residents_change_2010_2020": residents_2020 - residents_2010,
              "units_2020_2025": built(CENSUS_YEARS[1], DWELLINGS_PER_RESIDENT_YEARS[1]),
              "residents_change_2020_2025": estimate_2025 - residents_2020}
    values["overall"] = values["units_2010_2025"] / values["residents_change_2010_2025"]
    values["first_period"] = values["units_2010_2019"] / values["residents_change_2010_2020"]
    values["second_period"] = values["units_2020_2025"] / values["residents_change_2020_2025"]
    assert np.isclose(values["overall"], DWELLINGS_PER_ADDED_RESIDENT), "DWELLINGS_PER_ADDED_RESIDENT does not match the data"
    if verbose:
        print(f"dwellings per added resident: 2010-2025 {values['units_2010_2025']:,.0f} / {values['residents_change_2010_2025']:,.0f} "
              f"= {values['overall']:.4f} (constant {DWELLINGS_PER_ADDED_RESIDENT:.4f}); 2010-2019 / change 2010-2020 "
              f"{values['units_2010_2019']:,.0f} / {values['residents_change_2010_2020']:,.0f} = {values['first_period']:.4f}; "
              f"2020-2025 {values['units_2020_2025']:,.0f} / {values['residents_change_2020_2025']:,.0f} = {values['second_period']:.4f}")
    return values


def realised_densities(stock: pd.DataFrame, flags: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Realised density per zone group: for every block that built dwellings in REALISED_DENSITY_YEARS, its units over the
    land of those parcels (parcels with units and land); then the CAPACITY_DENSITY_QUANTILE and LAND_USE_DENSITY_QUANTILE
    over the blocks of each zone group (county values for groups with fewer than MIN_DENSITY_BLOCKS such blocks).
    Parcel-level quantiles (each parcel one observation) are printed beside them for comparison.

    Input:  stock (landing.read_housing_stock), flags (landing.zone_flags, with zone_group).
    Output: DataFrame, one row per zone group, columns zone_group, blocks_that_built, capacity_density, land_use_density
            (dwellings per acre), source ("zone group" or "county"), parcel_q50, parcel_q90.

    Example:
        >>> realised_densities(stock, flags, verbose=False)
    """
    built = stock["dating_year"].between(*REALISED_DENSITY_YEARS).fillna(False).to_numpy(dtype=bool) & \
        (stock["dwelling_units"].to_numpy() > 0) & (stock["land_area_acres"].to_numpy() > 0)
    parcels = stock.loc[built, ["census_block", "dwelling_units", "land_area_acres"]].merge(
        flags[["census_block", "zone_group"]], on="census_block")
    per_block = parcels.groupby(["census_block", "zone_group"])[["dwelling_units", "land_area_acres"]].sum().reset_index()
    per_block["density"] = per_block["dwelling_units"] / per_block["land_area_acres"]
    parcels["density"] = parcels["dwelling_units"] / parcels["land_area_acres"]
    county = per_block["density"].quantile([CAPACITY_DENSITY_QUANTILE, LAND_USE_DENSITY_QUANTILE]).to_numpy()
    rows = []
    for group in sorted(flags["zone_group"].unique()):
        values = per_block.loc[per_block["zone_group"] == group, "density"]
        own = len(values) >= MIN_DENSITY_BLOCKS
        quantiles = values.quantile([CAPACITY_DENSITY_QUANTILE, LAND_USE_DENSITY_QUANTILE]).to_numpy() if own else county
        parcel_values = parcels.loc[parcels["zone_group"] == group, "density"]
        rows.append({"zone_group": group, "blocks_that_built": len(values), "capacity_density": quantiles[0],
                     "land_use_density": quantiles[1], "source": "zone group" if own else "county",
                     "parcel_q50": parcel_values.median(), "parcel_q90": parcel_values.quantile(CAPACITY_DENSITY_QUANTILE)})
    densities = pd.DataFrame(rows)
    if verbose:
        print(f"realised density (dwellings per acre of parcels built {REALISED_DENSITY_YEARS[0]}-{REALISED_DENSITY_YEARS[1]}), "
              f"block level; county q{CAPACITY_DENSITY_QUANTILE:.2f} {county[0]:.2f}, q{LAND_USE_DENSITY_QUANTILE:.2f} {county[1]:.2f}")
        print(densities.round(2).to_string(), "\n")
    return densities


def kind_mix(stock: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Rule 6: the mix of house, multi_family and mobile_home among the units built in KIND_MIX_YEARS in each tract (the
    county mix for tracts that built fewer than KIND_MIN_UNITS units).

    Input:  stock (landing.read_housing_stock).
    Output: DataFrame, index census_tract (every tract of the stock), columns KINDS (shares summing to 1), units_built,
            source ("tract" or "county").

    Example:
        >>> kind_mix(stock, verbose=False).loc["12001002204"]
    """
    built = stock["dating_year"].between(*KIND_MIX_YEARS).fillna(False).to_numpy(dtype=bool) & (stock["dwelling_units"].to_numpy() > 0)
    units = stock.loc[built].assign(kind=lambda frame: frame["dwelling_kind"].map(RATE_GROUP_BY_DWELLING_KIND))
    by_tract = units.pivot_table(index="census_tract", columns="kind", values="dwelling_units", aggfunc="sum", fill_value=0)
    by_tract = by_tract.reindex(index=sorted(stock["census_tract"].unique()), columns=KINDS, fill_value=0)
    county = by_tract.sum() / by_tract.sum().sum()
    totals = by_tract.sum(axis=1)
    mix = by_tract.div(totals.where(totals > 0, 1), axis=0)
    small = totals < KIND_MIN_UNITS
    mix.loc[small, KINDS] = county.to_numpy()
    mix["units_built"] = totals
    mix["source"] = np.where(small, "county", "tract")
    if verbose:
        print(f"kind mix of units built {KIND_MIX_YEARS[0]}-{KIND_MIX_YEARS[1]}: county {county.round(3).to_dict()}; "
              f"{int(small.sum())} tracts use the county mix")
        landing.show_table("kind mix by tract", mix.reset_index(), verbose)
    return mix


def neighbourhood_matrices(blocks: pd.DataFrame, stock: pd.DataFrame, weights: pd.DataFrame, radius_m: float,
                           chunk: int = 500) -> dict[str, sparse.csr_matrix]:
    """For every weight column, a block x block matrix M with M[c, b] = sum of the weights of block b's parcels whose point
    lies within radius_m of block c's centroid; M @ multiplier gives the neighbourhood sum when every block's parcels are
    multiplied by its own factor.

    Input:  blocks (centroid_x, centroid_y; n blocks in order), stock (x, y, census_block), weights (one row per parcel,
            k columns), radius_m (metres), chunk (blocks per query).
    Output: dict weight column -> scipy.sparse CSR matrix (n x n).

    Example:
        >>> matrices = neighbourhood_matrices(blocks, stock, weights, 1000); (matrices["dwellings"] @ np.ones(len(blocks)))[:3]
    """
    carries = (weights.to_numpy() != 0).any(axis=1)
    parcel_xy = stock.loc[carries, ["x", "y"]].to_numpy()
    parcel_block = pd.Index(blocks["census_block"]).get_indexer(stock.loc[carries, "census_block"])
    parcel_weights = weights.loc[carries].to_numpy(dtype=float)
    tree = KDTree(parcel_xy)
    centroids = blocks[["centroid_x", "centroid_y"]].to_numpy()
    pieces = {column: [] for column in weights.columns}
    for start in range(0, len(blocks), chunk):
        found = tree.query_radius(centroids[start:start + chunk], r=radius_m)
        rows = np.repeat(np.arange(len(found)), [len(item) for item in found])
        hits = np.concatenate(found)
        for position, column in enumerate(weights.columns):
            pieces[column].append(sparse.coo_matrix((parcel_weights[hits, position], (rows, parcel_block[hits])),
                                                    shape=(len(found), len(blocks))).tocsr())
    return {column: sparse.vstack(parts).tocsr() for column, parts in pieces.items()}


def centroid_matrix(blocks: pd.DataFrame, radius_m: float) -> sparse.csr_matrix:
    """Block x block indicator: 1 where block b's centroid lies within radius_m of block c's centroid (synthetic
    dwellings sit at their block's centroid).

    Input:  blocks (centroid_x, centroid_y), radius_m (metres).
    Output: scipy.sparse CSR matrix (n x n) of 0/1.

    Example:
        >>> centroid_matrix(blocks, 1000).sum(axis=1)[:3]
    """
    centroids = blocks[["centroid_x", "centroid_y"]].to_numpy()
    found = KDTree(centroids).query_radius(centroids, r=radius_m)
    rows = np.repeat(np.arange(len(found)), [len(item) for item in found])
    return sparse.csr_matrix((np.ones(len(rows)), (rows, np.concatenate(found))), shape=(len(blocks), len(blocks)))


def prior_window_real_years(state_year: int) -> tuple[int, int] | None:
    """The recorded years inside the 8 calendar years up to a state year (None when the window holds no recorded year).

    Input:  state_year (int), e.g. 2030.
    Output: (first, last) or None, e.g. (2023, 2025); prior_window_real_years(2035) -> None.

    Example:
        >>> prior_window_real_years(2025)                # (2018, 2025)
    """
    first, last = landing.prior_window(state_year)
    return (first, min(last, LAST_RECORD_YEAR)) if first <= LAST_RECORD_YEAR else None


def stage_overlap(stage_year: int, state_year: int) -> float:
    """Share of a stage's synthetic dwellings that fall in the 8 calendar years up to a state year (the stage's dwellings
    are spread evenly over its STAGE_LENGTH_YEARS years, which end at stage_year).

    Input:  stage_year (the stage's end year, e.g. 2030), state_year (e.g. 2035).
    Output: float in [0, 1], e.g. stage_overlap(2030, 2035) = 3 / 5 (years 2028-2030 of 2026-2030).

    Example:
        >>> stage_overlap(2030, 2035)                   # 0.6
    """
    first, last = landing.prior_window(state_year)
    years = np.arange(stage_year - STAGE_LENGTH_YEARS + 1, stage_year + 1)
    return float(((years >= first) & (years <= last)).mean())


def build_base(verbose: bool = VERBOSE) -> dict:
    """Everything that is the same for every scenario: blocks, zones, the state at the end of 2025 (main land rule), the
    learned surface (fitted on both periods with the settings in landing_settings.csv), real 2025 residents, persons per
    dwelling, realised densities, kind mixes and the neighbourhood matrices.

    Input:  verbose (bool).
    Output: dict with keys blocks, stock (with the replaced-building flag), features_2025, flags, surface,
            persons_per_dwelling (per block, rule 1 only), residents_real, rebuild_rate (per dwelling and year),
            dwellings_per_resident (dict of the measured values),
            existing_dwellings, real_prior_block {state year: per block}, matrices {(name, radius): csr}, centroid
            matrices {radius: csr}, capacity_density, land_use_density (per block), kind_mix_by_block (blocks x KINDS),
            densities, kinds, official (official_growth table), estimate_2025.

    Example:
        >>> base = build_base(verbose=False); base["residents_real"].sum()     # 298,485
    """
    blocks = landing.read_blocks(verbose)
    edges = landing.read_drive_edges(verbose=False)
    geometry = landing.geometry_features(blocks, edges, verbose=False)
    zones = landing.zone_geometry(blocks, edges, verbose=False)
    stock, _ = landing.flag_redevelopment(blocks, landing.read_housing_stock(blocks, verbose=False), verbose=False)
    features_2025 = landing.block_state_features(blocks, stock, geometry, landing.SURFACE_STATE_YEAR, verbose=verbose)
    flags = landing.zone_flags(zones, features_2025, verbose)
    settings = pd.read_csv(landing.OUTPUT_FILES["settings"])
    chosen_row = settings[settings["chosen"]].iloc[0]
    chosen = {key: type(landing.BOOSTING_GRID[key][0])(chosen_row[key]) for key in landing.BOOSTING_GRID}
    periods = pd.read_parquet(landing.OUTPUT_FILES["blocks"])
    surface = landing.fit_surface(periods[periods["period"] == landing.PERIOD_FIT].reset_index(drop=True),
                                  periods[periods["period"] == landing.PERIOD_TEST].reset_index(drop=True), chosen, verbose)
    official = scenario_table.official_growth(verbose=False)
    estimate_2025 = float(official[f"population_{scenario_table.BASE_YEAR}"].iloc[0])
    ppd_tract = tract_persons_per_dwelling(blocks, verbose)
    residents_real = real_2025_residents(blocks, stock, ppd_tract, estimate_2025, verbose)
    densities = realised_densities(stock, flags, verbose)
    kinds = kind_mix(stock, verbose)
    dwellings_per_resident = dwellings_per_added_resident(blocks, stock, estimate_2025, verbose)
    rebuild_rate = float(landing.rebuilding_rates(blocks, stock, REBUILD_MIN_DWELLINGS, verbose)["rate"].quantile(REBUILD_RATE_QUANTILE))
    if verbose:
        print(f"rebuilding allowance: rate q{REBUILD_RATE_QUANTILE:.2f} = {rebuild_rate:.5f} per dwelling and year, "
              f"{rebuild_rate * STAGE_LENGTH_YEARS:.4f} per dwelling and stage")
    standing = landing.parcel_state(stock, LAST_RECORD_YEAR)
    weights = pd.DataFrame({"dwellings": standing["dwellings"]})
    real_prior_block = {}
    for state_year in STAGE_YEARS[:-1]:
        window = prior_window_real_years(state_year)
        if window is None:
            continue
        in_window = stock["dating_year"].between(*window).fillna(False).to_numpy(dtype=bool)
        weights[f"prior_{state_year}"] = np.where(in_window, stock["dwelling_units"], 0)
        real_prior_block[state_year] = weights.groupby(stock["census_block"])[f"prior_{state_year}"].sum() \
            .reindex(blocks["census_block"]).fillna(0).to_numpy()
    matrices, centroid_matrices = {}, {}
    for radius in landing.NEIGHBOURHOOD_RADII_M:
        for name, matrix in neighbourhood_matrices(blocks, stock, weights, radius).items():
            matrices[(name, radius)] = matrix
        centroid_matrices[radius] = centroid_matrix(blocks, radius)
    group_density = densities.set_index("zone_group")
    zone_group = flags.set_index("census_block").loc[blocks["census_block"], "zone_group"].to_numpy()
    base = {"blocks": blocks, "stock": stock, "features_2025": features_2025, "flags": flags, "surface": surface,
            "chosen": chosen, "persons_per_dwelling": blocks["census_tract"].map(ppd_tract).to_numpy(),
            "persons_per_dwelling_tract": ppd_tract, "residents_real": residents_real.to_numpy(),
            "existing_dwellings": features_2025["dwellings"].to_numpy(dtype=float), "real_prior_block": real_prior_block,
            "matrices": matrices, "centroid_matrices": centroid_matrices,
            "capacity_density": group_density.loc[zone_group, "capacity_density"].to_numpy(),
            "land_use_density": group_density.loc[zone_group, "land_use_density"].to_numpy(),
            "kind_mix_by_block": kinds.loc[blocks["census_tract"], KINDS].to_numpy(), "densities": densities,
            "kinds": kinds, "official": official, "estimate_2025": estimate_2025, "rebuild_rate": rebuild_rate,
            "dwellings_per_resident": dwellings_per_resident,
            "zone_masks": {column: flags.set_index("census_block").loc[blocks["census_block"], column].to_numpy(dtype=bool)
                           for column in ZONE_COLUMNS}}
    check = matrices[("dwellings", landing.NEIGHBOURHOOD_RADII_M[0])] @ np.ones(len(blocks))
    assert np.allclose(check, features_2025[f"dwellings_{landing.NEIGHBOURHOOD_RADII_M[0] // landing.METRES_PER_KM}km"]), \
        "neighbourhood matrix does not reproduce the 2025 features"
    if verbose:
        print(f"neighbourhood matrices: " + ", ".join(f"{name} {radius} m nnz {matrix.nnz:,}" for (name, radius), matrix in matrices.items()))
        print("check: matrices x 1 reproduce dwellings_1km of the 2025 features")
    return base


# =============================================================================================
# One scenario
# =============================================================================================
def present_multipliers(scenario: pd.Series, base: dict, verbose: bool = VERBOSE) -> tuple[np.ndarray, dict]:
    """Rule 2: the block multipliers of the scenario's present (existing_stock_weight).

    present_shift_to_west moves that share of the county's residents from the blocks outside zone_west_corridor to those
    inside (each side scaled proportionally), then present_shift_to_edge does the same for zone_edge, then everything
    is multiplied by population_2025_factor.

    Input:  scenario (one row of the scenario table), base (from build_base).
    Output: (multiplier per block (n), trace dict with the side factors).

    Example:
        >>> weight, trace = present_multipliers(table.iloc[0], base, verbose=False)
    """
    residents = base["residents_real"].copy()
    multiplier = np.ones(len(residents))
    trace = {}
    for parameter, zone in [("present_shift_to_west", "zone_west_corridor"), ("present_shift_to_edge", "zone_edge")]:
        inside = base["zone_masks"][zone]
        moved = float(scenario[parameter]) * residents.sum()
        factor_inside = (residents[inside].sum() + moved) / residents[inside].sum()
        factor_outside = (residents[~inside].sum() - moved) / residents[~inside].sum()
        step = np.where(inside, factor_inside, factor_outside)
        residents, multiplier = residents * step, multiplier * step
        trace[f"{parameter}: factor inside / outside"] = (round(factor_inside, 4), round(factor_outside, 4))
    multiplier = multiplier * float(scenario["population_2025_factor"])
    trace["population_2025_factor"] = float(scenario["population_2025_factor"])
    if verbose:
        print(f"rule 2 ({scenario['scenario_id']}): {trace}")
    return multiplier, trace


def county_totals(scenario: pd.Series, present_total: float, base: dict) -> dict[int, float]:
    """Rule 3: county residents at every stage year.

    Input:  scenario (one row), present_total (residents of the scenario's present), base (from build_base).
    Output: dict stage year -> residents, e.g. {2025: 298485, 2030: ..., 2045: ...}.

    Example:
        >>> county_totals(table.iloc[0], 298485.0, base)
    """
    if scenario["scenario_set"] == "real":
        series = base["official"].set_index("growth_series").loc[scenario["growth_series"]]
        return {year: float(series[f"population_{year}"]) * float(scenario["population_2025_factor"]) for year in STAGE_YEARS}
    growth, share = float(scenario["growth_20yr"]), float(scenario["growth_first_decade_share"])
    totals = {STAGE_YEARS[0]: present_total, STAGE_YEARS[2]: present_total * (1 + share * growth),
              STAGE_YEARS[4]: present_total * (1 + growth)}
    totals[STAGE_YEARS[1]] = np.sqrt(totals[STAGE_YEARS[0]] * totals[STAGE_YEARS[2]])
    totals[STAGE_YEARS[3]] = np.sqrt(totals[STAGE_YEARS[2]] * totals[STAGE_YEARS[4]])
    return dict(sorted(totals.items()))


def stage_features(base: dict, state_year: int, multiplier: np.ndarray, built: dict[int, np.ndarray],
                   undeveloped: np.ndarray) -> pd.DataFrame:
    """The learned surface's FEATURES of every block at the start of a stage (end of state_year): recorded dwellings x
    the block multiplier plus the synthetic dwellings built so far (at their block's centroid), recent new dwellings in
    the 8 calendar years before (recorded years and the overlapping share of each synthetic stage), the current
    undeveloped acres; distances and the 2025 city limits stay as they are.

    Input:  base (from build_base), state_year (2025, 2030, 2035 or 2040), multiplier (n), built (stage year -> synthetic
            dwellings per block), undeveloped (n acres).
    Output: DataFrame, n rows x FEATURES.

    Example:
        >>> stage_features(base, 2025, np.ones(n), {}, base["features_2025"]["undeveloped_acres"].to_numpy())
    """
    features = base["features_2025"][landing.FEATURES].copy()
    synthetic_total = sum(built.values()) if built else np.zeros(len(multiplier))
    synthetic_recent = sum(dwellings * stage_overlap(stage, state_year) for stage, dwellings in built.items()) if built \
        else np.zeros(len(multiplier))
    land = features["land_acres"].to_numpy()
    features["dwellings"] = base["existing_dwellings"] * multiplier + synthetic_total
    features["dwellings_per_acre"] = np.divide(features["dwellings"].to_numpy(), land, out=np.zeros_like(land), where=land > 0)
    real_recent = base["real_prior_block"].get(state_year)
    features["new_dwellings_prior_block"] = (real_recent * multiplier if real_recent is not None else 0) + synthetic_recent
    for radius in landing.NEIGHBOURHOOD_RADII_M:
        label = f"{radius // landing.METRES_PER_KM}km"
        nearby = base["centroid_matrices"][radius]
        features[f"dwellings_{label}"] = base["matrices"][("dwellings", radius)] @ multiplier + nearby @ synthetic_total
        recorded = base["matrices"].get((f"prior_{state_year}", radius))
        features[f"new_dwellings_prior_{label}"] = (recorded @ multiplier if recorded is not None else 0) + nearby @ synthetic_recent
    features["undeveloped_acres"] = undeveloped
    capped = np.maximum(land, undeveloped)
    features["undeveloped_share"] = np.divide(undeveloped, capped, out=np.zeros_like(land), where=capped > 0)
    return features


def water_fill(amount: float, weights: np.ndarray, caps: np.ndarray) -> tuple[np.ndarray, float]:
    """Give an amount to units in proportion to their weights without exceeding their caps; what a capped unit cannot
    take is redistributed over the others in proportion to their weights.

    Input:  amount (float), weights (n, >= 0), caps (n, >= 0).
    Output: (allocation (n), amount left over when every unit with weight is full).

    Example:
        >>> water_fill(10, np.array([1., 1., 2.]), np.array([1., 100., 100.]))     # ([1, 3, 6], 0)
    """
    allocation = np.zeros(len(weights))
    active = (weights > 0) & (caps > 0)
    remaining = float(amount)
    while remaining > ALLOCATION_TOLERANCE and active.any():
        proposal = allocation + remaining * np.where(active, weights, 0) / weights[active].sum()
        over = active & (proposal >= caps)
        if not over.any():
            allocation, remaining = proposal, 0.0
            break
        remaining -= float((caps[over] - allocation[over]).sum())
        allocation[over] = caps[over]
        active &= ~over
    return allocation, max(remaining, 0.0)


def allocate_increment(new_total: float, potential: np.ndarray, capacity: np.ndarray, landing_shares: dict[str, float],
                       zone_masks: dict[str, np.ndarray], scenario_id: str, stage_year: int) -> tuple[np.ndarray, dict, float]:
    """Rule 5 for one stage: the core, west-corridor and edge parts in that order, each in proportion to the potential of
    its zone's blocks within the remaining capacity, then the rest plus every overflow over all blocks. Raises an error
    when dwellings remain unplaced after the last part (residents are never placed without dwellings).

    Input:  new_total (dwellings), potential (n), capacity (n dwellings), landing_shares ({"core": 0.2, ...}), zone_masks
            ({"zone_core": bool n, ...}), scenario_id and stage_year (for the error message).
    Output: (dwellings per block (n), trace dict of each part's amount and overflow, unplaced dwellings (<= tolerance)).

    Example:
        >>> allocate_increment(10.0, np.ones(2), np.full(2, 100.0), {"core": 0, "west corridor": 0, "edge": 0},
        ...                    {"zone_core": np.ones(2, bool), "zone_west_corridor": np.ones(2, bool), "zone_edge": np.ones(2, bool)},
        ...                    "x", 2030)[0]                                    # [5, 5]
    """
    remaining = capacity.copy()
    dwellings, overflow, trace = np.zeros(len(potential)), 0.0, {}
    for part, (zone, _) in PARTS.items():
        part_amount = landing_shares[part] * new_total
        given, left = water_fill(part_amount, np.where(zone_masks[zone], potential, 0), remaining)
        dwellings += given
        remaining = remaining - given
        overflow += left
        trace[f"part {part}: dwellings / overflow"] = (round(part_amount), round(left))
    all_amount = (1 - sum(landing_shares.values())) * new_total + overflow
    given, left = water_fill(all_amount, potential, remaining)
    dwellings += given
    trace["part all: dwellings / left over"] = (round(all_amount), round(left))
    if left > UNPLACED_DWELLINGS_TOLERANCE:
        raise ValueError(f"scenario {scenario_id}, stage {stage_year}: {left:.6f} of {new_total:.6f} new dwellings could "
                         f"not be placed (every block with potential is at capacity)")
    return dwellings, trace, left


def run_self_checks() -> None:
    """Assert the allocation helpers behave as documented, including the error for unplaced dwellings; run_all calls it.

    Input:  none.  Output: none (raises AssertionError on a failure).

    Example:
        >>> run_self_checks()
    """
    assert np.allclose(water_fill(10, np.array([1., 1., 2.]), np.array([1., 100., 100.]))[0], [1, 3, 6])
    assert stage_overlap(2030, 2035) == 0.6 and prior_window_real_years(2035) is None
    masks = {zone: np.ones(2, dtype=bool) for zone in ZONE_COLUMNS}
    no_landing = {part: 0.0 for part in PARTS}
    placed, _, left = allocate_increment(10.0, np.ones(2), np.full(2, 100.0), no_landing, masks, "self check", 2030)
    assert np.allclose(placed, [5, 5]) and left == 0
    for capacity in [np.full(2, 10.0), np.zeros(2)]:          # 47.97 dwellings needed, 20 or 0 fit: must raise
        try:
            allocate_increment(DWELLINGS_PER_ADDED_RESIDENT * 100, np.ones(2), capacity, no_landing, masks, "self check", 2030)
        except ValueError as error:
            assert "self check, stage 2030" in str(error)
        else:
            raise AssertionError("unplaced dwellings did not raise")


def run_scenario(scenario: pd.Series, base: dict, use_capacity: bool = True, verbose: bool = VERBOSE) -> dict:
    """Rules 2 to 6 for one row of the scenario table (new dwellings = increment x DWELLINGS_PER_ADDED_RESIDENT; their
    residents go with them; capacity = land capacity + rebuilding allowance).

    Input:  scenario (one row of scenario_table.csv), base (from build_base), use_capacity (False only for the check
            that the shares equal the surface's shares).
    Output: dict with "table" (long DataFrame, one row per block and stage year: scenario_id, stage_year, census_block,
            census_tract, residents, residents_real_2025, residents_in_new_dwellings, existing_stock_weight,
            new_<kind>_<stage> for every kind and stage after 2025, zero until built), "summary" (one row per stage),
            "trace" (one dict per stage with the numbers of each rule), "checks" (dict), "potential_2025" (n), "seconds".

    Example:
        >>> result = run_scenario(table.set_index("scenario_id").loc["real_medium_ageing"].reset_index().iloc[0], base)
    """
    started = time.perf_counter()
    n = len(base["blocks"])
    multiplier, present_trace = present_multipliers(scenario, base, verbose=False)
    residents = base["residents_real"] * multiplier
    in_new = np.zeros(n)
    totals = county_totals(scenario, residents.sum(), base)
    undeveloped = base["features_2025"]["undeveloped_acres"].to_numpy(dtype=float).copy()
    built, built_kind = {}, {}
    snapshots = {STAGE_YEARS[0]: (residents.copy(), in_new.copy())}
    trace, summary_rows, potential_first = [{"stage_year": STAGE_YEARS[0], **present_trace, "county residents": residents.sum()}], [], None
    max_capacity_ratio, leftover_total, capped_blocks = 0.0, 0.0, {}
    for start, stage in zip(STAGE_YEARS[:-1], STAGE_YEARS[1:]):
        features = stage_features(base, start, multiplier, built, undeveloped)
        potential = np.clip(base["surface"].predict(features), 0, None)
        potential_first = potential if potential_first is None else potential_first
        change = totals[stage] - residents.sum()
        dwellings = np.zeros(n)
        stage_trace = {"stage_year": stage, "county target": totals[stage], "increment": change}
        if change > 0:
            new_total = DWELLINGS_PER_ADDED_RESIDENT * change
            land_capacity = undeveloped * base["capacity_density"]
            allowance = features["dwellings"].to_numpy() * base["rebuild_rate"] * STAGE_LENGTH_YEARS
            capacity = land_capacity + allowance if use_capacity else np.full(n, np.inf)
            remaining_capacity = capacity.copy()
            landing_shares = {part: float(scenario[parameter]) for part, (_, parameter) in PARTS.items()}
            dwellings, part_trace, left = allocate_increment(new_total, potential, remaining_capacity, landing_shares,
                                                             base["zone_masks"], scenario["scenario_id"], stage)
            stage_trace.update(part_trace)
            leftover_total += left
            arriving = change * landing.to_shares(dwellings)
            residents = residents + arriving
            in_new = in_new + arriving
            no_land = undeveloped <= 0
            on_land = np.minimum(dwellings, land_capacity)
            if use_capacity:
                ratio = np.divide(dwellings, capacity, out=np.zeros(n), where=capacity > 0)
                ratio[(capacity <= 0) & (dwellings > ALLOCATION_TOLERANCE)] = np.inf      # dwellings where nothing fits
                max_capacity_ratio = max(max_capacity_ratio, float(ratio.max()))
                capped_blocks[stage] = int((ratio >= 1 - CHECK_TOLERANCE).sum())
            undeveloped = np.clip(undeveloped - on_land / base["land_use_density"], 0, None)
            stage_trace.update({"residents in new dwellings": change, "new dwellings": dwellings.sum(),
                                "new dwellings using the rebuilding allowance": float((dwellings - on_land).sum()),
                                "blocks at capacity": capped_blocks.get(stage, 0),
                                "share in blocks with no undeveloped land": float(dwellings[no_land].sum() / dwellings.sum())})
        else:
            factor = totals[stage] / residents.sum()
            residents, in_new = residents * factor, in_new * factor
            stage_trace.update({"removal factor": factor, "new dwellings": 0.0})
        built[stage] = dwellings
        built_kind[stage] = dwellings[:, None] * base["kind_mix_by_block"]
        snapshots[stage] = (residents.copy(), in_new.copy())
        zone_shares = {f"share_{zone.removeprefix('zone_')}": float(dwellings[base["zone_masks"][zone]].sum() / dwellings.sum())
                       if dwellings.sum() > 0 else np.nan for zone in ZONE_COLUMNS}
        outside = ~np.any([base["zone_masks"][zone] for zone in ZONE_COLUMNS], axis=0)
        zone_shares["share_outside_all_zones"] = float(dwellings[outside].sum() / dwellings.sum()) if dwellings.sum() > 0 else np.nan
        zone_shares["share_no_undeveloped_land"] = stage_trace.get("share in blocks with no undeveloped land", np.nan)
        stage_trace.update(zone_shares)
        trace.append(stage_trace)
        summary_rows.append({"stage_year": stage, "residents": residents.sum(),
                             **{f"new_{kind}": built_kind[stage][:, index].sum() for index, kind in enumerate(KINDS)},
                             **zone_shares})
    table = scenario_long_table(scenario, base, multiplier, snapshots, built_kind)
    summary = pd.DataFrame([{"stage_year": STAGE_YEARS[0], "residents": snapshots[STAGE_YEARS[0]][0].sum(),
                             **{f"new_{kind}": 0.0 for kind in KINDS}}] + summary_rows)
    summary.insert(0, "scenario_id", scenario["scenario_id"])
    county = table.groupby("stage_year")["residents"].sum()
    checks = {"max relative total error": float(max(abs(county[year] - totals[year]) / totals[year] for year in STAGE_YEARS)),
              "min value": float(table.select_dtypes("number").min().min()),
              "max dwellings over capacity": max_capacity_ratio, "dwellings left unallocated": leftover_total,
              "blocks at capacity by stage": capped_blocks,
              "max new-dwelling residents over residents": float(np.divide(
                  table["residents_in_new_dwellings"], table["residents"], out=np.zeros(len(table)),
                  where=table["residents"].to_numpy() > 0).max())}
    seconds = time.perf_counter() - started
    if verbose:
        print(f"{scenario['scenario_id']}: {seconds:.2f} s; checks {checks}")
    return {"table": table, "summary": summary, "trace": trace, "checks": checks, "potential_2025": potential_first,
            "totals": totals, "seconds": seconds, "dwellings_by_stage": built}


def scenario_long_table(scenario: pd.Series, base: dict, multiplier: np.ndarray, snapshots: dict, built_kind: dict) -> pd.DataFrame:
    """The long table of one scenario: one row per block and stage year.

    Input:  scenario (one row), base (from build_base), multiplier (n), snapshots (stage year -> (residents,
            residents in new dwellings)), built_kind (stage year -> n x KINDS synthetic dwellings).
    Output: DataFrame, n x 5 rows, columns scenario_id, stage_year, census_block, census_tract, residents,
            residents_real_2025, residents_in_new_dwellings, existing_stock_weight, new_<kind>_<stage> (float32).

    Example:
        >>> scenario_long_table(scenario, base, multiplier, snapshots, built_kind).shape
    """
    blocks = base["blocks"]
    frames = []
    for year in STAGE_YEARS:
        frame = {"scenario_id": scenario["scenario_id"], "stage_year": np.int16(year),
                 "census_block": blocks["census_block"].to_numpy(), "census_tract": blocks["census_tract"].to_numpy(),
                 "residents": snapshots[year][0].astype(np.float32),
                 "residents_real_2025": base["residents_real"].astype(np.float32),
                 "residents_in_new_dwellings": snapshots[year][1].astype(np.float32),
                 "existing_stock_weight": multiplier.astype(np.float32)}
        for stage in STAGE_YEARS[1:]:
            for index, kind in enumerate(KINDS):
                frame[f"new_{kind}_{stage}"] = (built_kind[stage][:, index] if stage <= year else np.zeros(len(blocks))).astype(np.float32)
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True)


# =============================================================================================
# All scenarios, checks and outputs
# =============================================================================================
def run_all_scenarios(table: pd.DataFrame, base: dict, verbose: bool = VERBOSE) -> dict:
    """Run every row of the scenario table, stream the long tables into population_housing.parquet (one row group per
    scenario), then drop the blocks with no residents and no dwellings in any stage of any scenario.

    Input:  table (scenario_table.csv as a DataFrame), base (from build_base).
    Output: dict with "summary" (DataFrame, one row per scenario and stage), "checks" (DataFrame, one row per scenario),
            "kept_blocks" (int), "rows" (int), "file_megabytes" (float), "results" (results of the example scenarios).

    Example:
        >>> outputs = run_all_scenarios(table, base)
    """
    examples = example_scenarios(table)
    existing = base["existing_dwellings"] > 0
    ever = (base["residents_real"] > 0) | existing
    writer, summaries, checks, results = None, [], [], {}
    staging = POPULATION_HOUSING_PARQUET.with_suffix(".staging.parquet")
    for _, scenario in table.iterrows():
        result = run_scenario(scenario, base, verbose=False)
        ever |= sum(result["dwellings_by_stage"].values()) > 0
        arrow = pa.Table.from_pandas(result["table"], preserve_index=False)
        writer = writer or pq.ParquetWriter(staging, arrow.schema, compression="zstd")
        writer.write_table(arrow)
        summaries.append(result["summary"])
        checks.append({"scenario_id": scenario["scenario_id"], "scenario_set": scenario["scenario_set"],
                       **{key: value for key, value in result["checks"].items() if key != "blocks at capacity by stage"},
                       "blocks_at_capacity_max_stage": max(result["checks"]["blocks at capacity by stage"].values(), default=0),
                       "seconds": result["seconds"]})
        if scenario["scenario_id"] in examples.values():
            results[scenario["scenario_id"]] = result
    writer.close()
    kept = set(base["blocks"].loc[ever, "census_block"])
    source = pq.ParquetFile(staging)
    with pq.ParquetWriter(POPULATION_HOUSING_PARQUET, source.schema_arrow, compression="zstd") as final:
        for group in range(source.num_row_groups):
            part = source.read_row_group(group)
            final.write_table(part.filter(pc.is_in(part["census_block"], value_set=pa.array(sorted(kept)))))
    staging.unlink()
    rows = pq.ParquetFile(POPULATION_HOUSING_PARQUET).metadata.num_rows
    megabytes = POPULATION_HOUSING_PARQUET.stat().st_size / 1e6
    checks = pd.DataFrame(checks)
    if verbose:
        print(f"{len(table)} scenarios: kept {len(kept):,} of {len(base['blocks']):,} blocks; {rows:,} rows; "
              f"{megabytes:.1f} MB; run time per scenario {checks['seconds'].mean():.2f} s (max {checks['seconds'].max():.2f})")
    return {"summary": pd.concat(summaries, ignore_index=True), "checks": checks, "kept_blocks": len(kept), "rows": rows,
            "file_megabytes": megabytes, "results": results}


def example_scenarios(table: pd.DataFrame) -> dict[str, str]:
    """The three example scenarios (rule in EXAMPLE_SCENARIOS_RULE).

    Input:  table (scenario table).
    Output: dict {"real medium": id, "largest growth": id, "largest edge share": id}.

    Example:
        >>> example_scenarios(table)       # {'real medium': 'real_medium_ageing', ...}
    """
    training = table[table["scenario_set"] == "training"]
    return {"real medium": REAL_REFERENCE_SCENARIO,
            "largest growth": training.loc[training["growth_20yr"].idxmax(), "scenario_id"],
            "largest edge share": training.loc[training["landing_edge"].idxmax(), "scenario_id"]}


def surface_share_check(table: pd.DataFrame, base: dict) -> dict:
    """With all three landing parameters at 0 (the real rows) and capacity switched off, the first stage's new dwellings
    must follow the surface's shares exactly; with capacity on, the number of blocks at capacity shows where they differ.

    Input:  table (scenario table), base (from build_base).
    Output: dict with max_abs_share_difference_without_capacity, max_abs_share_difference_with_capacity,
            blocks_at_capacity_first_stage.

    Example:
        >>> surface_share_check(table, base)
    """
    scenario = table.set_index("scenario_id").loc[REAL_REFERENCE_SCENARIO].copy()
    scenario["scenario_id"] = REAL_REFERENCE_SCENARIO
    assert all(scenario[parameter] == 0 for _, parameter in PARTS.values())
    surface_shares = landing.to_shares(base["surface"].predict(stage_features(
        base, STAGE_YEARS[0], np.ones(len(base["blocks"])), {}, base["features_2025"]["undeveloped_acres"].to_numpy(dtype=float))))
    without = run_scenario(scenario, base, use_capacity=False, verbose=False)["dwellings_by_stage"][STAGE_YEARS[1]]
    with_capacity = run_scenario(scenario, base, verbose=False)
    first = with_capacity["dwellings_by_stage"][STAGE_YEARS[1]]
    return {"max_abs_share_difference_without_capacity": float(np.abs(landing.to_shares(without) - surface_shares).max()),
            "max_abs_share_difference_with_capacity": float(np.abs(landing.to_shares(first) - surface_shares).max()),
            "blocks_at_capacity_first_stage": with_capacity["checks"]["blocks at capacity by stage"].get(STAGE_YEARS[1], 0)}


def observed_zone_shares(base: dict) -> dict:
    """Zone shares of the dwellings built 2019-2025 (from the housing stock), for the comparison with real_medium.

    Input:  base (from build_base).
    Output: dict share_core, share_west_corridor, share_edge, share_outside_all_zones, share_no_undeveloped_land (blocks
            with no undeveloped land other than land built later at the end of 2018).

    Example:
        >>> observed_zone_shares(base)
    """
    built = base["stock"]["dating_year"].between(*landing.TEST_YEARS).fillna(False).to_numpy(dtype=bool)
    units = base["stock"].loc[built].groupby("census_block")["dwelling_units"].sum() \
        .reindex(base["blocks"]["census_block"]).fillna(0).to_numpy()
    shares = {f"share_{zone.removeprefix('zone_')}": float(units[base["zone_masks"][zone]].sum() / units.sum()) for zone in ZONE_COLUMNS}
    outside = ~np.any([base["zone_masks"][zone] for zone in ZONE_COLUMNS], axis=0)
    shares["share_outside_all_zones"] = float(units[outside].sum() / units.sum())
    no_land = landing.redevelopment_condition(base["blocks"], base["stock"],
                                              landing.period_start_year(landing.TEST_YEARS))["no_other_land"].to_numpy()
    shares["share_no_undeveloped_land"] = float(units[no_land].sum() / units.sum())
    return shares


def checks_table(outputs: dict, share_check: dict, observed: dict, base: dict, verbose: bool = VERBOSE) -> pd.DataFrame:
    """population_housing_checks.csv: one row per check (totals, negatives, capacity, unallocated residents, surface
    shares, real_medium zone shares by stage against 2019-2025, run time).

    Input:  outputs (from run_all_scenarios), share_check (from surface_share_check), observed (observed_zone_shares),
            base (from build_base, for the county-fallback counts).
    Output: DataFrame, columns check, scenario_id, stage_year, value, passed, note.

    Example:
        >>> checks_table(outputs, share_check, observed)
    """
    per = outputs["checks"]
    rows = [
        {"check": "county totals equal rule 3 (max relative error)", "value": per["max relative total error"].max(),
         "passed": bool(per["max relative total error"].max() < CHECK_TOLERANCE)},
        {"check": "nothing negative (min of every numeric column)", "value": per["min value"].min(),
         "passed": bool(per["min value"].min() >= -CHECK_TOLERANCE)},
        {"check": "capacity never exceeded (max dwellings over capacity)", "value": per["max dwellings over capacity"].max(),
         "passed": bool(per["max dwellings over capacity"].max() <= 1 + CHECK_TOLERANCE)},
        {"check": "dwellings left unallocated (sum over scenarios)", "value": per["dwellings left unallocated"].sum(),
         "passed": bool(per["dwellings left unallocated"].sum() < CHECK_TOLERANCE)},
        {"check": "residents in new dwellings never exceed residents", "value": per["max new-dwelling residents over residents"].max(),
         "passed": bool(per["max new-dwelling residents over residents"].max() <= 1 + CHECK_TOLERANCE)},
        {"check": "landing 0, no capacity: shares equal the surface's (max abs difference)", "scenario_id": REAL_REFERENCE_SCENARIO,
         "stage_year": STAGE_YEARS[1], "value": share_check["max_abs_share_difference_without_capacity"],
         "passed": bool(share_check["max_abs_share_difference_without_capacity"] < CHECK_TOLERANCE)},
        {"check": "landing 0, with capacity: max abs share difference", "scenario_id": REAL_REFERENCE_SCENARIO,
         "stage_year": STAGE_YEARS[1], "value": share_check["max_abs_share_difference_with_capacity"],
         "note": f"{share_check['blocks_at_capacity_first_stage']} blocks at capacity in the first stage"},
        {"check": "run time per scenario, mean (s)", "value": per["seconds"].mean()},
        {"check": "run time per scenario, max (s)", "value": per["seconds"].max()},
        {"check": "rows and file size (MB)", "value": outputs["file_megabytes"],
         "note": f"{outputs['rows']:,} rows, {outputs['kept_blocks']:,} blocks kept"}]
    densities, kinds, flags = base["densities"], base["kinds"], base["flags"]
    fallback_groups = densities.loc[densities["source"] == "county", "zone_group"].tolist()
    fallback_tracts = kinds.index[kinds["source"] == "county"]
    rows += [{"check": "blocks using the county density fallback", "value": int(flags["zone_group"].isin(fallback_groups).sum()),
              "note": f"zone groups {fallback_groups} (fewer than {MIN_DENSITY_BLOCKS} blocks that built)"},
             {"check": "tracts using the county kind mix", "value": len(fallback_tracts),
              "note": f"fewer than {KIND_MIN_UNITS} units built {KIND_MIX_YEARS[0]}-{KIND_MIX_YEARS[1]}"},
             {"check": "blocks in tracts using the county kind mix",
              "value": int(base["blocks"]["census_tract"].isin(fallback_tracts).sum())}]
    summary = outputs["summary"]
    reference = summary[(summary["scenario_id"] == REAL_REFERENCE_SCENARIO) & (summary["stage_year"] > STAGE_YEARS[0])]
    for _, stage in reference.iterrows():
        for key in observed:
            rows.append({"check": f"real_medium zone share: {key}", "scenario_id": REAL_REFERENCE_SCENARIO,
                         "stage_year": int(stage["stage_year"]), "value": stage[key],
                         "note": f"observed 2019-2025: {observed[key]:.3f}"})
    checks = pd.DataFrame(rows)
    if verbose:
        print(checks.round(4).to_string(), "\n")
    return checks


def write_population_outputs(outputs: dict, checks: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """Write the summary and checks CSV files and update landing_files.csv (the parquet is already written).

    Input:  outputs (from run_all_scenarios), checks (from checks_table).
    Output: the files table (DataFrame).

    Example:
        >>> write_population_outputs(outputs, checks)
    """
    outputs["summary"].to_csv(SUMMARY_CSV, index=False)
    checks.to_csv(CHECKS_CSV, index=False)
    landing.show_table(f"written {SUMMARY_CSV.name}", outputs["summary"], verbose)
    landing.show_table(f"written {CHECKS_CSV.name}", checks, verbose)
    columns = pq.ParquetFile(POPULATION_HOUSING_PARQUET).schema_arrow.names
    rows = [{"file": POPULATION_HOUSING_PARQUET.name, "rows": outputs["rows"], "columns": ", ".join(columns),
             "one_row_is": "one 2020 block at one stage year (2025-2045) in one scenario: residents, real 2025 residents, "
                           "residents in new dwellings, existing_stock_weight, new dwellings by kind and stage built "
                           "(blocks with no residents and no dwellings in any scenario dropped)"},
            {"file": SUMMARY_CSV.name, "rows": len(outputs["summary"]), "columns": ", ".join(outputs["summary"].columns),
             "one_row_is": "one scenario at one stage year: county residents, new dwellings by kind in the stage, zone shares"},
            {"file": CHECKS_CSV.name, "rows": len(checks), "columns": ", ".join(checks.columns),
             "one_row_is": "one check of the population-and-housing layer"}]
    return landing.update_files_table(rows, verbose)


def run_all(verbose: bool = VERBOSE) -> dict:
    """Build the static inputs, run every scenario, check and write.

    Input:  verbose (bool).
    Output: dict with base, table, outputs, checks.

    Example:
        >>> results = run_all(verbose=False)
    """
    run_self_checks()
    table = scenario_table.read_scenario_table(verbose)
    base = build_base(verbose)
    outputs = run_all_scenarios(table, base, verbose)
    checks = checks_table(outputs, surface_share_check(table, base), observed_zone_shares(base), base, verbose)
    write_population_outputs(outputs, checks, verbose)
    return {"base": base, "table": table, "outputs": outputs, "checks": checks}


if __name__ == "__main__":
    run_all()
