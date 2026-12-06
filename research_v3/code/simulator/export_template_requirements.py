"""Export, once, the exogenous part of every fiscal-year-2025 incident from the dispatch simulator's record and
calibration: which unit pools the incident's initial assignment asks for, and how long each recorded unit worked on
scene. The scenario generator reads both files as static inputs, so no scenario module imports the simulator, its
road-network travel model, its in-service roster or its cancellation rules.

Run from research_v3/code with: python -m simulator.export_template_requirements
Outputs in research_v3/data/scenarios_v4/:
  template_requirements.parquet  one row per required unit of the initial assignment of an incident
  template_onscene.parquet       one row per recorded unit that reached the scene, with its on-scene seconds
Ambulance pools and the classes off every response matrix (community health, unknown role) are left out, as the
synthetic scenarios leave them out.
"""
from __future__ import annotations

import pandas as pd

from simulator import environment
from simulator.environment import AMBULANCE_POOLS, DATA_DIR, OFF_MATRIX_CLASSES

# =============================================================================================
# Constants
# =============================================================================================
GENERATED_CALLS_CSV = DATA_DIR / "calibration" / "generated_calls.csv"   # [SOURCE] calibration: requested pools of the
                                             # incidents with a documented response rule (matrix slots, before any slot
                                             # is dropped for want of a unit in service or filled by a unit at the scene)
POOL_SEPARATOR = " + "                       # [SOURCE] separator of requested_pools in that table
REQUIREMENTS_PARQUET = DATA_DIR / "scenarios_v4" / "template_requirements.parquet"   # [DESIGN] static input
ONSCENE_PARQUET = DATA_DIR / "scenarios_v4" / "template_onscene.parquet"             # [DESIGN] static input
SOURCE_RULE = "response matrix (documented rule)"   # [DESIGN] requirement_source labels
SOURCE_RECORD = "recorded request"                  # [DESIGN]
VERBOSE = True                               # [DESIGN] print inputs and outputs


# =============================================================================================
# Steps
# =============================================================================================
def modelled_runs(dispatches: pd.DataFrame) -> pd.DataFrame:
    """The recorded runs of the pools the scenarios model: ambulance pools and off-matrix classes left out.

    Input:  dispatches (environment.load_unit_record: one row per recorded run with incident_id, unit_id, unit_class,
            request_pool, dispatched_at, enroute_at, arrived_at, departed_scene_at, cleared_at).
    Output: the kept rows (DataFrame).

    Example:
        >>> modelled_runs(dispatches)["request_pool"].value_counts().head()
    """
    left_out = dispatches["request_pool"].isin(AMBULANCE_POOLS) | dispatches["unit_class"].isin(OFF_MATRIX_CLASSES)
    return dispatches.loc[~left_out]


def template_requirements(dispatches: pd.DataFrame, generated_calls: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per required unit of every incident's initial assignment.

    An incident with a documented response rule takes the calibration's requested pools (the matrix slots as printed
    for its call type: a slot later dropped because no unit was in service, or filled by a unit already at the scene,
    keeps the pool the matrix asks for; ambulance slots are not in that list). Every other incident takes the recorded
    runs of the modelled pools in its initial assignment (environment.initial_assignment_mask: dispatched within 180 s
    of the incident's first dispatch, the calibration's rule). Units requested later in an incident (escalation, which
    follows the course of the incident) are not part of the initial assignment; their work on scene is in
    template_onscene.

    Input:  dispatches (environment.load_unit_record), generated_calls (calibration table: incident_id,
            requested_pools as "engine + aerial + chief").
    Output: DataFrame, one row per required unit, columns template_incident_id (str), slot (1, 2, ...), request_pool
            (str, e.g. "engine"), requirement_source (SOURCE_RULE or SOURCE_RECORD).

    Example:
        >>> template_requirements(dispatches, generated_calls, verbose=False).groupby("requirement_source").size()
    """
    rules = generated_calls[["incident_id", "requested_pools"]].assign(
        request_pool=lambda frame: frame["requested_pools"].str.split(POOL_SEPARATOR, regex=False)).explode("request_pool")
    rules = rules.assign(requirement_source=SOURCE_RULE)[["incident_id", "request_pool", "requirement_source"]]
    recorded = modelled_runs(dispatches.loc[environment.initial_assignment_mask(dispatches)])
    recorded = recorded.loc[~recorded["incident_id"].isin(rules["incident_id"])].sort_values(
        ["incident_id", "dispatched_at", "unit_id"], kind="stable")
    recorded = recorded.assign(requirement_source=SOURCE_RECORD)[["incident_id", "request_pool", "requirement_source"]]
    table = pd.concat([rules, recorded], ignore_index=True).rename(columns={"incident_id": "template_incident_id"})
    table["template_incident_id"] = table["template_incident_id"].astype(str)
    table.insert(1, "slot", table.groupby("template_incident_id").cumcount() + 1)
    if verbose:
        print(f"requirements: {len(table):,} required units of {table['template_incident_id'].nunique():,} incidents "
              f"({table.groupby('requirement_source')['template_incident_id'].nunique().to_dict()} incidents by source)")
        print(table["request_pool"].value_counts().to_string(), "\n")
    return table


def template_onscene(dispatches: pd.DataFrame, verbose: bool = VERBOSE) -> pd.DataFrame:
    """One row per recorded unit that reached the scene: how long it worked there.

    The arrival is the one the simulator uses (the recorded arrival, at least the en-route time); the end is the
    earlier of the recorded scene departure (when there is one at or after the arrival) and the cleared time: a unit
    that never left for a destination is free at the scene, and no unit works past its clearance (a run without a
    cleared time ends at its scene departure). The return drive and any hospital leg are not on-scene time: they depend
    on where units are based. Runs without an arrival (units released on the way) have no row.

    Input:  dispatches (environment.load_unit_record).
    Output: DataFrame, columns template_incident_id (str), unit_class (str), request_pool (str), on_scene_seconds
            (float, e.g. 709.0).

    Example:
        >>> template_onscene(dispatches, verbose=False)["on_scene_seconds"].median()
    """
    runs = modelled_runs(dispatches)
    arrival = runs["arrived_at"].where(runs["enroute_at"].isna() | runs["arrived_at"].isna(),
                                       runs[["arrived_at", "enroute_at"]].max(axis=1))
    departed = runs["departed_scene_at"].where(runs["departed_scene_at"] >= arrival)
    end = departed.where((departed <= runs["cleared_at"]) | runs["cleared_at"].isna(), runs["cleared_at"])
    seconds = (end - arrival).dt.total_seconds()
    keep = seconds.notna() & (seconds >= 0)
    table = pd.DataFrame({"template_incident_id": runs.loc[keep, "incident_id"].astype(str).to_numpy(),
                          "unit_class": runs.loc[keep, "unit_class"].astype(str).to_numpy(),
                          "request_pool": runs.loc[keep, "request_pool"].astype(str).to_numpy(),
                          "on_scene_seconds": seconds[keep].to_numpy(dtype=float)})
    if verbose:
        print(f"on scene: {len(table):,} of {len(runs):,} modelled runs reached the scene (end at scene departure for "
              f"{int((end == departed)[keep].sum()):,}); dropped without arrival or with negative time {int((~keep).sum()):,}")
        print(table.groupby("request_pool")["on_scene_seconds"].agg(["size", "median"]).round(0).to_string(), "\n")
    return table


def run_all(verbose: bool = VERBOSE) -> dict:
    """Read the simulator's record and the calibration's requested pools, build both tables and write them.

    Input:  verbose (bool).
    Output: dict with requirements and onscene (DataFrames, as written).

    Example:
        >>> tables = run_all(verbose=False)
    """
    dispatches, _ = environment.load_unit_record(verbose=False)
    generated_calls = pd.read_csv(GENERATED_CALLS_CSV)
    tables = {"requirements": template_requirements(dispatches, generated_calls, verbose),
              "onscene": template_onscene(dispatches, verbose)}
    REQUIREMENTS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    tables["requirements"].to_parquet(REQUIREMENTS_PARQUET, index=False)
    tables["onscene"].to_parquet(ONSCENE_PARQUET, index=False)
    if verbose:
        print(f"written {REQUIREMENTS_PARQUET.name} ({len(tables['requirements']):,} rows), {ONSCENE_PARQUET.name} "
              f"({len(tables['onscene']):,} rows)")
    return tables


if __name__ == "__main__":
    run_all()
