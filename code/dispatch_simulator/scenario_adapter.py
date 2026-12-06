"""Thin adapter from the scenario generator's Output A (research_v3/data/scenarios_v4) to the planning model.

Reads the scenario table and, for one scenario and stage year, the expected demand the planning evaluator needs. It
never generates anything: the tables are written by research_v3/code/scenarios (scenario_table, population_housing,
call_generator).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# =============================================================================================
# Constants
# =============================================================================================
SCENARIOS_V4 = Path(__file__).resolve().parents[2] / "research_v3" / "data" / "scenarios_v4"   # [DESIGN] Output A folder
SCENARIO_PARAMS = SCENARIOS_V4 / "scenario_params.parquet"      # [SOURCE] scenario_table.py: one row per scenario
DEMAND_RATES = SCENARIOS_V4 / "demand_rates.parquet"            # [SOURCE] call_generator.py: expected calls by tract and class
TRAINING_SPLIT = "train"                                        # [SOURCE] work plan S1 / S4: the only split RL trains on
STAGE_YEARS = (2025, 2030, 2035, 2040, 2045)                    # [SOURCE] the generator's stage years (planning: 2025 + its STAGE_YEARS)
FIRE_CLASSES = ["structure_fire", "other_fire"]                 # [DESIGN] the planning study's fire calls (outside, structure,
                                                                # vehicle and brush fires) fall in these two classes
OTHER_CLASSES = ["ems_other"]                                   # [DESIGN] the planning study's other calls: mostly this class


# =============================================================================================
# Scenario table
# =============================================================================================
def scenario_rows(split: str, training: bool = False) -> pd.DataFrame:
    """Rows of one split of the scenario table.

    The RL training loader is training=True: it reads split "train" only and refuses every other split (val selects
    models, reference and stress are for evaluation only; work plan S1-S4).
    Input:  split ("train", "val", "reference" or "stress"), training (bool).
    Output: DataFrame, the split's rows (scenario_id, split, seed, the parameters), e.g. 500 rows for "train".

    Example:
        >>> scenario_rows("train", training=True).shape        # (500, 18)
        >>> scenario_rows("stress", training=True)             # ValueError
    """
    if training and split != TRAINING_SPLIT:
        raise ValueError(f"split '{split}' cannot be read for training (only '{TRAINING_SPLIT}')")
    table = pd.read_parquet(SCENARIO_PARAMS)
    rows = table[table["split"] == split].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"no rows of split '{split}' in {SCENARIO_PARAMS.name}")
    return rows


# =============================================================================================
# Demand
# =============================================================================================
def multipliers_from_rates(rates: pd.DataFrame, tract_ids) -> tuple[np.ndarray, np.ndarray]:
    """Tract multipliers from demand_rates rows of one scenario: each stage year's value over the first stage's (2025),
    for the other calls (ems_other: calls) and the fire calls (structure_fire + other_fire: calls for the rates and
    on-scene unit-hours for the loads, which differ when the mix of the two classes changes).

    Input:  rates (demand_rates rows of one scenario: stage_year, census_tract, call_class, expected_annual_calls,
            expected_onscene_unit_hours; the first stage year 2025), tract_ids (sequence of 11-digit tract GEOIDs, the
            evaluator's tract rows).
    Output: (other, fire): other of shape (stages, n) and fire of shape (stages, 2, n) (row 0 calls, row 1 unit-hours);
            every stage-2025 entry is 1; 1 where a tract has no 2025 value (outside_county_blocks is not a tract of the
            evaluator and is left out).
    """
    rates = rates.astype({"census_tract": str, "call_class": str})
    stages = sorted(rates["stage_year"].unique())
    if stages[0] != STAGE_YEARS[0]:
        raise ValueError(f"the first stage year must be {STAGE_YEARS[0]}, not {stages[0]}")
    tract_ids = [str(tract) for tract in tract_ids]

    def ratio(classes: list[str], column: str) -> np.ndarray:
        values = rates[rates["call_class"].isin(classes)].pivot_table(index="stage_year", columns="census_tract",
                                                                      values=column, aggfunc="sum")
        values = values.reindex(index=stages, columns=tract_ids, fill_value=0.0).fillna(0.0).to_numpy()
        base = values[0]
        return np.where(base > 0, values / np.where(base > 0, base, 1.0), 1.0)

    other = ratio(OTHER_CLASSES, "expected_annual_calls")
    fire = np.stack([ratio(FIRE_CLASSES, "expected_annual_calls"), ratio(FIRE_CLASSES, "expected_onscene_unit_hours")], axis=1)
    return other, fire


def stage_multipliers(scenario_id: str, tract_ids) -> tuple[np.ndarray, np.ndarray]:
    """Tract multipliers of one scenario for the planning evaluator, read from demand_rates.parquet (the same 2025 state
    in every scenario, so row 0 is all ones).

    Input:  scenario_id (e.g. "ref_med_trend"), tract_ids (the evaluator's tract GEOIDs).
    Output: (other, fire) for 2025-2045: other (5, n), fire (5, 2, n) (multipliers_from_rates).

    Example:
        >>> other, fire = stage_multipliers("ref_high_west", tracts["tract"]); fire[-1, 0].max()
    """
    rates = pd.read_parquet(DEMAND_RATES, filters=[("scenario_id", "=", scenario_id)])
    if sorted(rates["stage_year"].unique()) != list(STAGE_YEARS):
        raise ValueError(f"scenario '{scenario_id}': demand rates lack stage years {STAGE_YEARS}")
    return multipliers_from_rates(rates, tract_ids)
