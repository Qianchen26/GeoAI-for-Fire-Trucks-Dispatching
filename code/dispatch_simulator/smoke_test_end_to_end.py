"""End-to-end smoke test of the reworked scenario generator with the planning model and the dispatch simulator
(work plan R2).

Run from the project root with: python code/dispatch_simulator/smoke_test_end_to_end.py
Three parts, printed and written to research_v3/data/scenarios_v4/validation/r2_smoke_test.csv (one row per number):
(1) No-Action (the current stations, no decision) on the 9 reference scenarios: M_F and D_F in 2025 and 2045, from the
    fast evaluator with the scenarios_v4 stage multipliers.
(2) 20,000 steps of MaskablePPO on scenarios drawn from the train split; the trained policy's total cost against
    No-Action on ref_high_west (cost = minus the episode return, the sum of the four stage costs).
(3) 30 days of sample_calls for ref_high_west 2045 replayed in the calibrated dispatch simulator (research_v3/code/
    simulator, run in its own process because its generator package is also called "scenarios"): arrival summary.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

import environment
import planning
import scenario_adapter
import scenarios
import train

REFERENCE_IDS = [f"ref_{series}_{pattern}" for series in ["low", "med", "high"] for pattern in ["trend", "core", "west"]]   # [SOURCE] S3
COMPARED = ("ref_high_west", "ref_low_trend")   # [SOURCE] work plan R2 (1): the two scenarios compared under No-Action
PPO_STEPS = 20_000                              # [SOURCE] work plan R2 (2)
PPO_ENVS = 8                                    # [SOURCE] plan_train.ENVS: environments per model
PPO_SEED = 2026120605                           # [DESIGN] seed of the model and of the training environments
PLAN_GAMMA = 1.0                                # [SOURCE] plan_train.PLAN_GAMMA: no discount over the four stages
DES_STATE = ("ref_high_west", 2045)             # [SOURCE] work plan R2 (3)
DES_DAYS = 30                                   # [SOURCE] work plan R2 (3)
DES_SEED = 1                                    # [DESIGN] seed of the sampled calls
RESEARCH_CODE = environment.PROJECT_ROOT / "research_v3" / "code"   # [DESIGN] the generator and the dispatch simulator
OUTPUT_CSV = environment.PROJECT_ROOT / "research_v3" / "data" / "scenarios_v4" / "validation" / "r2_smoke_test.csv"   # [DESIGN]
DES_SCRIPT = """
import json, sys
from scenarios import call_generator
from simulator import simulator_link
calls = call_generator.sample_calls(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
contract = calls.rename(columns={"lon": "longitude", "lat": "latitude"}).assign(scene_time_factor=1.0)
world, templates = simulator_link.load_calibrated(verbose=False)
scenario = simulator_link.build_synthetic_scenario(world, templates, contract, verbose=False)
outcomes = simulator_link.run_synthetic(world, scenario, verbose=False)["outcomes"]
summary = {"sampled_calls": len(calls), "replayed_calls": int(len(outcomes))}
for column in ["first_unit_min", "first_suppression_min"]:
    summary[column + "_arrived"] = int(outcomes[column].notna().sum())
    summary[column + "_median"] = float(outcomes[column].median())
    summary[column + "_p90"] = float(outcomes[column].quantile(0.9))
print(json.dumps(summary))
"""                                             # [DESIGN] scene_time_factor 1.0: the frozen scene duration (D12)


def no_action_references(inputs, evaluator):
    """Part 1: the current stations at 2025 and 2045 demand of every reference scenario.

    Input: inputs, evaluator (planning.prepare). Output: DataFrame, one row per scenario: M_F and D_F in 2025 and 2045
    and their changes (minutes).
    """
    start = planning.start_configuration(inputs)
    rows = []
    for scenario_id in REFERENCE_IDS:
        other, fire = scenario_adapter.stage_multipliers(scenario_id, inputs["tracts"]["tract"])
        now, later = evaluator.evaluate(start, other[0], fire[0]), evaluator.evaluate(start, other[-1], fire[-1])
        rows.append({"scenario_id": scenario_id, "M_F_2025": now["M_F"], "M_F_2045": later["M_F"], "D_F_2025": now["D_F"],
                     "D_F_2045": later["D_F"], "delta_M_F": later["M_F"] - now["M_F"], "delta_D_F": later["D_F"] - now["D_F"]})
    return pd.DataFrame(rows)


def ppo_against_no_action(inputs, evaluator, candidates):
    """Part 2: train MaskablePPO for PPO_STEPS on train scenarios (train.DESIGN_SETTINGS, no discount), then play
    ref_high_west with the deterministic policy and with No-Action.

    Input: inputs, evaluator, candidates (planning.prepare). Output: dict with steps, finite (parameters and episode
    returns), episodes, ppo_cost, no_action_cost.
    """
    torch.manual_seed(PPO_SEED)
    train_ids = scenario_adapter.scenario_rows("train", training=True)["scenario_id"]
    env = VecMonitor(DummyVecEnv([(lambda seed=PPO_SEED + i: ActionMasker(
        planning.PlanningEnv(inputs, evaluator, candidates, seed=seed, scenario_ids=train_ids), lambda e: e.action_masks()))
        for i in range(PPO_ENVS)]))
    model = train.build_model(env, train.DESIGN_SETTINGS, seed=PPO_SEED, gamma=PLAN_GAMMA)
    model.learn(total_timesteps=PPO_STEPS)
    returns = [episode["r"] for episode in model.ep_info_buffer]
    finite = all(bool(torch.isfinite(parameter).all()) for parameter in model.policy.parameters()) and bool(np.isfinite(returns).all())
    costs = {}
    for name, choose in [("ppo", lambda e, observation: int(model.predict(observation, action_masks=e.action_masks(), deterministic=True)[0])),
                         ("no_action", lambda e, observation: 0)]:
        play_env = planning.PlanningEnv(inputs, evaluator, candidates, seed=0, scenario_ids=[COMPARED[0]])
        observation, _ = play_env.reset(options={"scenario_id": COMPARED[0]})
        done, info = False, {}
        while not done:
            observation, _, done, _, info = play_env.step(choose(play_env, observation))
        costs[name] = -info["unshaped_return"]
    return {"steps": int(model.num_timesteps), "finite": finite, "episodes": len(returns), "ppo_cost": costs["ppo"],
            "no_action_cost": costs["no_action"]}


def des_bridge():
    """Part 3: sample DES_DAYS of ref_high_west 2045 and replay them in the dispatch simulator, in its own process.

    Input: none. Output: dict, the arrival summary printed by DES_SCRIPT (sampled and replayed calls, arrivals, median
    and 90th percentile minutes of the first unit and the first suppression unit).
    """
    environment_vars = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run([sys.executable, "-c", DES_SCRIPT, DES_STATE[0], str(DES_STATE[1]), str(DES_DAYS), str(DES_SEED)],
                          cwd=RESEARCH_CODE, env=environment_vars, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"dispatch replay failed:\n{done.stderr[-3000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def main():
    """Run the three parts, print every number and the three pass conditions, write OUTPUT_CSV. Output: bool (all pass)."""
    world = environment.build_world(verbose=False)
    inputs, evaluator, candidates = planning.prepare(world, scenarios.fit_generator(world, verbose=False))
    references = no_action_references(inputs, evaluator)
    print(references.round(4).to_string(index=False))
    high, low = (references.set_index("scenario_id").loc[name] for name in COMPARED)
    ppo = ppo_against_no_action(inputs, evaluator, candidates)
    print(f"PPO: {ppo}")
    des = des_bridge()
    print(f"DES: {des}")
    checks = {"(1) No-Action: ref_high_west M_F worsens more than ref_low_trend, delta D_F non-zero":
              bool(high["delta_M_F"] > low["delta_M_F"] and high["delta_D_F"] != 0),
              "(2) 20,000-step PPO: no NaN, total cost on ref_high_west below No-Action":
              bool(ppo["finite"] and ppo["steps"] >= PPO_STEPS and ppo["ppo_cost"] < ppo["no_action_cost"]),
              "(3) 30-day DES: replay without error, arrival summary": bool(des["replayed_calls"] > 0 and des["first_unit_min_arrived"] > 0)}
    rows = [{"part": 1, "name": f"{row.scenario_id} {column}", "value": getattr(row, column)} for row in references.itertuples()
            for column in ["M_F_2025", "M_F_2045", "D_F_2025", "D_F_2045", "delta_M_F", "delta_D_F"]]
    rows += [{"part": 2, "name": key, "value": float(value)} for key, value in ppo.items()]
    rows += [{"part": 3, "name": key, "value": float(value)} for key, value in des.items()]
    rows += [{"part": 0, "name": name, "value": float(passed)} for name, passed in checks.items()]
    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    return all(checks.values())


if __name__ == "__main__":
    passed = main()
    print(f"=== R2: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)
