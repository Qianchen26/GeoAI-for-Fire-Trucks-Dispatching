"""Unit test of the scenarios_v4 mode of the planning model (work plan R1).

Run from the project root with: python code/dispatch_simulator/test_scenario_adapter.py
Checks: (1) the fast evaluator returns finite M_F, D_F, M_O and busy probabilities on ref_med_trend 2025, and they equal
the original setting's (2025 is the shared present, every multiplier 1); (2) a planning episode on a scenario drawn
from the train split runs its 4 stages (8 decisions) without error and with finite rewards and observations.
"""
import numpy as np

import environment
import planning
import scenario_adapter
import scenarios

REFERENCE = "ref_med_trend"                  # [SOURCE] work plan R1: the scenario of check (1)
EPISODE_SEED = 1                             # [DESIGN] seed of the scenario draw and of the random masked actions


def test_scenarios_v4_mode():
    """Both R1 checks; prints the evaluated numbers. Input: none. Output: None (AssertionError on failure)."""
    world = environment.build_world(verbose=False)
    generator = scenarios.fit_generator(world, verbose=False)
    inputs, evaluator, candidates = planning.prepare(world, generator)
    start = planning.start_configuration(inputs)
    other, fire = scenario_adapter.stage_multipliers(REFERENCE, inputs["tracts"]["tract"])
    result = evaluator.evaluate(start, other[0], fire[0])
    values = np.array([result["M_F"], result["D_F"], result["M_O"], *result["busy"]])
    assert np.all(np.isfinite(values)), f"non-finite metrics: {values}"
    original = evaluator.evaluate(start, np.ones(evaluator.tracts))
    gaps = [abs(result[key] - original[key]) for key in ("M_F", "D_F", "M_O")] + [float(np.abs(result["busy"] - original["busy"]).max())]
    assert max(gaps) < 1e-12, f"2025 differs from the original setting: {gaps}"
    print(f"(1) {REFERENCE} 2025: M_F {result['M_F']:.4f} min, D_F {result['D_F']:.4f}, M_O {result['M_O']:.4f}, busy "
          f"{result['busy'].min():.3f}-{result['busy'].max():.3f} over {len(result['busy'])} vehicles; largest gap to the "
          f"original setting {max(gaps):.1e}")
    train = scenario_adapter.scenario_rows("train", training=True)["scenario_id"]
    env = planning.PlanningEnv(inputs, evaluator, candidates, seed=EPISODE_SEED, scenario_ids=train)
    observation, _ = env.reset(seed=EPISODE_SEED)
    rng = np.random.default_rng(EPISODE_SEED)
    done, steps, info = False, 0, {}
    while not done:
        observation, reward, done, _, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        steps += 1
        assert np.isfinite(reward) and np.all(np.isfinite(observation)), f"non-finite step {steps}"
    assert steps == 2 * len(planning.STAGE_YEARS) and len(info["history"]) == len(planning.STAGE_YEARS)
    print(f"(2) episode on {info['draw']}: {steps} decisions, return {info['unshaped_return']:.4f}; "
          + "; ".join(f"{row['year']} M_F {row['M_F']:.3f} D_F {row['D_F']:.3f}" for row in info["history"]))


if __name__ == "__main__":
    test_scenarios_v4_mode()
    print("R1 test: PASS")
