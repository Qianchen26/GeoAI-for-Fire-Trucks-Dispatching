"""Small fixed-origin test of building-fire counts and spatial shares, with native TreeSHAP.

Run this file with Python, pandas, GeoPandas, PyArrow and xgboost==3.1.2.
Years 2012–2013 seed the fire history. Train on 2014–2018, then use the end-2018
information for all seven test years. Housing is reconstructed from the 2026 roll.
"""
import numpy as np
import pandas as pd
import xgboost as xgb

import fire_rates as fire


def features(stock, counts, as_of):
    # Only buildings with a known construction date at or before the forecast origin.
    buildings = stock.loc[stock.known_year_built.le(as_of).fillna(False)].copy()
    homes = buildings.dwelling_units.fillna(0).where(buildings.rate_group.isin(fire.DWELLING_RATE_GROUPS), 0)
    buildings["homes"] = homes
    buildings["older_homes"] = homes.where(buildings.known_year_built <= 1980, 0)
    buildings["multifamily_homes"] = homes.where(buildings.rate_group.eq("multi_family"), 0)
    buildings["nonresidential_parcels"] = buildings.rate_group.eq(fire.NON_RESIDENTIAL_GROUP).astype(int)
    totals = buildings.groupby("census_tract")[["homes", "older_homes", "multifamily_homes", "nonresidential_parcels"]].sum()
    totals = totals.reindex(counts.index, fill_value=0)
    for field in ["older_homes", "multifamily_homes"]:
        totals[field + "_share"] = totals.pop(field).div(totals.homes.replace(0, np.nan)).fillna(0)
    totals["past_fires_per_year"] = counts.loc[:, :as_of].mean(axis=1)
    return totals.astype(float)


def main():
    stock = fire.read_housing_stock(verbose=False)
    located = fire.read_fires(stock, verbose=False)
    located = located.loc[located.fire_class.eq("building fire")]
    tracts = pd.Index(sorted(fire.read_tracts(verbose=False).census_tract), name="census_tract")
    counts = pd.crosstab(located.census_tract, located.incident_year).reindex(index=tracts, columns=fire.ALL_YEARS, fill_value=0)
    assert counts.to_numpy().sum() == len(located)
    all_fires = pd.read_parquet(fire.BUILDING_FIRES_PARQUET, columns=["fire_class", "exposure_number", "incident_year"])
    all_counts = all_fires.loc[all_fires.fire_class.eq("building fire") & all_fires.exposure_number.eq(0)].groupby("incident_year").size()
    fit_years = fire.FIT_YEARS[2:]
    first_test = min(fire.TEST_YEARS)
    inputs = pd.concat([features(stock, counts, year - 1) for year in fit_years])
    labels = np.concatenate([counts[year].to_numpy() for year in fit_years])
    train = xgb.DMatrix(inputs, label=labels)
    model = xgb.train({"objective": "count:poisson", "eta": 0.05, "max_depth": 2,
                       "min_child_weight": 10, "lambda": 5, "seed": 1, "nthread": 1}, train, num_boost_round=60)
    test_inputs = features(stock, counts, first_test - 1)
    test = xgb.DMatrix(test_inputs)
    annual = pd.DataFrame({"historical": test_inputs["past_fires_per_year"],
                           "xgboost": model.predict(test).astype(float)}, index=tracts)
    observed = counts[fire.TEST_YEARS].sum(axis=1)
    previous = pd.read_parquet(fire.OUTPUT_DIR / "fire_tract_predictions.parquet")
    reference = previous.loc[(previous.outcome_definition == "building fires") &
                             (previous.method == "full model, construction era")].set_index("census_tract").loc[tracts]
    np.testing.assert_array_equal(observed, reference.observed)
    match_rate = counts[fire.FIT_YEARS].to_numpy().sum() / all_counts[fire.FIT_YEARS].sum()
    print(f"XGBoost {xgb.__version__}; {len(tracts)} tracts; {len(inputs)} training tract-years, {len(tracts)*len(fire.TEST_YEARS)} test tract-years.")
    print(f"Train labels: {labels.sum()} mapped building fires. Annual means frozen at end of 2018; no tuning.")
    print("The 58 forecasts repeat in each test year. Inputs use the 2026 parcel roll filtered by construction year.")
    print("Counts reflect reporting to NFIRS. Department reporting months were not adjusted in the pilot.")
    print(f"2012–18: {counts[fire.FIT_YEARS].to_numpy().sum()}/{all_counts[fire.FIT_YEARS].sum()} mapped; "
          f"2019–25: {observed.sum()}/{all_counts[fire.TEST_YEARS].sum()} mapped.")
    print("County totals: estimated recorded fires = predicted mapped count / pre-2019 mapped fraction.")
    county = pd.DataFrame({"recorded": all_counts.loc[fire.TEST_YEARS], "mapped": counts[fire.TEST_YEARS].sum()})
    for name in annual:
        county[name] = annual[name].sum() / match_rate
    print(county.round(2).to_string())
    for name in annual:
        print(f"{name}: county 7-year total {county[name].sum():.2f}; county annual MAE "
              f"{(county[name]-county.recorded).abs().mean():.2f}; 7-year mapped total {len(fire.TEST_YEARS)*annual[name].sum():.2f}")
    print("Spatial metrics conditional on located fires; normalize to shares only for scoring.")
    print("Current-era reference uses reconstructed test-period housing and reporting coverage; its inputs differ from the pilot.")
    for name, predicted in [*annual.items(), ("current_era_reference", reference.predicted)]:
        normalized = predicted / predicted.sum() * observed.sum()
        print(f"{name}: allocation_error {fire.allocation_error(predicted, observed):.5f}; "
              f"7-year conditional MAE per tract {fire.mean_absolute_error(normalized, observed):.4f}")
    # The fixed-origin baseline matches the original test definition.
    persistence = previous.loc[(previous.outcome_definition == "building fires") &
                               (previous.method == "persistence")].set_index("census_tract").loc[tracts]
    np.testing.assert_allclose(annual.historical / annual.historical.sum(), persistence.predicted / persistence.predicted.sum())
    shap = model.predict(test, pred_contribs=True, approx_contribs=False)
    np.testing.assert_allclose(np.exp(shap.sum(axis=1)), annual.xgboost, rtol=2e-5)
    print("Average |SHAP| across test tracts (log expected mapped count):")
    print(pd.Series(abs(shap[:, :-1]).mean(axis=0), index=test_inputs.columns).sort_values(ascending=False).round(4).to_string())
    tract = test_inputs.homes.idxmax()  # Pick the example by a pre-2019 feature, not by its prediction error.
    i = test_inputs.index.get_loc(tract)
    print(f"Largest known housing stock, tract {tract}: exp(base)={np.exp(shap[i,-1]):.3f}, "
          f"predicted mapped fires/year={annual.xgboost.loc[tract]:.3f}, held-out mapped fires/year={observed.loc[tract]/len(fire.TEST_YEARS):.3f}")
    print(pd.DataFrame({"input": test_inputs.loc[tract], "SHAP_log": shap[i,:-1],
                        "multiplier": np.exp(shap[i,:-1])}).round(4).to_string())


if __name__ == "__main__":
    main()
