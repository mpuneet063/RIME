# RIME: Rotor Icing Modelling & Energy forecasting

**Physics-informed ice-accretion nowcasting on open cold-climate data.**
Small-data study on the IEA Wind Task 54 public icing event database (Université Laval, Eastern Canada).

> **Headline.** Across 8 held-out icing events, a one-parameter Makkonen ice-accretion
> model beats every data-driven model at every horizon. This includes gradient boosting,
> ridge regression, and physics + ML hybrids. **Even without the icing sensor's LWC
> (RH-based proxy), physics (4.5 mm RMSE at 1 h) beats ML that has the sensor (6.2 mm).**
> The single fitted coefficient implies a rime density of 483 ± 45 kg/m³. That is a
> physically plausible value, which no black-box model offers.

![RMSE by horizon](results/fig_rmse_by_horizon.png)

## Question

Most wind turbines in cold climates have no icing sensor, and labelled icing data is
scarce and proprietary. In that small-data regime:

1. Does a physics model of ice accretion (ISO 12494 / Makkonen 2000) beat data-driven ML?
2. Does adding ML on top of physics (as a feature, or as a residual corrector) help?
3. How much does a measured liquid water content (LWC) add over standard met data?

## Data

[IEA Wind T54 Public Icing Event Database](https://zenodo.org/records/14447171) (ODbL), the
`UniLaval_Eastern_Canada` dataset: 8 icing events in winter 2018–19 at 500–1000 m altitude.
It has 1-minute wind, temperature, RH, pressure and solar data, plus an Icetek MCMS giving
*effective* LWC and ice thickness (read from webcam images, daylight only).
In total, 9,687 minutes, 4,261 thickness observations and 1,008 interval samples.
The data is not redistributed here; see [`data/README.md`](data/README.md).

## Method

**Task.** Nowcast the change in ice thickness over the next *h* = 1, 2, 3 h from met data
over that window. This is equivalent to a perfect weather forecast. A second test is a
chained hourly **rollout** across each event's whole daylight window (6–12 h), feeding
predictions back in as the state.

**Physics** ([`rime/physics.py`](rime/physics.py)). Makkonen accretion on a cylinder,
`dM/dt = E·w·V·D`. This gives a radial growth rate `d(thk)/dt = E·w·V / (π·ρ_ice)`,
independent of diameter. Accretion only occurs at T ≤ 0 °C. Two density options:
- **constant ρ**: one fitted coefficient k = E/(π ρ), which gives an implied density;
- **Macklin (1962)** rime density from impact speed and temperature (MVD assumed 20 µm),
  with one fitted scale.

Without a sensor, LWC is replaced by an in-cloud proxy that rises linearly with RH above
a threshold. The threshold is chosen on the training events.

**Models** ([`rime/models.py`](rime/models.py)), each in two input tiers (met only; met + LWC):
persistence · physics · ridge regression · gradient boosting · gradient boosting + physics
prediction as a feature · hybrid (physics + shrunk gradient-boosting residual).

**Evaluation.** Leave-one-event-out (8 folds); every parameter, including the physics
coefficient and the RH threshold, is fitted on the other 7 events. Scores are RMSE per
held-out event, averaged with equal weight per event. Models are compared with a paired
Wilcoxon signed-rank test over the 8 events; with n = 8 the smallest possible p is 0.0078.

## Results

RMSE of ice-thickness change (mm), mean ± SD over 8 held-out events:

| Tier | Model | 1 h | 2 h | 3 h | Rollout |
|---|---|---|---|---|---|
| Met + LWC | **Physics, constant ρ** | **3.55 ± 4.16** | **5.87 ± 6.47** | **8.00 ± 8.51** | **9.38 ± 6.97** |
| | Physics, Macklin ρ | 3.70 ± 4.35 | 6.29 ± 7.10 | 8.70 ± 9.81 | 10.85 ± 8.47 |
| | Gradient boosting | 6.23 ± 4.90 | 9.32 ± 6.74 | 12.71 ± 9.84 | 21.11 ± 21.90 |
| | GB + physics feature | 6.32 ± 4.50 | 9.39 ± 7.54 | 12.98 ± 10.60 | 20.54 ± 17.88 |
| | Hybrid (physics + GB residual) | 6.58 ± 5.59 | 9.05 ± 8.29 | 12.42 ± 11.11 | 22.52 ± 28.21 |
| | Ridge | 6.89 ± 4.54 | 9.39 ± 6.92 | 12.02 ± 8.94 | 26.09 ± 10.97 |
| Met only | **Physics, RH proxy** | **4.54 ± 3.72** | **7.89 ± 5.52** | **10.82 ± 7.37** | **14.47 ± 8.33** |
| | Gradient boosting | 7.52 ± 4.16 | 10.69 ± 6.13 | 14.28 ± 8.78 | 28.26 ± 20.01 |
| | GB + physics feature | 7.56 ± 4.11 | 11.11 ± 6.11 | 13.93 ± 9.08 | 27.19 ± 19.22 |
| | Hybrid (physics + GB residual) | 7.59 ± 3.64 | 10.19 ± 6.49 | 12.90 ± 8.86 | 26.50 ± 16.81 |
| | Ridge | 6.70 ± 4.32 | 9.30 ± 6.34 | 11.86 ± 8.26 | 25.32 ± 13.67 |
| — | Persistence (no growth) | 5.79 ± 3.08 | 10.41 ± 4.17 | 14.59 ± 5.18 | 22.94 ± 9.09 |

Paired tests, physics vs gradient boosting ([`results/paired_tests.csv`](results/paired_tests.csv)):
- **Met + LWC, 1 h:** constant-ρ physics wins on 8/8 events (p = 0.0078) and Macklin physics on 7/8 (p = 0.016).
- **Met only, 1 h:** physics wins on 8/8 events (p = 0.0078).
- **3 h:** physics wins on 8/8 events (p = 0.0078) with LWC, and 6/8 (p = 0.039) without.

**Findings**
1. **Physics wins in the small-data regime.** With 7 training events, ML cannot learn the
   interaction `LWC × wind speed` that physics gets for free. At 1 h no ML model beats
   persistence. Physics cuts gradient-boosting error by 24–56 % depending on tier and horizon.
2. **Adding ML to physics did not help here.** The physics-feature and residual-hybrid
   models both land near plain gradient boosting. With 7 events, the ML component mostly
   adds variance. This is a sample-size result, not a general one, and is worth retesting
   with more events.
3. **The fitted physics is physically meaningful.** The constant-ρ coefficient implies a
   rime density of 483 ± 45 kg/m³ across folds (range 397–543). That is within the typical
   range for rime ice (roughly 200–900 kg/m³). Macklin density needs a scale of 1.66 ± 0.26: with
   MVD = 20 µm it over-predicts density, so it under-predicts growth.
4. **The value of the sensor.** Measured LWC cuts physics error by 19 % at 1 h and 25 % on
   rollouts. But physics without the sensor (4.5 mm) still beats every ML model with it (≥ 6.2 mm).
5. **Physics stays physical.** Gradient-boosting rollouts can predict negative ice
   thickness (event 3). Physics cannot.

![Rollouts](results/fig_rollouts_lwc.png)

## Limitations

- **Small data.** 8 events, one site, one winter; per-event errors vary widely (see the SDs).
- **Possible circularity in the LWC tier.** The MCMS derives *effective* LWC from ice
  accreting on its own sensing elements, so "physics + LWC" may partly reuse the target.
  The met-only tier avoids this, and physics still wins there.
- **Thickness is read by eye** from webcam images, so horizons start at 1 h.
- **Weather is observed during the window**, which amounts to a perfect forecast. Real
  forecast skill would also need NWP inputs (for example, ERA5 or operational LWC forecasts).
- **No ablation or shedding model.** Event 5 sheds about 35 mm of ice around 13:00, and every model misses it.
- This is ice on an instrument, not rotor icing or power loss yet.

## Next steps

1. **Turbine-scale icing.** Use Meteotest Germany (T54): its Combitech IceMonitor *is* the
   ISO 12494 reference cylinder, and the data includes turbine status, real vs expected
   power and blade sensors. Fit a grey-box power model
   `P = P_ref · (1 − δ(ice))`, monotone in ice mass, and infer LWC by inverting the accretion model.
2. **Ablation and shedding** (sublimation, melt, wind- and rotation-driven shedding).
3. **Forecasts.** Drive the model with ERA5 / NWP liquid water content for 1–24 h horizons.
4. **Decision value.** Run a cost-loss analysis of ice-protection activation driven by the
   probabilistic forecast.

## Run it

```bash
pip install -r requirements.txt
python scripts/run_canada.py --data data/raw/UniLaval_Eastern_Canada --out results
pytest -q
```
The full experiment runs in about 15 s on a laptop CPU.

## Layout

```
rime/io_unilaval.py   loader → tidy 1-minute frame
rime/physics.py       Makkonen accretion, Macklin density, LWC proxy
rime/dataset.py       interval samples; features use only (t0, t0+h]
rime/models.py        persistence, physics, ridge, GB, GB+physics, hybrid
rime/evaluate.py      leave-one-event-out, chained rollouts, Wilcoxon tests
rime/plots.py         figures
scripts/run_canada.py end-to-end run
tests/test_rime.py    physics sanity and leakage tests
results/              CSVs, figures, run log
deviations.md         changes from the original plan
```

## References

- Makkonen, L. (2000). Models for the growth of rime, glaze, icicles and wet snow on structures. *Phil. Trans. R. Soc. A* 358.
- ISO 12494:2017. Atmospheric icing of structures.
- Macklin, W. C. (1962). The density and structure of ice formed by accretion. *QJRMS* 88.
- Kallarappayi, A., Nixon, J. D., Bégin-Drolet, A., Godreau, C. (2026). Machine- and deep-learning models for wind turbine icing prediction across multiple horizons. *Cold Regions Sci. Technol.* doi:10.1016/j.coldregions.2026.104940
- Davis, N. et al. (2014). Forecast of icing events at a wind farm in Sweden. *J. Appl. Meteor. Climatol.*
- IEA Wind TCP Task 54 public icing event database, Zenodo 14447171 (ODbL).
