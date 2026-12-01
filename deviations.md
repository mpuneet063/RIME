# Deviations from the original plan

| Plan | What was done | Why |
|---|---|---|
| Three T54 sites + Hill of Towie | Université Laval (Canada) only | Nergica's public zip has metadata only, with no time series. Meteotest (Germany) is deferred to the next phase for time. Hill of Towie (>1 GB) is deferred |
| Icing detection/forecast at 1, 6, 24 h | Ice-thickness-change nowcast at 1, 2, 3 h + full-window rollout | Events are daylight windows of 6–12 h, and thickness comes from hourly webcam reads |
| ERA5 forecast inputs | Observed met over the window (perfect-forecast nowcast) | ERA5 is not reachable from the build environment; NWP-driven forecasts are next |
| Grey-box power model, decision layer | Not yet | The Canadian dataset has no turbine data |
| ML features included current thickness | Removed `thk0` from ML inputs | In leave-one-event-out tests it let ML memorise each event's level (1 h RMSE 9.4 → 6.2 mm without it). Physics says radial growth does not depend on thickness, so dropping it makes the baseline fairer |
| — | Added ridge regression | A second, simpler data-driven baseline |
