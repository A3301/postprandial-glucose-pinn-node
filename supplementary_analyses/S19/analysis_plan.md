# Analysis protocol for the ODE output correction (Online Resource 1, Section S19)

English translation of the protocol recorded with this analysis. It was written before the new candidate was run; the earlier S18 results were known. The new comparisons are retrospective development and external evaluation.

CGMacros is evaluated in five person-level outer folds. For BIG IDEAs, tuning and training use only CGMacros Dexcom inputs. For ShanghaiT2DM, the sensor-matched CGMacros Libre arm is used, and the target is defined relative to the native Libre reading. The ShanghaiT2DM arm keeps the retrospective single-meal selection condition of S18. The Dexcom arms are not selected on meal information after the forecast origin. Every comparison uses the same observable targets and the same persons. No insulin or medication input is used.

All new learning candidates use the same 37 CGM values, four past meals (time and macronutrients), meal-presence masks and the age of the last sensor reading. The ODE core is the two-compartment meal absorption and glucose dynamics of the original model. The absorption rate and the glucose-appearance scale are chosen from a fixed 3 × 3 multiplier grid using training persons only. The remaining physiological parameters are the defaults of the earlier code. The output correction is learned in each inner training block from the forecasts for persons who were not part of the ODE fit.

The primary candidate is a small network that adds to the ODE output a bounded cubic Bernstein correction starting at zero. Control points are bounded to ±100 mg/dL. Training combines the forecast error with penalties on correction magnitude and curvature. The direct neural-network control uses the same capacity, loss, inputs and tuning range, with the last CGM value as its anchor. Further controls are the plain ODE, the ODE correction network without the curvature penalty, an equal-input tuned CatBoost, carrying the last measurement forward, and a convex ODE–CatBoost blend. The blend weight is chosen on inner-validation persons only.

The primary metric is the 60-min pooled RMSE. The 95 % interval from a paired person bootstrap, the equal-person-weighted RMSE and the MAE are reported. 30, 90 and 120 min are secondary. ShanghaiT2DM treatment groups are descriptive. The joint criterion is met in a cohort if the output correction gives a confidence interval below zero against both CatBoost and the equal-capacity direct network. The existing S18 hybrid has different additional inputs; its earlier forecast is given only as a contextual comparison after the target and window order have been verified.

The model is described as a modified ODE-based method. Any claim of better forecasts states the competitor, cohort and horizon to which it applies.

## Additional sensitivity analysis in the reporting of results

After the first run, the ShanghaiT2DM results were also reported, with the same frozen model forecasts, on the macro-complete meals used in S18 and in the treatment subgroups. This additional analysis was defined after the results had been observed; the main pooled result and the model selection did not change. The `meal_events` routine codes missing macronutrient amounts as zero, and the macro-complete subsets help to assess the sensitivity to this choice. Uncertainty about missing past meal events remains.
