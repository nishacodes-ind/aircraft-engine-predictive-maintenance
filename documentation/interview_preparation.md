# Interview preparation

## 30-second introduction

I built an educational predictive-maintenance system around NASA's simulated C-MAPSS turbofan data. It reads cycle-level sensor and operating-setting records, creates trailing-window signal features, compares Linear Regression with Random Forest using an engine-wise validation split, and predicts remaining useful life for held-out engines. A Streamlit dashboard lets me inspect sensor trends, filters, FFTs, predictions, and exploratory anomaly flags. It demonstrates ECE signal processing and instrumentation data analysis, but is not certified for aircraft maintenance.

## 1-minute explanation

C-MAPSS provides run-to-failure training trajectories and truncated test trajectories with official remaining useful life labels. I first validate the 26-column schema and calculate training RUL as the last training cycle minus the current cycle. For each row, I summarize the current and previous 19 cycles using sensor mean, standard deviation and slope. I split validation by engine so cycles from the same engine cannot appear in both training and validation. I compare a scaled Linear Regression baseline with Random Forest using MAE and RMSE, fit the final model, then evaluate terminal predictions against NASA's actual test RUL file. I also implemented moving-average, Butterworth and Savitzky-Golay filters plus a cycle-trend FFT. The dashboard reads saved artifacts and does not retrain when opened.

## 2-minute explanation

This project connects ECE measurements and signal processing with machine learning. The dataset has engine ID, cycle, three operating settings and 21 numbered channels. Since the distributed files do not document each numbered channel's physical transducer mapping, I avoid assigning unsupported component names or units. I create RUL labels from complete training runs; for test runs I use NASA's terminal RUL and add the number of cycles remaining until the last observed row. Feature extraction is causal: every prediction row sees only its engine's present and prior sensor samples. An engine-group split avoids an overly optimistic row-random validation split. I benchmark Linear Regression against Random Forest and report MAE and RMSE, then refit Random Forest on all training engines and evaluate once on the official test set. The dashboard presents trends, filters, FFT, per-engine RUL, configurable educational status bands, and Isolation Forest outlier flags. The FFT is only a spectrum of equally spaced operating-cycle trends, not raw acoustic or vibration frequency. Thresholds are project-defined and not aircraft maintenance limits. My contribution was the complete data, DSP, ML, evaluation and dashboard implementation, with reproducible Windows instructions and transparent limitations.

## Architecture explanation

Raw NASA text files -> schema checks/RUL labels -> engine-local rolling features -> engine-wise validation -> baseline/model comparison -> saved model and metrics -> terminal test predictions -> dashboard. DSP functions are independently reusable. Isolation Forest flags unusual feature vectors and does not classify known failure modes.

## Why this is ECE / why this project / contribution

- **ECE relevance:** sensor measurement channels, operating conditions, sampled discrete-time signals, smoothing, filters, FFT, statistical feature extraction, and instrumentation-data quality.
- **Why chosen:** it combines aircraft systems context with signal processing and practical machine learning using an accessible benchmark rather than unavailable hardware.
- **Contribution:** implemented preprocessing and RUL labeling, causal per-engine features, DSP methods, an engine-wise evaluation pipeline, model persistence, a Streamlit monitor, documentation and interview materials. Replace this contribution statement with your exact work if working in a team.

## 55 interview questions with simple answers

1. **What is a turbofan?** A gas-turbine engine that produces thrust using a core flow and a bypass flow around the core.
2. **What does the turbine do?** It extracts energy from hot gas to drive compressor stages and, in a turbofan, the fan through shafts.
3. **What is engine health monitoring?** Tracking measured behavior over time to identify changes that may need investigation.
4. **What is predictive maintenance?** Using condition data to estimate when maintenance may be needed, subject to validated operational procedures.
5. **What is C-MAPSS?** NASA's Commercial Modular Aero-Propulsion System Simulation dataset, containing simulated engine degradation trajectories.
6. **Is this real flight data?** No. These are simulation-generated benchmark measurements.
7. **What are FD001 through FD004?** Four benchmark subsets with different operating-condition and fault-mode complexity.
8. **What is one row?** One engine's measurements at one operating cycle.
9. **What are the 26 columns?** Two identifiers, three settings and 21 numbered sensor channels.
10. **Can you name sensor_2's physical component?** Not from the distributed column alone; I keep the numbered channel label unless an authoritative mapping is provided.
11. **What is RUL?** Remaining useful life, represented here as cycles until the dataset's simulated end-of-run point.
12. **How is training RUL calculated?** Per engine, final observed training cycle minus each row's cycle.
13. **How is test RUL obtained?** NASA gives a terminal RUL per truncated test engine; earlier test rows add the gap to that engine's last recorded cycle.
14. **Why not randomly split rows?** Rows from the same engine are correlated; random rows leak engine-specific trajectory patterns across sets.
15. **How does group splitting help?** It assigns whole engines to either training or validation.
16. **What is a feature?** A numeric summary derived from input measurements for a model.
17. **Why trailing-window features?** They represent recent trend and variability while using no future samples.
18. **What is the moving average?** The average of a local group of samples, often used to smooth short-term variation.
19. **What does a wider moving-average window do?** Smooths more but can blur changes and adds lag in a causal implementation.
20. **What is a Butterworth filter?** A filter designed for a maximally flat passband magnitude response.
21. **What is cutoff frequency?** The selected boundary between passband and attenuated frequency content, under the chosen sampling convention.
22. **Why zero-phase filtering?** Forward-backward filtering cancels phase shift offline, but uses future samples and is not directly causal for live monitoring.
23. **What is Savitzky-Golay filtering?** Local polynomial fitting that smooths data while preserving some shape features.
24. **What is FFT?** An efficient algorithm for computing the discrete Fourier transform.
25. **What is the time domain?** A signal represented by sample value versus time or sample index.
26. **What is the frequency domain?** A representation showing how signal energy or amplitude varies with frequency bins.
27. **What is the sampling theorem?** A band-limited signal needs sampling above twice its highest frequency to avoid aliasing under ideal assumptions.
28. **What is Nyquist frequency?** Half the sampling rate.
29. **What does the FFT frequency axis mean here?** Cycles per operating cycle under the uniform-index assumption, not Hz or vibration frequency.
30. **What are mean and standard deviation features?** Window average and spread of the channel values.
31. **What is slope feature?** A fitted line's change per sample within the trailing window.
32. **Why include operating settings?** They record operating-condition inputs that can influence measurements.
33. **What is Linear Regression?** A model estimating a target as a weighted linear combination of features.
34. **Why use it?** It is a simple, interpretable baseline.
35. **What is Random Forest?** An ensemble averaging predictions from many decision trees trained with randomness.
36. **Why might RF help?** It can model nonlinear relationships and interactions without manual transformations.
37. **What is MAE?** Mean absolute prediction error, in the target's units (cycles here).
38. **What is RMSE?** Square root of mean squared error; it penalizes larger errors more strongly than MAE.
39. **Why report both?** They communicate typical absolute error and greater sensitivity to large errors.
40. **What is overfitting?** Learning training-specific patterns that do not generalize to unseen engines.
41. **How do you reduce leakage?** Group engines in validation and calculate each row's features using only its own past/current values.
42. **Why clamp negative predicted RUL to zero?** Negative remaining cycles are not meaningful for this display; it is a simple output constraint.
43. **What is feature importance?** A model-specific summary of how features contribute to tree splits; it is not causal proof.
44. **What is Isolation Forest?** An unsupervised method that isolates unusual observations through random partitioning.
45. **Does an anomaly mean a fault?** No. It means the feature vector looks unusual under the fitted detector.
46. **What does contamination mean?** The assumed approximate fraction of training points treated as outliers.
47. **Why use Streamlit?** It quickly creates an interactive Python dashboard for data and model outputs.
48. **Does the dashboard retrain?** No, it loads model and processed files generated by the pipeline.
49. **What are health thresholds?** User-configurable educational labels; they are not certified maintenance limits.
50. **What are key limitations?** Simulated data, undocumented sensor mapping, subset-specific behavior, simplified features, and no certification or real-time validation.
51. **What would you improve?** Validate across subsets, use domain-reviewed sensor metadata, assess uncertainty and calibration, and evaluate cost-sensitive maintenance metrics.
52. **What is data leakage?** Information from outside the permitted training inputs influencing model fitting or evaluation.
53. **Why save preprocessing assumptions?** So inference uses the same window and feature ordering as training.
54. **What happens if NASA RUL file mismatches test subset?** Engine counts may fail validation; always use matching subset files.
55. **Can this decide whether an aircraft can fly?** No. It is a student benchmark project, not a certified safety tool.
