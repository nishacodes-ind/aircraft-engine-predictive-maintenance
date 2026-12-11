# Dataset and column reference

## NASA C-MAPSS

The NASA Commercial Modular Aero-Propulsion System Simulation benchmark provides simulated run-to-failure training trajectories and truncated test trajectories. Each subset has separate train, test and test-RUL text files. FD001/FD003 use one operating condition; FD002/FD004 include multiple operating conditions. Fault-mode complexity also differs by subset. See the [NASA PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) for the primary source. The [NASA Diagnostics and Prognostics Group's Zenodo deposit](https://zenodo.org/records/15346912) provides a 12.4 MB copy under CC BY 4.0.

After extraction, place files in `dataset/raw/` without renaming:

```text
train_FD001.txt  test_FD001.txt  RUL_FD001.txt
train_FD002.txt  test_FD002.txt  RUL_FD002.txt
...
```

Each train/test row has 26 whitespace-separated values and no header:

| Index | Project column | Description |
| --- | --- | --- |
| 1-2 | engine_id, cycle | Engine sequence identifier and operating cycle index |
| 3-5 | setting_1..setting_3 | Operating setting values as distributed by NASA |
| 6-26 | sensor_1..sensor_21 | Numbered sensor measurements as distributed by NASA |

The dataset package does not define a trustworthy component/transducer mapping for every numbered sensor column, so sensor labels remain numbered. Do not assign physical units or component names without an authoritative specification.

`RUL_FDxxx.txt` gives one nonnegative RUL value per test engine at that engine's last recorded cycle. For cycle `c` before the last test cycle `c_last`, its evaluation label is `RUL_terminal + c_last - c`. Training RUL at row `c` is `c_failure - c`, where `c_failure` is the final observed cycle in that training engine's run-to-failure trajectory.

## Data integrity

The loader validates missing values, positive identifiers/cycles, and equal counts of test engines and test RUL labels. Never mix engine cycles randomly across train/validation. Avoid using future cycles to construct a row's trailing-window features.
