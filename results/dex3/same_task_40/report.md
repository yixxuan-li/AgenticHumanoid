# Same-task success rate

Experiment manifest `c6c1f0a11de32619500c0caa4dfe6a05a22a2ad5e016166ca9d728e9fbd6bcd1`.

All cases use the same structured single-object transfer task and frozen controller and Agent. Each scene uses the same eight source and destination offsets, with four trials per workcell.

| Scene | Executed / scheduled | Successes | Success rate | Safety passes | First failures |
| --- | ---: | ---: | ---: | ---: | --- |
| japanese_modern | 8 / 8 | 5 | 62.5% | 8 | lift 3 |
| coastal | 8 / 8 | 4 | 50.0% | 8 | carry 1, lift 3 |
| urban | 8 / 8 | 6 | 75.0% | 8 | lift 2 |
| freiburg2_desk | 8 / 8 | 4 | 50.0% | 8 | carry 2, lift 2 |
| freiburg3_long_office_household | 8 / 8 | 5 | 62.5% | 8 | lift 3 |
| total | 40 / 40 | 24 | 60.0% | 40 | carry 3, lift 13 |
