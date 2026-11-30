# Experimental ordered pushes — not validated capabilities

These protocol packages preserve the registry-selected baseline and rejected
agent proposals from the two- and three-goal transfer studies. They initialize
from the selected single-goal contact sequence and add authored root advances.
Each study uses two model calls with separate development, validation and frozen
test configurations. No test feedback is used for selection.

| Package | Selection status | Frozen full-task success |
| --- | --- | ---: |
| [horizon_2](horizon_2/) | Unvalidated baseline; neither proposal improved validation | 0/6 |
| [horizon_3](horizon_3/) | Unvalidated baseline; improvement and safety/timeout gates rejected proposals | 0/6 |

Saving a protocol-compliant package makes the failed experiment reproducible;
it does not make its declared effects reliable. Replay requires the source
repository and pinned simulator/controller dependencies. Read the
[results](../../docs/ROBUSTNESS_RESULTS_20261126.md) before reuse.
