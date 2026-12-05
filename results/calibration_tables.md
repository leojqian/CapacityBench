Targets: p95 <= 1465.7 ms, served fraction >= 0.995, idle spend <= $0.045094 (= 451 idle container-s at the nominal price).

| Config | Real verdict | Sim verdict (measured cold start) | Match | Real p95 (ms) | Sim p95 (ms) | p95 rel. error | Real cost (container-s) | Sim cost (container-s) | Cost rel. error | Real idle (s) | Sim idle (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| oracle | pass | pass | yes | 1377 | 1239 | -10.1% | 300.0 | 300.0 | +0.0% | 220.9 | 210.8 |
| over | fail (idle) | fail (idle) | yes | 802 | 626 | -22.0% | 1200.0 | 1200.0 | +0.0% | 1023.3 | 1012.8 |
| fail | fail (idle, p95) | fail (idle) | yes | 1841 | 1185 | -35.6% | 986.0 | 893.9 | -9.3% | 778.3 | 672.1 |
| buffer | fail (idle) | fail (idle) | yes | 971 | 819 | -15.6% | 900.0 | 838.6 | -6.8% | 731.0 | 643.3 |

Rel. error = (sim - real) / real. Cost and idle are container-seconds from t = 0 to the run end times the same nominal price, so the comparison does not depend on the price.

| Config | Sim verdict with the pre-measurement cold-start guess | Sim p95 (ms) | Sim cost (container-s) | Real containers started | Sim containers started | Failed calls | Max send lag (ms) |
|---|---|---|---|---|---|---|---|
| oracle | pass | 1239 | 300.0 | 1 | 1 | 0 | 26.6 |
| over | fail | 626 | 1200.0 | 4 | 4 | 0 | 17.3 |
| fail | fail | 1640 | 893.9 | 7 | 7 | 0 | 16.8 |
| buffer | fail | 819 | 839.8 | 3 | 9 | 0 | 35.1 |

Cost order, real: oracle < buffer < fail < over; simulated: oracle < buffer < fail < over; match: yes.
