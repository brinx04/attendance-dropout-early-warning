# Model card

**Model.** Logistic regression that estimates the chance that an enrolled student
unregisters within the next 28 days. The weights are in `model/risk_model.json`.

**Trained on.** Three course runs (2013B, 2013J, 2014B) from the Open University Learning
Analytics Dataset: 454,885 student-weeks, weeks 2 to 28. CC BY 4.0.

**Inputs.** Online activity, share of due work missed or handed in late, average mark,
registration date, earlier attempts, credits, and the past leaving rate of the course at
that point of the term. Not used: gender, age, disability, deprivation, region, education.

## Intended use

Helping support staff decide whom to contact first when they cannot contact everyone. A
person makes the decision.

**Do not use it** to decide on admission, funding, grades or withdrawal, to judge staff, or
to describe why a student is struggling. Do not use it at another institution without
testing it there first.

## Performance on 2014J (later than all training data)

| Measure | Result (95% interval) |
| --- | --- |
| Recall when flagging the top 10% each week | 36.1% (34.1 to 37.9) |
| Precision when flagging the top 10% each week | 10.5% (9.8 to 11.4) |
| Leavers reached before silence, 2% weekly capacity | 36.3% (34.3 to 38.7) |
| Calibration error | 0.0011 (0.0009 to 0.0024) |
| Observed leavers per predicted leaver | 1.01 (0.96 to 1.06) |

About nine in ten weekly flags are students who do not leave within 28 days. Calibration
was good on 2014J but not on every run: on 2013J there were only 0.81 leavers for each one
predicted.

## Fairness on 2014J

| Group | Leavers | Recall, top 10% | Observed per predicted leaver |
| --- | --- | --- | --- |
| Women | 720 | 29.2% (26.2 to 32.1) | 1.04 (0.96 to 1.12) |
| Men | 1,121 | 40.5% (37.7 to 43.1) | 1.00 (0.93 to 1.06) |
| No declared disability | 1,605 | 35.9% (33.7 to 37.9) | 0.98 (0.93 to 1.02) |
| Declared disability | 236 | 37.2% (31.3 to 42.3) | 1.37 (1.20 to 1.57) |

- **Women who leave are missed more often.** The gap in recall is 11.3 points (7.9 to 15.1),
  and it appeared on both development runs too.
- **Disabled students leave more often than predicted**, by about a third. They are not
  missed more often, but staff would see a risk that is too low.
- Gaps by age band and deprivation were smaller, and their intervals include zero.

Leaving these attributes out means staff never see a higher score *because* of them. It
does not make results equal: the other inputs can carry the same information, and the gaps
above remain. Adding disability could correct its risk estimate, but would use protected
data to do so. That is a decision for an institution and its students, not for a model.

## Limits

- One distance-learning university, 2013 to 2014. No classroom attendance.
- 2014J had been looked at in an early exploration, so it is not a fully untouched test.
- The data has no mark return dates. Marks are assumed to come back 14 days after hand-in.
- Some students are in both training and test data, on different courses or attempts.
- With activity data 7 days late, the planner must be told about the delay. Otherwise every
  student looks silent and nobody is contacted.
- Contacting only active students helped on both development runs but not on 2014J, where
  ranking every enrolled student reached 2.8 points more leavers before silence.
- Boosted trees and a small neural network each reached 2 to 3 points more leavers on 2014J.
  Neither did clearly better on the development runs, so the simpler model was kept.
- It has not been tested with real contacts. It cannot say whether contact helps.
