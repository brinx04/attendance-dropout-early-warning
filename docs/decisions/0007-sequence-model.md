# 7. Keep the simple model over a neural network

**Question.** Would a network that reads each student's days in order choose contacts better?

**What was tried.** A small recurrent network (GRU, 64 units) in PyTorch. It reads daily
activity, hand-ins, missed work and returned marks up to the day before the decision, plus the
same fixed facts as logistic regression. A test changes everything from the decision day on
and requires the same prediction. Eleven settings were tried on 2013J and 2014B, varying
length of training, size, batch, learning rate and dropout. The results below use five new
seeds that were not used to choose.

**Rule, set before measuring.** Ship the network only if it reaches clearly more leavers
before silence, with a 95% interval above zero, on both development runs.

| Run | Measure | Logistic regression | Network, mean of 5 seeds | Difference |
| --- | --- | --- | --- | --- |
| 2013J | Reached before silence | 39.9% | 40.5% | +0.6 points (-1.2 to +2.4) |
| 2014B | Reached before silence | 37.6% | 38.5% | +0.8 points (-0.6 to +2.2) |
| 2013J | ROC-AUC | 0.747 | 0.746 | -0.000 (-0.009 to +0.008) |
| 2014B | ROC-AUC | 0.740 | 0.758 | +0.018 (+0.010 to +0.026) |

**Decision.** Keep logistic regression. The network ranked students better on 2014B but not
on 2013J, where it found fewer leavers in the top tenth. On neither run was it clearly better
at choosing contacts. Logistic regression also gives the reasons shown to staff and needs no
PyTorch.

**Afterwards, on 2014J.** Scored once, after this decision. The network reached 38.4% of
leavers against 36.3%, a gain of 2.1 points (0.6 to 3.6). Boosted trees gained 2.6 points
(0.9 to 4.1). The choice was not changed, because that would be choosing on the test run. A
new test run would be needed to tell whether these gains last.

PyTorch is in the optional `deep` group, so the API and the demo do not install it.
