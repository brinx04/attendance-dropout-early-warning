# 3. Logistic regression on each student's own signals

**Target.** Will this student leave within the next 28 days? Only students still
enrolled that morning are scored.

**Splits.** Train on earlier course runs and test on a later one. All choices were
made on 2013J (trained on 2013B) and 2014B (trained on 2013B and early 2013J). 2013J
was still running when 2014B began, so only the weeks whose 28-day outcome was
already known are used. 2014J is kept for one final run.

**Options.** Random order, days since last activity, the course's past leaving rate,
logistic regression, and boosted trees.

**Decision.** Logistic regression without the classmate comparisons.

- Boosted trees were no better on either development run. Average precision over all
  weeks was 0.074 against 0.088 on 2013J, and 0.084 against 0.090 on 2014B.
- Comparing each student with classmates (ranks and gaps within the course and week)
  did not change average precision on either run, so the simpler model ships. The
  comparison is still used to explain a contact in plain words.
- The model is a list of numbers, so it is saved as JSON and needs no pickle file.

**Trade-off.** Predicted risk drifts between runs. The model predicted too many
leavers on 2013J and slightly too few on 2014B, so scores are better for ranking than
as exact probabilities.

Gender, age band, disability and deprivation band are never inputs.
