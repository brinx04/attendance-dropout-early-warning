# 1. Use OULAD, downloaded from UCI

**Options**

- *Open University Learning Analytics Dataset (OULAD).* 32,593 enrolments on 22
  course runs, with daily online activity, dated assessments and the day each
  student unregistered. CC BY 4.0.
- *Predict Students' Dropout and Academic Success (UCI 697).* 4,424 students, one
  row each, with totals at the end of semesters one and two. CC BY 4.0.

**Decision.** OULAD. A weekly warning needs dated events, and only OULAD has them.

The archive comes from UCI (dataset 349) with a pinned SHA-256. The Open
University's own download link returned 404 when checked on 25 December 2026.

**Trade-off.** OULAD covers one distance-learning university in 2013 and 2014. It
has no classroom attendance, so the signal here is *online activity*. It does not
say when marks were returned, why students left, or whether anyone contacted them.

93 students are marked Withdrawn with no date. They are left out, because nobody
can say in which week they left.
