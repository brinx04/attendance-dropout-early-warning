# 2. What counts as known on day T

**Decision.** Day T means the start of day T. One function, `known_before`, removes
every event dated T or later, and all features are computed from what remains. A
test deletes and scrambles everything from day T onwards and requires identical
features.

- *Enrolled:* registered before T and not unregistered before T. Someone who leaves
  on day T is still scored, because staff would not know yet.
- *Marks:* OULAD records when work was handed in, not when the mark came back. A mark
  is hidden for 14 days after submission. This delay is an assumption; treating marks
  as known at once would be optimistic.
- *Missing work:* assessments past their due date with nothing handed in. The
  timetable is assumed to be published before the course starts.
- *Banked marks* are carried over from an earlier attempt and count as done. All are
  dated one day before the start.
- *Exams without a date* are never counted as due.
- *Missing registration dates* (45 rows) are treated as registered before the start.
- *Several courses:* features are built per enrolment, so activity on one course never
  leaks into another. Confidence intervals resample students, not enrolments.

**Trade-off.** The mark delay throws away some information staff may have had.
