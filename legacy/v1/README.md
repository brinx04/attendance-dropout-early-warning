# Version 1 (kept for comparison)

The first version of this project, unchanged apart from its location. The same
files are at the tag `v1-rule-labels`.

Its scores mean nothing: the "at risk" label is computed from the same columns
the model sees, so both models score 100%. The notebook also divides
submissions by the sum of the week numbers (78) instead of the number of weeks
(12). `student_attendance_dropout_data.csv` is synthetic: it was generated, not
collected from real students. No result in this repository uses it.

`feature_engineering.py` is still used once: as the "before" side of the
feature-building benchmark.
