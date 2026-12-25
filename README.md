# Dropout early warning

Which students can still be helped this week, and whom should staff contact first?

This project is being rebuilt on real outcomes from the Open University Learning
Analytics Dataset (OULAD). The first version, whose scores were meaningless, is in
[`legacy/v1`](legacy/v1) and at the tag `v1-rule-labels`.

## Data

Kuzilek J., Hlosta M., Zdrahal Z. *Open University Learning Analytics dataset.*
Scientific Data 4:170171 (2017). https://doi.org/10.1038/sdata.2017.171. Licensed
CC BY 4.0. The code downloads it from
[UCI](https://doi.org/10.24432/C5KK69) and checks it against a fixed checksum.

OULAD records online activity, not classroom attendance.

## Develop

```
uv sync --all-extras
uv run pytest
```
