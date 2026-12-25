# Dropout early warning

**[Try the live demo](https://attendance-dropout-warning-site.vercel.app)**: replay a real
course week by week.

**Which students can still be helped this week, and whom should staff contact first?**

This project ranks university students by their chance of leaving in the next 28 days,
then builds a weekly contact list of those who are still active. When staff could contact
2% of students a week, it reached 36% of leavers before they went silent on a later course
run (95% interval 34% to 39%). Contacting active students at random reached 20%.

![The same model scored correctly finds 27% leavers in its top tenth. Keeping students who already left makes it look like 96%.](docs/img/leakage.png)

The chart shows why published dropout scores can look so good. The model is the same in
every row. Only the evaluation changes. A student who left in week 3 is easy to "predict"
in week 8, but nobody can help them any more.

## How it works

1. **Data as it was that morning.** Features for day T use only events dated before day T.
   A test deletes and scrambles everything later and requires identical features.
2. **Risk.** Logistic regression on online activity, missed and late work, and marks.
3. **Contact list.** The highest-risk students who were active in the last 7 days. Students
   not contacted before come first. Repeats only get places that are left. Students who have gone silent get their own re-engage list.
4. **Reasons.** Up to three signals in plain words, such as "8 days without activity
   (classmates: 2)". They describe what was seen. They are not causes.

Gender, age, disability and deprivation are never inputs. They are used to check results.

## Results

Tested on the October 2014 course runs (2014J), trained only on earlier runs.

![At 2% weekly capacity the planner reaches 36% of leavers before silence, risk ranking of all students 39%, random active students 20%, longest silent first 25%.](docs/img/planner.png)

- **Against random:** 16.7 points more leavers reached (14.8 to 18.8).
- **The active-only rule did not hold up.** Ranking every enrolled student by the same risk
  score reached 39%, which is 2.8 points more than the planner (1.2 to 4.4). On the two
  development runs the planner was ahead by 5.5 and 6.0 points. The rule was fixed before
  2014J was scored, so it was not changed afterwards.
- **New students first** reached more leavers than repeating contacts after 4 weeks, which
  gave 29% on 2014J. Random contacts follow the same rule, and rose from 17% to 20%.
- **Cost:** a student contacted once, early, may need a second contact later. This data
  cannot show what a second contact is worth. 6% of contacts left within 28 days, against 9%
  with the old rule, and about 80% of contacted students never withdrew.
- **Boosted trees** did no better on the development runs, but reached 2.6 points more leavers
  on 2014J. The simpler model was kept, because it was chosen before 2014J was scored.
- **A neural network was tried too.** A small recurrent network reading each student's days
  chose contacts no better on the development runs: 40.5% against 39.9% on 2013J and 38.5%
  against 37.6% on 2014B, with both intervals including zero. So it was not shipped. On 2014J
  it reached 38.4%, 2.1 points more than the shipped model (0.6 to 3.6).
  [Details](docs/decisions/0007-sequence-model.md).
- **Groups:** the model finds fewer of the women who leave than of the men (29% against 41%
  when flagging a tenth of students). It also underestimates risk for disabled students.
  See the [model card](docs/MODEL_CARD.md).

2014J is not an untouched test set: an early exploration had already looked at it. All
design choices here were made on earlier runs, and 2014J was scored after they were fixed.

Every table, with intervals, stress tests and ideas that did not help:
[docs/RESULTS.md](docs/RESULTS.md).

## What this can and cannot claim

It can find students who are likely to leave while they are still active. It cannot show
that contacting them keeps them enrolled. Nobody in this data was contacted, and the
evidence from real trials is sobering:

- In a randomised experiment at a Dutch university, an early warning system predicted risk
  accurately, but counselling based on it did not reduce dropout or improve grades
  ([Plak et al., 2021](https://doi.org/10.1111/hequ.12298)).
- Trials at two UK universities found no measurable benefit from adding a phone call to an
  email for flagged students. There was no group without contact
  ([TASO, 2024](https://cdn.taso.org.uk/wp-content/uploads/2024_TASO_Impact-student-support-interventions-learning-analytics.pdf)).
- A study of Wisconsin schools argues that targeting by school and district could work as
  well as individual risk scores
  ([Perdomo et al., 2025](https://doi.org/10.1145/3715275.3732175)). That is why a
  course-average baseline is included here. It reached 29%.

## Run it

You need [uv](https://docs.astral.sh/uv/) and about 1 GB of free disk space.

```
git clone https://github.com/brinx04/attendance-dropout-early-warning
cd attendance-dropout-early-warning
uv sync --all-extras
uv run early-warning all
```

The last command downloads the data (45 MB), checks it, evaluates three course runs, and
rebuilds every table and chart.

```
uv run pytest                                      # tests; Node is used for the demo test
uv sync --all-extras --group deep                  # adds PyTorch for the neural network
uv run early-warning sequence dev                  # a few minutes on a laptop GPU
uv run python -m http.server 8080 -d site          # the demo, at http://localhost:8080
docker build -t early-warning . && docker run -p 8000:8000 early-warning   # the API
```

The API has one main call, `POST /plan`. Its form is described at
`http://localhost:8000/docs`.

## Data

Kuzilek J., Hlosta M., Zdrahal Z. *Open University Learning Analytics dataset.* Scientific
Data 4:170171 (2017), https://doi.org/10.1038/sdata.2017.171, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The code downloads it from
[UCI](https://doi.org/10.24432/C5KK69) and checks it against a fixed checksum.
`site/replay.json` and `model/risk_model.json` are derived from it.

No second public dataset was found with daily activity, recorded leaving dates and a licence
that allows this use, so the method is untested at other universities.

The data records online activity at a distance-learning university. It has no classroom
attendance. "Attendance" in the repository name comes from the first version.

## Related work

Separating silent students from reachable ones is not a new idea. Halawa, Greene and
Mitchell measured it for online courses in
[2014](https://www.oerknowledgecloud.org/record684), and
[engagement-early-warning](https://github.com/TilakHeble/engagement-early-warning) replays
weekly contact lists on this same data. This project adds the side-by-side comparison of
evaluation mistakes and strictly later test runs.

Also useful: [calibration and fairness on this data](https://doi.org/10.1371/journal.pone.0352867)
(Wu et al., 2026), [survival models on this data](https://arxiv.org/abs/2604.08870)
(da Silva et al., 2026), and [a framework for time-consistent dropout
prediction](https://doi.org/10.3390/info17060581) (Fauszt, 2026).

## The first version

[`legacy/v1`](legacy/v1) and the tag `v1-rule-labels` hold the first version. Its label was
computed from its own inputs, so its perfect scores meant nothing. Its small
data file is synthetic, not real students, and no result here uses it.

## More

[Design decisions](docs/decisions) · [Results](docs/RESULTS.md) ·
[Model card](docs/MODEL_CARD.md) · [MIT licence](LICENSE)
