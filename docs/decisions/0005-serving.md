# 5. A static demo and a small service

**Demo.** A static page replays one past course. Its data is computed in advance, so
there is no server to pay for or to wake up. The page runs the planning rule itself, so
changing the capacity replans the whole term. A test runs the page's JavaScript and
requires the same contacts as the Python planner. EEE 2014J was picked for its size,
before its results were seen. The planner does better on it than on all courses
together, and the page says so.

**Service.** `POST /plan` takes one week of student counts and returns the contact list,
the re-engage list and the reasons. It is in the repository with tests and a Dockerfile,
but not hosted. A test requires the same risks as the batch pipeline.

**Speed.** Each request needs a few milliseconds of processor time, so four clients at
once were slowed by threads competing. Handling requests one at a time, with one polars
thread, was faster. The trade-off is that a very large class briefly blocks others.

**Left out.** MLflow: the project trains one small model, and `results/*.json` already
records each run with its commit. A drift check: with no live data there is nothing to
watch.
