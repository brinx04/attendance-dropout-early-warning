import { countLeavers, planTerm, randomReach, reachedBeforeSilence } from "./plan.js";

const $ = (id) => document.getElementById(id);
const SHOWN = 8;
let replay;
let showAll = false;

const name = (student) => `Student ${String(student + 1).padStart(4, "0")}`;
const percent = (share) => `${Math.round(100 * share)}%`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function outcome(student, day) {
  const left = replay.left[student];
  if (left === null) return ["stayed", "Did not withdraw"];
  const last = replay.last_active[student];
  const silent = last === null || last < day ? "with no more activity" : "after more activity";
  return ["left", `Left ${plural(left - day, "day")} later, ${silent}`];
}

function cell(row, content, className = "") {
  const td = row.insertCell();
  td.className = className;
  td.append(content);
}

function fill(table, week, rows, reveal) {
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  for (const title of ["Student", "Risk", "What was seen", ...(reveal ? ["What happened"] : [])]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = title;
    head.append(th);
  }
  const body = table.createTBody();
  for (const i of rows) {
    const student = week.students[i];
    const row = body.insertRow();
    cell(row, name(student));
    cell(row, `${(week.risk[i] / 10).toFixed(1)}%`);
    const list = document.createElement("ul");
    for (const r of week.why[i]) {
      const li = document.createElement("li");
      li.textContent = replay.reasons[r];
      list.append(li);
    }
    cell(row, list);
    if (reveal) {
      const [kind, text] = outcome(student, 7 * week.week);
      const span = document.createElement("span");
      span.className = kind;
      span.textContent = text;
      cell(row, span, "outcome");
    }
  }
}

function bar(label, share, className) {
  const text = document.createElement("span");
  text.textContent = label;
  const track = document.createElement("div");
  track.className = "track";
  const fillBar = document.createElement("div");
  fillBar.className = `fill ${className}`;
  fillBar.style.width = `${80 * share}%`;
  const value = document.createElement("span");
  value.textContent = percent(share);
  track.append(fillBar, value);
  return [text, track];
}

function render() {
  const capacity = Number($("capacity").value);
  const reveal = $("reveal").checked;
  const at = replay.weeks.findIndex((w) => w.week === Number($("week").value));
  const week = replay.weeks[at];
  $("week-value").textContent = week.week;
  $("capacity-value").textContent = capacity;

  const plan = planTerm(replay, capacity);
  const chosen = plan[at].rows;
  const silent = week.students.map((_, i) => i).filter((i) => week.status[i] === "r");
  const waiting = [...week.status].filter((s) => s === "w").length;
  $("summary").textContent =
    `${week.students.length} students are still enrolled. ` +
    `${silent.length} ${silent.length === 1 ? "has" : "have"} gone silent, and ${waiting} ` +
    `${waiting === 1 ? "is" : "are"} quiet along with the rest of the class.`;

  fill($("contact"), week, chosen, reveal);
  $("silent-note").textContent =
    "Silent for longer than classmates. A contact list for active students would miss them, so they are listed separately.";
  fill($("silent"), week, showAll ? silent : silent.slice(0, SHOWN), reveal);
  $("more").hidden = silent.length <= SHOWN;
  $("more").textContent = showAll ? "Show fewer" : `Show all ${silent.length}`;

  $("term").hidden = !reveal;
  if (reveal) {
    const leavers = countLeavers(replay);
    const reached = reachedBeforeSilence(replay, plan).size;
    $("term-text").textContent =
      `${leavers} students left after week 2. With ${plural(capacity, "contact")} a week, ` +
      `the planner would have reached ${reached} of them before they went silent.`;
    $("bars").replaceChildren(
      ...bar("Planner", reached / leavers, "planner"),
      ...bar("Random active students", randomReach(replay, capacity), ""),
    );
  }
}

try {
  const response = await fetch("replay.json");
  if (!response.ok) throw new Error(response.statusText);
  replay = await response.json();
  for (const id of ["week", "capacity", "reveal"]) $(id).addEventListener("input", render);
  $("more").addEventListener("click", () => {
    showAll = !showAll;
    render();
  });
  render();
} catch {
  $("summary").textContent = "The course data could not be loaded. Please reload the page.";
}
