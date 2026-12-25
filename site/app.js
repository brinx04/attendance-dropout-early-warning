import { countLeavers, planTerm, randomReach, reachedBeforeSilence } from "./plan.js";

const $ = (id) => document.getElementById(id);
const SHOWN = 8;
const open = new Set(); // students whose activity is shown
let replay;
let showAll = false;

const name = (student) => `Student ${String(student + 1).padStart(4, "0")}`;
const percent = (share) => `${Math.round(100 * share)}%`;
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function make(tag, className = "", text = "") {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

// ---- How a bad test fools you

const TESTS = {
  honest: { left: 27, gone: 0, text: "flagged students left. This is what staff would see." },
  kept: {
    left: 96,
    gone: 95,
    text: "flagged students left. It looks brilliant, but 95 of them (grey) had already gone when they were flagged. Nobody could help them.",
  },
};

function renderTest() {
  const test = TESTS[document.querySelector('input[name="test"]:checked').value];
  $("dots").replaceChildren(
    ...Array.from({ length: 100 }, (_, i) =>
      make("i", i < test.gone ? "gone" : i < test.left ? "leaver" : ""),
    ),
  );
  $("test-text").replaceChildren(make("strong", "", `${test.left} of every 100`), ` ${test.text}`);
}

// ---- The replay

function outcome(student, day) {
  const left = replay.left[student];
  if (left === null) return ["stayed", "Did not withdraw"];
  const last = replay.last_active[student];
  const silent = last === null || last < day ? "with no more activity" : "after more activity";
  return ["left", `Left ${plural(left - day, "day")} later, ${silent}`];
}

/** Active days in each week, up to the chosen week, or for the whole course once revealed. */
function strip(student, week, contacts, reveal) {
  const days = [...replay.active_days[student]].map(Number);
  const left = replay.left[student];
  const leftWeek = left === null ? null : Math.floor(left / 7) + 1;
  const known = reveal ? days.length : week;
  // A contact in week w happens after w full weeks, so it is marked before the next bar.
  const contacted = contacts.filter((w) => w <= week || reveal).map((w) => w + 1);

  const figure = make("figure", "strip");
  const chart = make("div", "weeks");
  chart.setAttribute("aria-hidden", "true");
  days.forEach((n, i) => {
    const bar = make("i", i < known ? "" : "unknown");
    if (i < known) bar.style.height = `${(100 * n) / 7}%`;
    const slot = make("span");
    if (contacted.includes(i + 1)) slot.classList.add("contacted");
    if (reveal && leftWeek === i + 1) slot.classList.add("leaving");
    slot.title = i < known ? `Week ${i + 1}: active on ${plural(n, "day")}` : "Not known yet";
    slot.append(bar);
    chart.append(slot);
  });
  const notes = [`Active days a week, ${reveal ? "whole course" : `weeks 1 to ${week}`}.`];
  if (contacted.length) {
    notes.push(`Contacted after week ${contacted.map((w) => w - 1).join(", ")} (blue line).`);
  }
  if (reveal && leftWeek !== null) notes.push(`Left in week ${leftWeek} (red line).`);
  const spoken = make("span", "hidden", ` By week: ${days.slice(0, known).join(", ")}.`);
  const caption = make("figcaption", "note", notes.join(" "));
  caption.append(spoken);
  figure.append(chart, caption);
  return figure;
}

function cell(row, content, className = "") {
  const td = row.insertCell();
  td.className = className;
  td.append(content);
  return td;
}

function fill(table, week, rows, reveal, contactsOf) {
  const focused = table.contains(document.activeElement) ? document.activeElement.id : null;
  table.replaceChildren();
  const head = table.createTHead().insertRow();
  const titles = ["Student", "Risk", "What was seen", ...(reveal ? ["What happened"] : [])];
  for (const title of titles) {
    const th = make("th", "", title);
    th.scope = "col";
    head.append(th);
  }
  const body = table.createTBody();
  for (const i of rows) {
    const student = week.students[i];
    const row = body.insertRow();
    const button = make("button", "student", name(student));
    button.type = "button";
    button.id = `${table.id}-${student}`;
    button.setAttribute("aria-expanded", String(open.has(student)));
    button.addEventListener("click", () => {
      if (!open.delete(student)) open.add(student);
      render();
    });
    cell(row, button);
    cell(row, `${(week.risk[i] / 10).toFixed(1)}%`);
    const list = make("ul");
    for (const r of week.why[i]) list.append(make("li", "", replay.reasons[r]));
    cell(row, list);
    if (reveal) {
      const [kind, text] = outcome(student, 7 * week.week);
      cell(row, make("span", kind, text), "outcome");
    }
    if (open.has(student)) {
      const detail = body.insertRow();
      detail.className = "detail";
      const contacts = contactsOf.get(student) ?? [];
      cell(detail, strip(student, week.week, contacts, reveal)).colSpan = titles.length;
    }
  }
  if (focused) $(focused)?.focus();
}

function bar(label, share, className) {
  const track = make("div", "track");
  const filled = make("div", `fill ${className}`);
  filled.style.width = `${80 * share}%`;
  track.append(filled, make("b", "", percent(share)));
  return [make("span", "", label), track];
}

function render() {
  const capacity = Number($("capacity").value);
  const reveal = $("reveal").checked;
  const at = replay.weeks.findIndex((w) => w.week === Number($("week").value));
  const week = replay.weeks[at];
  $("week-value").textContent = week.week;
  $("capacity-value").textContent = capacity;

  const plan = planTerm(replay, capacity);
  const contactsOf = new Map();
  plan.forEach(({ week: w, rows }, k) => {
    for (const i of rows) {
      const student = replay.weeks[k].students[i];
      contactsOf.set(student, [...(contactsOf.get(student) ?? []), w]);
    }
  });
  const silent = week.students.map((_, i) => i).filter((i) => week.status[i] === "r");
  const waiting = [...week.status].filter((s) => s === "w").length;
  $("summary").textContent =
    `${week.students.length} students are still enrolled. ` +
    `${silent.length} ${silent.length === 1 ? "has" : "have"} gone silent, and ${waiting} ` +
    `${waiting === 1 ? "is" : "are"} quiet along with the rest of the class.`;

  fill($("contact"), week, plan[at].rows, reveal, contactsOf);
  fill($("silent"), week, showAll ? silent : silent.slice(0, SHOWN), reveal, contactsOf);
  $("more").hidden = silent.length <= SHOWN;
  $("more").textContent = showAll ? "Show fewer" : `Show all ${silent.length}`;

  $("term").hidden = !reveal;
  if (reveal) {
    const leavers = countLeavers(replay);
    const reached = reachedBeforeSilence(replay, plan).size;
    $("term-text").textContent =
      `${leavers} students left this course after week 2. With ${plural(capacity, "contact")} ` +
      `a week, the planner would have reached ${reached} of them before they went silent.`;
    $("bars").replaceChildren(
      ...bar("Planner", reached / leavers, "planner"),
      ...bar("Random active students", randomReach(replay, capacity), ""),
    );
  }
}

for (const input of document.querySelectorAll('input[name="test"]')) {
  input.addEventListener("change", renderTest);
}
renderTest();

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
