// The same weekly rule as src/early_warning/planner.py. A test compares the two.
export const COOLDOWN_WEEKS = 4;
export const MIN_NOTICE = 7;

/** Whom to contact each week. `order` can replace the risk order, for the random comparison. */
export function planTerm(replay, capacity, order = (week) => week.students.map((_, i) => i)) {
  const last = new Map();
  return replay.weeks.map((week) => {
    // New students first. Earlier contacts only get the places that are left.
    const fresh = [];
    const again = [];
    for (const i of order(week)) {
      if (week.status[i] !== "c") continue;
      const before = last.get(week.students[i]);
      if (before === undefined) fresh.push(i);
      else if (week.week - before >= COOLDOWN_WEEKS) again.push(i);
    }
    const chosen = [...fresh, ...again].slice(0, capacity);
    for (const i of chosen) last.set(week.students[i], week.week);
    return { week: week.week, rows: chosen };
  });
}

/** Leavers contacted at least 7 days before leaving who were active again after the contact. */
export function reachedBeforeSilence(replay, plan) {
  const reached = new Set();
  plan.forEach(({ week, rows }, w) => {
    for (const i of rows) {
      const student = replay.weeks[w].students[i];
      const left = replay.left[student];
      const active = replay.last_active[student];
      const day = 7 * week;
      if (left !== null && left - day >= MIN_NOTICE && active !== null && active >= day) {
        reached.add(student);
      }
    }
  });
  return reached;
}

/** Everyone who left after the first decision week. */
export function countLeavers(replay) {
  return replay.left.filter((day) => day !== null).length;
}

/** Average share of leavers reached when active students are picked at random. */
export function randomReach(replay, capacity, repeats = 40) {
  let seed = 1;
  const random = () => {
    // Small fixed generator, so the page shows the same comparison every time.
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const shuffled = (week) => {
    const order = week.students.map((_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }
    return order;
  };
  let total = 0;
  for (let r = 0; r < repeats; r++) {
    total += reachedBeforeSilence(replay, planTerm(replay, capacity, shuffled)).size;
  }
  return total / repeats / countLeavers(replay);
}
