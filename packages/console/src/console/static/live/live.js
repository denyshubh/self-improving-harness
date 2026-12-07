// The storyteller. It turns a run into five plain-language scenes (work, find the cause,
// write a fix, test, decide) and plays them on the 3D stage, one at a time.
//
//   Live          follows the newest run as it happens.
//   Guided tour   steps through a recorded run with Next and Back, for presenting.
//
// Facts (scores, decisions, verdicts) come from the registry and trace store through
// /live/state and /live/rollouts. OpenTelemetry spans from /live/poll only add the "is
// working right now" signals. All server text is written with textContent.

import { gsap } from 'gsap';
import { Stage, PAGES, SCENES } from './stage.js';

const $ = (id) => document.getElementById(id);
const STEPS = {
  work: ['Work', 'AI worker'], diagnose: ['Find the cause', 'Analyst'], fix: ['Write a fix', 'Engineer'],
  test: ['Test', 'Examiner'], decide: ['Decide', 'Approver'],
};
// Plain words for the ways a case can fail that every use case shares. A task pack adds its own (failure_titles).
const CAUSES = {
  max_turns: 'Ran out of steps', turn_limit: 'Ran out of steps', steps: 'Ran out of steps', max_tokens: 'Ran out of reading room',
  model_stop: 'Stopped without giving an answer', no_submission: 'Never gave an answer', hook_error: 'A playbook rule crashed',
};
const STOPS = {
  max_rounds: 'it used all the rounds it was given', token_cap: 'it reached its spending limit', search_budget: 'it reached its spending limit',
  no_recurring_harness_fault_cluster: 'there was no repeated mistake the playbook could fix', closed: 'a person closed it',
};
const CHECKS = {
  validation_not_regressed: (g) => `it got fewer exam cases right (${pct(g.rate)} against ${pct(g.parentRate)})`,
  tokens_within_budget: () => 'it costs more per case than the budget allows',
  dev_not_regressed: () => 'it did worse on the practice cases',
  changed_lines_executed: () => 'the change was never actually used',
  changed_lines_executed_on_target: () => 'the change never ran on the cases it was meant to fix',
  hook_errors_not_increased: () => 'it caused new errors',
  same_evaluation_size: () => 'the two exams were not the same size',
};

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child != null));
  return node;
}
const pct = (rate, digits = 1) => (rate == null ? '–' : `${(rate * 100).toFixed(digits)}%`);
const fmtK = (n) => (n == null ? '–' : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1000 ? `${Math.round(n / 1000)}k` : String(Math.round(n)));
const short = (id) => String(id || '').slice(0, 9);
const words = (text) => String(text || '').replaceAll('_', ' ');
const sentence = (text) => words(text).replace(/^./, (c) => c.toUpperCase());
const pageTitle = (module) => PAGES.find((page) => page.id === module)?.title || sentence(module);
async function get(url) {
  const response = await fetch(url, { cache: 'no-store' });
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

const S = {
  snap: null, selected: '', cursor: -1, heads: { registry: null, traces: null }, eventSeq: 0, rolloutSeq: 0, busy: false, online: true,
  spans: 0, lastSpanAt: 0, feed: [], scene: null, round: 0, tour: null, catchingUp: false, activity: { calls: 0, tools: 0 },
};
let N = freshStory();

function freshStory() {
  return {
    runId: null, round: 0, roundOver: false, parent: null, chain: [], limit: null, budget: null, work: { right: 0, wrong: 0, expected: 0 },
    workBeat: -1, workOpen: null, testOpen: null, val: {}, clusters: [], target: null, candidate: null, gate: null, finished: null, searchTokens: 0,
  };
}

let stage = null;
try {
  stage = new Stage($('scene'));
} catch (error) {
  console.error(error);
  $('scene').classList.add('no-webgl');
}
// Without WebGL every scene call does nothing and the captions still tell the story.
const nothing = new Proxy(() => undefined, { get: () => nothing });
const sets = stage ? stage.sets : nothing;

// ---- playing beats --------------------------------------------------------------------

const Q = { items: [], running: false, fast: false, idle: [] };
const wait = (seconds) => new Promise((resolve) => gsap.delayedCall(seconds, resolve));
const done = (tween) => new Promise((resolve) => (tween && tween.duration && tween.duration() > 0 ? tween.then(() => resolve()) : resolve()));

function play(beats) {
  Q.items.push(...beats);
  pump();
}

async function pump() {
  if (Q.running) return;
  Q.running = true;
  while (Q.items.length) {
    const beat = Q.items.shift();
    gsap.globalTimeline.timeScale(S.catchingUp ? 30 : Q.fast || Q.items.length > 3 ? 3 : 1);
    try {
      await beat.run();
    } catch (error) {
      console.error(error);
    }
  }
  gsap.globalTimeline.timeScale(1);
  Q.fast = false;
  Q.running = false;
  S.catchingUp = false;
  $('catchup').hidden = true;
  for (const resolve of Q.idle.splice(0)) resolve();
  render();
}

const idle = () => (Q.running ? new Promise((resolve) => Q.idle.push(resolve)) : Promise.resolve());

/** Drop what is queued and let the beat in flight finish quickly. */
async function drain() {
  Q.items.length = 0;
  Q.fast = true;
  if (Q.running) gsap.globalTimeline.timeScale(12);
  await idle();
}

async function go(scene, round) {
  S.scene = scene;
  if (round != null) S.round = round;
  renderSteps();
  if (stage && stage.current !== scene) await done(stage.focus(scene));
}

function say(main, sub = '') {
  $('cap-main').textContent = main;
  $('cap-sub').textContent = sub;
  S.activity = { calls: 0, tools: 0 };
  renderActivity();
  gsap.fromTo('#cap-text', { opacity: 0, y: 10 }, { opacity: 1, y: 0, duration: 0.45, ease: 'power2.out', overwrite: true });
}

function feed(text, cls = '', ts = null) {
  S.feed.unshift({ text, cls, ts: (ts ? new Date(ts) : new Date()).toLocaleTimeString([], { hour12: false }) });
  if (S.feed.length > 60) S.feed.length = 60;
}

// ---- facts about versions ---------------------------------------------------------------

const versionById = (id) => S.snap?.versions.find((version) => version.id === id);

function examStats(id) {
  const stats = versionById(id)?.scores[S.snap.roles.validation];
  if (stats && stats.pass_rate != null) {
    const n = stats.n_cases * stats.n_seeds, right = Math.round(n * stats.pass_rate);
    return { right, wrong: n - right, cost: stats.tokens_per_case };
  }
  const tally = N.val[id];
  return tally && tally.right + tally.wrong ? { right: tally.right, wrong: tally.wrong, cost: tally.tokens / (tally.right + tally.wrong) } : null;
}

function rateOf(id) {
  const exam = examStats(id);
  if (exam) return exam.right / (exam.right + exam.wrong);
  return versionById(id)?.scores[S.snap.roles.dev]?.pass_rate ?? null;
}

/** The accepted versions from the first playbook up to `id`, numbered v1, v2, ... */
function chainTo(id) {
  const line = [];
  for (let version = versionById(id); version; version = versionById(version.parent)) line.unshift(version);
  return line.map((version, i) => ({ no: i + 1, id: version.id, rate: rateOf(version.id) }));
}

/** Fill in pass rates that were not known when the chain was built. */
const rated = (chain) => chain.map((entry) => ({ ...entry, rate: entry.rate ?? rateOf(entry.id) }));

function causeTitle(signature) {
  const key = String(signature || '').split(':').pop();
  return S.snap?.config.failure_titles?.[key] || CAUSES[key] || sentence(key);
}

function pilesFrom(clusters, targetId) {
  const sorted = [...clusters].sort((a, b) => (b.cluster_id === targetId) - (a.cluster_id === targetId) || b.count - a.count).slice(0, 4);
  return sorted.sort((a, b) => b.count - a.count).map((cluster) => {
    const fixable = cluster.label === 'harness_fault';
    return {
      title: causeTitle(cluster.signature), count: cluster.n_cases || cluster.count, fixable, target: cluster.cluster_id === targetId,
      note: fixable ? 'the playbook can fix this' : 'the AI’s own slip', tech: `${words(String(cluster.signature).split(':').pop())} · ${words(cluster.label)}`,
      module: cluster.suspect_module,
    };
  });
}

// ---- the beats: one small piece of the story each ---------------------------------------

function beatIntro(chain) {
  return async () => {
    chain = rated(chain);
    sets.decide.setSteps(chain);
    const now = chain.at(-1);
    say(
      'An AI does the work by following a playbook. This loop tries to make that playbook better.',
      now ? `It starts with playbook v${now.no}${now.rate == null ? '' : `, which gets ${pct(now.rate)} of cases right`}.` : '',
    );
    await go('decide', 0);
    S.scene = null;
    renderSteps();
    await wait(1.5);
  };
}

function beatWork(round, versionNo, snapshot) {
  return async () => {
    const counts = () => (!S.tour && N.round === round ? N.work : snapshot);
    sets.work.reset(versionNo, counts().expected);
    say(`The AI works through practice cases, following playbook v${versionNo}.`, 'A checker marks every answer right or wrong.');
    await go('work', round);
    N.workOpen = round;
    sets.work.setCounts(counts().right, counts().wrong, counts().expected);
    if (S.tour) await sets.work.settled();
  };
}

function beatWorkDone(round, right, wrong) {
  return async () => {
    await go('work', round);
    sets.work.setCounts(right, wrong, right + wrong);
    await sets.work.settled();
    const total = right + wrong;
    say(`${right} of ${total} answers were right (${pct(total ? right / total : null, 0)}).`, wrong ? `The ${wrong} wrong ones go to the analyst.` : 'Nothing went wrong, so there is nothing to fix.');
    await wait(2.8);
  };
}

function beatHeap(round, wrong) {
  return async () => {
    say('The analyst reads the failed cases and sorts them by cause.', 'It is looking for a mistake that keeps repeating.');
    await go('diagnose', round);
    await done(sets.diagnose.showHeap(wrong));
    await wait(1.4);
  };
}

function beatPiles(round, piles) {
  return async () => {
    await go('diagnose', round);
    await done(sets.diagnose.showPiles(piles));
    const target = piles.find((pile) => pile.target);
    if (target) say(`Biggest cause the playbook can fix: ${target.title.toLowerCase()} (${target.count} cases).`, `The fix belongs on the playbook page “${pageTitle(target.module)}”.`);
    else say('No repeated mistake that the playbook could fix.', 'The playbook stays as it is this round.');
    await wait(4.2);
  };
}

function beatFix(round, module) {
  return async () => {
    say(`The engineer rewrites one page of the playbook: “${pageTitle(module)}”.`, 'Only that page may change, and only a little.');
    await go('fix', round);
    await done(sets.fix.pick(module));
    sets.fix.busy(true);
    await wait(1.6);
  };
}

function beatFixed(round, module, lines) {
  return async () => {
    if (S.scene !== 'fix') {
      await go('fix', round);
      await done(sets.fix.pick(module));
    }
    await done(sets.fix.showTrial(lines));
    say('A trial version of that page is ready.', `${lines ?? 'A few'} lines changed. Now it has to prove itself.`);
    await wait(3.2);
  };
}

function beatRefused(round, why) {
  return async () => {
    await go('fix', round);
    await done(sets.fix.refuse());
    say('The change broke a safety rule, so it was refused before any test.', why);
    await wait(3.6);
  };
}

function beatTest(round, versionNo, parent, candidate, snapshot) {
  return async () => {
    const lanes = () => (S.tour ? snapshot : { current: examStats(parent), trial: examStats(candidate) });
    const first = lanes();
    const expected = first.current ? first.current.right + first.current.wrong : 0;
    sets.test.reset(versionNo, expected);
    say('The current playbook and the trial one take the same exam.', `${expected ? `${expected} cases` : 'Cases'} neither has practised on. The trial must do at least as well, at no extra cost.`);
    await go('test', round);
    N.testOpen = { round, candidate };
    for (const [key, stats] of Object.entries(lanes())) if (stats) sets.test.setCounts(key, stats.right, stats.wrong, { cost: stats.cost, budget: N.budget });
    if (S.tour) await sets.test.settled();
  };
}

function beatTested(round, versionNo, lanes, gate, budget) {
  return async () => {
    if (S.scene !== 'test') {
      sets.test.reset(versionNo, lanes.current ? lanes.current.right + lanes.current.wrong : 0);
      await go('test', round);
    }
    for (const [key, stats] of Object.entries(lanes)) if (stats) sets.test.setCounts(key, stats.right, stats.wrong, { cost: stats.cost, budget });
    await sets.test.settled();
    await done(sets.test.verdict(gate.passed, gate.passed ? 'Passed' : 'Failed'));
    if (gate.passed) say(`The trial playbook passed: ${pct(gate.rate)} right against ${pct(gate.parentRate)}.`, 'It costs no more, and the change was really used.');
    else say('The trial playbook failed the exam.', `Why: ${gate.failed.map((name) => (CHECKS[name] ? CHECKS[name](gate) : words(name))).join('; ')}.`);
    await wait(4.4);
  };
}

function beatDecide(round, chain, trialRate, passed) {
  return async () => {
    chain = rated(chain);
    sets.decide.setSteps(chain);
    const now = chain.at(-1);
    say(passed ? 'It passed the exam. A person has the final say.' : 'It did not pass, so it will not be used.', '');
    await go('decide', round);
    await done(sets.decide.showTrial(trialRate));
    if (passed) {
      sets.decide.waiting(true);
      await wait(1.6);
      return;
    }
    await wait(0.8);
    await done(sets.decide.discard());
    say(`Discarded. The playbook stays at version ${now ? now.no : 1}.`, 'Next round the loop looks for a different fix.');
    await wait(3.4);
  };
}

function beatAwaiting(round) {
  return async () => {
    await go('decide', round);
    sets.decide.waiting(true);
    say('Waiting for a person to approve the new playbook.', 'Nothing changes until they say yes.');
  };
}

function beatReleased(round, versionNo, who, before, after) {
  return async () => {
    await go('decide', round);
    await done(sets.decide.release(versionNo));
    say(`Approved by ${who}. Playbook v${versionNo} is now in use: ${pct(before)} → ${pct(after)} right.`, 'From here on the AI works with the improved playbook.');
    await wait(4.4);
  };
}

function beatTurnedDown(round, who) {
  return async () => {
    await go('decide', round);
    await done(sets.decide.discard());
    say(`Turned down by ${who}. The playbook stays as it is.`, '');
    await wait(3.4);
  };
}

function beatFinished(round, chain, start, reason) {
  return async () => {
    chain = rated(chain);
    start = { ...start, rate: start.rate ?? chain[start.count - 1]?.rate ?? null };
    sets.decide.setSteps(chain);
    const now = chain.at(-1), gained = chain.length - start.count;
    const main = gained > 0
      ? `Done. The playbook improved ${gained === 1 ? 'once' : `${gained} times`}: ${pct(start.rate)} → ${pct(now?.rate)} right.`
      : `Done. No change was good enough this time, so the playbook stays at v${now ? now.no : 1}${now?.rate == null ? '' : ` (${pct(now.rate)} right)`}.`;
    say(main, `The run stopped because ${STOPS[reason] || words(reason || 'it finished')}.`);
    await go('decide', round);
    S.scene = null;
    renderSteps();
  };
}

// ---- from run events to beats -------------------------------------------------------------

function endRound() {
  Object.assign(N, { roundOver: true, work: { right: 0, wrong: 0, expected: 0 }, workOpen: null, testOpen: null });
}

function beginRound(round) {
  if (round != null && round > N.round) N.round = round;
  else if (N.roundOver && round == null) N.round += 1;
  if (N.roundOver) Object.assign(N, { roundOver: false, candidate: null, target: null, clusters: [], gate: null });
}

/** Update the story for one run event and return the beats that tell it. */
function narrate(e) {
  const beats = [];
  const add = (scene, run) => beats.push({ scene, round: N.round, run });
  if (typeof e.tokens === 'number') N.searchTokens += e.tokens;
  switch (e.stage) {
    case 'started':
      N = freshStory();
      Object.assign(N, { runId: S.snap.run.run_id, parent: e.parent, chain: chainTo(e.parent), limit: e.limits?.max_rounds });
      N.start = { count: N.chain.length, rate: N.chain.at(-1)?.rate ?? null };
      feed(`Run started from ${short(e.parent)}`, '', e.ts);
      if (S.tour) add('intro', beatIntro([...N.chain]));
      else {
        N.workBeat = 0;
        add('work', beatWork(0, N.chain.length, { ...N.work }));
      }
      break;
    case 'token_budget':
      N.budget = e.value;
      break;
    case 'evaluated': {
      beginRound(Number(e.round ?? N.round));
      const total = (e.dev?.n_cases || 0) * (e.dev?.n_seeds || 1), right = Math.round(total * (e.dev?.pass_rate || 0));
      N.work = { right, wrong: total - right, expected: total };
      if (N.workBeat !== N.round) {
        N.workBeat = N.round;
        add('work', beatWork(N.round, N.chain.length, { ...N.work }));
      }
      add('work', beatWorkDone(N.round, right, total - right));
      if (total - right > 0) add('diagnose', beatHeap(N.round, total - right));
      feed(`Evaluated ${short(e.version)} on dev: ${pct(e.dev?.pass_rate)}`, '', e.ts);
      break;
    }
    case 'diagnosed': {
      N.clusters = e.clusters || [];
      const piles = pilesFrom(N.clusters, e.target);
      const target = piles.find((pile) => pile.target);
      N.target = target || null;
      add('diagnose', beatPiles(N.round, piles));
      if (target) add('fix', beatFix(N.round, target.module));
      feed(`Diagnosed ${N.clusters.length} clusters${target ? `, target in ${target.module}` : ', none recurring'}`, '', e.ts);
      break;
    }
    case 'proposed': {
      N.candidate = { version: e.version, module: e.module, lines: e.changed_lines };
      add('fix', beatFixed(N.round, e.module, e.changed_lines));
      const snapshot = { current: examStats(N.parent), trial: examStats(e.version) };
      add('test', beatTest(N.round, N.chain.length, N.parent, e.version, snapshot));
      feed(`Candidate ${short(e.version)}: ${e.changed_lines ?? '?'} lines in ${e.module}`, 'cand', e.ts);
      break;
    }
    case 'proposal_rejected':
      add('fix', beatRefused(N.round, (e.issues || []).join('; ').slice(0, 140)));
      feed(`Proposal refused: ${(e.issues || []).join('; ').slice(0, 140)}`, 'bad', e.ts);
      endRound();
      break;
    case 'gated': {
      N.gate = { passed: Boolean(e.passed), failed: e.failed_checks || [], rate: e.pass_rate, parentRate: e.parent_pass_rate };
      const lanes = { current: examStats(N.parent), trial: examStats(e.version) };
      add('test', beatTested(N.round, N.chain.length, lanes, N.gate, N.budget));
      add('decide', beatDecide(N.round, [...N.chain], e.pass_rate, N.gate.passed));
      feed(`Gate ${e.passed ? 'passed' : 'rejected'} ${short(e.version)}${e.passed ? '' : `: ${(e.failed_checks || []).join(', ')}`}`, e.passed ? 'good' : 'bad', e.ts);
      if (!e.passed) endRound();
      break;
    }
    case 'awaiting_approval':
      add('decide', beatAwaiting(N.round));
      feed(`Waiting for approval of ${short(e.version)}`, 'cand', e.ts);
      break;
    case 'promoted': {
      const before = N.chain.at(-1)?.rate ?? rateOf(N.parent), after = N.gate?.rate ?? rateOf(e.version);
      N.chain = [...N.chain, { no: N.chain.length + 1, id: e.version, rate: after }];
      N.parent = e.version;
      add('decide', beatReleased(N.round, N.chain.length, String(e.approver || 'a person').replace(/^(auto|console):/, ''), before, after));
      feed(`Promoted ${short(e.version)} (${e.approver})`, 'good', e.ts);
      endRound();
      break;
    }
    case 'rejected_by_approver':
      add('decide', beatTurnedDown(N.round, String(e.approver || 'a person').replace(/^(auto|console):/, '')));
      feed(`${short(e.version)} rejected by ${e.approver}`, 'bad', e.ts);
      endRound();
      break;
    case 'stopped':
      N.stopped = e.reason;
      feed(`Stopped: ${e.reason}`, 'bad', e.ts);
      break;
    case 'finished':
      N.finished = e;
      if (typeof e.search_tokens === 'number') N.searchTokens = e.search_tokens;
      add('end', beatFinished(N.round, [...N.chain], N.start || { count: N.chain.length, rate: null }, N.stopped || e.stop_reason));
      feed(`Run finished: ${words(e.stop_reason)}`, '', e.ts);
      break;
    default:
      feed(words(e.stage), '', e.ts);
  }
  return beats;
}

// ---- live data ----------------------------------------------------------------------------

function onRollout(r) {
  if (r.run_id !== N.runId) return;
  const tokens = (r.input_tokens || 0) + (r.output_tokens || 0);
  const { dev, validation } = S.snap.roles;
  if (r.split === validation) {
    const tally = (N.val[r.harness_version] ||= { right: 0, wrong: 0, tokens: 0 });
    tally[r.passed ? 'right' : 'wrong'] += 1;
    tally.tokens += tokens;
    const lane = r.harness_version === N.candidate?.version ? 'trial' : r.harness_version === N.parent ? 'current' : null;
    if (lane && !S.tour && N.testOpen && N.testOpen.round === N.round && (lane === 'current' || N.testOpen.candidate === r.harness_version)) {
      const stats = examStats(r.harness_version);
      sets.test.setCounts(lane, stats.right, stats.wrong, { cost: stats.cost, budget: N.budget });
    }
  } else if (r.split === dev && r.harness_version === N.parent && !N.candidate && !N.finished) {
    beginRound();
    N.work[r.passed ? 'right' : 'wrong'] += 1;
    if (S.tour) return;
    if (N.workBeat !== N.round) {
      N.workBeat = N.round;
      play([{ scene: 'work', round: N.round, run: beatWork(N.round, N.chain.length, { ...N.work }) }]);
    } else if (N.workOpen === N.round) sets.work.setCounts(N.work.right, N.work.wrong, N.work.expected);
  }
}

function onSpan(span) {
  S.lastSpanAt = performance.now();
  if (S.tour) return;
  if (span.kind !== 'chat' && span.kind !== 'tool') return;
  S.activity[span.kind === 'chat' ? 'calls' : 'tools'] += 1;
  const bot = { work: sets.work.bot, diagnose: sets.diagnose.bot, fix: sets.fix.bot, test: sets.test.bot }[S.scene];
  const worker = Boolean(span.attrs?.['harness.case.id']);
  if (bot && (worker ? S.scene === 'work' : S.scene === 'diagnose' || S.scene === 'fix')) bot.pulse();
}

/** Show a run as it stands now: skip quickly through its current round, or go straight to the result. */
async function restore() {
  await drain();
  const run = S.snap?.run;
  N = freshStory();
  S.feed = [];
  S.eventSeq = 0;
  S.scene = null;
  if (!run || !run.events.length) return;
  const all = [];
  for (const e of run.events) {
    S.eventSeq = Math.max(S.eventSeq, e.seq);
    all.push(...narrate(e));
  }
  const data = await get(`/live/rollouts?run=${encodeURIComponent(run.run_id)}`);
  const lastEvent = run.events.at(-1).ts;
  for (const row of data.rollouts) {
    if (row.split === S.snap.roles.validation || row.ts > lastEvent) onRolloutQuiet(row);
  }
  S.rolloutSeq = data.last_seq;
  const tail = N.finished ? all.slice(-1) : all.filter((beat) => beat.round === N.round);
  if (!tail.length && all.length) tail.push(all.at(-1));
  S.catchingUp = !N.finished && tail.length > 1;
  $('catchup').hidden = !S.catchingUp;
  play(tail);
}

function onRolloutQuiet(row) {
  const tour = S.tour;
  S.tour = S.tour || { quiet: true };  // tally only: no beats, no scene updates
  onRollout(row);
  S.tour = tour;
}

async function refresh() {
  const snap = await get(`/live/state${S.selected ? `?run=${encodeURIComponent(S.selected)}` : ''}`);
  const sameRun = S.snap?.run?.run_id === snap.run?.run_id;
  S.snap = snap;
  S.heads.registry = snap.heads.registry;
  $('notice').hidden = Boolean(snap.run);
  if (!snap.run) say('No run yet.', 'Start one and it plays here as it happens.');
  if (S.tour) return;
  if (!sameRun || N.runId !== (snap.run?.run_id ?? null)) await restore();
  else {
    const beats = [];
    for (const e of snap.run.events) {
      if (e.seq <= S.eventSeq) continue;
      S.eventSeq = e.seq;
      beats.push(...narrate(e));
    }
    play(beats);
  }
}

async function pullRollouts() {
  const data = await get(`/live/rollouts?after=${S.rolloutSeq}`);
  if (!data.rollouts.length) return;
  S.rolloutSeq = data.rollouts.at(-1).seq;
  for (const row of data.rollouts) onRollout(row);
}

async function poll() {
  try {
    const data = await get(`/live/poll?cursor=${S.cursor}`);
    S.online = true;
    S.cursor = data.cursor;
    S.spans = data.telemetry.spans;
    data.spans.forEach(onSpan);
    if (!S.busy) {
      S.busy = true;
      try {
        if (data.heads.registry !== S.heads.registry) await refresh();
        if (data.heads.traces !== S.heads.traces) {
          S.heads.traces = data.heads.traces;
          if (!S.tour) await pullRollouts();
        }
      } finally {
        S.busy = false;
      }
    }
  } catch (error) {
    S.online = false;
    console.warn(error);
  }
  render();
  setTimeout(poll, 800);
}

// ---- guided tour --------------------------------------------------------------------------

async function startTour() {
  const run = S.snap?.run;
  if (!run || !run.events.length || S.tour) return;
  const tour = (S.tour = { steps: [], at: -1, auto: false });
  document.body.classList.add('touring');
  render();
  await drain();
  const data = await get(`/live/rollouts?run=${encodeURIComponent(run.run_id)}`);
  if (S.tour !== tour) return;  // switched back to live while this was loading
  N = freshStory();
  S.feed = [];
  const flat = [];
  for (const e of run.events) {
    // Tallies must be known before the event that reports on them is told.
    for (const row of data.rollouts) if (row.ts <= e.ts && !row.seen) (row.seen = true), onRollout(row);
    flat.push(...narrate(e));
  }
  for (const beat of flat) {
    const last = S.tour.steps.at(-1);
    if (last && last.scene === beat.scene && last.round === beat.round) last.beats.push(beat);
    else S.tour.steps.push({ scene: beat.scene, round: beat.round, beats: [beat] });
  }
  await tourGo(0);
}

async function tourGo(index) {
  const tour = S.tour;
  if (!tour || index < 0 || index >= tour.steps.length) return;
  if (Q.running) await drain();
  if (S.tour !== tour) return;
  tour.at = index;
  render();
  play(tour.steps[index].beats);
  await idle();
  if (S.tour === tour && tour.auto && tour.at === index) {
    await wait(1.2);
    if (S.tour === tour && tour.auto && tour.at === index) {
      if (index + 1 < tour.steps.length) tourGo(index + 1);
      else {
        tour.auto = false;
        render();
      }
    }
  }
}

async function stopTour() {
  if (!S.tour) return;
  S.tour = null;
  document.body.classList.remove('touring');
  await restore();
  render();
}

// ---- heads-up display -----------------------------------------------------------------------

function renderSteps() {
  const order = SCENES.indexOf(S.scene);
  const limit = N.limit ?? S.snap?.config.max_rounds;
  $('round').textContent = N.runId ? `Round ${S.round + 1}${limit ? ` of ${limit}` : ''}` : '';
  $('steps').replaceChildren(
    ...SCENES.map((name, i) => {
      const [title, who] = STEPS[name];
      const item = el('li', { class: i === order ? 'on' : order > i ? 'done' : '' }, el('b', { text: `${i + 1}  ${title}` }), el('span', { text: who }));
      if (S.tour) {
        const target = S.tour.steps.findIndex((step) => step.scene === name && step.round === S.round);
        if (target >= 0) {
          item.classList.add('jump');
          item.addEventListener('click', () => tourGo(target));
        }
      }
      return item;
    }),
  );
}

function renderActivity() {
  const fresh = S.spans > 0 && performance.now() - S.lastSpanAt < 20000;
  const { calls, tools } = S.activity;
  const line = $('cap-live');
  line.hidden = Boolean(S.tour) || !fresh || !(calls + tools);
  line.textContent = `Working now: ${calls} model ${calls === 1 ? 'call' : 'calls'} and ${tools} tool ${tools === 1 ? 'call' : 'calls'} in this step`;
}

function renderQuality() {
  const chain = rated(N.chain.length ? N.chain : S.snap?.default_version ? chainTo(S.snap.default_version) : []);
  const now = chain.at(-1), first = chain[0];
  $('q-now').textContent = now ? pct(now.rate) : '–';
  $('q-version').textContent = now ? `Playbook v${now.no} gets this many cases right` : 'No playbook yet';
  const delta = now && first && now !== first && now.rate != null && first.rate != null ? (now.rate - first.rate) * 100 : null;
  $('q-delta').textContent = delta == null ? '' : `${delta >= 0 ? '+' : '−'}${Math.abs(delta).toFixed(1)} points since v1`;
  $('q-delta').className = delta == null ? '' : delta >= 0 ? 'up' : 'down';
  const bars = $('q-bars');
  bars.replaceChildren(
    ...chain.slice(-6).map((entry, i, shown) => {
      const bar = el('i', { class: i === shown.length - 1 ? 'now' : '', title: `v${entry.no}: ${pct(entry.rate)}` });
      bar.style.height = `${Math.max(6, (entry.rate ?? 0) * 100)}%`;
      return el('div', {}, bar, el('span', { text: `v${entry.no}` }));
    }),
  );
}

function renderTop() {
  const snap = S.snap;
  const status = !S.online ? 'offline' : S.tour ? 'tour' : snap?.run?.status || 'none';
  const text = {
    offline: 'Console unreachable', tour: 'Recorded run', running: 'Live: running now', awaiting_approval: 'Waiting for approval',
    finished: 'Finished run', failed: 'Run failed', none: 'No runs yet',
  }[status];
  const pill = $('status');
  pill.className = `pill pill-${status}`;
  pill.textContent = text;
  $('mode-live').classList.toggle('on', !S.tour);
  $('mode-tour').classList.toggle('on', Boolean(S.tour));
  $('mode-tour').disabled = !snap?.run;
  const tour = S.tour;
  $('tour-pos').textContent = tour ? `Step ${tour.at + 1} of ${tour.steps.length}` : '';
  $('tour-back').disabled = !tour || tour.at <= 0;
  $('tour-next').disabled = !tour || tour.at >= tour.steps.length - 1;
  $('tour-play').textContent = tour?.auto ? 'Pause' : 'Play';
  $('tour-hint').hidden = Boolean(tour) || snap?.run?.status === 'running' || !snap?.run;
}

function renderDrawer() {
  if ($('drawer').hidden) return;
  const snap = S.snap, run = snap?.run;
  const select = $('run-select');
  const wanted = ['', ...(snap?.runs || []).map((item) => item.run_id).reverse()];
  if (wanted.join() !== [...select.options].map((option) => option.value).join()) {
    const runs = new Map((snap?.runs || []).map((item) => [item.run_id, item]));
    select.replaceChildren(...wanted.map((id) => el('option', { value: id, text: id ? `${id} · ${words(runs.get(id).status)}` : 'Newest run' })));
    select.value = S.selected;
  }
  const fresh = S.spans > 0 && performance.now() - S.lastSpanAt < 20000;
  $('d-run').replaceChildren(
    el('li', { text: `Run: ${run?.run_id || 'none'}` }),
    el('li', { text: `Status: ${words(run?.status || 'none')}, round ${N.round + 1}` }),
    el('li', { text: `Search spend: ${fmtK(N.searchTokens)} tokens` }),
    el('li', { text: `Token budget per case: ${N.budget ? fmtK(N.budget) : 'not set yet'}` }),
    el('li', { text: S.spans ? `OpenTelemetry: ${S.spans.toLocaleString()} spans${fresh ? ', arriving now' : ', idle'}` : 'OpenTelemetry: no spans yet. Start the run with `recon --live`.' }),
  );
  $('d-causes').replaceChildren(
    ...(N.clusters.length ? N.clusters : [null]).map((cluster) => {
      if (!cluster) return el('li', { class: 'empty', text: 'No diagnosis yet this round.' });
      return el('li', {}, el('b', { text: `${cluster.signature}${N.target && cluster.suspect_module === N.target.module && cluster.label === 'harness_fault' ? ' (target)' : ''}` }),
        el('span', { text: `${cluster.count} failures in ${cluster.n_cases ?? '?'} cases · ${words(cluster.label)}${cluster.suspect_module ? ` · ${cluster.suspect_module}` : ''}` }),
        cluster.rationale ? el('span', { text: String(cluster.rationale).slice(0, 200) }) : null);
    }),
  );
  const checks = versionById(N.candidate?.version)?.gate?.checks || [];
  $('d-checks').replaceChildren(
    ...(checks.length ? checks : [null]).map((check) => (check
      ? el('li', { class: check.passed ? 'pass' : 'fail', text: `${words(check.name)}: ${check.detail}` })
      : el('li', { class: 'empty', text: 'No exam result yet this round.' }))),
  );
  $('d-feed').replaceChildren(...(S.feed.length ? S.feed.slice(0, 30) : [{ ts: '', text: 'Nothing yet.', cls: 'empty' }]).map((item) => el('li', { class: item.cls }, el('time', { text: item.ts }), item.text)));
}

function render() {
  renderTop();
  renderSteps();
  renderQuality();
  renderActivity();
  renderDrawer();
}

// ---- controls ---------------------------------------------------------------------------------

$('mode-tour').addEventListener('click', startTour);
$('mode-live').addEventListener('click', stopTour);
$('tour-hint').addEventListener('click', startTour);
$('tour-next').addEventListener('click', () => S.tour && tourGo(S.tour.at + 1));
$('tour-back').addEventListener('click', () => S.tour && tourGo(S.tour.at - 1));
$('tour-play').addEventListener('click', () => {
  if (!S.tour) return;
  S.tour.auto = !S.tour.auto;
  render();
  if (S.tour.auto && !Q.running) tourGo(Math.min(S.tour.at + 1, S.tour.steps.length - 1));
});
$('details').addEventListener('click', () => {
  $('drawer').hidden = !$('drawer').hidden;
  $('details').setAttribute('aria-expanded', String(!$('drawer').hidden));
  render();
});
$('tech').addEventListener('change', (event) => document.body.classList.toggle('tech-on', event.target.checked));
$('run-select').addEventListener('change', async (event) => {
  S.selected = event.target.value;
  if (S.tour) {
    S.tour = null;
    document.body.classList.remove('touring');
  }
  S.snap = null;
  await refresh();
  render();
});
window.addEventListener('keydown', (event) => {
  if (event.target instanceof HTMLSelectElement || event.target instanceof HTMLInputElement || event.metaKey || event.ctrlKey) return;
  if (event.key === 'ArrowRight' && S.tour) $('tour-next').click();
  else if (event.key === 'ArrowLeft' && S.tour) $('tour-back').click();
  else if (event.key === ' ' && S.tour) {
    event.preventDefault();
    $('tour-play').click();
  }
});

window.__live = { stage, state: S, story: () => N, queue: Q, gsap };  // for debugging from the browser console
say('Loading the latest run…');
refresh().catch((error) => console.warn(error)).finally(poll);
