// The stage: five small sets, one per step of the story, built from a few reusable parts
// (robot, case card, playbook page) and animated with GSAP. One set is in view at a time;
// the camera glides between them. The stage knows nothing about runs or telemetry:
// live.js tells each set what to show.

import * as THREE from 'three';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { gsap } from 'gsap';

export const COLORS = {
  bg: 0xeef2f8, floor: 0xffffff, ink: 0x2b3550, belt: 0x5b6781, blue: 0x4c8dff, amber: 0xffb020, green: 0x2fbf71, red: 0xf2545b,
  purple: 0x9b6bff, orange: 0xff8a4c, teal: 0x19b5a5, cream: 0xf1e2c6, slate: 0xa3aec2, paper: 0xfdfdfb, skin: 0xf2c9a5,
};
export const PAGES = [
  { id: 'context', title: 'What it reads', tech: 'context module' },
  { id: 'control', title: 'When to stop', tech: 'control module' },
  { id: 'action', title: 'How it uses tools', tech: 'action module' },
  { id: 'verify', title: 'How it double-checks', tech: 'verify module' },
];
export const SCENES = ['work', 'diagnose', 'fix', 'test', 'decide'];

const GAP = 34;
const materials = new Map();
const geometries = new Map();

function mat(color, extra = null) {
  if (extra) return new THREE.MeshStandardMaterial({ color, roughness: 0.62, metalness: 0.02, ...extra });
  if (!materials.has(color)) materials.set(color, new THREE.MeshStandardMaterial({ color, roughness: 0.62, metalness: 0.02 }));
  return materials.get(color);
}

function rbox(w, h, d, r, color, material = null) {
  const key = `${w}|${h}|${d}|${r}`;
  if (!geometries.has(key)) geometries.set(key, new RoundedBoxGeometry(w, h, d, 4, r));
  const mesh = new THREE.Mesh(geometries.get(key), material || mat(color));
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function at(object, x, y, z) {
  object.position.set(x, y, z);
  return object;
}

/** A text label that follows a 3D object. `main` is the headline, `sub` the small line, `tech` the engineer's name for it. */
function makeLabel(cls = '') {
  const el = document.createElement('div');
  el.className = `l3 ${cls}`;
  const inner = document.createElement('div');
  inner.className = 'l3-in';
  const main = document.createElement('b'), sub = document.createElement('span'), tech = document.createElement('i');
  tech.className = 'tech';
  inner.append(main, sub, tech);
  el.append(inner);
  const object = new CSS2DObject(el);
  object.userData = { main, sub, tech, inner };
  return object;
}

function setLabel(object, main, sub = '', tech = '') {
  const parts = object.userData;
  parts.main.textContent = main;
  parts.sub.textContent = sub;
  parts.sub.hidden = !sub;
  parts.tech.textContent = tech;
  parts.tech.hidden = !tech;
}

/** A friendly robot. Each role gets its own colour; `pulse()` marks one unit of work, `busy(true)` a working loop. */
function makeBot(color) {
  const group = new THREE.Group();
  const body = at(rbox(1.1, 1.0, 0.9, 0.28, color), 0, 0.6, 0);
  const head = new THREE.Group();
  head.position.y = 1.62;
  head.add(rbox(1.0, 0.78, 0.82, 0.26, color), at(rbox(0.78, 0.4, 0.1, 0.04, COLORS.ink), 0, 0.02, 0.4));
  const eyeMaterial = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const eyes = [-0.18, 0.18].map((x) => at(new THREE.Mesh(new THREE.SphereGeometry(0.075, 16, 12), eyeMaterial), x, 0.03, 0.46));
  const lamp = at(new THREE.Mesh(new THREE.SphereGeometry(0.1, 16, 12), mat(COLORS.amber, { emissive: COLORS.amber, emissiveIntensity: 0.2 })), 0, 0.68, 0);
  const stalk = at(new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.3, 8), mat(COLORS.ink)), 0, 0.52, 0);
  head.add(...eyes, lamp, stalk);
  const arms = [-0.7, 0.7].map((x) => at(rbox(0.24, 0.62, 0.24, 0.1, color), x, 0.62, 0));
  group.add(body, head, ...arms);
  gsap.to(body.position, { y: 0.66, duration: 1.3, yoyo: true, repeat: -1, ease: 'sine.inOut' });
  gsap.to(head.position, { y: 1.7, duration: 1.3, yoyo: true, repeat: -1, ease: 'sine.inOut', delay: 0.1 });
  const blink = gsap.timeline({ repeat: -1, repeatDelay: 2.6 + Math.random() * 2 });
  for (const eye of eyes) blink.to(eye.scale, { y: 0.1, duration: 0.07, yoyo: true, repeat: 1 }, 0);
  let loop = null;
  return {
    group, head, arms,
    pulse() {
      gsap.fromTo(head.rotation, { z: -0.16 }, { z: 0, duration: 0.5, ease: 'elastic.out(1, 0.45)', overwrite: true });
      gsap.fromTo(lamp.material, { emissiveIntensity: 2.2 }, { emissiveIntensity: 0.2, duration: 0.7 });
      gsap.fromTo(lamp.scale, { x: 1.7, y: 1.7, z: 1.7 }, { x: 1, y: 1, z: 1, duration: 0.5 });
    },
    busy(on) {
      if (on && !loop) {
        loop = gsap.timeline({ repeat: -1 })
          .to(head.rotation, { y: 0.35, duration: 0.7, ease: 'sine.inOut' })
          .to(head.rotation, { y: -0.35, duration: 1.4, ease: 'sine.inOut' })
          .to(head.rotation, { y: 0, duration: 0.7, ease: 'sine.inOut' });
        gsap.to(arms[1].rotation, { x: -0.9, duration: 0.45, yoyo: true, repeat: -1, ease: 'sine.inOut' });
      } else if (!on && loop) {
        loop.kill();
        loop = null;
        gsap.killTweensOf(arms[1].rotation);
        gsap.to([head.rotation, arms[1].rotation], { x: 0, y: 0, duration: 0.3 });
      }
    },
  };
}

/** One page of the playbook: a sheet with a coloured band and a few "lines of text". */
function makePage(bandColor) {
  const page = new THREE.Group();
  page.add(rbox(1.55, 2.1, 0.12, 0.06, COLORS.paper), at(rbox(1.55, 0.34, 0.14, 0.06, bandColor), 0, 0.88, 0));
  for (let i = 0; i < 4; i++) page.add(at(rbox(i === 3 ? 0.7 : 1.1, 0.09, 0.14, 0.03, COLORS.slate), i === 3 ? -0.2 : 0, 0.42 - i * 0.32, 0));
  return page;
}

function makeCard(color = COLORS.cream) {
  return rbox(0.62, 0.07, 0.44, 0.03, color);
}

/** Order results so right and wrong answers are spread evenly rather than arriving in two blocks. */
function interleave(right, wrong) {
  const out = [], total = right + wrong;
  let made = 0;
  for (let i = 1; i <= total; i++) {
    const want = Math.round((i * right) / total);
    out.push(want > made);
    made = want;
  }
  return out;
}

class Set {
  constructor(stage, name, index, camera) {
    this.stage = stage;
    this.name = name;
    this.active = false;
    this.camera = camera;
    this.group = new THREE.Group();
    this.group.position.x = index * GAP;
    this.labels = [];
    const floor = new THREE.Mesh(new THREE.CylinderGeometry(10.5, 10.5, 0.3, 72), mat(COLORS.floor));
    floor.position.y = -0.15;
    floor.receiveShadow = true;
    this.group.add(floor);
    stage.scene.add(this.group);
  }

  label(parent, x, y, z, cls = '') {
    const object = makeLabel(cls);
    object.position.set(x, y, z);
    object.visible = false;
    parent.add(object);
    this.labels.push(object);
    return object;
  }

  showLabels(on) {
    for (const object of this.labels) object.visible = on && !object.userData.off;
  }

  /** Hide or show one label, whatever the set's own visibility. */
  toggle(object, on) {
    object.userData.off = !on;
    object.visible = on && this.labelsOn;
  }
}

// ---- 1. Work: the AI works through cases; a checker marks each right or wrong -----------

class WorkSet extends Set {
  constructor(stage) {
    super(stage, 'work', 0, { pos: [0.3, 7.6, 16.2], target: [0.2, 0.9, 0] });
    const g = this.group;
    g.add(at(rbox(8.6, 0.5, 1.3, 0.12, COLORS.belt), -2.4, 0.25, 0.7));
    this.bot = makeBot(COLORS.blue);
    at(this.bot.group, 0, 0, -0.9);
    g.add(this.bot.group);
    // The playbook the worker follows: four pages on a stand.
    this.book = new THREE.Group();
    at(this.book, -2.5, 0, -1.3);
    this.book.add(at(rbox(2.3, 0.3, 0.9, 0.08, COLORS.ink), 0, 0.15, 0));
    this.pages = PAGES.map((_, i) => {
      const page = makePage(COLORS.blue);
      page.scale.setScalar(0.42);
      at(page, -0.78 + i * 0.52, 0.76, 0);
      this.book.add(page);
      return page;
    });
    g.add(this.book);
    // The checker: an arch over the belt with a lamp that turns green or red.
    const arch = new THREE.Group();
    at(arch, 2.7, 0, 0.7);
    arch.add(at(rbox(0.3, 1.9, 0.3, 0.08, COLORS.ink), 0, 0.95, -0.95), at(rbox(0.3, 1.9, 0.3, 0.08, COLORS.ink), 0, 0.95, 0.95), at(rbox(0.3, 0.3, 2.2, 0.08, COLORS.ink), 0, 1.9, 0));
    this.lamp = at(new THREE.Mesh(new THREE.SphereGeometry(0.24, 20, 14), mat(COLORS.slate, { emissive: COLORS.slate, emissiveIntensity: 0.1 })), 0, 2.28, 0);
    arch.add(this.lamp);
    g.add(arch);
    this.trays = {};
    for (const [key, x, color] of [['right', 4.9, COLORS.green], ['wrong', 7.0, COLORS.red]]) {
      const tray = at(rbox(1.5, 0.16, 1.5, 0.06, COLORS.ink), x, 0.08, 0.7);
      const stack = at(rbox(1.1, 1, 1.1, 0.05, color), x, 0.16, 0.7);
      stack.scale.y = 0.01;
      g.add(tray, stack);
      this.trays[key] = { x, stack, height: 0.01, text: this.label(g, x, 1.2, 0.7, `l3-count l3-${key}`) };
    }
    this.workerText = this.label(g, 0, 2.95, -0.9);
    setLabel(this.workerText, 'AI worker', '', 'task agent');
    this.bookText = this.label(g, -2.5, 2.05, -1.3);
    this.checkerText = this.label(g, 2.7, 3.05, 0.7);
    setLabel(this.checkerText, 'Checker', '', 'verifier');
    this.reset(1);
  }

  reset(versionNo, expected = 0) {
    this.shown = { right: 0, wrong: 0 };
    this.goal = { right: 0, wrong: 0 };
    this.expected = expected;
    this.flying = 0;
    setLabel(this.bookText, `Playbook v${versionNo}`, 'four pages of instructions', 'harness');
    this._draw(false);
  }

  /** Totals so far. In view, cases travel down the belt until the trays catch up; out of view they just update. */
  setCounts(right, wrong, expected = 0) {
    this.goal = { right: Math.max(right, this.goal.right), wrong: Math.max(wrong, this.goal.wrong) };
    this.expected = Math.max(expected, this.expected);
    if (!this.active) {
      this.shown = { ...this.goal };
      this._draw(false);
      return;
    }
    this._pump();
  }

  /** Resolves when every case counted so far has landed in a tray. */
  settled() {
    return new Promise((resolve) => {
      const check = () => (this.pending() + this.flying === 0 || !this.active ? resolve() : gsap.delayedCall(0.2, check));
      check();
    });
  }

  pending() {
    return this.goal.right - this.shown.right + (this.goal.wrong - this.shown.wrong) - this.flying;
  }

  _pump() {
    if (this.pumping) return;
    this.pumping = true;
    const step = () => {
      const backlog = this.pending();
      if (backlog <= 0 || !this.active) {
        this.pumping = false;
        return;
      }
      // Keep the belt readable: act out at most a couple of dozen, count the rest straight in.
      if (backlog > 26) {
        const skip = backlog - 26, rightLeft = this.goal.right - this.shown.right, total = rightLeft + (this.goal.wrong - this.shown.wrong);
        const rightSkip = Math.min(rightLeft, Math.round((skip * rightLeft) / total));
        this.shown.right += rightSkip;
        this.shown.wrong += skip - rightSkip;
        this._draw(true);
      }
      const rightLeft = this.goal.right - this.shown.right - this.flyingRight();
      const wrongLeft = this.goal.wrong - this.shown.wrong - (this.flying - this.flyingRight());
      this._send(rightLeft > 0 && (wrongLeft <= 0 || Math.random() < rightLeft / (rightLeft + wrongLeft)));
      gsap.delayedCall(backlog > 12 ? 0.11 : 0.24, step);
    };
    step();
  }

  flyingRight() {
    return this._flyingRight || 0;
  }

  _send(passed) {
    this.flying += 1;
    this._flyingRight = this.flyingRight() + (passed ? 1 : 0);
    const card = makeCard();
    at(card, -6.9, 0.56, 0.7);
    card.scale.setScalar(0.01);
    this.group.add(card);
    const tray = this.trays[passed ? 'right' : 'wrong'];
    const color = passed ? COLORS.green : COLORS.red;
    const tl = gsap.timeline();
    tl.to(card.scale, { x: 1, y: 1, z: 1, duration: 0.2 }, 0)
      .to(card.position, { x: 0, duration: 0.55, ease: 'power1.inOut' }, 0)
      .call(() => {
        this.bot.pulse();
        const page = this.pages[Math.floor(Math.random() * this.pages.length)];
        gsap.fromTo(page.position, { y: 0.98 }, { y: 0.76, duration: 0.45, ease: 'bounce.out' });
      })
      .to(card.position, { x: 2.7, duration: 0.42, ease: 'power1.inOut' }, '+=0.2')
      .call(() => {
        card.material = mat(color);
        this.lamp.material.color.set(color);
        this.lamp.material.emissive.set(color);
        gsap.fromTo(this.lamp.material, { emissiveIntensity: 2 }, { emissiveIntensity: 0.15, duration: 0.5 });
      })
      .to(card.position, { x: tray.x, duration: 0.45, ease: 'power1.inOut' }, '+=0.05')
      .to(card.position, { y: tray.height + 1.3, duration: 0.22, ease: 'power2.out' }, '<')
      .to(card.position, { y: tray.height + 0.2, duration: 0.23, ease: 'power2.in' }, '>')
      .call(() => {
        this.group.remove(card);
        this.flying -= 1;
        this._flyingRight -= passed ? 1 : 0;
        this.shown[passed ? 'right' : 'wrong'] += 1;
        this._draw(true);
      });
  }

  _draw(animate) {
    const total = this.shown.right + this.shown.wrong;
    const unit = 1.7 / Math.max(this.expected, total, 20);
    for (const key of ['right', 'wrong']) {
      const tray = this.trays[key];
      tray.height = Math.max(0.01, this.shown[key] * unit);
      gsap.to(tray.stack.scale, { y: tray.height, duration: animate ? 0.25 : 0, overwrite: true });
      gsap.to(tray.text.position, { y: tray.height + 0.95, duration: animate ? 0.25 : 0, overwrite: true });
      setLabel(tray.text, String(this.shown[key]), key);
    }
  }
}

// ---- 2. Find the cause: the analyst sorts the wrong cases into piles --------------------

class DiagnoseSet extends Set {
  constructor(stage) {
    super(stage, 'diagnose', 1, { pos: [0.4, 7.8, 18.2], target: [0.4, 1.3, 0] });
    const g = this.group;
    g.add(at(rbox(12.0, 0.5, 2.8, 0.12, COLORS.slate), 1.2, 0.25, 0.3));
    this.bot = makeBot(COLORS.purple);
    at(this.bot.group, -6.6, 0, -0.2);
    const glass = new THREE.Group();
    glass.add(new THREE.Mesh(new THREE.TorusGeometry(0.26, 0.05, 10, 28), mat(COLORS.ink)), at(rbox(0.09, 0.4, 0.09, 0.03, COLORS.ink), 0, -0.44, 0));
    at(glass, 0.72, 1.25, 0.3);
    this.bot.group.add(glass);
    g.add(this.bot.group);
    this.cards = [];
    this.ring = new THREE.Mesh(new THREE.TorusGeometry(1.0, 0.07, 10, 48), mat(COLORS.amber, { emissive: COLORS.amber, emissiveIntensity: 0.5 }));
    this.ring.rotation.x = Math.PI / 2;
    this.ring.visible = false;
    g.add(this.ring);
    this.botText = this.label(g, -6.6, 2.95, -0.2);
    setLabel(this.botText, 'Analyst', '', 'diagnoser agent');
    this.heapText = this.label(g, 1.2, 2.5, 0.3, 'l3-count l3-wrong');
    this.pileTexts = [0, 1, 2, 3].map(() => this.label(g, 0, 0, 0, 'l3-pile'));
    this.clear();
  }

  clear() {
    for (const card of this.cards) this.group.remove(card);
    this.cards = [];
    this.ring.visible = false;
    this.toggle(this.heapText, false);
    for (const text of this.pileTexts) this.toggle(text, false);
    this.bot.busy(false);
  }

  /** The wrong cases arrive as one unsorted heap. */
  showHeap(wrong) {
    this.clear();
    const tl = gsap.timeline();
    const shown = Math.min(wrong, 20);
    for (let i = 0; i < shown; i++) {
      const card = makeCard(COLORS.red);
      this.group.add(card);
      this.cards.push(card);
      const end = { x: 1.2 + (Math.random() - 0.5) * 1.5, y: 0.56 + i * 0.045, z: 0.3 + (Math.random() - 0.5) * 0.9 };
      card.rotation.y = (Math.random() - 0.5) * 1.6;
      if (!this.active) {
        at(card, end.x, end.y, end.z);
        continue;
      }
      at(card, -11, 3.2, 0.3);
      tl.to(card.position, { x: end.x, z: end.z, duration: 0.7, ease: 'power2.out' }, i * 0.05)
        .to(card.position, { y: end.y, duration: 0.7, ease: 'bounce.out' }, i * 0.05);
    }
    setLabel(this.heapText, String(wrong), wrong === 1 ? 'wrong answer' : 'wrong answers');
    this.toggle(this.heapText, true);
    this.bot.busy(true);
    return tl;
  }

  /** piles: [{title, count, fixable, note, tech, target}] (at most four). Cards move from the heap into the piles. */
  showPiles(piles) {
    const tl = gsap.timeline();
    this.bot.busy(false);
    this.toggle(this.heapText, false);
    const total = piles.reduce((sum, pile) => sum + pile.count, 0) || 1;
    const sizes = piles.map((pile) => Math.max(1, Math.min(8, Math.round((pile.count / total) * 18))));
    const need = sizes.reduce((a, b) => a + b, 0);
    while (this.cards.length < need) {
      const card = makeCard(COLORS.red);
      at(card, 1.2, 0.6, 0.3);
      this.group.add(card);
      this.cards.push(card);
    }
    while (this.cards.length > need) this.group.remove(this.cards.pop());
    let next = 0;
    piles.forEach((pile, i) => {
      const x = 1.2 + (i - (piles.length - 1) / 2) * 3.1;
      for (let j = 0; j < sizes[i]; j++) {
        const card = this.cards[next++];
        card.material = mat(pile.fixable ? COLORS.red : COLORS.slate);
        const time = this.active ? 0.2 + i * 0.25 + j * 0.05 : 0;
        const duration = this.active ? 0.55 : 0;
        tl.to(card.position, { x, z: 0.3, duration, ease: 'power2.inOut' }, time)
          .to(card.position, { y: 0.56 + j * 0.085, duration, ease: 'power1.inOut' }, time)
          .to(card.rotation, { y: (Math.random() - 0.5) * 0.3, duration }, time);
      }
      const text = this.pileTexts[i];
      text.position.set(x, 0.56 + sizes[i] * 0.085 + (i % 2 ? 2.2 : 1.05), 0.3);
      text.element.classList.toggle('l3-target', Boolean(pile.target));
      text.element.classList.toggle('l3-dim', !pile.fixable);
      setLabel(text, pile.title, `${pile.count} ${pile.count === 1 ? 'case' : 'cases'} · ${pile.note}`, pile.tech);
      this.toggle(text, true);
      if (pile.target) {
        this.ring.position.set(x, 0.53, 0.3);
        this.ring.visible = true;
        tl.fromTo(this.ring.scale, { x: 0.2, y: 0.2, z: 0.2 }, { x: 1, y: 1, z: 1, duration: this.active ? 0.6 : 0, ease: 'back.out(2)' }, this.active ? 1.2 : 0);
      }
    });
    for (let i = piles.length; i < 4; i++) this.toggle(this.pileTexts[i], false);
    return tl;
  }
}

// ---- 3. Write a fix: the engineer rewrites one page of the playbook --------------------

class FixSet extends Set {
  constructor(stage) {
    super(stage, 'fix', 2, { pos: [0.6, 7.4, 18.4], target: [0.6, 1.6, 0] });
    const g = this.group;
    g.add(at(rbox(9.8, 0.3, 1.5, 0.1, COLORS.ink), -1.55, 0.15, 0));
    this.pages = PAGES.map((info, i) => {
      const page = makePage(COLORS.blue);
      const home = { x: -5.15 + i * 2.4, y: 1.38, z: 0 };
      at(page, home.x, home.y, home.z);
      g.add(page);
      const text = this.label(page, 0, 1.55, 0, 'l3-page');
      setLabel(text, info.title, '', info.tech);
      return { ...info, page, home, text };
    });
    this.trial = makePage(COLORS.amber);
    this.trial.visible = false;
    g.add(this.trial);
    this.trialText = this.label(this.trial, 0, -1.5, 0, 'l3-trial');
    g.add(at(rbox(1.6, 0.9, 1.3, 0.1, COLORS.slate), 7.4, 0.45, 0.4));
    this.bot = makeBot(COLORS.orange);
    at(this.bot.group, 5.6, 0, 0);
    g.add(this.bot.group);
    this.botText = this.label(g, 5.6, 2.95, 0);
    setLabel(this.botText, 'Engineer', '', 'proposer agent');
    this.sparks = [0, 1, 2, 3, 4].map(() => {
      const spark = new THREE.Mesh(new THREE.SphereGeometry(0.07, 10, 8), new THREE.MeshBasicMaterial({ color: COLORS.amber }));
      spark.visible = false;
      g.add(spark);
      return spark;
    });
    this.reset();
  }

  reset() {
    this.picked = null;
    this.sparkLoop?.kill();
    this.sparkLoop = null;
    for (const spark of this.sparks) spark.visible = false;
    for (const entry of this.pages) {
      gsap.killTweensOf([entry.page.position, entry.page.scale]);
      at(entry.page, entry.home.x, entry.home.y, entry.home.z);
      entry.page.scale.setScalar(1);
      entry.text.element.classList.remove('l3-target');
    }
    this.trial.visible = false;
    this.toggle(this.trialText, false);
    this.bot.busy(false);
  }

  /** The page the fix belongs on steps forward; the others step back. */
  pick(pageId) {
    this.reset();
    const tl = gsap.timeline();
    const duration = this.active ? 0.7 : 0;
    for (const entry of this.pages) {
      const mine = entry.id === pageId;
      if (mine) this.picked = entry;
      entry.text.element.classList.toggle('l3-target', mine);
      tl.to(entry.page.position, { z: mine ? 1.5 : -0.5, y: mine ? 1.55 : 1.3, duration, ease: 'power2.out' }, 0)
        .to(entry.page.scale, { x: mine ? 1.12 : 0.9, y: mine ? 1.12 : 0.9, z: 1, duration }, 0);
    }
    return tl;
  }

  busy(on) {
    this.bot.busy(on);
    this.sparkLoop?.kill();
    this.sparkLoop = null;
    for (const spark of this.sparks) spark.visible = false;
    if (!on || !this.picked) return;
    const origin = this.picked.page.position;
    this.sparkLoop = gsap.timeline({ repeat: -1, repeatDelay: 0.5 });
    this.sparks.forEach((spark, i) => {
      const dx = (Math.random() - 0.5) * 1.8, dy = 0.6 + Math.random() * 1.0;
      this.sparkLoop
        .set(spark, { visible: true }, i * 0.12)
        .fromTo(spark.position, { x: origin.x, y: origin.y, z: origin.z + 0.3 }, { x: origin.x + dx, y: origin.y + dy, z: origin.z + 0.6, duration: 0.6, ease: 'power2.out' }, i * 0.12)
        .fromTo(spark.scale, { x: 1, y: 1, z: 1 }, { x: 0.01, y: 0.01, z: 0.01, duration: 0.6 }, i * 0.12);
    });
  }

  /** The rewritten page arrives from the engineer's bench and sits in front of the original. */
  showTrial(lines) {
    this.busy(false);
    const entry = this.picked || this.pages[0];
    const tl = gsap.timeline();
    this.trial.visible = true;
    setLabel(this.trialText, 'Trial page', lines ? `${lines} lines changed` : 'a small rewrite', 'candidate patch');
    this.toggle(this.trialText, true);
    const end = { x: entry.home.x + 1.15, y: 1.5, z: 2.6 };
    if (!this.active) {
      at(this.trial, end.x, end.y, end.z);
      this.trial.rotation.set(0, -0.12, 0);
      return tl;
    }
    at(this.trial, 7.4, 1.6, 0.4);
    this.trial.scale.setScalar(0.3);
    this.trial.rotation.set(0, 1.2, 0);
    tl.to(this.trial.scale, { x: 1.12, y: 1.12, z: 1, duration: 0.5, ease: 'back.out(1.6)' }, 0)
      .to(this.trial.position, { x: end.x, z: end.z, duration: 0.9, ease: 'power2.inOut' }, 0.1)
      .to(this.trial.position, { y: 3.2, duration: 0.45, ease: 'power2.out' }, 0.1)
      .to(this.trial.position, { y: end.y, duration: 0.45, ease: 'bounce.out' }, 0.55)
      .to(this.trial.rotation, { y: -0.12, duration: 0.9, ease: 'power2.inOut' }, 0.1);
    return tl;
  }

  /** The change was refused before any test: the trial page (if any) drops away. */
  refuse() {
    this.busy(false);
    const tl = gsap.timeline();
    if (this.trial.visible && this.active) {
      tl.to(this.trial.rotation, { z: 0.5, duration: 0.3 }).to(this.trial.position, { y: -3, duration: 0.5, ease: 'power2.in' }, '<');
    }
    tl.call(() => this.reset());
    return tl;
  }
}

// ---- 4. Test: the current and the trial playbook take the same exam --------------------

const COLS = 12, CELL = 0.36;

class TestSet extends Set {
  constructor(stage) {
    super(stage, 'test', 3, { pos: [0, 6.6, 19.5], target: [0, 2.7, 0] });
    const g = this.group;
    this.lanes = {};
    for (const [key, x, color] of [['current', -4.0, COLORS.blue], ['trial', 4.0, COLORS.amber]]) {
      const board = new THREE.Group();
      at(board, x, 2.45, 0);
      board.rotation.x = -0.1;
      board.add(rbox(5.1, 4.3, 0.2, 0.12, COLORS.floor), at(rbox(5.1, 0.32, 0.24, 0.1, color), 0, 1.99, 0));
      g.add(board);
      this.lanes[key] = { board, tiles: [], shown: [], queue: [], right: 0, wrong: 0, head: this.label(g, x, 5.3, 0, `l3-lane l3-${key}`), meta: {} };
    }
    this.bot = makeBot(COLORS.teal);
    at(this.bot.group, 0, 0, 1.9);
    this.bot.group.scale.setScalar(0.85);
    const clip = at(rbox(0.5, 0.66, 0.06, 0.03, COLORS.paper), 0.72, 0.95, 0.32);
    this.bot.group.add(clip);
    g.add(this.bot.group);
    this.botText = this.label(g, 0, 2.6, 1.9);
    setLabel(this.botText, 'Examiner', 'same exam for both', 'promotion gate');
    this.stamp = this.label(g, 4.0, 2.6, 0.9, 'l3-stamp');
    this.reset(1, 0);
  }

  reset(versionNo, expected) {
    this.expected = expected || 0;
    this.rows = Math.max(4, Math.min(11, Math.ceil((this.expected || 48) / COLS)));
    this.per = Math.max(1, Math.ceil((this.expected || 1) / (COLS * 11)));
    for (const [key, lane] of Object.entries(this.lanes)) {
      for (const tile of lane.tiles) lane.board.remove(tile);
      Object.assign(lane, { tiles: [], queue: [], right: 0, wrong: 0, shown: 0, goalRight: 0, goalWrong: 0, meta: {} });
      lane.title = key === 'current' ? `Current playbook v${versionNo}` : 'Trial playbook';
      this._head(lane);
    }
    this.toggle(this.stamp, false);
    this.bot.busy(false);
  }

  /** Results so far for one lane. `meta`: {cost, budget}. Squares fill in as results arrive. */
  setCounts(key, right, wrong, meta = {}) {
    const lane = this.lanes[key];
    Object.assign(lane.meta, meta);
    const addRight = Math.max(0, right - lane.goalRight), addWrong = Math.max(0, wrong - lane.goalWrong);
    lane.goalRight += addRight;
    lane.goalWrong += addWrong;
    lane.queue.push(...interleave(addRight, addWrong));
    if (!this.active) {
      while (lane.queue.length) this._tile(lane, lane.queue.shift(), false);
      this._head(lane);
      return;
    }
    this._head(lane);
    this._pump(lane);
  }

  settled() {
    return new Promise((resolve) => {
      const check = () => (Object.values(this.lanes).every((lane) => !lane.queue.length) || !this.active ? resolve() : gsap.delayedCall(0.2, check));
      check();
    });
  }

  _pump(lane) {
    if (lane.pumping) return;
    lane.pumping = true;
    const step = () => {
      if (!lane.queue.length || !this.active) {
        lane.pumping = false;
        return;
      }
      const burst = lane.queue.length > 60 ? 4 : lane.queue.length > 20 ? 2 : 1;
      for (let i = 0; i < burst && lane.queue.length; i++) this._tile(lane, lane.queue.shift(), true);
      this._head(lane);
      this.bot.pulse();
      gsap.delayedCall(0.06, step);
    };
    step();
  }

  _tile(lane, passed, animate) {
    lane[passed ? 'right' : 'wrong'] += 1;
    lane.shown += 1;
    if (lane.shown % this.per !== 0 && this.per > 1) return;
    const index = lane.tiles.length;
    if (index >= COLS * 11) return;
    const tile = rbox(0.29, 0.29, 0.1, 0.05, passed ? COLORS.green : COLORS.red);
    tile.castShadow = false;
    at(tile, ((index % COLS) - (COLS - 1) / 2) * CELL, 1.5 - Math.floor(index / COLS) * CELL, 0.14);
    lane.board.add(tile);
    lane.tiles.push(tile);
    if (animate) gsap.from(tile.scale, { x: 0.01, y: 0.01, z: 0.01, duration: 0.35, ease: 'back.out(2.5)' });
  }

  _head(lane) {
    const total = lane.right + lane.wrong;
    const rate = total ? `${((lane.right / total) * 100).toFixed(total >= 20 ? 1 : 0)}% right` : 'waiting';
    const { cost, budget } = lane.meta;
    const money = cost ? `cost per case ${Math.round(cost / 1000)}k${budget ? ` · budget ${Math.round(budget / 1000)}k` : ''}` : `${total} checked`;
    lane.head.element.classList.toggle('l3-over', Boolean(cost && budget && cost > budget));
    setLabel(lane.head, lane.title, `${rate} · ${money}`);
  }

  /** The examiner's ruling, stamped over the trial board. */
  verdict(passed, text) {
    setLabel(this.stamp, text);
    this.stamp.element.classList.toggle('l3-pass', passed);
    this.stamp.element.classList.toggle('l3-fail', !passed);
    this.toggle(this.stamp, true);
    this.bot.pulse();
    if (!this.active) return gsap.timeline();
    return gsap.timeline().fromTo(this.stamp.userData.inner, { scale: 2.6, opacity: 0, rotate: -18 }, { scale: 1, opacity: 1, rotate: -6, duration: 0.45, ease: 'back.out(1.8)' });
  }
}

// ---- 5. Decide: a better playbook becomes the next step up -----------------------------

const STEP_W = 1.7;

class DecideSet extends Set {
  constructor(stage) {
    super(stage, 'decide', 4, { pos: [0.8, 7.6, 18.5], target: [0.8, 2.0, 0] });
    const g = this.group;
    this.steps = [];
    this.stepTexts = [0, 1, 2, 3, 4, 5].map(() => this.label(g, 0, 0, 0, 'l3-step'));
    this.trial = rbox(STEP_W - 0.15, 1, 2.0, 0.1, COLORS.amber, mat(COLORS.amber, { transparent: true, opacity: 0.9 }));
    this.trial.visible = false;
    g.add(this.trial);
    this.trialText = this.label(g, 0, 0, 0, 'l3-trial');
    this.bot = makeBot(COLORS.blue);
    this.bot.group.scale.setScalar(0.62);
    g.add(this.bot.group);
    // The person who has the final say.
    this.person = new THREE.Group();
    const torso = new THREE.Mesh(new THREE.ConeGeometry(0.62, 1.5, 28), mat(COLORS.ink));
    torso.castShadow = true;
    this.person.add(at(torso, 0, 0.75, 0), at(new THREE.Mesh(new THREE.SphereGeometry(0.36, 24, 16), mat(COLORS.skin)), 0, 1.78, 0));
    at(this.person, 6.6, 0, 1.6);
    g.add(this.person);
    this.personText = this.label(g, 6.6, 2.85, 1.6);
    setLabel(this.personText, 'Approver', '', 'human approval');
    this.confetti = Array.from({ length: 36 }, (_, i) => {
      const bit = rbox(0.14, 0.14, 0.04, 0.02, [COLORS.green, COLORS.amber, COLORS.blue, COLORS.red, COLORS.purple][i % 5]);
      bit.castShadow = false;
      bit.visible = false;
      g.add(bit);
      return bit;
    });
    this.setSteps([]);
  }

  height(rate) {
    return 0.4 + (rate ?? 0) * 3.2;
  }

  x(index, count) {
    return (index - (count + 0.6) / 2) * STEP_W;
  }

  /** chain: [{no, rate}], oldest first, ending with the version in use now. */
  setSteps(chain) {
    const shown = chain.slice(-5);
    this.chain = shown;
    for (const step of this.steps) this.group.remove(step);
    this.steps = shown.map((entry, i) => {
      const height = this.height(entry.rate);
      const step = rbox(STEP_W - 0.15, 1, 2.0, 0.1, i === shown.length - 1 ? COLORS.blue : COLORS.slate);
      step.scale.y = height;
      at(step, this.x(i, shown.length), height / 2, 0);
      this.group.add(step);
      const text = this.stepTexts[i];
      text.position.set(step.position.x, height + (i === shown.length - 1 ? 1.75 : 0.75), 0);
      setLabel(text, `v${entry.no}`, entry.rate == null ? 'not scored yet' : `${(entry.rate * 100).toFixed(1)}% right`);
      text.element.classList.toggle('l3-now', i === shown.length - 1);
      this.toggle(text, true);
      return step;
    });
    for (let i = shown.length; i < this.stepTexts.length; i++) this.toggle(this.stepTexts[i], false);
    const last = this.steps.at(-1);
    this.bot.group.visible = Boolean(last);
    if (last) at(this.bot.group, last.position.x, last.scale.y, 0);
    this.trial.visible = false;
    this.toggle(this.trialText, false);
    this.waiting(false);
  }

  /** The trial playbook stands next to the staircase as a possible next step. */
  showTrial(rate) {
    const count = this.chain.length, height = this.height(rate);
    this.trialSpot = { x: this.x(count, count), height };
    this.trial.material.color.set(COLORS.amber);
    this.trial.material.opacity = 0.9;
    this.trial.rotation.set(0, 0, 0);
    this.trial.visible = true;
    at(this.trial, this.trialSpot.x, height / 2, 0);
    this.trialText.position.set(this.trialSpot.x, height + 0.75, 0);
    setLabel(this.trialText, 'Trial', rate == null ? '' : `${(rate * 100).toFixed(1)}% right`);
    this.toggle(this.trialText, true);
    const tl = gsap.timeline();
    if (this.active) tl.fromTo(this.trial.scale, { y: 0.01 }, { y: height, duration: 0.8, ease: 'back.out(1.4)' }).fromTo(this.trial.position, { y: 0 }, { y: height / 2, duration: 0.8, ease: 'back.out(1.4)' }, 0);
    else this.trial.scale.y = height;
    return tl;
  }

  waiting(on) {
    gsap.killTweensOf(this.person.position);
    this.person.position.y = 0;
    if (on) gsap.to(this.person.position, { y: 0.25, duration: 0.5, yoyo: true, repeat: -1, ease: 'sine.inOut' });
    setLabel(this.personText, 'Approver', on ? 'needs to say yes or no' : '', 'human approval');
  }

  /** Approved: the trial becomes the next step and the worker hops up onto it. */
  release(versionNo) {
    this.waiting(false);
    const tl = gsap.timeline();
    if (!this.trialSpot) return tl;
    const { x, height } = this.trialSpot;
    const color = new THREE.Color(COLORS.green);
    setLabel(this.trialText, `v${versionNo}`, this.trialText.userData.sub.textContent);
    this.trialText.element.classList.add('l3-now');
    if (!this.active) {
      this.trial.material.color.copy(color);
      at(this.bot.group, x, height, 0);
      return tl;
    }
    tl.to(this.trial.material.color, { r: color.r, g: color.g, b: color.b, duration: 0.4 }, 0)
      .to(this.trial.material, { opacity: 1, duration: 0.4 }, 0)
      .to(this.bot.group.position, { x, duration: 0.7, ease: 'power1.inOut' }, 0.3)
      .to(this.bot.group.position, { y: Math.max(height, this.bot.group.position.y) + 1.6, duration: 0.35, ease: 'power2.out' }, 0.3)
      .to(this.bot.group.position, { y: height, duration: 0.35, ease: 'bounce.out' }, 0.65)
      .call(() => this._confetti(x, height + 1.2), [], 0.9);
    return tl;
  }

  /** Not better, or turned down: the trial tips over and is gone. */
  discard() {
    this.waiting(false);
    const tl = gsap.timeline();
    if (!this.trial.visible) return tl;
    setLabel(this.trialText, 'Discarded');
    if (!this.active) {
      this.trial.visible = false;
      this.toggle(this.trialText, false);
      return tl;
    }
    const color = new THREE.Color(COLORS.red);
    tl.to(this.trial.material.color, { r: color.r, g: color.g, b: color.b, duration: 0.3 }, 0)
      .to(this.trial.rotation, { z: -0.5, duration: 0.5, ease: 'power2.in' }, 0.3)
      .to(this.trial.position, { y: -3, x: '+=1.2', duration: 0.7, ease: 'power2.in' }, 0.4)
      .to(this.trial.material, { opacity: 0, duration: 0.5 }, 0.6)
      .call(() => {
        this.trial.visible = false;
        this.toggle(this.trialText, false);
      });
    return tl;
  }

  _confetti(x, y) {
    this.confetti.forEach((bit) => {
      bit.visible = true;
      at(bit, x, y, 0);
      bit.scale.setScalar(1);
      const dx = (Math.random() - 0.5) * 6, dz = (Math.random() - 0.5) * 3, up = 1.5 + Math.random() * 2.5, duration = 1.1 + Math.random() * 0.7;
      gsap.timeline()
        .to(bit.position, { x: x + dx, z: dz, duration, ease: 'power1.out' }, 0)
        .to(bit.position, { y: y + up, duration: duration * 0.35, ease: 'power2.out' }, 0)
        .to(bit.position, { y: 0.1, duration: duration * 0.65, ease: 'power2.in' }, duration * 0.35)
        .to(bit.rotation, { x: Math.random() * 12, y: Math.random() * 12, duration }, 0)
        .to(bit.scale, { x: 0.01, y: 0.01, z: 0.01, duration: 0.3 }, duration)
        .set(bit, { visible: false });
    });
  }
}

// ---- the stage itself ------------------------------------------------------------------

export class Stage {
  constructor(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    host.append(this.renderer.domElement);
    this.labels = new CSS2DRenderer();
    this.labels.domElement.className = 'labels';
    host.append(this.labels.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(COLORS.bg);
    this.scene.fog = new THREE.Fog(COLORS.bg, 26, 62);
    this.camera = new THREE.PerspectiveCamera(34, 1, 0.1, 300);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xcfd8ea, 1.5));
    this.sun = new THREE.DirectionalLight(0xffffff, 2.1);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    Object.assign(this.sun.shadow.camera, { left: -14, right: 14, top: 14, bottom: -14, near: 1, far: 60 });
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.radius = 5;
    this.scene.add(this.sun, this.sun.target);
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(600, 200), mat(COLORS.bg));
    ground.rotation.x = -Math.PI / 2;
    ground.position.y = -0.3;
    ground.receiveShadow = true;
    this.scene.add(ground);

    this.sets = { work: new WorkSet(this), diagnose: new DiagnoseSet(this), fix: new FixSet(this), test: new TestSet(this), decide: new DecideSet(this) };
    this.view = { x: 0, y: 8, z: 16, tx: 0, ty: 1, tz: 0 };
    this.pointer = { x: 0, y: 0 };
    this.current = null;
    window.addEventListener('pointermove', (event) => {
      this.pointer.x = (event.clientX / window.innerWidth - 0.5) * 2;
      this.pointer.y = (event.clientY / window.innerHeight - 0.5) * 2;
    });
    window.addEventListener('resize', () => this.resize());
    this.resize();
    this.focus('work', 0);
    gsap.ticker.add(() => this.render());
  }

  resize() {
    const w = this.host.clientWidth || window.innerWidth, h = this.host.clientHeight || window.innerHeight;
    this.camera.aspect = w / h;
    // The caption bar covers the bottom of the window, so the picture is centred in what is left above it.
    this.camera.setViewOffset(w, h, 0, Math.min(h * 0.12, 90), w, h);
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    if (this.current) this.focus(this.current, 0);
  }

  /** Glide the camera to a set. Returns the tween, so callers can wait for it. */
  focus(name, seconds = 1.6) {
    const next = this.sets[name], previous = this.current ? this.sets[this.current] : null;
    const fit = Math.max(1, 1.6 / this.camera.aspect);  // pull back on narrow windows so the whole set fits
    const [px, py, pz] = next.camera.pos, [tx, ty, tz] = next.camera.target, base = next.group.position.x;
    const goal = { x: base + px, y: ty + (py - ty) * fit, z: pz * fit, tx: base + tx, ty, tz };
    this.current = name;
    next.active = true;
    next.labelsOn = true;
    next.showLabels(true);
    const done = () => {
      if (previous && previous !== next) {
        previous.active = false;
        previous.labelsOn = false;
        previous.showLabels(false);
      }
    };
    if (!seconds || !previous || previous === next) {
      Object.assign(this.view, goal);
      done();
      return gsap.timeline();
    }
    return gsap.to(this.view, { ...goal, duration: seconds, ease: 'power2.inOut', overwrite: true, onComplete: done });
  }

  render() {
    const view = this.view;
    this.camera.position.set(view.x + this.pointer.x * 0.5, view.y - this.pointer.y * 0.25, view.z);
    this.camera.lookAt(view.tx, view.ty, view.tz);
    this.sun.position.set(view.tx + 7, 17, 11);
    this.sun.target.position.set(view.tx, 0, 0);
    this.renderer.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
  }
}
