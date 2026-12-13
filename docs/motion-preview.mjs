// A bounded Roomba subset of the paper's DSL for the interactive SVG preview.
export const INSTRUCTIONS = [
  "Write a Roomba motion program for a 2D simulator. Return JSON with a single program string.",
  "Use + between at most 8 steps. No other syntax or Markdown.",
  "Supported steps: pose(dir=front|back|left|right, t=0…3); hold(t=0…3);",
  "path(base, line, x=meters, y=meters, rep=1…4, spd=0.25…4, hold=0…3);",
  "path(base, arc, r=meters, deg=degrees, rep=1…4, spd=0.25…4, hold=0…3).",
  "For lines, supply x or y or both (-1 to 1 m). For arcs, supply r (0 to 1 m) and deg (-360 to 360°).",
  "A signed pair [-a,a] or ±a oscillates on that axis or angle; r=0 rotates in place. A scalar goes one way.",
  "For a revision preserve the gesture unless asked to change it. Faster: increase spd; sharper: increase amplitude and spd and shorten holds.",
  "Keep the total preview under 25 seconds. Example: path(base, arc, r=0, deg=±30, rep=2, spd=2) + hold(t=0.4).",
].join(" ");

export const PROGRAM_SCHEMA = {
  type: "object", properties: { program: { type: "string" } }, required: ["program"],
};

export const EXAMPLES = {
  shake: "path(base, arc, r=0, deg=±30, rep=3, spd=2.0)",
  beckon: "path(base, line, x=-0.15, spd=3.0)\n+ path(base, arc, r=0, deg=90, spd=2.5)\n+ path(base, arc, r=0, deg=±15, rep=2, spd=2.0)",
  bird: "path(base, arc, r=0.8, deg=360, rep=1, spd=2.5)\n+ path(base, line, x=+0.40, spd=2.5)\n+ path(base, arc, r=0.8, deg=360, rep=1, spd=2.5)",
};

const HEADINGS = { front: 0, back: 180, left: 90, right: -90 };
const NUM = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/;
const KEYS = {
  pose: ["dir", "t"],
  hold: ["t"],
  line: ["x", "y", "rep", "spd", "hold"],
  arc: ["r", "deg", "rep", "spd", "hold"],
};

function number(value, min, max, name) {
  if (!NUM.test(String(value)) || Number(value) < min || Number(value) > max) {
    throw new Error(`${name} must be between ${min} and ${max}.`);
  }
  return Number(value);
}

function span(value, max, name) {
  if (value.startsWith("±")) {
    const a = number(value.slice(1), 0, max, name);
    return [-a, a];
  }
  if (value.startsWith("[") && value.endsWith("]")) {
    const entries = value.slice(1, -1).split(",").map((v) => v.trim());
    if (entries.length === 2) return entries.map((v) => number(v, -max, max, name));
  }
  return number(value, -max, max, name);
}

export function parseProgram(source) {
  if (typeof source !== "string" || source.length > 1400) throw new Error("Use up to 1,400 characters.");
  const pieces = source.trim().split(/\)\s*\+\s*/);
  if (pieces.length > 8) throw new Error("Use at most eight steps.");
  return pieces.map((piece, i) => {
    const expression = i < pieces.length - 1 ? piece + ")" : piece;
    const match = expression.match(/^(pose|path|hold)\s*\(([^()]*)\)$/);
    if (!match) throw new Error(`Step ${i + 1} must use pose(...), path(...), or hold(...).`);
    const tokens = match[2].split(/,(?![^\[]*\])/).map((v) => v.trim()).filter(Boolean);
    let kind = match[1];
    if (kind === "path") {
      const base = tokens.shift();
      kind = tokens.shift();
      if (base !== "base" || (kind !== "line" && kind !== "arc")) throw new Error("Use path(base, line, …) or path(base, arc, …).");
    }
    const params = Object.create(null);
    for (const token of tokens) {
      const argument = token.match(/^([a-z]+)\s*=\s*(.+)$/);
      if (!argument || !KEYS[kind].includes(argument[1]) || Object.hasOwn(params, argument[1])) {
        throw new Error(`Invalid or repeated parameter in step ${i + 1}: ${token}.`);
      }
      params[argument[1]] = argument[2];
    }
    if (kind === "pose") {
      const dir = params.dir ?? "front";
      if (!Object.hasOwn(HEADINGS, dir)) throw new Error("Use front, back, left or right for dir.");
      return { kind, dir, t: number(params.t ?? 0.6, 0, 3, "t") };
    }
    if (kind === "hold") return { kind, t: number(params.t ?? 1, 0, 3, "t") };
    const step = {
      kind, spd: number(params.spd ?? 1, 0.25, 4, "spd"),
      rep: number(params.rep ?? 1, 1, 4, "rep"), hold: number(params.hold ?? 0, 0, 3, "hold"),
    };
    if (!Number.isInteger(step.rep)) throw new Error("rep must be a whole number.");
    if (kind === "arc") {
      if (!params.r || !params.deg) throw new Error("An arc requires r and deg.");
      return { ...step, r: number(params.r, 0, 1, "r"), deg: span(params.deg, 360, "deg") };
    }
    if (!params.x && !params.y) throw new Error("A line requires x or y.");
    return { ...step, x: span(params.x ?? "0", 1, "x"), y: span(params.y ?? "0", 1, "y") };
  });
}

const rad = (degrees) => degrees * Math.PI / 180;
const round = (value) => Number(value.toFixed(3));
const clamp = (value, limit) => Math.min(limit, Math.max(-limit, value));
const ease = (t) => (1 - Math.cos(Math.PI * t)) / 2;
const mix = (a, b, t) => a + (b - a) * t;
const cycleLength = (values) => 2 * Math.abs(values[1] - values[0]);

function orderedOscillation(pair, cycle) {
  const p = (cycle % 1) * 3;
  const stops = [0, ...pair, 0];
  const i = Math.floor(p);
  return mix(stops[i], stops[i + 1], ease(p - i));
}

export function trajectory(steps) {
  let x = 0, y = 0, yaw = 0, time = 0;
  const points = [{ x, y, yaw, time }];
  function segment(duration, transform) {
    if (time + duration > 25) throw new Error("Preview exceeds 25 seconds. Shorten the path or raise spd.");
    const frames = Math.max(1, Math.ceil(duration * 30));
    for (let i = 1; i <= frames; i++) {
      const t = i / frames;
      points.push({ ...transform(t), time: time + duration * t });
    }
    time += duration;
    ({ x, y, yaw } = points.at(-1));
  }
  const pause = (seconds) => { if (seconds > 0) segment(seconds, () => ({ x, y, yaw })); };
  pause(0.5);
  for (const step of steps) {
    if (step.kind === "hold") {
      pause(step.t);
    } else if (step.kind === "pose") {
      const delta = ((HEADINGS[step.dir] - yaw + 540) % 360 + 360) % 360 - 180;
      if (delta) segment(Math.max(0.12, Math.min(0.5, step.t)), (t) => ({ x, y, yaw: yaw + delta * t }));
      pause(step.t);
    } else if (step.kind === "line") {
      const distance = (v) => Array.isArray(v) ? cycleLength(v) : Math.abs(v);
      const offset = (v, t) => Array.isArray(v)
        ? (v[0] + v[1]) / 2 + (v[1] - v[0]) / 2 * Math.sin(t * step.rep * 2 * Math.PI)
        : v * step.rep * t;
      const length = Math.hypot(distance(step.x), distance(step.y)) * step.rep;
      if (length) segment(Math.max(0.08, length / (0.3 * step.spd)), (t) => ({
        x: x + offset(step.x, t), y: y + offset(step.y, t), yaw,
      }));
      pause(step.hold);
    } else {
      const degrees = Array.isArray(step.deg) ? cycleLength(step.deg) : Math.abs(step.deg);
      const length = step.rep * (step.r ? step.r * rad(degrees) : degrees / 600);
      if (length) segment(Math.max(0.12, length / (0.3 * step.spd)), (t) => {
        const delta = Array.isArray(step.deg) ? orderedOscillation(step.deg, t * step.rep) : step.deg * step.rep * t;
        return {
          x: x + step.r * (Math.sin(rad(yaw + delta)) - Math.sin(rad(yaw))),
          y: y - step.r * (Math.cos(rad(yaw + delta)) - Math.cos(rad(yaw))),
          yaw: yaw + delta,
        };
      });
      pause(step.hold);
    }
  }
  pause(0.5);
  return points;
}

export function adjustProgram(steps, style) {
  if (style !== "faster" && style !== "angrier") throw new Error("Unknown motion preset.");
  const sharp = style === "angrier";
  const amplitude = (value, max) => {
    const update = (v) => round(clamp(v * (sharp ? 1.25 : 1), max));
    return Array.isArray(value) ? `[${value.map(update).join(",")}]` : update(value);
  };
  const pause = (v) => round(v * (sharp ? 0.65 : 0.8));
  return steps.map((step) => {
    if (step.kind === "hold") return `hold(t=${pause(step.t)})`;
    if (step.kind === "pose") return `pose(dir=${step.dir}, t=${pause(step.t)})`;
    const args = step.kind === "line"
      ? `x=${amplitude(step.x, 1)}, y=${amplitude(step.y, 1)}`
      : `r=${step.r}, deg=${amplitude(step.deg, 360)}`;
    const speed = round(Math.min(4, step.spd * (sharp ? 1.6 : 1.35)));
    return `path(base, ${step.kind}, ${args}, rep=${step.rep}, spd=${speed}, hold=${pause(step.hold)})`;
  }).join("\n+ ");
}
