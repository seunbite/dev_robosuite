import { adjustProgram, INSTRUCTIONS, parseProgram, trajectory } from "./motion-preview.mjs";

export const ROBOTS = {
  humanoid: { name: "Unitree G1", arms: 2, head: true, torso: true, base: false },
  tiago: { name: "TIAGo", arms: 2, head: true, torso: true, base: true },
  single_arm: { name: "KUKA IIWA", arms: 1, head: false, torso: false, base: false },
  stretch: { name: "Hello Robot Stretch", arms: 1, head: true, torso: true, base: true },
  roomba: { name: "Roomba", arms: 0, head: false, torso: false, base: true },
};

export function instructionsFor(robot) {
  if (robot === "roomba") return INSTRUCTIONS;
  const body = ROBOTS[robot];
  return [
    `Write a Motion Program for a schematic preview of ${body.name}. Return JSON with a single program string.`,
    "Use + between at most 8 steps. No Markdown. Stay under 25 seconds.",
    "pose(dir=front|back|in|out|up|down|still, grip=horiz|vert, x=0–100, y=0–100, z=0–100, elbow=T|F, t=0–3).",
    body.arms === 2 ? "Use left_arm=mirror for a two-arm pose." : "",
    body.head ? "Use pose(head=center|up|down|left|right) or move(head, pan|tilt, degrees)." : "",
    body.torso ? "Use pose(torso=low|mid|high) or move(torso, height, low|mid|high)." : "",
    "move(shoulder|elbow|wrist, x|y|z, degrees, rep=1–4, spd=0.25–4, hold=0–3).",
    "path(ee, line, axis=x|y|z, dist=meters) or path(ee, arc, plane=xy|xz|yz, r=meters, sweep=degrees).",
    body.base ? "path(base, line, x=meters, y=meters) or path(base, arc, r=meters, deg=degrees) can move the base." : "",
    "Use hold(t=0–3). A signed pair [-a,a] or ±a oscillates. Keep move angles within ±180°, path radius within 1 m and line distance within ±1 m.",
    "For revisions preserve the gesture unless asked to change it. Faster raises spd. Sharper increases stroke and reduces holds.",
  ].filter(Boolean).join(" ");
}

const enumValue = (s, options) => options.includes(s);
const num = (s, lo, hi) => /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(s) && +s >= lo && +s <= hi;
const limits = { t: [0, 3], hold: [0, 3], rep: [1, 4], spd: [0.25, 6], x: [0, 100], y: [0, 100], z: [0, 100] };
const dirs = ["front", "back", "in", "out", "up", "down", "left", "right", "still"];
const heights = ["low", "mid", "high", "tall"];
const grippers = ["horiz", "vert", "horizontal", "vertical", "open", "close", "closed", "pinch"];

function numeric(s, lo, hi, key) {
  if (!num(s, lo, hi)) throw new Error(`${key} must be between ${lo} and ${hi}.`);
  return Number(s);
}

function interval(s, max, key) {
  s = s.trim().replace(/°$/, "");
  if (s.startsWith("±")) {
    const a = numeric(s.slice(1), 0, max, key);
    return [-a, a];
  }
  if (s.startsWith("[") && s.endsWith("]")) {
    const pair = s.slice(1, -1).split(",").map((x) => numeric(x.trim(), -max, max, key));
    if (pair.length === 2) return pair;
    if (pair.length === 1) return pair[0];
  }
  return numeric(s, -max, max, key);
}

export function parseRobotProgram(source, robot) {
  if (!Object.hasOwn(ROBOTS, robot)) throw new Error("Choose a supported robot.");
  if (robot === "roomba") return parseProgram(source);
  if (typeof source !== "string" || source.length > 1400) throw new Error("Use up to 1,400 characters.");
  const body = ROBOTS[robot];
  const steps = source.trim().split(/(?<=\))\s*\+\s*/);
  if (steps.length > 8) throw new Error("Use at most eight steps.");
  return steps.map((step, i) => {
    const expression = step.match(/^(pose|move|path|hold)\s*\(([^()]*)\)$/);
    if (!expression) throw new Error(`Step ${i + 1}: use pose, move, path, or hold.`);
    const kind = expression[1];
    const tokens = expression[2].split(/,(?![^\[]*\])/).map((t) => t.trim());
    const args = Object.create(null);
    const parts = [];
    for (const token of tokens) {
      const match = token.match(/^([a-z_]+)\s*=\s*(.+)$/);
      if (!match && token) { parts.push(token); continue; }
      if (!match || Object.hasOwn(args, match[1])) throw new Error(`Invalid argument in step ${i + 1}.`);
      args[match[1]] = match[2];
    }
    const keys = (allowed) => {
      const bad = Object.keys(args).find((k) => !allowed.includes(k));
      if (bad) throw new Error(`Unsupported ${kind} parameter: ${bad}.`);
    };
    const value = (k, fallback) => args[k] === undefined ? fallback : numeric(args[k], ...limits[k], k);
    if (kind === "hold" || kind === "pose") {
      keys(kind === "hold" ? ["t"] : ["t", "dir", "grip", "x", "y", "z", "elbow", "head", "torso", "left_arm", "spd"]);
      if (parts.length) throw new Error(`Use named arguments for ${kind}.`);
      const pose = { ...args };
      for (const k of ["x", "y", "z", "spd"]) if (k in pose) pose[k] = value(k);
      if (pose.dir && !enumValue(pose.dir, dirs)) throw new Error("Unrecognized arm direction.");
      if (pose.grip) {
        const [grip, palm, extra] = pose.grip.split("|");
        if (!enumValue(grip, grippers) || extra || (palm && !/^palm(up|down|in|out|front|back)$/.test(palm))) {
          throw new Error("Unrecognized grip or palm orientation.");
        }
      }
      if (pose.elbow && !/^[TF]$/.test(pose.elbow)) throw new Error("Use elbow=T or elbow=F.");
      if (pose.head && (!body.head || !enumValue(pose.head, ["center", "left", "right", "up", "down"]))) throw new Error("This head pose is unavailable.");
      if (pose.torso && (!body.torso || !enumValue(pose.torso, heights))) throw new Error("This torso pose is unavailable.");
      if (pose.left_arm && (body.arms !== 2 || !enumValue(pose.left_arm, ["mirror", "still"]))) throw new Error("This second-arm pose is unavailable.");
      return { kind, pose, t: value("t", kind === "pose" ? 0.6 : 1), source: step };
    }
    const timing = { spd: value("spd", 1), rep: value("rep", 1), hold: value("hold", 0) };
    if (!Number.isInteger(timing.rep)) throw new Error("rep must be a whole number.");
    if (args.order && !enumValue(args.order, ["together", "sequential"])) throw new Error("Unknown movement order.");
    if (kind === "move") {
      keys(["spd", "rep", "hold", "order", "axis", "dist"]);
      const [joint, axis = args.axis, amount = args.dist] = parts;
      if (parts.length > 3 || !amount) throw new Error("Specify move(joint, axis, amount).");
      if (joint === "torso" && body.torso && axis === "height" && enumValue(amount, heights)) {
        return { kind, joint, axis, amount, ...timing, source: step };
      }
      const allowed = joint === "head" && body.head ? ["pan", "tilt"]
        : joint === "torso" && body.torso ? ["pan", "tilt", "x", "y", "z"]
          : enumValue(joint, ["shoulder", "elbow", "wrist"]) ? ["x", "y", "z"] : [];
      if (!allowed.includes(axis)) throw new Error(`The ${joint} / ${axis} motion is unavailable on ${body.name}.`);
      return { kind, joint, axis, amount: interval(amount, 180, "angle"), ...timing, source: step };
    }
    const [carrier, shape] = parts;
    if (parts.length !== 2 || !enumValue(shape, ["line", "arc"]) ||
        (carrier !== "ee" && (carrier !== "base" || !body.base))) throw new Error(`Unsupported path on ${body.name}.`);
    keys(["spd", "rep", "hold", "order", ...(shape === "line" && carrier === "base" ? ["x", "y"]
      : shape === "line" ? ["axis", "dist"] : ["r", "deg", "sweep", ...(carrier === "ee" ? ["plane"] : [])])]);
    if (shape === "line") {
      if (carrier === "base" && !args.x && !args.y) throw new Error("Use x or y on a base line.");
      if (carrier === "ee" && (!enumValue(args.axis, ["x", "y", "z"]) || !args.dist)) throw new Error("Use axis and dist on an end-effector line.");
      const axes = carrier === "base" ? { x: interval(args.x || "0", 1, "x"), y: interval(args.y || "0", 1, "y") }
        : { [args.axis]: interval(args.dist, 1, "dist") };
      return { kind, carrier, shape, axes, ...timing, source: step };
    }
    const plane = carrier === "base" ? "xy" : args.plane || "xz";
    if (!enumValue(plane, ["xy", "xz", "yz"])) throw new Error("Use an xy, xz, or yz arc plane.");
    const radius = numeric(args.r ?? "", 0, 1, "r");
    const angle = interval(args.sweep ?? args.deg ?? "", 720, "sweep");
    return { kind, carrier, shape, plane, radius, angle, ...timing, source: step };
  });
}

const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
const mix = (a, b, t) => a + (b - a) * t;
const radians = (v) => v * Math.PI / 180;
const height = { low: -19, mid: 0, high: 22, tall: 22 };
const aim = {
  front: [48, 2, 0], back: [-30, 3, -3], in: [15, -44, 18], out: [4, 57, -4],
  up: [10, 10, 68], down: [4, 7, -62], left: [4, -57, 0], right: [4, 57, 0],
  still: [0, 4, -52],
};
const axes = ["x", "y", "z"];
const smooth = (t) => (1 - Math.cos(Math.PI * t)) / 2;
const extent = (n) => Array.isArray(n) ? 2 * Math.abs(n[1] - n[0]) : Math.abs(n);

function oscillation(value, t, rep) {
  if (!Array.isArray(value)) return value * rep * t;
  const phase = (t * rep % 1) * 3;
  const values = [0, ...value, 0];
  const i = Math.floor(phase);
  return mix(values[i], values[i + 1], smooth(phase - i));
}

function neutral() {
  return { x: 0, y: 0, yaw: 0, armX: 0, armY: 4, armZ: -52, elbow: 0.3, wrist: 0,
    pan: 0, tilt: 0, shoulder: 0, lift: 0, mirror: 0 };
}

function poseTarget(state, pose) {
  const target = { ...state };
  if (pose.dir) [target.armX, target.armY, target.armZ] = aim[pose.dir];
  if (pose.x !== undefined) target.armX += (pose.x - 50) * 0.55;
  if (pose.y !== undefined) target.armY += (pose.y - 50) * 0.48;
  if (pose.z !== undefined) target.armZ = mix(target.armZ, (pose.z - 50) * 1.4, 0.55);
  if (pose.elbow) target.elbow = pose.elbow === "T" ? 0.8 : 0.14;
  if (pose.left_arm) target.mirror = pose.left_arm === "mirror" ? 1 : 0;
  if (pose.grip) {
    const [grip, palm] = pose.grip.split("|");
    const angle = { palmup: -25, palmdown: 25, palmfront: -55, palmback: 55, palmin: -75, palmout: 75 };
    target.wrist = (grip.startsWith("vert") ? 75 : 0) + (angle[palm] ?? 0);
  }
  if (pose.head) {
    target.pan = { left: 34, right: -34 }[pose.head] || 0;
    target.tilt = { up: 22, down: -22 }[pose.head] || 0;
  }
  if (pose.torso) target.lift = height[pose.torso];
  return target;
}

export function compilePreview(source, robot) {
  const steps = parseRobotProgram(source, robot);
  if (robot === "roomba") return trajectory(steps);
  let state = neutral();
  let time = 0;
  const frames = [{ ...state, time }];
  function segment(duration, frame) {
    if (time + duration > 25) throw new Error("Preview exceeds 25 seconds. Shorten a path or raise spd.");
    if (duration <= 0) return;
    const count = Math.ceil(duration * 30);
    for (let i = 1; i <= count; i++) frames.push({ ...frame(i / count), time: time + duration * i / count });
    state = frames.at(-1);
    time += duration;
  }
  const pause = (t) => segment(t, () => state);
  const blend = (target, t) => Object.fromEntries(Object.keys(neutral()).map((key) => [key, mix(state[key], target[key], t)]));
  pause(0.25);
  for (const step of steps) {
    if (step.kind === "hold") { pause(step.t); continue; }
    if (step.kind === "pose") {
      const target = poseTarget(state, step.pose);
      segment(Math.max(0.12, step.t / (step.pose.spd || 1)), (t) => blend(target, smooth(t)));
      continue;
    }
    if (step.kind === "move") {
      const duration = Math.max(0.15, 0.5 * step.rep / step.spd);
      segment(duration, (t) => {
        if (step.axis === "height") return { ...state, lift: mix(state.lift, height[step.amount], smooth(t)) };
        const n = oscillation(step.amount, Array.isArray(step.amount) ? t : smooth(t), step.rep);
        if (step.joint === "head") return { ...state, [step.axis]: state[step.axis] + n };
        if (step.joint === "torso") return { ...state, shoulder: state.shoulder + n * 0.5 };
        if (step.joint === "wrist" || step.joint === "elbow") {
          return { ...state, wrist: state.wrist + n, elbow: clamp(state.elbow + n * 0.008, 0, 1),
            armZ: state.armZ + n * (step.joint === "elbow" ? 0.5 : 0.15) };
        }
        const key = "arm" + step.axis.toUpperCase();
        return { ...state, [key]: state[key] + n * 1.05, shoulder: state.shoulder + n * 0.22 };
      });
    } else {
      const magnitude = step.shape === "line" ? Math.hypot(...Object.values(step.axes).map(extent))
        : (step.radius || 0.095) * radians(extent(step.angle));
      const duration = Math.max(0.12, magnitude * step.rep / (0.3 * step.spd));
      segment(duration, (t) => {
        const arc = step.shape === "arc" ? oscillation(step.angle, t, step.rep) : 0;
        const facing = step.carrier === "base" ? radians(state.yaw) : 0;
        const offset = step.shape === "line" ? Object.fromEntries(
          Object.entries(step.axes).map(([axis, v]) => [axis, oscillation(v, t, step.rep)]),
        ) : {
          [step.plane[0]]: step.radius * (Math.sin(facing + radians(arc)) - Math.sin(facing)),
          [step.plane[1]]: -step.radius * (Math.cos(facing + radians(arc)) - Math.cos(facing)),
        };
        if (step.carrier === "base") return { ...state, x: state.x + (offset.x || 0), y: state.y + (offset.y || 0), yaw: state.yaw + arc };
        return { ...state, ...Object.fromEntries(axes.map((axis) => {
          const name = "arm" + axis.toUpperCase();
          return [name, state[name] + 142 * (offset[axis] || 0)];
        })) };
      });
    }
    pause(step.hold);
  }
  pause(0.25);
  return frames;
}

export function applyPreset(source, robot, style) {
  const steps = parseRobotProgram(source, robot);
  if (robot === "roomba") return adjustProgram(steps, style);
  const sharp = style === "angrier";
  const round = (n) => Number(n.toFixed(3));
  const amplitude = (n, max) => {
    const a = (v) => round(clamp(v * (sharp ? 1.25 : 1), -max, max));
    return Array.isArray(n) ? `[${n.map(a).join(",")}]` : a(n);
  };
  const shorter = (n) => round(n * (sharp ? 0.65 : 0.8));
  return steps.map((s) => {
    if (s.kind === "hold") return `hold(t=${shorter(s.t)})`;
    if (s.kind === "pose") {
      const { t, ...pose } = s.pose;
      const args = Object.entries(pose).map(([key, val]) => `${key}=${val}`);
      return `pose(${[...args, `t=${shorter(s.t)}`].join(", ")})`;
    }
    const timing = `rep=${s.rep}, spd=${round(Math.min(6, s.spd * (sharp ? 1.6 : 1.35)))}, hold=${shorter(s.hold)}`;
    if (s.kind === "move") {
      const amount = typeof s.amount === "string" ? s.amount : amplitude(s.amount, 180);
      return `move(${s.joint}, ${s.axis}, ${amount}, ${timing})`;
    }
    let args;
    if (s.shape === "arc") args = s.carrier === "base"
      ? `r=${s.radius}, deg=${amplitude(s.angle, 720)}`
      : `plane=${s.plane}, r=${s.radius}, sweep=${amplitude(s.angle, 720)}`;
    else if (s.carrier === "base") args = Object.entries(s.axes).map(([axis, v]) => `${axis}=${amplitude(v, 1)}`).join(", ");
    else {
      const [[axis, v]] = Object.entries(s.axes);
      args = `axis=${axis}, dist=${amplitude(v, 1)}`;
    }
    return `path(${s.carrier}, ${s.shape}, ${args}, ${timing})`;
  }).join("\n+ ");
}
