(() => {
  // docs/motion-preview.mjs
  var INSTRUCTIONS = [
    "Write a Roomba motion program for a 2D simulator. Return JSON with a single program string.",
    "Use + between at most 8 steps. No other syntax or Markdown.",
    "Supported steps: pose(dir=front|back|left|right, t=0\u20263); hold(t=0\u20263);",
    "path(base, line, x=meters, y=meters, rep=1\u20264, spd=0.25\u20264, hold=0\u20263);",
    "path(base, arc, r=meters, deg=degrees, rep=1\u20264, spd=0.25\u20264, hold=0\u20263).",
    "For lines, supply x or y or both (-1 to 1 m). For arcs, supply r (0 to 1 m) and deg (-360 to 360\xB0).",
    "A signed pair [-a,a] or \xB1a oscillates on that axis or angle; r=0 rotates in place. A scalar goes one way.",
    "For a revision preserve the gesture unless asked to change it. Faster: increase spd; sharper: increase amplitude and spd and shorten holds.",
    "Keep the total preview under 25 seconds. Example: path(base, arc, r=0, deg=\xB130, rep=2, spd=2) + hold(t=0.4)."
  ].join(" ");
  var PROGRAM_SCHEMA = {
    type: "object",
    properties: {
      program: {
        type: "string"
      }
    },
    required: [
      "program"
    ]
  };
  var HEADINGS = {
    front: 0,
    back: 180,
    left: 90,
    right: -90
  };
  var NUM = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/;
  var KEYS = {
    pose: [
      "dir",
      "t"
    ],
    hold: [
      "t"
    ],
    line: [
      "x",
      "y",
      "rep",
      "spd",
      "hold"
    ],
    arc: [
      "r",
      "deg",
      "rep",
      "spd",
      "hold"
    ]
  };
  function number(value, min, max, name) {
    if (!NUM.test(String(value)) || Number(value) < min || Number(value) > max) {
      throw new Error(`${name} must be between ${min} and ${max}.`);
    }
    return Number(value);
  }
  function span(value, max, name) {
    value = value.replace(/°$/, "");
    if (value.startsWith("\xB1")) {
      const a = number(value.slice(1), 0, max, name);
      return [
        -a,
        a
      ];
    }
    if (value.startsWith("[") && value.endsWith("]")) {
      const entries = value.slice(1, -1).split(",").map((v) => v.trim());
      if (entries.length === 1) return number(entries[0], -max, max, name);
      if (entries.length === 2) return entries.map((v) => number(v, -max, max, name));
    }
    return number(value, -max, max, name);
  }
  function parseProgram(source) {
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
        if (base !== "base" || kind !== "line" && kind !== "arc") throw new Error("Use path(base, line, \u2026) or path(base, arc, \u2026).");
      }
      const params = /* @__PURE__ */ Object.create(null);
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
        return {
          kind,
          dir,
          t: number(params.t ?? 0.6, 0, 3, "t")
        };
      }
      if (kind === "hold") return {
        kind,
        t: number(params.t ?? 1, 0, 3, "t")
      };
      const step = {
        kind,
        spd: Math.max(0.25, number(params.spd ?? 1, 0.2, 4, "spd")),
        rep: number(params.rep ?? 1, 1, 4, "rep"),
        hold: number(params.hold ?? 0, 0, 3, "hold")
      };
      if (!Number.isInteger(step.rep)) throw new Error("rep must be a whole number.");
      if (kind === "arc") {
        if (!params.r || !params.deg) throw new Error("An arc requires r and deg.");
        return {
          ...step,
          r: number(params.r, 0, 1, "r"),
          deg: span(params.deg, 720, "deg")
        };
      }
      if (!params.x && !params.y) throw new Error("A line requires x or y.");
      return {
        ...step,
        x: span(params.x ?? "0", 1, "x"),
        y: span(params.y ?? "0", 1, "y")
      };
    });
  }
  var rad = (degrees) => degrees * Math.PI / 180;
  var round = (value) => Number(value.toFixed(3));
  var clamp = (value, limit) => Math.min(limit, Math.max(-limit, value));
  var ease = (t) => (1 - Math.cos(Math.PI * t)) / 2;
  var mix = (a, b, t) => a + (b - a) * t;
  var cycleLength = (values) => 2 * Math.abs(values[1] - values[0]);
  function orderedOscillation(pair, cycle) {
    const p = cycle % 1 * 3;
    const stops = [
      0,
      ...pair,
      0
    ];
    const i = Math.floor(p);
    return mix(stops[i], stops[i + 1], ease(p - i));
  }
  function trajectory(steps) {
    let x = 0, y = 0, yaw = 0, time = 0;
    const points = [
      {
        x,
        y,
        yaw,
        time
      }
    ];
    function segment(duration, transform) {
      if (time + duration > 25) throw new Error("Preview exceeds 25 seconds. Shorten the path or raise spd.");
      const frames = Math.max(1, Math.ceil(duration * 30));
      for (let i = 1; i <= frames; i++) {
        const t = i / frames;
        points.push({
          ...transform(t),
          time: time + duration * t
        });
      }
      time += duration;
      ({ x, y, yaw } = points.at(-1));
    }
    const pause = (seconds) => {
      if (seconds > 0) segment(seconds, () => ({
        x,
        y,
        yaw
      }));
    };
    pause(0.5);
    for (const step of steps) {
      if (step.kind === "hold") {
        pause(step.t);
      } else if (step.kind === "pose") {
        const delta = ((HEADINGS[step.dir] - yaw + 540) % 360 + 360) % 360 - 180;
        if (delta) segment(Math.max(0.12, Math.min(0.5, step.t)), (t) => ({
          x,
          y,
          yaw: yaw + delta * t
        }));
        pause(step.t);
      } else if (step.kind === "line") {
        const distance = (v) => Array.isArray(v) ? cycleLength(v) : Math.abs(v);
        const offset = (v, t) => Array.isArray(v) ? (v[0] + v[1]) / 2 + (v[1] - v[0]) / 2 * Math.sin(t * step.rep * 2 * Math.PI) : v * step.rep * t;
        const length = Math.hypot(distance(step.x), distance(step.y)) * step.rep;
        if (length) segment(Math.max(0.08, length / (0.3 * step.spd)), (t) => ({
          x: x + offset(step.x, t),
          y: y + offset(step.y, t),
          yaw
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
            yaw: yaw + delta
          };
        });
        pause(step.hold);
      }
    }
    pause(0.5);
    return points;
  }
  function adjustProgram(steps, style) {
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
      const args = step.kind === "line" ? `x=${amplitude(step.x, 1)}, y=${amplitude(step.y, 1)}` : `r=${step.r}, deg=${amplitude(step.deg, 720)}`;
      const speed = round(Math.min(4, step.spd * (sharp ? 1.6 : 1.35)));
      return `path(base, ${step.kind}, ${args}, rep=${step.rep}, spd=${speed}, hold=${pause(step.hold)})`;
    }).join("\n+ ");
  }

  // docs/playground-examples.mjs
  var EXAMPLES = [
    {
      "id": "beckon_come_here",
      "label": "Beckon",
      "meaning": "Extend the arm forward and repeatedly pull the hand inward toward the body.",
      "programs": {
        "humanoid": "pose(dir=front, grip=vert|palmin, z=80, x=60)\n+ move(wrist, x, [-35,+35],\n  rep=3, spd=3.5, hold=0.1)",
        "tiago": "pose(dir=front, grip=vert, z=60, x=70, elbow=T) + move(wrist, y, [-40, 5], rep=3, spd=2.5, hold=0.1)",
        "single_arm": "pose(dir=front, grip=vert, z=60) + move(shoulder, x, [-25,25], rep=3, spd=2.0, hold=0)",
        "stretch": "pose(dir=front, grip=horiz, z=65, x=50) + path(base, line, x=-0.15, spd=2.8) + move(elbow, y, [-40, 5], rep=3, spd=2.0, hold=0.25)",
        "roomba": "path(base, line, x=-0.15, spd=3.0) + path(base, arc, r=0, deg=90, spd=2.5) + path(base, arc, r=0, deg=\xB115, rep=2, spd=2.0)"
      }
    },
    {
      "id": "nod_yes",
      "label": "Nod yes",
      "meaning": "Repeatedly tilt the head downward and upward in a rhythmic motion.",
      "programs": {
        "humanoid": "pose(head=center, torso=mid)\n+ move(head, tilt, [-22,22],\n  rep=3, spd=1.5, hold=0.1)",
        "tiago": "pose(head=center, torso=mid)\n+ move(head, tilt, [-22,22],\n  rep=3, spd=1.5, hold=0.1)",
        "single_arm": "pose(dir=front, grip=horiz, y=50) + move(shoulder, z, [-25,25], rep=3, spd=1.5, hold=0.1)",
        "stretch": "pose(head=center, torso=mid) + move(head, tilt, [20, 0], rep=2, spd=1.5, hold=0.1)",
        "roomba": "path(base, line, x=\xB10.15,\n  rep=3, spd=2.0)"
      }
    },
    {
      "id": "shake_head_no",
      "label": "Shake no",
      "meaning": "Repeatedly rotate the head side-to-side to indicate disagreement.",
      "programs": {
        "humanoid": "pose(head=center, torso=mid)\n+ move(head, pan, [-25,25],\n  rep=3, spd=2.0, hold=0.1)",
        "tiago": "pose(head=center, torso=mid)\n+ move(head, pan, [-25,25],\n  rep=3, spd=2.0, hold=0.1)",
        "single_arm": "pose(dir=front, grip=vert, y=50, z=70) + move(wrist, y, \xB130, rep=2, spd=2.8)",
        "stretch": "pose(dir=still, torso=mid) + move(head, pan, [-30, 30], rep=2, spd=2.2, hold=0.1)",
        "roomba": "path(base, arc, r=0,\n  deg=\xB130, rep=3, spd=2.0)"
      }
    },
    {
      "id": "draw_circle_repeat",
      "label": "Draw a circle",
      "meaning": "Repeatedly trace a circular motion in the air with the hand.",
      "programs": {
        "humanoid": "pose(dir=front, grip=vert,\n  z=60, elbow=T)\n+ path(ee, arc, plane=xz,\n  r=0.12, sweep=360\xB0, rep=2, spd=1.5)",
        "tiago": "pose(dir=front, grip=vert,\n  z=60, elbow=T)\n+ path(ee, arc, plane=yz,\n  r=0.12, sweep=360\xB0, rep=2, spd=1.5)",
        "single_arm": "pose(dir=front, grip=vert, z=60) + path(ee, arc, plane=yz, r=0.12, sweep=360\xB0, rep=2, spd=2)",
        "stretch": "pose(dir=front, grip=vert, z=65, x=40) + path(ee, arc, plane=yz, r=0.05, sweep=360, rep=2, spd=1.4)",
        "roomba": "path(base, arc,\n  r=0.4, deg=360\xB0,\n  rep=2, spd=1.5)"
      }
    },
    {
      "id": "fist_pump",
      "label": "Fist pump",
      "meaning": "Raise the arm with a clenched fist in a short upward thrust.",
      "programs": {
        "humanoid": "pose(dir=up, grip=vert|palmin, z=60, y=60, x=75, torso=mid) + move(shoulder, z, [+35], rep=1, spd=3.5, hold=0.6)",
        "tiago": "pose(dir=up, grip=vert, torso=mid, x=75, y=60, z=80) + move(shoulder, z, [+30], rep=1, spd=3.5, hold=0.6)",
        "single_arm": "pose(dir=up, grip=vert) + move(shoulder, z, [+35], rep=1, spd=3.5, hold=0.6)",
        "stretch": "pose(dir=up, grip=vert, torso=high, z=85, x=15) + move(shoulder, z, [+20, -20], rep=1, spd=3.0, hold=0.6)",
        "roomba": "path(base, line, x=[0.4], spd=4.0, rep=1, hold=0.6)"
      }
    },
    {
      "id": "point_self",
      "label": "Point at yourself",
      "meaning": "Direct the hand or finger toward the robot\u2019s own body or chest area.",
      "programs": {
        "humanoid": "pose(dir=back, grip=horiz, y=70, z=80, x=90) + hold(t=1.5)",
        "tiago": "pose(dir=back, grip=vert, z=60)\n+ hold(t=1.5)",
        "single_arm": "pose(dir=back, grip=vert, z=40) + hold(t=1.5)",
        "stretch": "pose(dir=back, grip=vert, elbow=T, x=20, z=55) + path(ee, line, axis=x, dist=-0.05, spd=1.8) + hold(t=1.2)",
        "roomba": "path(base, arc, r=0, deg=180, spd=1.5, hold=1.5)"
      }
    },
    {
      "id": "cover_yawn_sleepy",
      "label": "Cover a yawn",
      "meaning": "Open mouth wide and cover it (Sleepy / Yawn).",
      "programs": {
        "humanoid": "pose(head=up, dir=up, grip=horiz,\n  z=65, x=70, y=50, torso=mid)\n+ move(head, tilt, +15, spd=0.5, hold=1.0)\n+ move(torso, height, low, spd=0.6)",
        "tiago": "pose(dir=in, grip=horiz, z=60, y=75, x=70, torso=mid) + move(torso, height, high, spd=1.2, hold=0.25) + move(torso, height, mid, spd=0.8) + hold(t=1.5)",
        "single_arm": "pose(grip=horiz, dir=up, y=50, z=75, x=60, spd=0.7) + path(ee, line, axis=z, dist=+0.08, spd=0.5) + path(ee, line, axis=z, dist=-0.2, spd=0.5) + hold(t=1.0)",
        "stretch": "pose(dir=front, grip=horiz, z=60, x=25) + path(ee, arc, plane=xz, r=0.15, sweep=90, spd=0.6) + move(head, tilt, -20, spd=0.5) + path(ee, line, axis=z, dist=-0.15, spd=0.25) + hold(t=1.0)",
        "roomba": "pose(dir=front) + path(base, arc, r=0.4, deg=10, spd=1) + path(base, arc, r=0.4, deg=-25, spd=0.5) + path(base, arc, r=0.4, deg=-10, spd=0.2, hold=1.5)"
      }
    },
    {
      "id": "rub_eye_tired",
      "label": "Rub an eye",
      "meaning": "Rub the eye area repeatedly with the hand to express fatigue.",
      "programs": {
        "humanoid": "pose(dir=in, grip=vert, z=80, y=50, x=75)\n+ path(ee, arc, plane=yz,\n  r=0.03, sweep=360\xB0, rep=3, spd=1.5)",
        "tiago": "pose(dir=in, grip=vert, z=62, y=70, x=70) + path(ee, arc, plane=yz, r=0.03, sweep=360\xB0, rep=3, spd=0.8)",
        "single_arm": "pose(dir=in, grip=vert, z=80) + path(ee, line, axis=z, dist=\xB10.05, rep=3, spd=1, hold=0)",
        "stretch": "pose(dir=in, grip=vert, torso=high, z=90) + path(ee, arc, plane=yz, r=0.02, sweep=360, rep=3, spd=1.2) + path(ee, line, axis=z, dist=-0.12, spd=0.25) + hold(t=0.8)",
        "roomba": "path(base, line, y=\xB10.05, rep=3, spd=1.5) + path(base, arc, r=0.4, deg=-20, spd=0.2, hold=1.5)"
      }
    },
    {
      "id": "point_you",
      "label": "Point at you",
      "meaning": "Extend the arm and orient the finger or palm toward another person or object.",
      "programs": {
        "humanoid": "pose(dir=front, grip=vert, z=50,\n  elbow=F)\n+ hold(t=1.5)",
        "tiago": "pose(dir=front, grip=vert, z=50,\n  elbow=F)\n+ hold(t=1.5)",
        "single_arm": "pose(dir=front, grip=vert, z=50) + hold(t=1.5)",
        "stretch": "pose(dir=front, grip=vert, torso=mid, z=60, x=30, elbow=F) + path(ee, line, axis=x, dist=+0.12, spd=2.0) + hold(t=1.3)",
        "roomba": "hold(t=0.5)"
      }
    },
    {
      "id": "stop_palm_out",
      "label": "Stop, palm out",
      "meaning": "Raise the palm outward toward the target and hold the position firmly.",
      "programs": {
        "humanoid": "pose(dir=up, grip=horiz|palmfront, z=60)\n+ hold(t=1.5)",
        "tiago": "pose(dir=up, grip=horiz, z=60, elbow=F) +  move(shoulder, z, [+15], rep=1, spd=3.5, hold=1.5)",
        "single_arm": "pose(dir=front, grip=horiz, z=60) + path(ee, line, axis=x, dist=+0.10, rep=1, spd=1.5, hold=0.2) + hold(t=1.5)",
        "stretch": "pose(dir=front, grip=horiz, torso=high, z=80, x=25) + path(base, arc, r=0, deg=\xB112, rep=2, spd=2.0) + path(base, line, x=0.18, spd=2.4) + hold(t=1.5)",
        "roomba": "path(base, arc, r=0, deg=\xB115, rep=2, spd=2.0) + path(base, line, x=0.2, spd=2.5) + hold(t=1.5)"
      }
    },
    {
      "id": "salute",
      "label": "Salute",
      "meaning": "Raise the hand to the forehead in a brief formal acknowledgment.",
      "programs": {
        "humanoid": "pose(dir=in, grip=horiz|palmdown, z=80, y=50, x=40, elbow=T) + path(ee, line, axis=x, dist=-0.10, rep=1, spd=3.5, hold=0.2) + move(elbow, z, +20, spd=2.5, hold=0.2) + hold(t=1.2)",
        "tiago": "pose(dir=up, grip=vert, z=65, y=50, x=50, torso=mid) + path(ee, line, axis=x, dist=-0.10, rep=1, spd=3.5, hold=0.2) + hold(t=1.2)",
        "single_arm": "pose(dir=up, grip=horiz) + hold(t=1.2)",
        "stretch": "pose(dir=in, grip=horiz, torso=mid, z=60, x=10) + path(ee, line, axis=z, dist=+0.30, spd=2.5) + hold(t=1.5)",
        "roomba": "path(base, line, x=+0.25, spd=2.0) + path(base, arc, r=0, deg=45, spd=3.0) + hold(t=2.0)"
      }
    },
    {
      "id": "highfive_invite",
      "label": "Invite a high five",
      "meaning": "Raise the palm outward at shoulder level and hold to invite contact.",
      "programs": {
        "humanoid": "pose(dir=up, grip=horiz|palmfront) + path(ee, line, axis=x, dist=0.10, rep=1, spd=1.2, hold=0.2) + hold(t=1.5)",
        "tiago": "pose(dir=front, grip=horiz, z=55, y=50, x=85, elbow=F) + path(ee, line, axis=x, dist=0.20, rep=1, spd=1.5, hold=0.2) + hold(t=1.5)",
        "single_arm": "pose(dir=up, grip=horiz, z=70) + move(shoulder, x, 10, rep=1, spd=2.0, hold=1.5)",
        "stretch": "pose(dir=front, grip=horiz, z=60, torso=mid) + pose(dir=up, grip=horiz, torso=high, z=80, x=25) + path(ee, line, axis=x, dist=0.15, spd=1.5) + hold(t=1.5)",
        "roomba": "path(base, arc, r=0, deg=360, spd=2.5) + path(base, line, x=+0.30, spd=2.0) + hold(t=1.5)"
      }
    },
    {
      "id": "shrug_idk",
      "label": "Shrug",
      "meaning": "Raise the shoulders slightly while loosening the arms to express uncertainty.",
      "programs": {
        "humanoid": "pose(dir=out, grip=horiz|palmup, z=30, y=40, left_arm=mirror, torso=mid) + move(shoulder, z, [+20,-20], rep=1, spd=1.0, hold=0.8)",
        "tiago": "pose(dir=out, grip=horiz, z=50, y=30, left_arm=mirror, torso=mid) + move(shoulder, z, [+20,-20], rep=1, spd=1.0, hold=0.8)",
        "single_arm": "pose(dir=out, grip=horiz, z=50) + move(shoulder, z, [+20,-20], rep=1, spd=1.0, hold=0.8)",
        "stretch": "pose(dir=out, grip=horiz, torso=mid, z=50) + move(torso, height, high, spd=2.0, hold=0.4) + move(shoulder, z, [+15, -15], rep=1, spd=1.5, hold=0.3) + move(torso, height, mid, spd=1.5) + pose(dir=in, grip=horiz, torso=mid)",
        "roomba": "path(base, arc, r=0, deg=+150, spd=1.2) + path(base, arc, r=0, deg=\xB135, rep=3, spd=1.5)"
      }
    },
    {
      "id": "air_quotes",
      "label": "Air quotes",
      "meaning": "Repeatedly flex index and middle fingers on both hands to indicate quotation.",
      "programs": {
        "humanoid": "pose(dir=front, grip=horiz|palmdown, z=70, x=80, y=60, left_arm=mirror) + move(wrist, z, [-20,20], rep=2, spd=2.0, hold=0.1)",
        "tiago": "pose(dir=front, grip=horiz, z=60, x=75, y=60, left_arm=mirror, elbow=T) + move(wrist, z, [-15,15], rep=2, spd=2.5, hold=0.1)",
        "single_arm": "pose(dir=front, grip=horiz, y=40, z=75, elbow=T, spd=1.2) + move(wrist, z, \xB115, rep=2, spd=3.0, hold=0.15) + hold(t=0.4) + move(wrist, z, \xB115, rep=2, spd=3.0, hold=0.15) + hold(t=0.4)",
        "stretch": "pose(dir=front, grip=vert, torso=high, z=85) + move(wrist, z, [-10, 10], rep=2, spd=3.2, hold=0.1) + hold(t=0.4) + move(wrist, z, [-10, 10], rep=2, spd=3.2, hold=0.1) + hold(t=0.4)",
        "roomba": "path(base, line, x=\xB10.05, rep=2, spd=2.5) + hold(t=0.4) + path(base, line, x=\xB10.05, rep=2, spd=2.5) + hold(t=0.5)"
      }
    },
    {
      "id": "facepalm",
      "label": "Facepalm",
      "meaning": "Bring the palm to the face in a quick covering motion.",
      "programs": {
        "humanoid": "pose(dir=in, grip=horiz|palmback, z=80, y=75, x=65, elbow=T) + path(ee, line, axis=x, dist=-0.05, spd=3.5) + move(head, tilt, -25, spd=0.7) + move(torso, height, low, spd=0.7) + hold(t=1.2)",
        "tiago": "pose(head=up, dir=up, grip=horiz, z=70, x=70, y=65, torso=mid) + move(head, tilt, +15, spd=0.5, hold=1.0)",
        "single_arm": "pose(dir=in, grip=vertical, z=80) + path(ee, line, axis=z, dist=+0.05, spd=0.4, hold=1.0)",
        "stretch": "pose(dir=back, grip=horiz, torso=high, z=50) + hold(t=0.8) + move(head, tilt, -30, spd=0.7) + move(torso, height, high, spd=0.6)",
        "roomba": "path(base, arc, r=0.3, deg=180, spd=1.4) + path(base, line, x=+0.05, spd=0.4) + path(base, arc, r=0, deg=\xB110, rep=3, spd=2.0) + hold(t=1.0)"
      }
    }
  ];

  // docs/robot-program.mjs
  var ROBOTS = {
    humanoid: {
      name: "Unitree G1",
      arms: 2,
      head: true,
      torso: true,
      base: false
    },
    tiago: {
      name: "TIAGo",
      arms: 2,
      head: true,
      torso: true,
      base: true
    },
    single_arm: {
      name: "KUKA IIWA",
      arms: 1,
      head: false,
      torso: false,
      base: false
    },
    stretch: {
      name: "Hello Robot Stretch",
      arms: 1,
      head: true,
      torso: true,
      base: true
    },
    roomba: {
      name: "Roomba",
      arms: 0,
      head: false,
      torso: false,
      base: true
    }
  };
  function instructionsFor(robot) {
    if (robot === "roomba") return INSTRUCTIONS;
    const body = ROBOTS[robot];
    return [
      `Write a Motion Program for a schematic preview of ${body.name}. Return JSON with a single program string.`,
      "Use + between at most 8 steps. No Markdown. Stay under 25 seconds.",
      "pose(dir=front|back|in|out|up|down|still, grip=horiz|vert, x=0\u2013100, y=0\u2013100, z=0\u2013100, elbow=T|F, t=0\u20133).",
      body.arms === 2 ? "Use left_arm=mirror for a two-arm pose." : "",
      body.head ? "Use pose(head=center|up|down|left|right) or move(head, pan|tilt, degrees)." : "",
      body.torso ? "Use pose(torso=low|mid|high) or move(torso, height, low|mid|high)." : "",
      "move(shoulder|elbow|wrist, x|y|z, degrees, rep=1\u20134, spd=0.25\u20134, hold=0\u20133).",
      "path(ee, line, axis=x|y|z, dist=meters) or path(ee, arc, plane=xy|xz|yz, r=meters, sweep=degrees).",
      body.base ? "path(base, line, x=meters, y=meters) or path(base, arc, r=meters, deg=degrees) can move the base." : "",
      "Use hold(t=0\u20133). A signed pair [-a,a] or \xB1a oscillates. Keep move angles within \xB1180\xB0, path radius within 1 m and line distance within \xB11 m.",
      "For revisions preserve the gesture unless asked to change it. Faster raises spd. Sharper increases stroke and reduces holds."
    ].filter(Boolean).join(" ");
  }
  var enumValue = (s, options) => options.includes(s);
  var num = (s, lo, hi) => /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(s) && +s >= lo && +s <= hi;
  var limits = {
    t: [
      0,
      3
    ],
    hold: [
      0,
      3
    ],
    rep: [
      1,
      4
    ],
    spd: [
      0.25,
      6
    ],
    x: [
      0,
      100
    ],
    y: [
      0,
      100
    ],
    z: [
      0,
      100
    ]
  };
  var dirs = [
    "front",
    "back",
    "in",
    "out",
    "up",
    "down",
    "left",
    "right",
    "still"
  ];
  var heights = [
    "low",
    "mid",
    "high",
    "tall"
  ];
  var grippers = [
    "horiz",
    "vert",
    "horizontal",
    "vertical",
    "open",
    "close",
    "closed",
    "pinch"
  ];
  function numeric(s, lo, hi, key) {
    if (!num(s, lo, hi)) throw new Error(`${key} must be between ${lo} and ${hi}.`);
    return Number(s);
  }
  function interval(s, max, key) {
    s = s.trim().replace(/°$/, "");
    if (s.startsWith("\xB1")) {
      const a = numeric(s.slice(1), 0, max, key);
      return [
        -a,
        a
      ];
    }
    if (s.startsWith("[") && s.endsWith("]")) {
      const pair = s.slice(1, -1).split(",").map((x) => numeric(x.trim(), -max, max, key));
      if (pair.length === 2) return pair;
      if (pair.length === 1) return pair[0];
    }
    return numeric(s, -max, max, key);
  }
  function parseRobotProgram(source, robot) {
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
      const args = /* @__PURE__ */ Object.create(null);
      const parts = [];
      for (const token of tokens) {
        const match = token.match(/^([a-z_]+)\s*=\s*(.+)$/);
        if (!match && token) {
          parts.push(token);
          continue;
        }
        if (!match || Object.hasOwn(args, match[1])) throw new Error(`Invalid argument in step ${i + 1}.`);
        args[match[1]] = match[2];
      }
      const keys = (allowed) => {
        const bad = Object.keys(args).find((k) => !allowed.includes(k));
        if (bad) throw new Error(`Unsupported ${kind} parameter: ${bad}.`);
      };
      const value = (k, fallback) => args[k] === void 0 ? fallback : numeric(args[k], ...limits[k], k);
      if (kind === "hold" || kind === "pose") {
        keys(kind === "hold" ? [
          "t"
        ] : [
          "t",
          "dir",
          "grip",
          "x",
          "y",
          "z",
          "elbow",
          "head",
          "torso",
          "left_arm",
          "spd"
        ]);
        if (parts.length) throw new Error(`Use named arguments for ${kind}.`);
        const pose = {
          ...args
        };
        for (const k of [
          "x",
          "y",
          "z",
          "spd"
        ]) if (k in pose) pose[k] = value(k);
        if (pose.dir && !enumValue(pose.dir, dirs)) throw new Error("Unrecognized arm direction.");
        if (pose.grip) {
          const [grip, palm, extra] = pose.grip.split("|");
          if (!enumValue(grip, grippers) || extra || palm && !/^palm(up|down|in|out|front|back)$/.test(palm)) {
            throw new Error("Unrecognized grip or palm orientation.");
          }
        }
        if (pose.elbow && !/^[TF]$/.test(pose.elbow)) throw new Error("Use elbow=T or elbow=F.");
        if (pose.head && (!body.head || !enumValue(pose.head, [
          "center",
          "left",
          "right",
          "up",
          "down"
        ]))) throw new Error("This head pose is unavailable.");
        if (pose.torso && (!body.torso || !enumValue(pose.torso, heights))) throw new Error("This torso pose is unavailable.");
        if (pose.left_arm && (body.arms !== 2 || !enumValue(pose.left_arm, [
          "mirror",
          "still"
        ]))) throw new Error("This second-arm pose is unavailable.");
        return {
          kind,
          pose,
          t: value("t", kind === "pose" ? 0.6 : 1),
          source: step
        };
      }
      const timing = {
        spd: value("spd", 1),
        rep: value("rep", 1),
        hold: value("hold", 0)
      };
      if (!Number.isInteger(timing.rep)) throw new Error("rep must be a whole number.");
      if (args.order && !enumValue(args.order, [
        "together",
        "sequential"
      ])) throw new Error("Unknown movement order.");
      if (kind === "move") {
        keys([
          "spd",
          "rep",
          "hold",
          "order",
          "axis",
          "dist"
        ]);
        const [joint, axis = args.axis, amount = args.dist] = parts;
        if (parts.length > 3 || !amount) throw new Error("Specify move(joint, axis, amount).");
        if (joint === "torso" && body.torso && axis === "height" && enumValue(amount, heights)) {
          return {
            kind,
            joint,
            axis,
            amount,
            ...timing,
            source: step
          };
        }
        const allowed = joint === "head" && body.head ? [
          "pan",
          "tilt"
        ] : joint === "torso" && body.torso ? [
          "pan",
          "tilt",
          "x",
          "y",
          "z"
        ] : enumValue(joint, [
          "shoulder",
          "elbow",
          "wrist"
        ]) ? [
          "x",
          "y",
          "z"
        ] : [];
        if (!allowed.includes(axis)) throw new Error(`The ${joint} / ${axis} motion is unavailable on ${body.name}.`);
        return {
          kind,
          joint,
          axis,
          amount: interval(amount, 180, "angle"),
          ...timing,
          source: step
        };
      }
      const [carrier, shape] = parts;
      if (parts.length !== 2 || !enumValue(shape, [
        "line",
        "arc"
      ]) || carrier !== "ee" && (carrier !== "base" || !body.base)) throw new Error(`Unsupported path on ${body.name}.`);
      keys([
        "spd",
        "rep",
        "hold",
        "order",
        ...shape === "line" && carrier === "base" ? [
          "x",
          "y"
        ] : shape === "line" ? [
          "axis",
          "dist"
        ] : [
          "r",
          "deg",
          "sweep",
          ...carrier === "ee" ? [
            "plane"
          ] : []
        ]
      ]);
      if (shape === "line") {
        if (carrier === "base" && !args.x && !args.y) throw new Error("Use x or y on a base line.");
        if (carrier === "ee" && (!enumValue(args.axis, [
          "x",
          "y",
          "z"
        ]) || !args.dist)) throw new Error("Use axis and dist on an end-effector line.");
        const axes2 = carrier === "base" ? {
          x: interval(args.x || "0", 1, "x"),
          y: interval(args.y || "0", 1, "y")
        } : {
          [args.axis]: interval(args.dist, 1, "dist")
        };
        return {
          kind,
          carrier,
          shape,
          axes: axes2,
          ...timing,
          source: step
        };
      }
      const plane = carrier === "base" ? "xy" : args.plane || "xz";
      if (!enumValue(plane, [
        "xy",
        "xz",
        "yz"
      ])) throw new Error("Use an xy, xz, or yz arc plane.");
      const radius = numeric(args.r ?? "", 0, 1, "r");
      const angle = interval(args.sweep ?? args.deg ?? "", 720, "sweep");
      return {
        kind,
        carrier,
        shape,
        plane,
        radius,
        angle,
        ...timing,
        source: step
      };
    });
  }
  var clamp2 = (v, min, max) => Math.min(max, Math.max(min, v));
  var mix2 = (a, b, t) => a + (b - a) * t;
  var radians = (v) => v * Math.PI / 180;
  var height = {
    low: -19,
    mid: 0,
    high: 22,
    tall: 22
  };
  var aim = {
    front: [
      48,
      2,
      0
    ],
    back: [
      -30,
      3,
      -3
    ],
    in: [
      15,
      -44,
      18
    ],
    out: [
      4,
      57,
      -4
    ],
    up: [
      10,
      10,
      68
    ],
    down: [
      4,
      7,
      -62
    ],
    left: [
      4,
      -57,
      0
    ],
    right: [
      4,
      57,
      0
    ],
    still: [
      0,
      4,
      -52
    ]
  };
  var axes = [
    "x",
    "y",
    "z"
  ];
  var smooth = (t) => (1 - Math.cos(Math.PI * t)) / 2;
  var extent = (n) => Array.isArray(n) ? 2 * Math.abs(n[1] - n[0]) : Math.abs(n);
  function oscillation(value, t, rep) {
    if (!Array.isArray(value)) return value * rep * t;
    const phase = t * rep % 1 * 3;
    const values = [
      0,
      ...value,
      0
    ];
    const i = Math.floor(phase);
    return mix2(values[i], values[i + 1], smooth(phase - i));
  }
  function neutral() {
    return {
      x: 0,
      y: 0,
      yaw: 0,
      armX: 0,
      armY: 4,
      armZ: -52,
      elbow: 0.3,
      wrist: 0,
      pan: 0,
      tilt: 0,
      shoulder: 0,
      lift: 0,
      mirror: 0
    };
  }
  function poseTarget(state, pose) {
    const target = {
      ...state
    };
    if (pose.dir) [target.armX, target.armY, target.armZ] = aim[pose.dir];
    if (pose.x !== void 0) target.armX += (pose.x - 50) * 0.55;
    if (pose.y !== void 0) target.armY += (pose.y - 50) * 0.48;
    if (pose.z !== void 0) target.armZ = mix2(target.armZ, (pose.z - 50) * 1.4, 0.55);
    if (pose.elbow) target.elbow = pose.elbow === "T" ? 0.8 : 0.14;
    if (pose.left_arm) target.mirror = pose.left_arm === "mirror" ? 1 : 0;
    if (pose.grip) {
      const [grip, palm] = pose.grip.split("|");
      const angle = {
        palmup: -25,
        palmdown: 25,
        palmfront: -55,
        palmback: 55,
        palmin: -75,
        palmout: 75
      };
      target.wrist = (grip.startsWith("vert") ? 75 : 0) + (angle[palm] ?? 0);
    }
    if (pose.head) {
      target.pan = {
        left: 34,
        right: -34
      }[pose.head] || 0;
      target.tilt = {
        up: 22,
        down: -22
      }[pose.head] || 0;
    }
    if (pose.torso) target.lift = height[pose.torso];
    return target;
  }
  function compilePreview(source, robot) {
    const steps = parseRobotProgram(source, robot);
    if (robot === "roomba") return trajectory(steps);
    let state = neutral();
    let time = 0;
    const frames = [
      {
        ...state,
        time
      }
    ];
    function segment(duration, frame) {
      if (time + duration > 25) throw new Error("Preview exceeds 25 seconds. Shorten a path or raise spd.");
      if (duration <= 0) return;
      const count = Math.ceil(duration * 30);
      for (let i = 1; i <= count; i++) frames.push({
        ...frame(i / count),
        time: time + duration * i / count
      });
      state = frames.at(-1);
      time += duration;
    }
    const pause = (t) => segment(t, () => state);
    const blend = (target, t) => Object.fromEntries(Object.keys(neutral()).map((key) => [
      key,
      mix2(state[key], target[key], t)
    ]));
    pause(0.25);
    for (const step of steps) {
      if (step.kind === "hold") {
        pause(step.t);
        continue;
      }
      if (step.kind === "pose") {
        const target = poseTarget(state, step.pose);
        segment(Math.max(0.12, step.t / (step.pose.spd || 1)), (t) => blend(target, smooth(t)));
        continue;
      }
      if (step.kind === "move") {
        const duration = Math.max(0.15, 0.5 * step.rep / step.spd);
        segment(duration, (t) => {
          if (step.axis === "height") return {
            ...state,
            lift: mix2(state.lift, height[step.amount], smooth(t))
          };
          const n = oscillation(step.amount, Array.isArray(step.amount) ? t : smooth(t), step.rep);
          if (step.joint === "head") return {
            ...state,
            [step.axis]: state[step.axis] + n
          };
          if (step.joint === "torso") return {
            ...state,
            shoulder: state.shoulder + n * 0.5
          };
          if (step.joint === "wrist" || step.joint === "elbow") {
            return {
              ...state,
              wrist: state.wrist + n,
              elbow: clamp2(state.elbow + n * 8e-3, 0, 1),
              armZ: state.armZ + n * (step.joint === "elbow" ? 0.5 : 0.15)
            };
          }
          const key = "arm" + step.axis.toUpperCase();
          return {
            ...state,
            [key]: state[key] + n * 1.05,
            shoulder: state.shoulder + n * 0.22
          };
        });
      } else {
        const magnitude = step.shape === "line" ? Math.hypot(...Object.values(step.axes).map(extent)) : (step.radius || 0.095) * radians(extent(step.angle));
        const duration = Math.max(0.12, magnitude * step.rep / (0.3 * step.spd));
        segment(duration, (t) => {
          const arc = step.shape === "arc" ? oscillation(step.angle, t, step.rep) : 0;
          const facing = step.carrier === "base" ? radians(state.yaw) : 0;
          const offset = step.shape === "line" ? Object.fromEntries(Object.entries(step.axes).map(([axis, v]) => [
            axis,
            oscillation(v, t, step.rep)
          ])) : {
            [step.plane[0]]: step.radius * (Math.sin(facing + radians(arc)) - Math.sin(facing)),
            [step.plane[1]]: -step.radius * (Math.cos(facing + radians(arc)) - Math.cos(facing))
          };
          if (step.carrier === "base") return {
            ...state,
            x: state.x + (offset.x || 0),
            y: state.y + (offset.y || 0),
            yaw: state.yaw + arc
          };
          return {
            ...state,
            ...Object.fromEntries(axes.map((axis) => {
              const name = "arm" + axis.toUpperCase();
              return [
                name,
                state[name] + 142 * (offset[axis] || 0)
              ];
            }))
          };
        });
      }
      pause(step.hold);
    }
    pause(0.25);
    return frames;
  }
  function applyPreset(source, robot, style) {
    const steps = parseRobotProgram(source, robot);
    if (robot === "roomba") return adjustProgram(steps, style);
    const sharp = style === "angrier";
    const round2 = (n) => Number(n.toFixed(3));
    const amplitude = (n, max) => {
      const a = (v) => round2(clamp2(v * (sharp ? 1.25 : 1), -max, max));
      return Array.isArray(n) ? `[${n.map(a).join(",")}]` : a(n);
    };
    const shorter = (n) => round2(n * (sharp ? 0.65 : 0.8));
    return steps.map((s) => {
      if (s.kind === "hold") return `hold(t=${shorter(s.t)})`;
      if (s.kind === "pose") {
        const { t, ...pose } = s.pose;
        const args2 = Object.entries(pose).map(([key, val]) => `${key}=${val}`);
        return `pose(${[
          ...args2,
          `t=${shorter(s.t)}`
        ].join(", ")})`;
      }
      const timing = `rep=${s.rep}, spd=${round2(Math.min(6, s.spd * (sharp ? 1.6 : 1.35)))}, hold=${shorter(s.hold)}`;
      if (s.kind === "move") {
        const amount = typeof s.amount === "string" ? s.amount : amplitude(s.amount, 180);
        return `move(${s.joint}, ${s.axis}, ${amount}, ${timing})`;
      }
      let args;
      if (s.shape === "arc") args = s.carrier === "base" ? `r=${s.radius}, deg=${amplitude(s.angle, 720)}` : `plane=${s.plane}, r=${s.radius}, sweep=${amplitude(s.angle, 720)}`;
      else if (s.carrier === "base") args = Object.entries(s.axes).map(([axis, v]) => `${axis}=${amplitude(v, 1)}`).join(", ");
      else {
        const [[axis, v]] = Object.entries(s.axes);
        args = `axis=${axis}, dist=${amplitude(v, 1)}`;
      }
      return `path(${s.carrier}, ${s.shape}, ${args}, ${timing})`;
    }).join("\n+ ");
  }

  // docs/playground.mjs
  var $ = (id) => document.getElementById(id);
  var editor = $("program");
  var status = $("program-status");
  var aiStatus = $("ai-status");
  var reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  var endpoint = document.querySelector('meta[name="motion-api"]')?.content;
  var robotSelect = $("robot-type");
  var gestureSelect = $("gesture-example");
  var preview = $("motion-preview");
  var renderAvailability = $("render-availability");
  var robotMediaName = { humanoid: "g1", tiago: "tiago", single_arm: "iiwa", stretch: "stretch", roomba: "roomba" };
  var aiMode = null;
  var busy = false;
  var editVersion = 0;
  var renderReady = false;
  var rendering = false;
  var renderedUrl;
  function report(message, error = false) {
    status.textContent = message;
    status.classList.toggle("is-error", error);
  }
  async function render(source) {
    if (rendering || !renderReady) return;
    const robot = robotSelect.value;
    const requestedVersion = editVersion;
    let timeout;
    try {
      compilePreview(source, robot);
      rendering = true;
      $("render-program").disabled = true;
      report(`Rendering ${ROBOTS[robot].name} in MuJoCo\u2026`);
      timeout = AbortSignal.timeout(68e3);
      const response = await fetch("/api/render", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ robot, program: source }),
        signal: timeout
      });
      if (!response.ok) {
        const { error } = await response.json();
        throw new Error(error);
      }
      const gif = await response.blob();
      if (requestedVersion !== editVersion) return;
      if (renderedUrl) URL.revokeObjectURL(renderedUrl);
      renderedUrl = URL.createObjectURL(gif);
      preview.src = renderedUrl;
      preview.hidden = false;
      preview.alt = `MuJoCo render of your program on ${ROBOTS[robot].name}`;
      $("preview-caption").textContent = `${ROBOTS[robot].name} \xB7 Your MuJoCo render`;
      report("Your MuJoCo render is ready.");
    } catch (error) {
      if (requestedVersion === editVersion) report(timeout?.aborted ? "Render timed out." : error.message, true);
    } finally {
      rendering = false;
      $("render-program").disabled = !renderReady;
    }
  }
  function setProgram(source, message) {
    compilePreview(source, robotSelect.value);
    editor.value = source;
    editVersion++;
    report(message);
  }
  function applyStyle(style) {
    try {
      const updated = applyPreset(editor.value, robotSelect.value, style);
      setProgram(updated, style === "angrier" ? "Applied a sharper motion preset." : "Increased speed and shortened pauses.");
      if (renderReady) render(updated);
    } catch (error) {
      report(error.message, true);
    }
  }
  async function author(request, previous = "") {
    if (busy) return;
    if (!aiMode) {
      report("AI is unavailable here. Try a released example or edit the Motion Program directly.", true);
      return;
    }
    const versionBeforeRequest = editVersion;
    const robot = robotSelect.value;
    busy = true;
    $("generate").disabled = true;
    $("revise").disabled = true;
    report(previous ? "Revising the Motion Program\u2026" : "Generating a Motion Program\u2026");
    try {
      let result;
      if (aiMode === "service") {
        const response = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ request, previous, robot }),
          signal: AbortSignal.timeout(18e3)
        });
        result = await response.json();
        if (!response.ok) throw new Error(result.error || "The generation service is unavailable.");
      } else {
        const session = await globalThis.LanguageModel.create({
          initialPrompts: [{ role: "system", content: instructionsFor(robot) }],
          signal: AbortSignal.timeout(3e4),
          monitor(monitor) {
            monitor.addEventListener("downloadprogress", (event) => {
              report(`Preparing the browser\u2019s model\u2026 ${Math.round(event.loaded * 100)}%`);
            });
          }
        });
        try {
          const output = await session.prompt(JSON.stringify({ request, previous }), {
            responseConstraint: PROGRAM_SCHEMA,
            signal: AbortSignal.timeout(3e4)
          });
          result = JSON.parse(output);
        } finally {
          session.destroy();
        }
      }
      if (editVersion !== versionBeforeRequest) {
        report("The program changed during the request. Your current edit was kept.");
        return;
      }
      setProgram(result.program, previous ? "Revised the Motion Program." : "Generated a Motion Program.");
      if (renderReady) render(result.program);
    } catch (error) {
      report(error.name === "TimeoutError" ? "Generation timed out. The current program is still available." : error.message, true);
    } finally {
      busy = false;
      $("generate").disabled = !aiMode;
      $("revise").disabled = false;
    }
  }
  $("generate-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const request = $("gesture-request").value.trim();
    if (request) author(request);
  });
  $("revise-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const request = $("revision-request").value.trim();
    if (!request || busy) return;
    if (/^(?:make it )?(?:a little )?(?:faster|quicker)[.!]?$/i.test(request) || /^(?:좀\s*)?빨리(?:\s*해봐)?[.!]?$/.test(request)) {
      return applyStyle("faster");
    }
    if (/^(?:make it (?:look )?)?(?:angrier|sharper)[.!]?$/i.test(request) || /^(?:좀\s*)?화난\s*것처럼(?:\s*해봐)?[.!]?$/.test(request)) {
      return applyStyle("angrier");
    }
    try {
      compilePreview(editor.value, robotSelect.value);
      author(request, editor.value);
    } catch (error) {
      report(error.message, true);
    }
  });
  $("revise").disabled = false;
  $("render-program").addEventListener("click", () => render(editor.value));
  gestureSelect.replaceChildren();
  for (const cue of EXAMPLES) {
    const option = document.createElement("option");
    option.value = cue.id;
    option.textContent = cue.label;
    gestureSelect.append(option);
  }
  function loadExample() {
    const cue = EXAMPLES.find((row) => row.id === gestureSelect.value);
    const robot = robotSelect.value;
    $("gesture-request").value = cue.meaning;
    setProgram(cue.programs[robot], "Example loaded.");
    if (renderedUrl) {
      URL.revokeObjectURL(renderedUrl);
      renderedUrl = void 0;
    }
    if (cue.id === "beckon_come_here") {
      preview.src = `assets/demos/${robotMediaName[robot]}-beckon_come_here.gif`;
      preview.alt = `Recorded ${ROBOTS[robot].name} Beckon in MuJoCo`;
      preview.hidden = false;
      $("preview-caption").textContent = `${ROBOTS[robot].name} \xB7 Recorded MuJoCo example`;
    } else {
      preview.hidden = true;
      $("preview-caption").textContent = `${ROBOTS[robot].name} \xB7 ${cue.label}`;
    }
  }
  robotSelect.addEventListener("change", loadExample);
  gestureSelect.addEventListener("change", loadExample);
  editor.addEventListener("input", () => {
    editVersion++;
  });
  document.querySelectorAll("[data-style]").forEach((button) => {
    button.addEventListener("click", () => applyStyle(button.dataset.style));
  });
  loadExample();
  async function checkRenderer() {
    if (!["localhost", "127.0.0.1"].includes(location.hostname)) {
      $("render-program").disabled = true;
      return;
    }
    try {
      const response = await fetch("/api/render/status", { signal: AbortSignal.timeout(2500) });
      if (response.ok && (await response.json()).renderer === "MuJoCo") {
        renderReady = true;
        $("render-program").disabled = false;
        renderAvailability.textContent = "Local MuJoCo renderer connected.";
      }
    } catch {
    }
  }
  $("render-program").disabled = true;
  checkRenderer();
  async function configureAI() {
    try {
      if (endpoint) {
        aiMode = "service";
        aiStatus.textContent = "AI requests are sent to the configured Gemini service. Manual edits and presets stay in your browser.";
      } else if (globalThis.LanguageModel?.availability) {
        const available = await globalThis.LanguageModel.availability();
        if (["available", "downloadable", "downloading"].includes(available)) {
          aiMode = "local";
          aiStatus.textContent = available === "available" ? "Chrome\u2019s on-device model is ready. AI requests stay on this device." : "Chrome\u2019s on-device model may need a one-time download when you first generate.";
        }
      }
    } catch {
    }
    $("generate").disabled = !aiMode;
    if (!aiMode) aiStatus.textContent = "AI generation is unavailable in this browser. Try an example, edit the program, or request \u201Cfaster\u201D or \u201Cangrier.\u201D";
  }
  configureAI();
  var walkthrough = $("playground-walkthrough");
  var walkthroughSteps = [...$("walkthrough-steps").children];
  var walkthroughProgress = $("walkthrough-progress");
  var walkthroughSpeed = $("walkthrough-speed");
  var walkthroughRobot = $("walkthrough-robot");
  var replayWalkthrough = $("replay-walkthrough");
  var originalBeckon = EXAMPLES.find((cue) => cue.id === "beckon_come_here").programs.humanoid;
  var fasterBeckon = applyPreset(originalBeckon, "humanoid", "faster");
  var fasterSpeed = fasterBeckon.match(/spd=([\d.]+)/)?.[1];
  var walkthroughFrame = 0;
  function showWalkthrough(step, progress) {
    walkthroughProgress.value = progress;
    walkthroughSpeed.textContent = step === 0 ? "spd=3.5" : `spd=${fasterSpeed}`;
    walkthroughSteps.forEach((item, index) => {
      if (index === step) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    });
    const clip = step === 2 ? "g1-beckon-faster.gif" : "g1-beckon_come_here.gif";
    if (!walkthroughRobot.getAttribute("src").endsWith(clip)) {
      walkthroughRobot.src = `assets/demos/${clip}`;
      walkthroughRobot.alt = step === 2 ? "Unitree G1 beckoning faster in MuJoCo" : "Original Unitree G1 Beckon in MuJoCo";
    }
  }
  function runWalkthrough() {
    cancelAnimationFrame(walkthroughFrame);
    if (reducedMotion.matches) {
      showWalkthrough(2, 1);
      return;
    }
    const complete = 7400;
    const start = performance.now();
    let previousStep = -1;
    function tick(now) {
      const elapsed = now - start;
      const step = elapsed < 2650 ? 0 : elapsed < 3900 ? 1 : 2;
      const progress = Math.min(1, elapsed / complete);
      if (step !== previousStep) {
        showWalkthrough(step, progress);
        previousStep = step;
      } else {
        walkthroughProgress.value = progress;
      }
      if (elapsed < complete) walkthroughFrame = requestAnimationFrame(tick);
    }
    walkthroughFrame = requestAnimationFrame(tick);
  }
  showWalkthrough(0, 0);
  replayWalkthrough.hidden = false;
  replayWalkthrough.addEventListener("click", runWalkthrough);
  if (!reducedMotion.matches && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      runWalkthrough();
    }, { threshold: 0.45 });
    observer.observe(walkthrough);
  }
  reducedMotion.addEventListener("change", () => {
    if (reducedMotion.matches) cancelAnimationFrame(walkthroughFrame);
  });
})();
