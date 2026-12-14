const blue = "#2167bf";
const ink = "#263b51";
const pale = "#c9dbea";
const dim = "#7b97af";
const svg = (tag, attrs) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
  return node;
};

function line(x1, y1, x2, y2, color = ink, size = 6) {
  return svg("line", { x1, y1, x2, y2, stroke: color, "stroke-width": size, "stroke-linecap": "round" });
}
function rect(x, y, width, height, fill, radius = 3) {
  return svg("rect", { x, y, width, height, fill, rx: radius });
}
function circle(x, y, r, fill) {
  return svg("circle", { cx: x, cy: y, r, fill });
}

export function drawRobot(group, frame, robot, [x, y]) {
  const spin = -frame.yaw || 0;
  group.replaceChildren();
  group.setAttribute("transform", `translate(${x} ${y})`);
  if (robot === "roomba") {
    group.setAttribute("transform", `translate(${x} ${y}) rotate(${spin})`);
    group.append(circle(0, 0, 17, ink), svg("path", { d: "M3 -5L12 0L3 5Z", fill: "#a5daff" }));
    return;
  }
  const body = svg("g", {});
  group.append(body);
  body.append(svg("ellipse", { cx: 0, cy: 5, rx: 59, ry: 9, fill: "#e3edf6" }));
  const dash = svg("g", { transform: `rotate(${spin})` });
  const lift = frame.lift || 0;
  let shoulderY = -116 - lift;
  if (robot === "humanoid") {
    body.append(line(-17, -64 - lift, -17, -2, dim, 9), line(17, -64 - lift, 17, -2, dim, 9));
    body.append(rect(-22, -6, 17, 8, ink), rect(9, -6, 17, 8, ink));
    body.append(rect(-24, shoulderY + 2, 48, 60, ink, 8), rect(-18, shoulderY + 13, 36, 18, pale, 3));
  } else if (robot === "tiago") {
    body.append(rect(-34, -21, 68, 21, ink, 7), rect(-13, -83 - lift, 26, 72, dim));
    body.append(rect(-24, shoulderY, 48, 53, pale, 7), rect(-12, shoulderY + 30, 24, 6, blue));
  } else if (robot === "stretch") {
    shoulderY = -80 - lift;
    body.append(rect(-43, -24, 72, 24, ink, 6), line(-26, -17, -26, -143, dim, 9));
    body.append(rect(-33, shoulderY - 8, 25, 15, blue));
  } else {
    shoulderY = -55;
    body.append(rect(-40, -13, 80, 13, ink, 5), line(-18, -13, -18, shoulderY, dim, 12), circle(-18, shoulderY, 10, ink));
  }
  if (robot !== "humanoid") {
    dash.append(line(1, -12, 22, -12, "#a5daff", 3));
    body.append(dash);
  }
  if (robot !== "single_arm") {
    const headX = robot === "stretch" ? -25 : 0;
    const headY = robot === "stretch" ? -148 : shoulderY - 22;
    const head = svg("g", { transform: `translate(${headX} ${headY}) rotate(${-frame.tilt * 0.9})` });
    head.append(rect(-13, -11, 26, 21, ink, 5), rect(-8 + 7 * Math.sin(frame.pan * Math.PI / 180), -4, 16, 5, "#a5daff"));
    body.append(head);
  }
  const shoulderX = robot === "single_arm" ? -18 : robot === "stretch" ? -12 : 24;
  const drawArm = (left) => {
    const sx = left ? -shoulderX : shoulderX;
    const direction = left ? -1 : 1;
    const horizontal = (frame.armY + 0.58 * frame.armX) * direction;
    const handX = sx + Math.max(-88, Math.min(88, horizontal));
    const handY = Math.max(-173, Math.min(0, shoulderY - frame.armZ + 0.21 * frame.armX));
    const elbowX = sx + (handX - sx) * 0.52 + frame.elbow * 22 * direction;
    const elbowY = (shoulderY + handY) / 2 + frame.elbow * 24;
    const c = robot === "single_arm" ? "#c66c2a" : dim;
    body.append(line(sx, shoulderY, elbowX, elbowY, c, 9), line(elbowX, elbowY, handX, handY, ink, 7));
    body.append(circle(sx, shoulderY, 6, ink), circle(elbowX, elbowY, 6, pale));
    const grip = svg("g", { transform: `translate(${handX} ${handY}) rotate(${frame.wrist * direction})` });
    grip.append(line(-4, 0, 5, 0, blue, 4), line(5, 0, 10, -3, blue, 2), line(5, 0, 10, 3, blue, 2));
    body.append(grip);
  };
  if (robot === "humanoid" || robot === "tiago") {
    if (frame.mirror > 0.5) drawArm(true);
    else body.append(line(-shoulderX, shoulderY, -shoulderX - 7, shoulderY + 50, dim, 7));
  }
  drawArm(false);
}
