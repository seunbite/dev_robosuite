import assert from "node:assert/strict";
import { test } from "node:test";
import { adjustProgram, EXAMPLES, parseProgram, trajectory } from "../../docs/motion-preview.mjs";
import worker from "./worker.mjs";

test("released examples and presets render bounded trajectories", () => {
  for (const source of Object.values(EXAMPLES)) {
    const program = parseProgram(source);
    const initial = trajectory(program).at(-1).time;
    const faster = trajectory(parseProgram(adjustProgram(program, "faster"))).at(-1).time;
    assert.ok(faster < initial);
    for (const point of trajectory(parseProgram(adjustProgram(program, "angrier")))) {
      assert.ok(Object.values(point).every(Number.isFinite));
    }
  }
  assert.throws(() => parseProgram("path(base, line, x=0.3, rep=999)"), /rep/);
  assert.throws(() => parseProgram("move(head, pan, 30)"), /Step 1/);
  assert.throws(() => trajectory(parseProgram("path(base, arc, r=1, deg=360, spd=0.25, rep=4)")), /25 seconds/);
  const turn = trajectory(parseProgram("path(base, arc, r=0, deg=90, spd=2)")).at(-1);
  assert.deepEqual([turn.x, turn.y, turn.yaw], [0, 0, 90]);
});

test("the worker limits requests and returns only validated DSL", async (t) => {
  const origin = "https://seunbite.github.io";
  const limit = { limit: async () => ({ success: true }) };
  const env = { ALLOWED_ORIGIN: origin, GEMINI_API_KEY: "test-key", VISITOR_LIMIT: limit, DEMO_LIMIT: limit };
  const make = (body, site = origin) => new Request("https://worker.example/generate", {
    method: "POST",
    headers: { Origin: site, "Content-Type": "application/json", "CF-Connecting-IP": "192.0.2.3" },
    body: JSON.stringify(body),
  });
  const input = { request: "Turn left", previous: "" };
  assert.equal((await worker.fetch(make(input, "https://example.net"), env)).status, 403);
  assert.equal((await worker.fetch(make({ ...input, previous: "invalid" }), env)).status, 400);
  assert.equal((await worker.fetch(make({ ...input, padding: "a".repeat(9000) }), env)).status, 400);
  assert.equal((await worker.fetch(make(input), { ...env, GEMINI_API_KEY: "" })).status, 503);
  const blocked = { limit: async () => ({ success: false }) };
  assert.equal((await worker.fetch(make(input), { ...env, VISITOR_LIMIT: blocked })).status, 429);
  let program = "path(base, arc, r=0, deg=90)";
  const upstream = t.mock.method(globalThis, "fetch", async (url, options) => {
    assert.match(url, /generativelanguage\.googleapis\.com/);
    assert.equal(JSON.parse(options.body).generationConfig.maxOutputTokens, 800);
    return Response.json({ candidates: [{ content: { parts: [{ text: JSON.stringify({ program }) }] } }] });
  });
  const valid = await worker.fetch(make(input), env);
  assert.equal(valid.status, 200);
  assert.equal(valid.headers.get("access-control-allow-origin"), origin);
  assert.deepEqual(await valid.json(), { program });
  program = "path(base, arc, r=100, deg=90)";
  assert.equal((await worker.fetch(make(input), env)).status, 502);
  assert.equal(upstream.mock.callCount(), 2);
});
