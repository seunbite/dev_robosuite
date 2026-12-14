import { PROGRAM_SCHEMA } from "../../docs/motion-preview.mjs";
import { compilePreview, instructionsFor, ROBOTS } from "../../docs/robot-program.mjs";

const headersFor = (origin) => ({
  "Access-Control-Allow-Origin": origin,
  "Access-Control-Allow-Methods": "POST, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Cache-Control": "no-store",
  Vary: "Origin",
});

async function readBody(request) {
  if (!request.body) throw new Error("Expected JSON.");
  const reader = request.body.getReader();
  const decoder = new TextDecoder();
  let body = "";
  let bytes = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    bytes += value.length;
    if (bytes > 8192) {
      await reader.cancel();
      throw new Error("Request too large.");
    }
    body += decoder.decode(value, { stream: true });
  }
  return JSON.parse(body + decoder.decode());
}

export default {
  async fetch(request, env) {
    if (new URL(request.url).pathname !== "/generate") return new Response(null, { status: 404 });
    const origin = request.headers.get("Origin");
    if (!origin || origin !== env.ALLOWED_ORIGIN) return new Response(null, { status: 403 });
    const headers = headersFor(origin);
    const reply = (message, status) => Response.json({ error: message }, { status, headers });
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers });
    if (request.method !== "POST") return reply("Use POST.", 405);
    if (!/^application\/json(?:;|$)/i.test(request.headers.get("Content-Type") || "")) return reply("Expected JSON.", 415);
    if (!env.GEMINI_API_KEY || !env.VISITOR_LIMIT || !env.DEMO_LIMIT) return reply("AI generation is not configured.", 503);

    let input;
    try {
      input = await readBody(request);
      if (typeof input?.request !== "string" || !input.request.trim() || input.request.length > 280) throw new Error();
      if (typeof input.previous !== "string" || input.previous.length > 1400) throw new Error();
      const robot = input.robot ?? "roomba";
      if (typeof robot !== "string" || !Object.hasOwn(ROBOTS, robot)) throw new Error();
      input = { request: input.request.trim(), previous: input.previous, robot };
      if (input.previous) compilePreview(input.previous, robot);
    } catch {
      return reply("Enter a gesture of up to 280 characters and a valid program for revisions.", 400);
    }
    const visitor = request.headers.get("CF-Connecting-IP");
    if (!visitor || !(await env.VISITOR_LIMIT.limit({ key: visitor })).success ||
        !(await env.DEMO_LIMIT.limit({ key: "generate" })).success) {
      return reply("Generation limit reached. Try again in a minute or edit the program locally.", 429);
    }

    try {
      const model = env.GEMINI_MODEL || "gemini-3.5-flash-lite";
      const upstream = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`, {
        method: "POST",
        headers: { "Content-Type": "application/json", "x-goog-api-key": env.GEMINI_API_KEY },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: instructionsFor(input.robot) }] },
          contents: [{ role: "user", parts: [{ text: JSON.stringify(input) }] }],
          generationConfig: { responseMimeType: "application/json", responseJsonSchema: PROGRAM_SCHEMA, maxOutputTokens: 800 },
        }),
        signal: AbortSignal.timeout(14000),
      });
      if (upstream.status === 429) return reply("Model quota is temporarily unavailable.", 429);
      if (!upstream.ok) return reply("The model service is temporarily unavailable.", 502);
      const response = await upstream.json();
      const output = response.candidates?.[0]?.content?.parts?.filter((p) => !p.thought).map((p) => p.text).join("");
      const result = JSON.parse(output || "{}");
      compilePreview(result.program, input.robot);
      return Response.json({ program: result.program }, { headers });
    } catch {
      return reply("The model timed out or returned a program this preview cannot render. Try a shorter request.", 502);
    }
  },
};
