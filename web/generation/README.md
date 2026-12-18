# Motion Program playground

GitHub Pages serves the editor and recorded paper demos. G1, TIAGo, IIWA, Stretch and Roomba programs use a bounded subset of the Motion Program grammar. Replay, editing and speed/style presets run in the browser. The SVG preview is schematic and the original Beckon simulations use the repository’s MuJoCo renderers.

The example menu contains 15 entries shared by the 100-cue pilot inventory and the released human-authored paper dataset. Rebuild the exact sources and cue descriptions with `node web/generation/build-examples.mjs`.

After changing the playground modules, rebuild the classic script so the demo also works when opening the HTML directly from disk.

```sh
deno bundle --format iife --platform browser docs/playground.mjs -o docs/playground.bundle.js
```

Supported versions of Chrome can generate and revise programs using the [Prompt API](https://developer.chrome.com/docs/ai/prompt-api). Availability depends on device support and a one-time model download. Offline examples and parameter presets are always available.

## Enable LLM generation across browsers

The optional Cloudflare Worker sends one bounded text request per Generate or Revise action to [Gemini Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite). It accepts only the configured site origin, rate-limits requests, validates both existing and returned DSL, and stores no prompts or programs. Configure provider quotas appropriate to your budget. Cloudflare’s [rate-limit bindings](https://developers.cloudflare.com/workers/runtime-apis/bindings/rate-limit/) are approximate per location. Origin checks alone cannot prevent scripted callers. Before broadly promoting a paid public demo, add bot protection or require sign-in.

From the repository root, with an authorized Cloudflare account and a Gemini API key:

```sh
npx wrangler secret put GEMINI_API_KEY --config web/generation/wrangler.toml
npx wrangler deploy --config web/generation/wrangler.toml
```

Add `<meta name="motion-api" content="https://YOUR-WORKER.workers.dev/generate">` in the head of `docs/index.html` and deploy the site. The API key belongs in the Worker’s secret store. The HTML contains only the public endpoint URL. When the service is configured, natural-language requests and any program submitted for revision are sent to the service. Manual edits and presets stay in the browser.

For physics-faithful 3D, use a separate Python render queue with cached, bounded jobs. The static site can continue providing instant previews while the optional worker renders selected outputs.

## Render edits locally in MuJoCo

Use the project’s MuJoCo Python environment and robot assets described in
[REPRODUCIBILITY.md](../../REPRODUCIBILITY.md). Node.js validates the browser grammar
before the local service passes a program to the existing Python compiler and
robot renderer. From the repository root:

```sh
python -m web.generation.render_local --port 8770
```

Open `http://127.0.0.1:8770/#playground`, choose a robot, and select
**Render in MuJoCo**. The local service uses the actual G1, TIAGo, IIWA,
Stretch, and Roomba assets. It serves one render at a time with a 60-second
render limit. The G1 renderer expects the neighboring `unitree_rl_mjlab`
workspace. The default graphics backend is GLFW on macOS and OSMesa on Linux.
Linux needs a working Mesa installation. AI authoring and rendering are
independent, so editing and rendering locally work without an LLM key.

For a public deployment, keep GitHub Pages for the site and run the renderer in
a separate CPU container. Start with Cloud Run and test the same five robots
under Linux with Mesa/OSMesa. Package all licensed robot assets with pinned
dependencies. Use an authenticated API with per-user rate limits, a bounded
queue, and cache renders by robot, program, and renderer version. A production
API can return a job ID and store the completed GIF in Cloud Storage. The local
HTTP server binds to loopback and serves the development workflow.
