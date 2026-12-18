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
