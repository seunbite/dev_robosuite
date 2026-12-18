"""Serve the paper site and render Motion Programs with its existing MuJoCo models."""

from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
PLATFORMS = frozenset(("humanoid", "tiago", "single_arm", "stretch", "roomba"))
MAX_REQUEST_BYTES = 8192
RENDER_TIMEOUT = 60
RENDER_SLOT = BoundedSemaphore(1)


def render_program(platform: str, code: str, output: Path) -> None:
    """Compile one validated program and dispatch to the existing robot renderer."""
    sys.path[:0] = [
        str(ROOT / "adhoc/generation/robotarm"),
        str(ROOT / "adhoc/generation/tiago"),
    ]
    from motion_programs.compiler import compile_motion_code

    config = compile_motion_code(code, platform)
    incompatible = set(config.get("notes", ())) - {"prepended default pose"}
    if not config["parse_ok"] or not config["movements"] or incompatible:
        raise ValueError("The MuJoCo compiler could not interpret every step.")

    from adhoc.generation.robotarm.embodiment_renderers import (
        render_roomba,
        render_stretch,
        render_unitree_g1,
    )
    from adhoc.generation.robotarm.motion_code_to_config import (
        render_manipulator,
        render_tiago,
    )

    row = {"idx": 1, "cue": "preview", "platform": platform, **config}
    render = {
        "humanoid": partial(render_unitree_g1, out_dir=output.parent, fps=12),
        "tiago": partial(render_tiago, out_root=output.parent),
        "single_arm": partial(render_manipulator, out_root=output.parent),
        "stretch": partial(render_stretch, out_dir=output.parent, fps=12),
        "roomba": partial(render_roomba, out_dir=output.parent, fps=12),
    }[platform]
    clips = render([row])
    if "preview" not in clips:
        raise RuntimeError("The robot renderer did not produce a clip.")
    # Keep the original frame times while reducing large legacy renders for the web.
    from PIL import Image, ImageSequence

    with Image.open(clips["preview"]) as original:
        images, durations = [], []
        for frame in ImageSequence.Iterator(original):
            rgb = frame.convert("RGB")
            rgb.thumbnail((360, 360), Image.Resampling.LANCZOS)
            images.append(rgb.quantize(colors=96))
            durations.append(frame.info.get("duration", 80))
    images[0].save(
        output, save_all=True, append_images=images[1:], duration=durations,
        loop=0, optimize=True,
    )


def validate_program(platform: str, program: str) -> bool:
    """Use the same bounded grammar as the authoring UI and the generation service."""
    validator = """
import { compilePreview } from './docs/robot-program.mjs';
const [body, code] = process.argv.slice(1);
try {
  compilePreview(code, body);
} catch {
  process.exit(1);
}
"""
    result = subprocess.run(
        ["node", "--input-type=module", "-e", validator, "--", platform, program],
        cwd=ROOT,
        timeout=5,
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


class RenderHandler(SimpleHTTPRequestHandler):
    def send_payload(self, status: HTTPStatus, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, status: HTTPStatus, payload: dict) -> None:
        self.send_payload(status, "application/json", json.dumps(payload).encode())

    def do_GET(self) -> None:
        if urlsplit(self.path).path == "/api/render/status":
            self.send_json(HTTPStatus.OK, {"renderer": "MuJoCo"})
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/render":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "Open the demo on the same local server."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES or self.headers.get_content_type() != "application/json":
                raise ValueError
            payload = json.loads(self.rfile.read(length))
            robot, program = payload["robot"], payload["program"]
            if not isinstance(robot, str) or robot not in PLATFORMS or not isinstance(program, str):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "Choose a robot and enter a Motion Program."})
            return
        if not RENDER_SLOT.acquire(blocking=False):
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Another render is running. Try again shortly."})
            return
        try:
            if not validate_program(robot, program):
                self.send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "Use a supported Motion Program under 25 seconds."})
                return
            with TemporaryDirectory(prefix="motion-render-") as directory:
                output = Path(directory) / "render.gif"
                result = subprocess.run(
                    [sys.executable, "-m", "web.generation.render_local", "--render", robot, program, str(output)],
                    cwd=ROOT,
                    timeout=RENDER_TIMEOUT,
                    capture_output=True,
                    text=True,
                )
                if result.returncode or not output.is_file():
                    self.log_error("MuJoCo render failed: %s", result.stderr[-1800:])
                    self.send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": "MuJoCo could not render this program. Try a released example and check the local server log."})
                    return
                self.send_payload(HTTPStatus.OK, "image/gif", output.read_bytes())
        except subprocess.TimeoutExpired:
            self.send_json(HTTPStatus.GATEWAY_TIMEOUT, {"error": "The render took too long. Try a shorter program."})
        except FileNotFoundError:
            self.send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Install Node.js and follow the local MuJoCo setup instructions."})
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            RENDER_SLOT.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--render", nargs=3, metavar=("ROBOT", "PROGRAM", "OUTPUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.render:
        robot, code, output = args.render
        render_program(robot, code, Path(output))
        return
    os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "osmesa")
    handler = partial(RenderHandler, directory=str(ROOT / "docs"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"http://127.0.0.1:{args.port}/#playground", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
