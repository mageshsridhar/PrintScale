"""Command-line entry point for PrintScale Studio and batch upscaling."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from .engine import PrintJobConfig, SuperResEngine, encode_print_image


def _get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _open_browser_when_ready(url: str) -> None:
    time.sleep(0.9)
    webbrowser.open(url)


def cmd_serve(args: argparse.Namespace) -> int:
    host = "0.0.0.0" if args.lan else "127.0.0.1"
    local_url = f"http://127.0.0.1:{args.port}"
    print(f"PrintScale Local Studio running at {local_url}")
    if args.lan:
        lan_ip = _get_local_ip()
        print(f"Phone / Wi-Fi URL: http://{lan_ip}:{args.port}")
        print("Privacy: Local Wi-Fi only — processed on this Mac, never uploaded to the cloud.")
    else:
        print("Privacy: 100% local on this Mac (bound strictly to 127.0.0.1).")
        print("Tip: Run with --lan to also open from your phone on the same Wi-Fi.")
    if not args.no_browser:
        threading.Thread(target=_open_browser_when_ready, args=(local_url,), daemon=True).start()
    uvicorn.run(
        "printscale.server:app",
        host=host,
        port=args.port,
        log_level="warning",
    )
    return 0


def cmd_upscale(args: argparse.Namespace) -> int:
    in_path = Path(args.input).expanduser().resolve()
    if not in_path.exists():
        print(f"Error: Input file not found: {in_path}", file=sys.stderr)
        return 1

    width_in, height_in = 12.0, 12.0
    if args.size:
        parts = args.size.lower().split("x")
        if len(parts) != 2:
            print("Error: --size must look like 12x12 or 16x20", file=sys.stderr)
            return 1
        width_in, height_in = float(parts[0]), float(parts[1])

    fmt = args.format.lower()
    if fmt not in ("png", "tiff", "jpeg"):
        print("Error: --format must be png, tiff, or jpeg", file=sys.stderr)
        return 1

    ext = "tif" if fmt == "tiff" else ("jpg" if fmt == "jpeg" else "png")
    if args.output:
        out_path = Path(args.output).expanduser().resolve()
    else:
        suffix = (
            f"{width_in:g}x{height_in:g}in_{args.dpi}dpi"
            if args.mode in ("crop", "fit")
            else f"{args.scale}x_{args.dpi}dpi"
        )
        out_path = in_path.with_name(f"{in_path.stem}_{suffix}.{ext}")

    cfg = PrintJobConfig(
        model_id=args.model,
        framing_mode=args.mode,
        print_width_in=width_in,
        print_height_in=height_in,
        dpi=args.dpi,
        crop_center_x=args.crop_x,
        crop_center_y=args.crop_y,
        mat_border_in=args.border,
        mat_color=args.mat_color,
        scale_factor=args.scale,
        auto_multipass=not args.single_pass,
        ai_strength=args.ai_strength,
        print_sharpen=args.sharpen,
        output_format=fmt,  # type: ignore[arg-type]
    )

    engine = SuperResEngine()
    print(f"Device: {engine.device.type.upper()} | Model: {cfg.model_id}")

    def on_progress(pct: float, msg: str) -> None:
        print(f"\r[{int(pct * 100):3d}%] {msg:<60}", end="", flush=True)

    result = engine.process(in_path.read_bytes(), cfg, progress_cb=on_progress)
    print()

    data, _, _ = encode_print_image(
        result.upscaled_image,
        fmt=cfg.output_format,
        dpi=result.dpi,
        icc_profile=result.icc_profile,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)

    print(
        f"Saved {out_path} ({result.final_size[0]}x{result.final_size[1]} px @ {result.dpi} DPI, "
        f"{len(data) / (1024 * 1024):.1f} MB) in {result.elapsed_seconds:.1f}s"
    )
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="printscale",
        description="PrintScale — 100% local 4x AI super-resolution & print studio",
    )
    sub = parser.add_subparsers(dest="command")

    p_serve = sub.add_parser("serve", help="Launch the local web studio (default)")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument(
        "--lan",
        action="store_true",
        help="Allow access from your phone/devices on the same Wi-Fi network",
    )
    p_serve.add_argument("--no-browser", action="store_true")

    p_up = sub.add_parser("upscale", help="Upscale an image directly from the CLI")
    p_up.add_argument("input", help="Path to source image")
    p_up.add_argument("-o", "--output", help="Output file path")
    p_up.add_argument(
        "--mode",
        choices=["crop", "fit", "original"],
        default="crop",
        help="crop = fill print area, fit = keep full image with mat border, original = pure scale",
    )
    p_up.add_argument("--size", default="12x12", help="Print size in inches (e.g. 12x12, 16x20)")
    p_up.add_argument("--dpi", type=int, default=300, help="Target print DPI (default: 300)")
    p_up.add_argument("--model", default="realesrgan-x4plus", choices=["realesrgan-x4plus", "realesrgan-x4plus-anime"])
    p_up.add_argument("--scale", type=int, default=4, choices=[2, 4], help="Scale factor for original mode")
    p_up.add_argument("--crop-x", type=float, default=0.5, help="Horizontal crop center (0..1)")
    p_up.add_argument("--crop-y", type=float, default=0.5, help="Vertical crop center (0..1)")
    p_up.add_argument("--border", type=float, default=0.0, help="Extra mat border in inches (fit mode)")
    p_up.add_argument("--mat-color", default="#FFFFFF", help="Mat background hex color (fit mode)")
    p_up.add_argument("--ai-strength", type=float, default=1.0, help="Blend 0..1 (1 = full AI)")
    p_up.add_argument("--sharpen", type=float, default=12.0, help="Print sharpening 0..100")
    p_up.add_argument("--single-pass", action="store_true", help="Disable automatic 2nd pass on tiny images")
    p_up.add_argument("--format", default="png", choices=["png", "tiff", "jpeg"])

    args = parser.parse_args(argv)
    if args.command == "upscale":
        raise SystemExit(cmd_upscale(args))
    if args.command is None:
        args = p_serve.parse_args([])
    raise SystemExit(cmd_serve(args))
