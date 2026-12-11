"""Local 4x super-resolution and print-mastering engine.

Runs 100% locally on Apple Silicon (MPS), CUDA, or CPU using Spandrel + PyTorch.
Zero network calls during image processing.
"""

from __future__ import annotations

import gc
import io
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

import numpy as np
import torch
from PIL import Image, ImageColor, ImageFilter, ImageOps
from spandrel import ImageModelDescriptor, ModelLoader

# Allow very large print images (e.g., 24x36 @ 300 DPI = 7200x10800 = 77MP)
Image.MAX_IMAGE_PIXELS = 250_000_000

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    description: str
    filename: str
    scale: int
    recommended_for: str


AVAILABLE_MODELS: dict[str, ModelSpec] = {
    "realesrgan-x4plus": ModelSpec(
        id="realesrgan-x4plus",
        name="Real-ESRGAN 4x Photo",
        description="Best all-around 4x upscaler for photographs, portraits, landscapes, and natural textures.",
        filename="RealESRGAN_x4plus.pth",
        scale=4,
        recommended_for="Photos & Realism",
    ),
    "realesrgan-x4plus-anime": ModelSpec(
        id="realesrgan-x4plus-anime",
        name="Real-ESRGAN 4x Art & Graphics",
        description="Crisp edges and clean flats for illustrations, posters, line art, and anime.",
        filename="RealESRGAN_x4plus_anime_6B.pth",
        scale=4,
        recommended_for="Art, Posters & Graphics",
    ),
}

FramingMode = Literal["crop", "fit", "original"]
OutputFormat = Literal["png", "tiff", "jpeg"]


@dataclass
class PrintJobConfig:
    model_id: str = "realesrgan-x4plus"
    framing_mode: FramingMode = "crop"
    # Print target dimensions (used when framing_mode is "crop" or "fit")
    print_width_in: float = 12.0
    print_height_in: float = 12.0
    dpi: int = 300
    # Interactive crop settings (normalized center 0..1 and zoom >= 1.0)
    crop_center_x: float = 0.5
    crop_center_y: float = 0.5
    crop_zoom: float = 1.0
    # Mat/border settings for "fit" mode
    mat_border_in: float = 0.0
    mat_color: str = "#FFFFFF"
    # Quality controls
    scale_factor: int = 4  # Used in "original" mode (2 or 4)
    auto_multipass: bool = True  # Run 2nd AI pass if 1st pass < 70% of target print pixels
    ai_strength: float = 1.0  # 0.0..1.0 blend between Lanczos and AI
    print_sharpen: float = 12.0  # 0..100 subtle paper output sharpening
    tile_size: int = 512
    output_format: OutputFormat = "png"
    jpeg_quality: int = 96


@dataclass
class PrintJobResult:
    upscaled_image: Image.Image
    baseline_image: Image.Image  # Same framing/size using plain Lanczos for A/B comparison
    icc_profile: Optional[bytes]
    dpi: int
    source_size: tuple[int, int]
    cropped_source_size: tuple[int, int]
    ai_raw_size: tuple[int, int]
    final_size: tuple[int, int]
    effective_dpi_before_upscale: float
    effective_dpi_after_ai: float
    passes_run: int
    device_used: str
    elapsed_seconds: float


ProgressCallback = Callable[[float, str], None]


def get_best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class SuperResEngine:
    """Thread-safe local super-resolution engine with cached model weights."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.device = get_best_device()
        self._lock = threading.Lock()
        self._loaded_model_id: Optional[str] = None
        self._loaded_descriptor: Optional[ImageModelDescriptor] = None

    def list_models(self) -> list[dict]:
        items = []
        for spec in AVAILABLE_MODELS.values():
            path = self.models_dir / spec.filename
            items.append(
                {
                    "id": spec.id,
                    "name": spec.name,
                    "description": spec.description,
                    "scale": spec.scale,
                    "recommended_for": spec.recommended_for,
                    "installed": path.exists() and path.stat().st_size > 1_000_000,
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 1)
                    if path.exists()
                    else 0,
                }
            )
        return items

    def _get_model(self, model_id: str) -> ImageModelDescriptor:
        if model_id not in AVAILABLE_MODELS:
            raise ValueError(f"Unknown model: {model_id}")
        spec = AVAILABLE_MODELS[model_id]
        weight_path = self.models_dir / spec.filename
        if not weight_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at {weight_path}. Please download {spec.filename}."
            )

        if self._loaded_model_id == model_id and self._loaded_descriptor is not None:
            return self._loaded_descriptor

        # Unload previous model to keep memory tidy
        self._loaded_descriptor = None
        self._loaded_model_id = None
        self._clear_device_cache()

        loader = ModelLoader(device=self.device)
        descriptor = loader.load_from_file(weight_path)
        if not isinstance(descriptor, ImageModelDescriptor):
            raise RuntimeError(f"Model {model_id} is not an image-to-image model.")

        descriptor.eval()
        # Use float32 on MPS/CPU for maximum numerical stability (no RRDB overflow artifacts)
        descriptor.to(self.device, dtype=torch.float32)

        self._loaded_descriptor = descriptor
        self._loaded_model_id = model_id
        return descriptor

    def _clear_device_cache(self) -> None:
        gc.collect()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _make_feather_weight(h: int, w: int, overlap: int) -> np.ndarray:
        """Create a 2D linear ramp weight map so overlapping tiles blend seamlessly."""
        if overlap <= 0:
            return np.ones((h, w, 1), dtype=np.float32)

        wy = np.ones(h, dtype=np.float32)
        wx = np.ones(w, dtype=np.float32)

        ramp_y = min(overlap, h // 2)
        ramp_x = min(overlap, w // 2)

        if ramp_y > 0:
            ramp = np.linspace(0.05, 1.0, ramp_y, dtype=np.float32)
            wy[:ramp_y] = ramp
            wy[-ramp_y:] = ramp[::-1]

        if ramp_x > 0:
            ramp = np.linspace(0.05, 1.0, ramp_x, dtype=np.float32)
            wx[:ramp_x] = ramp
            wx[-ramp_x:] = ramp[::-1]

        return (wy[:, None] * wx[None, :])[:, :, None]

    def _upscale_rgb_array(
        self,
        rgb: np.ndarray,
        model: ImageModelDescriptor,
        tile_size: int = 512,
        tile_pad: int = 32,
        progress_cb: Optional[ProgressCallback] = None,
        progress_range: tuple[float, float] = (0.0, 1.0),
        pass_label: str = "Upscaling 4x",
    ) -> np.ndarray:
        """Run tiled 4x neural super-resolution with feathered overlap blending."""
        scale = model.scale
        h, w, _ = rgb.shape
        out_h, out_w = h * scale, w * scale

        p_start, p_end = progress_range

        # Fast path: small image fits in a single pass without tiling
        if h <= tile_size and w <= tile_size:
            if progress_cb:
                progress_cb(p_start, f"{pass_label} on {self.device.type.upper()}...")
            tensor = (
                torch.from_numpy(rgb.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
            with torch.inference_mode():
                out = model(tensor).clamp(0.0, 1.0)
            out_np = (
                out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0
            ).round().astype(np.uint8)
            del tensor, out
            if progress_cb:
                progress_cb(p_end, f"{pass_label} complete")
            return out_np

        # Tiled path with overlapping stride + feathered blending
        blend_overlap = 16  # Overlap in input pixels for seamless blending
        stride = max(64, tile_size - blend_overlap)

        xs = list(range(0, max(1, w - tile_size + 1), stride))
        if not xs or xs[-1] + tile_size < w:
            xs.append(max(0, w - tile_size))
        ys = list(range(0, max(1, h - tile_size + 1), stride))
        if not ys or ys[-1] + tile_size < h:
            ys.append(max(0, h - tile_size))

        # Deduplicate while preserving order
        xs = list(dict.fromkeys(xs))
        ys = list(dict.fromkeys(ys))

        total_tiles = len(xs) * len(ys)
        out_acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight_acc = np.zeros((out_h, out_w, 1), dtype=np.float32)

        tile_idx = 0
        for y0 in ys:
            y1 = min(h, y0 + tile_size)
            for x0 in xs:
                x1 = min(w, x0 + tile_size)
                tile_idx += 1

                if progress_cb:
                    frac = p_start + (p_end - p_start) * ((tile_idx - 1) / total_tiles)
                    progress_cb(
                        frac,
                        f"{pass_label}: tile {tile_idx}/{total_tiles} ({self.device.type.upper()})",
                    )

                # Extract context-padded tile (real image pixels where available)
                py0 = max(0, y0 - tile_pad)
                px0 = max(0, x0 - tile_pad)
                py1 = min(h, y1 + tile_pad)
                px1 = min(w, x1 + tile_pad)

                patch = rgb[py0:py1, px0:px1]
                tensor = (
                    torch.from_numpy(patch.astype(np.float32) / 255.0)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(self.device)
                )

                with torch.inference_mode():
                    out_patch = model(tensor).clamp(0.0, 1.0)

                out_patch_np = (
                    out_patch.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0
                )
                del tensor, out_patch

                # Trim the extra context padding
                crop_top = (y0 - py0) * scale
                crop_left = (x0 - px0) * scale
                crop_bottom = crop_top + (y1 - y0) * scale
                crop_right = crop_left + (x1 - x0) * scale

                tile_out = out_patch_np[crop_top:crop_bottom, crop_left:crop_right]
                th, tw, _ = tile_out.shape

                # Feather weights (don't feather outer image borders!)
                w_map = self._make_feather_weight(th, tw, blend_overlap * scale)
                if y0 == 0:
                    w_map[: min(blend_overlap * scale, th // 2), :, :] = 1.0
                if y1 == h:
                    w_map[-min(blend_overlap * scale, th // 2) :, :, :] = 1.0
                if x0 == 0:
                    w_map[:, : min(blend_overlap * scale, tw // 2), :] = 1.0
                if x1 == w:
                    w_map[:, -min(blend_overlap * scale, tw // 2) :, :] = 1.0

                oy0, ox0 = y0 * scale, x0 * scale
                out_acc[oy0 : oy0 + th, ox0 : ox0 + tw] += tile_out * w_map
                weight_acc[oy0 : oy0 + th, ox0 : ox0 + tw] += w_map

                if tile_idx % 8 == 0:
                    self._clear_device_cache()

        result = np.clip(out_acc / np.maximum(weight_acc, 1e-6), 0.0, 255.0)
        self._clear_device_cache()

        if progress_cb:
            progress_cb(p_end, f"{pass_label} complete")
        return result.round().astype(np.uint8)

    def _upscale_pil(
        self,
        image: Image.Image,
        model: ImageModelDescriptor,
        tile_size: int,
        progress_cb: Optional[ProgressCallback],
        progress_range: tuple[float, float],
        pass_label: str,
    ) -> Image.Image:
        has_alpha = image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        )
        if has_alpha:
            rgba = image.convert("RGBA")
            rgb_img = rgba.convert("RGB")
            alpha = rgba.getchannel("A")
        else:
            rgb_img = image.convert("RGB")
            alpha = None

        rgb_np = np.array(rgb_img)
        up_np = self._upscale_rgb_array(
            rgb_np,
            model=model,
            tile_size=tile_size,
            progress_cb=progress_cb,
            progress_range=progress_range,
            pass_label=pass_label,
        )
        up_img = Image.fromarray(up_np, mode="RGB")

        if alpha is not None:
            up_alpha = alpha.resize(up_img.size, Image.Resampling.LANCZOS)
            up_img = up_img.convert("RGBA")
            up_img.putalpha(up_alpha)

        return up_img

    @staticmethod
    def compute_crop_box(
        img_w: int,
        img_h: int,
        target_aspect: float,
        center_x: float = 0.5,
        center_y: float = 0.5,
        zoom: float = 1.0,
    ) -> tuple[int, int, int, int]:
        """Compute exact integer (left, top, right, bottom) crop box for target aspect."""
        zoom = max(1.0, min(4.0, zoom))
        src_aspect = img_w / img_h

        if src_aspect > target_aspect:
            # Source is wider than target -> height constrained
            base_h = float(img_h)
            base_w = base_h * target_aspect
        else:
            # Source is taller than target (e.g. 4x5 -> 12x12) -> width constrained
            base_w = float(img_w)
            base_h = base_w / target_aspect

        crop_w = max(16.0, base_w / zoom)
        crop_h = max(16.0, base_h / zoom)

        cx = max(0.0, min(1.0, center_x)) * img_w
        cy = max(0.0, min(1.0, center_y)) * img_h

        left = cx - crop_w / 2.0
        top = cy - crop_h / 2.0

        # Clamp within image bounds
        left = max(0.0, min(img_w - crop_w, left))
        top = max(0.0, min(img_h - crop_h, top))

        x0 = int(round(left))
        y0 = int(round(top))
        x1 = min(img_w, max(x0 + 16, int(round(left + crop_w))))
        y1 = min(img_h, max(y0 + 16, int(round(top + crop_h))))
        return (x0, y0, x1, y1)

    @staticmethod
    def _apply_print_finish(
        upscaled: Image.Image,
        baseline: Image.Image,
        ai_strength: float,
        print_sharpen: float,
    ) -> Image.Image:
        out = upscaled
        strength = max(0.0, min(1.0, ai_strength))
        if strength < 0.999 and baseline.size == out.size:
            base = baseline.convert(out.mode)
            out = Image.blend(base, out, strength)

        if print_sharpen > 0.5:
            # Gentle print-optimized unsharp mask (compensates for paper dot gain)
            percent = int(round(min(100.0, max(0.0, print_sharpen)) * 1.1))
            if out.mode == "RGBA":
                rgb = out.convert("RGB").filter(
                    ImageFilter.UnsharpMask(radius=1.2, percent=percent, threshold=3)
                )
                rgb = rgb.convert("RGBA")
                rgb.putalpha(out.getchannel("A"))
                out = rgb
            else:
                out = out.filter(
                    ImageFilter.UnsharpMask(radius=1.2, percent=percent, threshold=3)
                )
        return out

    def process(
        self,
        image_bytes: bytes,
        config: PrintJobConfig,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> PrintJobResult:
        import time

        t0 = time.perf_counter()

        if progress_cb:
            progress_cb(0.02, "Loading source image...")

        with Image.open(io.BytesIO(image_bytes)) as raw_im:
            icc_profile = raw_im.info.get("icc_profile")
            # Respect camera EXIF rotation so portrait photos never come out sideways
            src_img = ImageOps.exif_transpose(raw_im)
            src_img.load()

        src_w, src_h = src_img.size

        with self._lock:
            if progress_cb:
                progress_cb(0.05, f"Loading {AVAILABLE_MODELS[config.model_id].name}...")
            model = self._get_model(config.model_id)

            passes_run = 1

            if config.framing_mode == "crop":
                target_w = max(64, int(round(config.print_width_in * config.dpi)))
                target_h = max(64, int(round(config.print_height_in * config.dpi)))
                target_aspect = config.print_width_in / config.print_height_in

                x0, y0, x1, y1 = self.compute_crop_box(
                    src_w,
                    src_h,
                    target_aspect,
                    config.crop_center_x,
                    config.crop_center_y,
                    config.crop_zoom,
                )
                crop_w, crop_h = x1 - x0, y1 - y0
                effective_dpi_before = min(
                    crop_w / config.print_width_in, crop_h / config.print_height_in
                )

                # Pad crop with up to 16px of real surrounding pixels before AI upscale
                # so the print edges have real convolutional context
                ctx_pad = 16
                px0 = max(0, x0 - ctx_pad)
                py0 = max(0, y0 - ctx_pad)
                px1 = min(src_w, x1 + ctx_pad)
                py1 = min(src_h, y1 + ctx_pad)

                work_img = src_img.crop((px0, py0, px1, py1))
                exact_crop_img = src_img.crop((x0, y0, x1, y1))

                # Decide if a 2nd AI pass is helpful (e.g., very small source image)
                need_second_pass = (
                    config.auto_multipass
                    and (crop_w * model.scale) < target_w * 0.72
                    and (crop_w * model.scale) <= 2400
                )

                p1_end = 0.55 if need_second_pass else 0.88
                up_padded = self._upscale_pil(
                    work_img,
                    model=model,
                    tile_size=config.tile_size,
                    progress_cb=progress_cb,
                    progress_range=(0.08, p1_end),
                    pass_label="Pass 1 (4x AI)",
                )

                # Trim context pad after Pass 1
                s = model.scale
                trim_left = (x0 - px0) * s
                trim_top = (y0 - py0) * s
                up_cropped = up_padded.crop(
                    (
                        trim_left,
                        trim_top,
                        trim_left + crop_w * s,
                        trim_top + crop_h * s,
                    )
                )

                if need_second_pass:
                    passes_run = 2
                    up_cropped = self._upscale_pil(
                        up_cropped,
                        model=model,
                        tile_size=config.tile_size,
                        progress_cb=progress_cb,
                        progress_range=(0.56, 0.88),
                        pass_label="Pass 2 (Ultra 16x AI)",
                    )

                ai_raw_size = up_cropped.size
                effective_dpi_after = min(
                    ai_raw_size[0] / config.print_width_in,
                    ai_raw_size[1] / config.print_height_in,
                )

                if progress_cb:
                    progress_cb(0.92, f"Mastering {target_w}x{target_h} @ {config.dpi} DPI...")

                final_img = up_cropped.resize(
                    (target_w, target_h), Image.Resampling.LANCZOS
                )
                baseline_img = exact_crop_img.resize(
                    (target_w, target_h), Image.Resampling.LANCZOS
                )
                final_img = self._apply_print_finish(
                    final_img, baseline_img, config.ai_strength, config.print_sharpen
                )

                cropped_source_size = (crop_w, crop_h)

            elif config.framing_mode == "fit":
                target_w = max(64, int(round(config.print_width_in * config.dpi)))
                target_h = max(64, int(round(config.print_height_in * config.dpi)))

                border_px = max(0, int(round(config.mat_border_in * config.dpi)))
                inner_w = max(64, target_w - 2 * border_px)
                inner_h = max(64, target_h - 2 * border_px)

                # Fit source inside inner_w x inner_h preserving aspect ratio
                fit_ratio = min(inner_w / src_w, inner_h / src_h)
                placed_w = max(1, int(round(src_w * fit_ratio)))
                placed_h = max(1, int(round(src_h * fit_ratio)))

                effective_dpi_before = min(
                    src_w / (placed_w / config.dpi), src_h / (placed_h / config.dpi)
                )

                need_second_pass = (
                    config.auto_multipass
                    and (src_w * model.scale) < placed_w * 0.72
                    and (src_w * model.scale) <= 2400
                )

                p1_end = 0.55 if need_second_pass else 0.88
                up_full = self._upscale_pil(
                    src_img,
                    model=model,
                    tile_size=config.tile_size,
                    progress_cb=progress_cb,
                    progress_range=(0.08, p1_end),
                    pass_label="Pass 1 (4x AI)",
                )

                if need_second_pass:
                    passes_run = 2
                    up_full = self._upscale_pil(
                        up_full,
                        model=model,
                        tile_size=config.tile_size,
                        progress_cb=progress_cb,
                        progress_range=(0.56, 0.88),
                        pass_label="Pass 2 (Ultra 16x AI)",
                    )

                ai_raw_size = up_full.size
                effective_dpi_after = min(
                    ai_raw_size[0] / (placed_w / config.dpi),
                    ai_raw_size[1] / (placed_h / config.dpi),
                )

                if progress_cb:
                    progress_cb(0.92, f"Composing matted {target_w}x{target_h} print...")

                placed_up = up_full.resize(
                    (placed_w, placed_h), Image.Resampling.LANCZOS
                )
                placed_base = src_img.resize(
                    (placed_w, placed_h), Image.Resampling.LANCZOS
                )
                placed_up = self._apply_print_finish(
                    placed_up, placed_base, config.ai_strength, config.print_sharpen
                )

                try:
                    mat_rgb = ImageColor.getrgb(config.mat_color)
                except ValueError:
                    mat_rgb = (255, 255, 255)

                canvas_up = Image.new("RGB", (target_w, target_h), mat_rgb)
                canvas_base = Image.new("RGB", (target_w, target_h), mat_rgb)
                offset_x = (target_w - placed_w) // 2
                offset_y = (target_h - placed_h) // 2

                if placed_up.mode == "RGBA":
                    canvas_up.paste(placed_up, (offset_x, offset_y), placed_up)
                    canvas_base.paste(
                        placed_base.convert("RGBA"),
                        (offset_x, offset_y),
                        placed_base.convert("RGBA"),
                    )
                else:
                    canvas_up.paste(placed_up.convert("RGB"), (offset_x, offset_y))
                    canvas_base.paste(placed_base.convert("RGB"), (offset_x, offset_y))

                final_img = canvas_up
                baseline_img = canvas_base
                cropped_source_size = (src_w, src_h)

            else:
                # Pure original aspect ratio scale (2x or 4x)
                scale_target = 2 if config.scale_factor == 2 else 4
                target_w = src_w * scale_target
                target_h = src_h * scale_target

                up_full = self._upscale_pil(
                    src_img,
                    model=model,
                    tile_size=config.tile_size,
                    progress_cb=progress_cb,
                    progress_range=(0.08, 0.88),
                    pass_label="Upscaling 4x AI",
                )
                ai_raw_size = up_full.size

                if progress_cb:
                    progress_cb(0.92, f"Finishing {target_w}x{target_h} output...")

                final_img = (
                    up_full
                    if up_full.size == (target_w, target_h)
                    else up_full.resize((target_w, target_h), Image.Resampling.LANCZOS)
                )
                baseline_img = src_img.resize(
                    (target_w, target_h), Image.Resampling.LANCZOS
                )
                final_img = self._apply_print_finish(
                    final_img, baseline_img, config.ai_strength, config.print_sharpen
                )

                cropped_source_size = (src_w, src_h)
                effective_dpi_before = config.dpi / scale_target
                effective_dpi_after = float(config.dpi)

        elapsed = time.perf_counter() - t0
        if progress_cb:
            progress_cb(1.0, f"Ready in {elapsed:.1f}s")

        return PrintJobResult(
            upscaled_image=final_img,
            baseline_image=baseline_img,
            icc_profile=icc_profile,
            dpi=config.dpi,
            source_size=(src_w, src_h),
            cropped_source_size=cropped_source_size,
            ai_raw_size=ai_raw_size,
            final_size=final_img.size,
            effective_dpi_before_upscale=round(effective_dpi_before, 1),
            effective_dpi_after_ai=round(effective_dpi_after, 1),
            passes_run=passes_run,
            device_used=self.device.type.upper(),
            elapsed_seconds=round(elapsed, 2),
        )


def encode_print_image(
    image: Image.Image,
    fmt: OutputFormat = "png",
    dpi: int = 300,
    icc_profile: Optional[bytes] = None,
    jpeg_quality: int = 96,
) -> tuple[bytes, str, str]:
    """Encode an image with proper DPI metadata and ICC color profile for printing."""
    buf = io.BytesIO()
    extra: dict = {"dpi": (dpi, dpi)}
    if icc_profile:
        extra["icc_profile"] = icc_profile

    if fmt == "tiff":
        # Lossless LZW-compressed TIFF print master
        save_img = image if image.mode in ("RGB", "RGBA") else image.convert("RGB")
        save_img.save(buf, format="TIFF", compression="tiff_lzw", **extra)
        return buf.getvalue(), "image/tiff", "tif"

    if fmt == "jpeg":
        # High-quality 4:4:4 chroma subsampling (no color bleeding)
        if image.mode == "RGBA":
            bg = Image.new("RGB", image.size, (255, 255, 255))
            bg.paste(image, mask=image.getchannel("A"))
            save_img = bg
        else:
            save_img = image.convert("RGB")
        save_img.save(
            buf,
            format="JPEG",
            quality=max(80, min(100, jpeg_quality)),
            subsampling=0,
            optimize=True,
            **extra,
        )
        return buf.getvalue(), "image/jpeg", "jpg"

    # Default: lossless PNG with pHYs DPI metadata
    save_img = image if image.mode in ("RGB", "RGBA") else image.convert("RGB")
    save_img.save(buf, format="PNG", compress_level=4, **extra)
    return buf.getvalue(), "image/png", "png"
