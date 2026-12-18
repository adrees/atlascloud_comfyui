from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..auth.atlas_client_node import AtlasClientHandle


class AtlasKlingV40ReferenceToVideo:
    CATEGORY = "AtlasCloud/Video"
    FUNCTION = "run"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_url", "prediction_id")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "atlas_client": ("ATLAS_CLIENT",),
                "reference_images": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "0+ image URLs/base64, one per line (up to 10)"},
                ),
                "reference_videos": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "0+ video URLs, one per line (up to 5, 3-30s each, combined <= 30s)",
                    },
                ),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "The man in @image_1 walks through a park at golden hour, following "
                        "the motion rhythm of @video_1. Photorealistic style.",
                        "tooltip": "Describes the scene. Cite inputs with @image_N / @video_N",
                    },
                ),
            },
            "optional": {
                "duration": ("INT", {"default": 10, "min": 3, "max": 30, "tooltip": "Duration in seconds (3-30)"}),
                "aspect_ratio": (
                    ["auto", "16:9", "9:16", "1:1", "21:9"],
                    {"default": "auto", "tooltip": "Aspect ratio"},
                ),
                "resolution": (
                    ["720p", "1080p", "4k", "1080p-esr", "2k-esr", "4k-esr"],
                    {"default": "1080p", "tooltip": "Resolution. -esr variants upscale via Tencent ESR (billed extra)"},
                ),
                "dynamic_range": (
                    ["sdr", "hdr"],
                    {"default": "sdr", "tooltip": "HDR is 10-bit and only valid at 1080p/4k (billed extra)"},
                ),
                "poll_interval_sec": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.5, "max": 10.0, "tooltip": "Polling interval (seconds)"},
                ),
                "timeout_sec": (
                    "INT",
                    {"default": 900, "min": 30, "max": 7200, "tooltip": "Timeout (seconds)"},
                ),
                # elements (named character/subject binding), voice_ids, image/middle_images/last_image
                # (keyframe) are available API fields not yet surfaced here.
            },
        }

    def run(
        self,
        atlas_client: AtlasClientHandle,
        reference_images: str,
        reference_videos: str,
        prompt: str,
        duration: int = 10,
        aspect_ratio: str = "auto",
        resolution: str = "1080p",
        dynamic_range: str = "sdr",
        poll_interval_sec: float = 2.0,
        timeout_sec: int = 900,
    ) -> Tuple[str, str]:
        p = (prompt or "").strip()
        if not p:
            raise RuntimeError("prompt is required for AtlasCloud Kling 4.0 Reference-to-Video")

        ref_imgs: List[str] = [v.strip() for v in (reference_images or "").splitlines() if v.strip()]
        ref_vids: List[str] = [v.strip() for v in (reference_videos or "").splitlines() if v.strip()]

        if not ref_imgs and not ref_vids:
            raise RuntimeError("Provide at least one reference image or reference video")
        if len(ref_imgs) > 10:
            raise RuntimeError(f"At most 10 reference images are supported, got {len(ref_imgs)}")
        if len(ref_vids) > 5:
            raise RuntimeError(f"At most 5 reference videos are supported, got {len(ref_vids)}")

        if dynamic_range == "hdr" and resolution not in ("1080p", "4k"):
            raise RuntimeError("dynamic_range=hdr is only valid with resolution 1080p or 4k")

        client = atlas_client.client

        payload: Dict[str, Any] = {
            "model": "kwaivgi/kling-v4.0/reference-to-video",
            "prompt": p,
            "duration": int(duration),
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "dynamic_range": dynamic_range,
        }

        if ref_imgs:
            payload["reference_images"] = ref_imgs
        if ref_vids:
            payload["reference_videos"] = ref_vids

        prediction_id = client.generate_video(payload)
        result = client.poll_prediction(
            prediction_id,
            poll_interval_sec=float(poll_interval_sec),
            timeout_sec=float(timeout_sec),
        )

        outputs = (result.get("data") or {}).get("outputs") or []
        if not outputs:
            raise RuntimeError(f"No outputs returned for prediction {prediction_id}: {result}")

        first = outputs[0]
        if not isinstance(first, str):
            raise RuntimeError(
                f"Unexpected output type for prediction {prediction_id}: {type(first).__name__} {first!r}"
            )

        return (first, prediction_id)
