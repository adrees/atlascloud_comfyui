from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..auth.atlas_client_node import AtlasClientHandle


class AtlasSeedance26FlashReferenceToVideo:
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
                    {"multiline": True, "default": "", "tooltip": "0+ image URLs/base64/asset://, one per line (up to 10)"},
                ),
                "reference_videos": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "0+ video URLs/asset://, one per line (up to 5, 2-30s each, combined <= 30s)"},
                ),
            },
            "optional": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "The character in image 1 dances gracefully to the music",
                        "tooltip": "Prompt (optional). Cite inputs with @Image1 / @Video1 / @Audio1. Edit prompts require duration -1",
                    },
                ),
                "reference_audios": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "Reference audio URLs/asset://, one per line (up to 5, combined <= 30s)"},
                ),
                "duration": (
                    "INT",
                    {"default": -1, "min": -1, "max": 30, "tooltip": "Duration in seconds (4-30), or -1 for auto"},
                ),
                "resolution": (["720p", "1080p"], {"default": "720p", "tooltip": "Resolution (480p and 4k not supported)"}),
                "aspect_ratio": (
                    ["auto", "16:9", "4:3", "1:1", "3:4", "9:16", "21:9"],
                    {"default": "auto", "tooltip": "Aspect ratio. Edit/extend require auto"},
                ),
                "generate_audio": ("BOOLEAN", {"default": True, "tooltip": "Generate synchronized audio"}),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2**31 - 1, "tooltip": "Random if -1"}),
                "watermark": ("BOOLEAN", {"default": False, "tooltip": "Add watermark"}),
                "return_last_frame": ("BOOLEAN", {"default": False, "tooltip": "Return last frame as a separate image"}),
                "output_format": (["mp4", "mov"], {"default": "mp4", "tooltip": "Output container format (mov encodes yuv444p)"}),
                "poll_interval_sec": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.5, "max": 10.0, "tooltip": "Polling interval (seconds)"},
                ),
                "timeout_sec": (
                    "INT",
                    {"default": 900, "min": 30, "max": 7200, "tooltip": "Timeout (seconds)"},
                ),
                # omni_reference_task_type (auto/reference/edit/extend) is an available API field
                # not yet surfaced here, matching the precedent set by Seedance 2.5 Flash.
            },
        }

    def run(
        self,
        atlas_client: AtlasClientHandle,
        reference_images: str,
        reference_videos: str,
        prompt: str = "The character in image 1 dances gracefully to the music",
        reference_audios: str = "",
        duration: int = -1,
        resolution: str = "720p",
        aspect_ratio: str = "auto",
        generate_audio: bool = True,
        seed: int = -1,
        watermark: bool = False,
        return_last_frame: bool = False,
        output_format: str = "mp4",
        poll_interval_sec: float = 2.0,
        timeout_sec: int = 900,
    ) -> Tuple[str, str]:
        ref_imgs: List[str] = [v.strip() for v in (reference_images or "").splitlines() if v.strip()]
        ref_vids: List[str] = [v.strip() for v in (reference_videos or "").splitlines() if v.strip()]
        ref_auds: List[str] = [v.strip() for v in (reference_audios or "").splitlines() if v.strip()]

        if not ref_imgs and not ref_vids and not ref_auds:
            raise RuntimeError("Provide at least one reference image, video, or audio")
        if len(ref_imgs) > 10:
            raise RuntimeError(f"At most 10 reference images are supported, got {len(ref_imgs)}")
        if len(ref_vids) > 5:
            raise RuntimeError(f"At most 5 reference videos are supported, got {len(ref_vids)}")
        if len(ref_auds) > 5:
            raise RuntimeError(f"At most 5 reference audios are supported, got {len(ref_auds)}")

        client = atlas_client.client

        payload: Dict[str, Any] = {
            "model": "bytedance/seedance-2.6-flash/reference-to-video",
            "duration": int(duration),
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "generate_audio": bool(generate_audio),
            "watermark": bool(watermark),
            "return_last_frame": bool(return_last_frame),
            "output_format": output_format,
        }

        p = (prompt or "").strip()
        if p:
            payload["prompt"] = p

        if int(seed) >= 0:
            payload["seed"] = int(seed)

        if ref_imgs:
            payload["reference_images"] = ref_imgs
        if ref_vids:
            payload["reference_videos"] = ref_vids
        if ref_auds:
            payload["reference_audios"] = ref_auds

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
