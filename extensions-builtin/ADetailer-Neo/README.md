# ADetailer Neo

Built-in fork of [ADetailer](https://github.com/Bing-su/adetailer) rewritten for [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo). After generation, it detects regions (such as faces, hands, or people) with **YOLO** or **MediaPipe** models and automatically inpaints them for finer detail.

> [!CAUTION]
> Settings and UI defaults from older ADetailer versions are incompatible; review `ADetailer` settings (or reset `config.json` and `ui-config.json`) if upgrading from another fork.

## Models

Ten stock detector models are listed by default and downloaded on demand into `models/adetailer/` on first use (nothing downloads at launch). Launch with `--ad-no-huggingface` to disable automatic downloads and list only locally installed models.

| Filename | Source |
|---|---|
| `face_yolov8n.pt`, `face_yolov8s.pt` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) |
| `hand_yolov8n.pt`, `hand_yolov8s.pt` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) |
| `person_yolov8n-seg.pt`, `person_yolov8s-seg.pt` | [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) |
| `yolov8x-worldv2.pt` | [ultralytics/assets](https://github.com/ultralytics/assets) |
| `mediapipe_face_short.tflite`, `mediapipe_face_full.tflite` | [mediapipe/face_detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) |
| `face_landmarker.task` | [mediapipe/face_landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) |

- Custom [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO `.pt` models can be placed in `models/adetailer/`.
- **Refresh models** rescans model folders without downloading.
- `GET /adetailer/v1/ad_model` also includes stock models not yet downloaded.

## API

- **Remi WebUI (`/api/v2`)**: named params `ad_enable`, `ad_skip_img2img`, then each tab's [`ADetailerArgs`](lib_adetailer/args.py) fields suffixed from the 2nd tab onward (`ad_model`, `ad_model_2nd`, `ad_model_3rd`, ...), followed by one UI-only flag per tab (`ad_model_is_world`, `ad_model_is_world_2nd`, ...; toggles "Detector Classes", never processed).
- **A1111 (`/sdapi/v1`)**: unchanged — pass one dict per model in `alwayson_scripts`, e.g. `{"ADetailer": {"args": [true, false, {"ad_model": "face_yolov8n.pt"}]}}`. `/sdapi/v1/script-info` lists the scalar form params (`2 + 40 × tabs`, without tab ordinals), while dict payloads remain accepted.
- **Endpoints**: `GET /adetailer/v1/version`, `GET /adetailer/v1/schema`, `GET /adetailer/v1/ad_model`.

## License

Copyright (C) 2026 Bing-su, Haoming02. Licensed under the [GNU Affero General Public License v3.0](https://www.gnu.org/licenses/agpl-3.0.en.html) or later.
