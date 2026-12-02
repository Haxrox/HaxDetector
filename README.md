# HaxDetector

HaxDetector is a standalone, offline companion for HaxArlo. It watches a completed-video directory, detects motion, writes event clips to a mirrored directory tree, and sends Discord embeds. It never connects to Arlo and never changes or deletes source videos.

## Input and output

HaxDetector reads each configured input directory recursively. Normally, configure one input directory per camera, each containing its date folders:

```text
<camera input dir>/
  <YYYY-MM-DD>/
    <camera>-<HH-MM-SS>.mp4
```

The default motion root is a sibling `Motion` directory beside the input directories. HaxDetector separates each input by its directory basename:

```text
<common parent>/
  Motion/
    <input directory basename>/
      <YYYY-MM-DD>/
        <source-name>__motion-<event-start-local-time>.mp4
```

For inputs with different parents, set `motion_dir` explicitly in the JSON file or pass `--motion-dir`. Input directories must not overlap, and their basenames must be unique.

The event timestamp is the first qualifying motion frame, translated to the server's local recording time. Filenames include the local UTC offset. The clip covers 60 seconds before motion starts through 60 seconds after it ends. Overlapping padded event windows are merged. If the event is too close to the source video's beginning or end, the clip uses the available footage and the embed marks the missing pre/post-roll.

No-motion inputs produce no clip, but do produce a message on the separately configured no-motion Discord webhook. That message includes the maximum motion score and configured trigger threshold. The OpenCV motion score is a heuristic, not a calibrated probability.

On motion candidates, HaxDetector runs OpenCV Zoo's YOLOX COCO object detector on CPU. It reports recognized object types with their model confidence and source-frame bounding-box coordinates, and overlays boxes/labels in the motion clip. Annotated snapshots are not attached to Discord embeds by default; set `include_snapshot` to `true` or pass `--include-snapshot` to enable them. Object confidence is a model score, not a calibrated probability; COCO classes do not include every object type. The default INT8 model is sampled at 2 frames/second only while the motion heuristic is active.

The watcher waits for a file to stop changing and for `ffprobe` to read it before analysis. Since HaxDetector works on finalized recordings, alerts are delayed until the recording closes and the file has been analyzed. It scans existing files on startup and records processed inputs in a SQLite database so a restart does not normally repeat completed work. Some source files can be zero-byte or unfinalized; those are retried and logged, never removed.

Each input directory has one worker. That worker processes its eligible recordings oldest-to-newest using the recording date/time in the path or filename, falling back to file modification time when needed. Files within a directory are never split; different directories run concurrently. New files discovered while a backlog is processing are picked up by the next scan after the current queues drain.

## Install

Requirements: Python 3.10+, FFmpeg (`ffmpeg` and `ffprobe`) on `PATH`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/download_model.py
cp config.example.json config.json
```

Edit `config.json` with the camera input directories and both Discord webhook URLs. `config.json` is ignored by Git. The supplied example is prefilled with the three camera directories from the server listing. If `motion_dir` is omitted, clips go to `Motion/<input directory basename>` beside the shared parent directory.

## Run

```bash
bash run.sh
```

Command-line values take precedence over JSON settings. Repeat `--input-dir` to replace the configured list, or pass `--config` to select another JSON file:

```bash
bash run.sh \
  --input-dir "<path/to/dir1>" \
  --input-dir "<path/to/dir2>" \
  --motion-dir "<path/to/motion-dir>" \
  --once
```

HaxDetector sends Discord embeds with camera, event/source timestamp, motion score and threshold, recognized object types and confidence, bounding-box coordinates, and disk usage for the filesystem containing `motion_dir`, shown as both percent used and `used / total` in human-readable units. Annotated image attachments are opt-in.

Webhook failures log Discord's HTTP status and response body to help diagnose rejected sends; the webhook URL is not logged.

To send a diagnostic embed without processing a recording, run:

```bash
.venv/bin/python scripts/test_webhook.py --target motion --client urllib
```

The script reads webhook URLs from the ignored `config.json` and reports the HTTP status, response body, and relevant headers such as `CF-Ray`, without printing the webhook URL. Use `--target no-motion` or `--target both` to select other configured webhooks. To compare the `discord.py` synchronous client with the built-in `urllib` sender, install the optional dependencies and use `--client both`:

```bash
.venv/bin/python -m pip install -e '.[webhook-test]'
.venv/bin/python scripts/test_webhook.py --target motion --client both
```

Each selected client sends a separate test message. A successful send confirms delivery only; a Cloudflare 1010 response indicates a client-signature block and may not be resolved by changing libraries.

Logs are written under `logs/` by default. `latest.log` points to the active `HaxDetector.log`; it rotates at local midnight and retains up to 90 daily archives. The systemd service also forwards stdout/stderr to the user journal. The JSON `log_dir` setting or `--log-dir` changes the log location.

Useful options:

```text
--once                       Process probeable inputs now, then exit (only after capture has finished)
--poll-seconds 15            Directory rescan interval
--stable-seconds 60          Minimum unchanged period before probing
--max-workers N              Cap concurrent directory workers (default: one per input directory)
--include-snapshot           Attach an annotated snapshot to the motion webhook (off by default)
--sample-fps 4               Frames analyzed per second of source video
--object-sample-fps 2        Maximum object-inference rate during motion
--model-path models/...      Path to the installed YOLOX ONNX model
--motion-only                Disable object classification and annotated boxes
--object-confidence-threshold 0.35
--motion-threshold 0.003     Foreground-area ratio that qualifies as motion
--event-gap-seconds 2        Quiet gap that ends an event
--pre-roll-seconds 60
--post-roll-seconds 60
--state-db /path/state.db    Persistent processing state
```

The motion detector uses OpenCV MOG2 foreground extraction and connected-component filtering. Thresholds should be calibrated on representative day/night, weather, lighting, and camera-motion footage. Do not treat the default score as a universal high-accuracy setting: validate precision, recall, and false positives on labeled examples before unattended deployment. The object detector is the OpenCV Zoo YOLOX model (Apache-2.0, COCO classes); its confidence and labels are likewise not guaranteed for every camera, scene, or object. Review representative local recordings before relying on alerts. The INT8 model is the default for lower CPU cost; FP32 weights can be selected with `python scripts/download_model.py --precision fp32`. Inference runs on CPU, not the GTX 750 Ti.

The target host information supplied for deployment is a dual-socket Xeon E5-2687W v4 system with 48 logical CPUs, 121 GiB RAM, and a 2 GiB GeForce GTX 750 Ti. The current pipeline uses CPU inference. A local smoke run measured about 0.11 seconds for one INT8 YOLOX inference on a 1920x1072 frame; inference is limited to motion candidates, so at the default 2 frames/second it is unlikely to need GPU acceleration. By default, one worker handles each input directory, processing that directory's files sequentially; `max_workers` or `--max-workers` can cap concurrent directories. Because detection and clip encoding share CPU and disk resources with HaxArlo, benchmark representative recordings on the host and tune this limit before unattended operation.

Persistent state defaults to `~/.local/state/haxdetector/state.sqlite3`, outside both the source and motion trees. The database stores each resolved source path and its size/modified-time fingerprint, along with processing status, attempt count, last error, and retry time. A deleted source does not remove its database row; rows are not currently pruned automatically. Database growth is therefore proportional to distinct file versions, not polling frequency. Failures are retried with exponential backoff; the original videos remain untouched.

## User service

The installer creates a user-level systemd unit, sets up the virtual environment and model if needed, enables the service, and starts it:

```bash
bash deploy/install-user-service.sh
```

On its first run it creates `config.json` from `config.example.json` with restrictive permissions and exits so you can fill in the directories and webhook URLs; rerun it after editing. It installs the unit at `~/.config/systemd/user/haxdetector.service` and configures automatic restart if the process exits. It also tries to enable user lingering so the service starts at boot before an interactive login. If the machine does not authorize that operation, the script warns that an administrator must enable lingering for the account.

Useful service commands:

```bash
systemctl --user status haxdetector
systemctl --user restart haxdetector
journalctl --user -u haxdetector -f
```

The user unit runs as the installing account, so it uses that account's normal filesystem permissions. Its template deliberately avoids hard-coded input/output paths and `ReadOnlyPaths`/`ReadWritePaths`; those locations come from `config.json` and may be on different mounts. `ProtectSystem=full` and `NoNewPrivileges=true` remain enabled. This is an independent service; it does not change or restart HaxArlo.

## Packaging and model choice

`pyproject.toml` is the project metadata and dependency source of truth; `pip install -e .` is used by the installer. A separate `requirements.txt` would duplicate the runtime dependency declarations. If exact repeatable deployments are needed later, add a generated lock/constraints file rather than replacing the project metadata. See the [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).

YOLOX is not universally the most accurate or fastest detector, but the OpenCV Zoo INT8 ONNX model is a practical fit here: it runs through the existing OpenCV DNN dependency, has no PyTorch/CUDA runtime requirement, and the [YOLOX-S model card](https://huggingface.co/opencv/opencv_zoo/blob/main/models/object_detection_yolox/README.md) reports 40.5 COCO AP (23.2 AP for small objects). Newer nano models such as [YOLO26n](https://docs.ultralytics.com/models/yolo26/) are worth benchmarking as candidate replacements, but vendor benchmark figures on different CPUs do not predict this server's OpenCV-DNN performance; also review the candidate's licensing before replacing the Apache-2.0 OpenCV Zoo model. The [GTX 750 Ti is listed as a legacy CUDA GPU](https://developer.nvidia.com/cuda/gpus/legacy); keep CPU inference as the reliable baseline unless a direct benchmark proves a supported GPU runtime is faster and stable. The best accuracy check is a labeled sample of this camera's day/night footage, especially small/distant people and vehicles, not generic COCO scores.

## Testing

```bash
pytest
```

Tests use generated local videos and mock Discord HTTP requests; no Arlo access or real webhook is required.

