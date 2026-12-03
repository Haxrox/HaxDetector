# HaxDetector

HaxDetector is a standalone, offline video motion detector. It watches completed-video directories, writes event clips to a mirrored directory tree, and can send Discord embeds. It does not change or delete source videos.

## Input and output

HaxDetector reads each configured input directory recursively. An input may contain date folders or another directory structure:

```text
<input dir>/
  <YYYY-MM-DD>/
    <video-name>.mp4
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

No-motion inputs produce no clip, but do produce a message on the input's configured webhook, or the default webhook when no input webhook is set. That message includes the maximum motion score and configured trigger threshold. The OpenCV motion score is a heuristic, not a calibrated probability.

On motion candidates, HaxDetector runs OpenCV Zoo's YOLOX COCO object detector on CPU. It reports recognized object types with their model confidence and source-frame bounding-box coordinates, overlays boxes/labels in the motion clip, and attaches the first detected object's annotated snapshot when available. Snapshots are enabled by default; set `include_snapshot` to `false` or pass `--no-include-snapshot` to disable them. Object confidence is a model score, not a calibrated probability; COCO classes do not include every object type. The default INT8 model is sampled at 2 frames/second only while the motion heuristic is active.

Motion clips are saved and alerted when the foreground-area ratio meets `motion_threshold` (default `0.003`, or 0.3% of the frame). This is an image-area measurement, not a probability that motion occurred. The object detector uses `object_confidence_threshold` (default `0.9`); this score is also not a calibrated probability. If no recognized object meets that score, the motion clip is still saved and its embed reports unclassified motion without an object box. `--motion-only` disables object detection but still sends an embed for each motion clip.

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

Edit `config.json` with input directory objects. Each entry requires `dir` and may override `webhook`, `motion_threshold`, and `object_confidence_threshold`; omitted settings use their global defaults. `default_webhook_url` is used when an input does not specify a webhook, but is unnecessary if every input has its own webhook. The old string-only `input_dirs` format is not accepted; move each path into an object and put its webhook on that object. Set `discord_user_id` to a numeric Discord user ID to ping it on motion alerts only; leave it `null` to disable pings. Existing `motion_webhook_url` and `no_motion_webhook_url` config keys and command-line flags remain accepted as default-webhook fallbacks, with the motion URL preferred when both are set. `config.json` is ignored by Git. Detection thresholds can be adjusted globally or per input; command-line threshold flags override both global and per-input JSON values. If `motion_dir` is omitted, clips go to `Motion/<input directory basename>` beside the shared parent directory.

## Run

```bash
bash run.sh
```

Command-line values take precedence over JSON settings. Repeat `--input-dir` to replace the configured input list (replaced entries use global settings), or pass `--config` to select another JSON file:

```bash
bash run.sh \
  --input-dir "<path/to/dir1>" \
  --input-dir "<path/to/dir2>" \
  --motion-dir "<path/to/motion-dir>" \
  --once
```

HaxDetector sends one Discord embed per motion clip, with input and output clip paths relative to their roots, event start/end and source timestamps in `YYYY-MM-DD HH:MM:SS.mmm` format, motion score and threshold, recognized object types and confidence, bounding-box coordinates, and disk usage for the filesystem containing `motion_dir`, shown as both percent used and `used / total` in human-readable units. Input paths include the input directory basename; output paths are relative to `motion_dir`. No-motion embeds include the input clip path. Motion alerts ping only the configured user ID, when set. Annotated image attachments are enabled by default when an object box is available.

Webhook failures log the HTTP status, response body, and safe diagnostic headers (`Server`, `CF-Ray`, and `Content-Type`) to help diagnose rejected sends; the webhook URL is not logged.

To send a diagnostic embed without processing a recording, run:

```bash
.venv/bin/python scripts/test_webhook.py --target default --client urllib
```

The script reads webhook URLs from the ignored `config.json` and reports the HTTP status, response body, and relevant headers such as `CF-Ray`, without printing the webhook URL. Use `--input-dir "<configured path>"` to test that input's route, including the default fallback, or `--target both` to test the default and every distinct input route. To compare the `discord.py` synchronous client with the built-in `urllib` sender, install the optional dependencies and use `--client both`:

```bash
.venv/bin/python -m pip install -e '.[webhook-test]'
.venv/bin/python scripts/test_webhook.py --target default --client both
```

Each selected client sends a separate test message. A successful send confirms delivery only; a Cloudflare 1010 response indicates a client-signature block and may not be resolved by changing libraries.

Logs are written under `logs/` by default. `latest.log` points to the active `HaxDetector.log`; it rotates at local midnight and retains up to 90 daily archives. The systemd service also forwards stdout/stderr to the user journal. The JSON `log_dir` setting or `--log-dir` changes the log location.

Useful options:

```text
--once                       Process probeable inputs now, then exit (only after capture has finished)
--poll-seconds 15            Directory rescan interval
--stable-seconds 60          Minimum unchanged period before probing
--max-workers N              Cap concurrent directory workers (default: one per input directory)
--include-snapshot           Attach an annotated snapshot to the motion webhook (on by default)
--sample-fps 4               Frames analyzed per second of source video
--object-sample-fps 2        Maximum object-inference rate during motion
--model-path models/...      Path to the installed YOLOX ONNX model
--motion-only                Disable object classification and annotated boxes
--object-confidence-threshold 0.9
--motion-threshold 0.003     Foreground-area ratio that qualifies as motion
--event-gap-seconds 2        Quiet gap that ends an event
--pre-roll-seconds 60
--post-roll-seconds 60
--state-db /path/state.db    Persistent processing state
```

The motion detector uses OpenCV MOG2 foreground extraction and connected-component filtering. Thresholds should be calibrated on representative day/night, weather, lighting, and scene-change footage. Do not treat the motion score as a probability: validate precision, recall, and false positives on labeled examples before unattended deployment. The object detector is the OpenCV Zoo YOLOX model (Apache-2.0, COCO classes); its confidence scores and labels are likewise not calibrated or guaranteed for every scene or object. A higher object-score threshold reduces low-scoring detections, but may also miss real objects. Review representative local recordings before relying on alerts. The INT8 model is the default for lower CPU cost; FP32 weights can be selected with `python scripts/download_model.py --precision fp32`. Inference runs on CPU.

The current pipeline uses CPU inference. By default, one worker handles each input directory, processing that directory's files sequentially; `max_workers` or `--max-workers` can cap concurrent input processing. Benchmark representative recordings on the deployment host and tune this limit before unattended operation.

Persistent state defaults to `.haxdetector/state.sqlite3` beside the config file, inside the repository when using its default `config.json`. This directory is ignored by Git. The database stores each resolved source path and its size/modified-time fingerprint, along with processing status, attempt count, last error, and retry time. A deleted source does not remove its database row; rows are not currently pruned automatically. Database growth is therefore proportional to distinct file versions, not polling frequency. Failures are retried with exponential backoff; the original videos remain untouched.

To clear the processed-file cache and start over, stop HaxDetector and remove `.haxdetector/state.sqlite3` beside the config file, then restart it. If you set `state_db` in `config.json` or use `--state-db`, remove that database file instead. This clears processing history only; it does not delete source videos or existing motion clips, so reprocessing may send duplicate alerts.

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

The user unit runs as the installing account, so it uses that account's normal filesystem permissions. Its template deliberately avoids hard-coded input/output paths and `ReadOnlyPaths`/`ReadWritePaths`; those locations come from `config.json` and may be on different mounts. `ProtectSystem=full` and `NoNewPrivileges=true` remain enabled.

## Packaging and model choice

`pyproject.toml` is the project metadata and dependency source of truth; `pip install -e .` is used by the installer. A separate `requirements.txt` would duplicate the runtime dependency declarations. If exact repeatable deployments are needed later, add a generated lock/constraints file rather than replacing the project metadata. See the [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/).

YOLOX is not universally the most accurate or fastest detector, but the OpenCV Zoo INT8 ONNX model is a practical fit here: it runs through the existing OpenCV DNN dependency, has no PyTorch/CUDA runtime requirement, and the [YOLOX-S model card](https://huggingface.co/opencv/opencv_zoo/blob/main/models/object_detection_yolox/README.md) reports 40.5 COCO AP (23.2 AP for small objects). Newer nano models such as [YOLO26n](https://docs.ultralytics.com/models/yolo26/) are worth benchmarking as candidate replacements, but vendor benchmark figures on different CPUs do not predict this server's OpenCV-DNN performance; also review the candidate's licensing before replacing the Apache-2.0 OpenCV Zoo model. The [GTX 750 Ti is listed as a legacy CUDA GPU](https://developer.nvidia.com/cuda/gpus/legacy); keep CPU inference as the reliable baseline unless a direct benchmark proves a supported GPU runtime is faster and stable. The best accuracy check is a labeled sample of target day/night footage, especially small or distant objects, not generic COCO scores.

## Testing

```bash
pytest
```

Tests use generated local videos and mock Discord HTTP requests; no external service or real webhook is required.

