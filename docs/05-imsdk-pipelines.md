# IMSDK pipelines that work: file or camera in, boxes, tracks and MQTT out

Run IMSDK 2.1.0 in Qualcomm's container, set `results=50`, and copy the pipeline closest to yours.

You don't need IMSDK or a container to run a model from Python: [chapter 2](02-will-my-model-run.md#how-do-i-load-it) does that on the board itself. This chapter is for video, where the decoding, resizing and drawing should stay off the CPU. What you need later, like picky clips, track IDs and how many streams fit, is in [IMSDK in depth](05b-imsdk-in-depth.md).

My first IMSDK app watched for left luggage and never saw a bag. The station clip had plenty of them. The post-processor was handing me five boxes a frame, the five it was surest of, and in a crowd those are always people. A single property fixed it, and most of the traps in this chapter are that size. Finding them is what takes the time.

## The short answers

| Question | Answer |
|---|---|
| Container or Ubuntu packages, and which version? | The container, version 2.1.0, pinned by its digest. `latest` moved to 2.2.0 on 23 Dec 2026 and I haven't tested that. [More](#container-or-ubuntu-packages-and-which-version) |
| Which pipeline do I copy? | Five cover all my apps: file with tracks, webcam, two models in a row, raw tensors into Python, and MQTT or Redis out. [Pick yours](#which-pipeline-do-i-copy) |
| Why do I only get 5 boxes? | `qtimlpostprocess` has `results=5` by default. Set it, up to 50. For more than 50, read the tensors yourself. [More](#why-do-i-only-get-5-boxes) |
| Why does the decoder refuse my clip? | Usually the H.264 profile or a color tag, not the picture. Some clips need a relabel, others a re-encode. [More](05b-imsdk-in-depth.md#why-does-the-decoder-refuse-my-clip) |
| How many streams fit? | Ten 1080p streams at 30 FPS or more, on both NPU cores, with my overlay. Twelve with IMSDK's own overlay. [More](05b-imsdk-in-depth.md#how-many-streams-fit) |
| How fast is a whole app? | 144 to 172 FPS for a detector with tracking on a 1080p file, about 50 for two models in a row. [More](05b-imsdk-in-depth.md#how-fast-is-each-app-end-to-end) |

![Four panels of the same nine seconds at a store entrance. Boxes on the people, then a numbered tag and trail on each, then only their feet against a line on the pavement, then the count of people in and out](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-people-analytics/cf93055785104d68ccd1fe421b4f47e8d721cdd3/images/pipeline.gif)

*What this chapter gets you: panels 1 and 2, boxes and tracks. Panels 3 and 4 are rules in Python, and those are in [From boxes to decisions](06-live-cameras-and-robots.md).*

### How to read the numbers here

Unless a row says otherwise, a number means: Dragonwing IQ-9075 EVK, Ubuntu 24.04, IMSDK in the `qimsdk-python` 2.1.0 container ([QAIRT 2.50](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L21)), a w8a8 `.tflite` model through the QNN TFLite delegate, delegate mode not set, CPU governor pinned to `performance`. FPS is the whole pipeline, reading a file as fast as it can. Sizes are width x height.

"Read, not measured" means it comes from Qualcomm's documentation or source code, at the date given. The source is [github.com/qualcomm/qimsdk](https://github.com/qualcomm/qimsdk/tree/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e), read on 26 Dec 2026 at the commit of 17 Dec. That is newer than the 2.1.0 image I ran, so a detail may differ. "Measured, not published yet" means I ran it on the same board and the log isn't public.

## What IMSDK is

IMSDK, also called the QIM SDK, is a set of GStreamer plugins from Qualcomm. Each plugin does a single job on a specific piece of the chip: the video codec decodes, the GPU resizes, the NPU runs the model. You string them together, and the pixels stay in hardware memory all the way. [Qualcomm's documentation](https://imsdkdocs.qualcomm.com) lists every plugin.

If you haven't used GStreamer: an *element* does a step, `!` joins two elements, a `tee` copies the stream into branches, and a `queue` gives the branch after it its own thread. An `appsink` hands data to your Python code, and an `appsrc` takes it back.

These are the ones my apps use:

| Element | Job | Runs on |
|---|---|---|
| `v4l2h264dec`, `v4l2h264enc` | decode and encode H.264 | video codec |
| `qtivtransform` | copy into hardware memory, resize, change color format | GPU |
| `qtimlvconverter` | turn a frame, or a crop, into the model's input tensor | GPU |
| `qtimltflite` | run the `.tflite` model | NPU |
| `qtimlpostprocess` | turn output tensors into boxes or keypoints, as text | CPU |
| `qtiobjtracker` | give each box an ID that follows it | CPU |
| `qtimetamux` | attach those boxes to the frame they came from | CPU |
| `qtivoverlay`, `qtivcomposer` | draw IMSDK's boxes, or blend your own layer | GPU |
| `qtimlmetaparser` | boxes to JSON | CPU |
| `qtimsgpub`, `qtiredissink` | publish to MQTT, to Redis | CPU |

The pipeline is [explained element by element](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L62-L78) in the luggage guide.

## Container or Ubuntu packages, and which version?

Use the container. Every number in this chapter comes from it, except where I say so.

| | Container, `qimsdk-python` 2.1.0 | Ubuntu packages from Qualcomm's PPA |
|---|---|---|
| Changes your board's own runtime? | No. It brings its own [QAIRT 2.50](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L21) and leaves [the 2.46 on my board](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L22) alone | It can, see [the traps](05b-imsdk-in-depth.md#if-you-install-the-ubuntu-packages-anyway) |
| Python App Builder (`qimsdk` package) | Included | Not in the build I installed on 5 Nov 2026 (0.1.3) |
| Size | [3.99 GB](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/README.md?plain=1#L56) | 217 packages with their dependencies (measured, not published yet) |
| Same sample (YOLOX w8a8, 640x640), same 1080p clip | [18.1 to 20.1 s](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/README.md?plain=1#L46) with start-up, three runs | 18.2 s, single run, governor not pinned (measured, not published yet) |

Speed doesn't separate them. Being able to throw the container away does.

### Pin the digest

```
artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python@sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e
```

That is 2.1.0, uploaded on [16 Oct 2026](https://artifacts.codelinaro.org/artifactory/api/storage/iot-solutions-microservices/qimsdk-python/2.1.0/manifest.json). The tag `:2.1.0` is the same image: I pulled it by tag and [got this digest](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/results/imsdk/pinned-2.1.0.log#L7).

**Gotcha: `latest` is a different image now.** Since [23 Dec 2026](https://artifacts.codelinaro.org/artifactory/api/storage/iot-solutions-microservices/qimsdk-python/latest/manifest.json) it points to 2.2.0 (`sha256:bb4e9978...`). [Qualcomm's page](https://imsdkdocs.qualcomm.com/advanced/docker) says that image holds IMSDK 2.1.1 and QAIRT 2.53 (read 26 Dec 2026, not measured), and the [release notes](https://imsdkdocs.qualcomm.com/relnotes) mark several changes as breaking. I haven't run it. Some of my own guides said `:latest`, and on 26 Dec the start scripts of [two](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/board/start_container.sh#L19) [repos](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/app/start_container.sh#L4) still did, so change that line before you run them. To see what you have:

```bash
sudo docker images --digests | grep qimsdk
```

### Start it

1. Install Docker, the broker if you want MQTT, and the server if you want Redis. Do that first: the container borrows the broker's library when it starts.

   ```bash
   sudo apt update && sudo apt install docker.io qcom-fastrpc1 mosquitto mosquitto-clients redis-server git curl
   ```

2. Fetch two files. The device file tells Docker which hardware the container may touch, the environment file sets the paths. These are the versions I ran with:

   ```bash
   sudo mkdir -p /etc/cdi /etc/docker/env
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
   ```

   **Gotcha:** that server answers `429` when it has had enough of you. It did it to me again while I wrote this. Wait a minute and repeat. The `-f` matters: without it, curl saves the error page as your device file.

   Qualcomm's page now links newer device files, made for 2.2.0. I haven't tried those with 2.1.0.

3. Pull the image and get Qualcomm's sample models, labels and video:

   ```bash
   sudo docker pull artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python@sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e
   curl -L -O https://raw.githubusercontent.com/qualcomm/sample-apps-for-qualcomm-linux/refs/heads/main/qualcomm-linux/scripts/download_artifacts_2.x.sh
   chmod +x download_artifacts_2.x.sh && ./download_artifacts_2.x.sh
   mkdir -p ~/Downloads/qimsdk_samples/out    # Qualcomm's sample writes its video here
   ```

   **Gotcha:** run the download script as yourself, not with `sudo`. With `sudo` the files land in `/root/Downloads`, [where nothing looks for them](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L177).

4. Copy a start script. To follow the pipelines below, use the luggage repo's: [the commands are here](#which-pipeline-do-i-copy), and it starts a container called `qimsdk21`. For an app of your own, [the smoke and fire script](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/scripts/board/start_container.sh#L16-L54) pins the digest. On top of Qualcomm's `docker run` it adds what every app of mine ended up needing:

   | Added | Why |
   |---|---|
   | `--device` for each USB camera | the only video nodes in Qualcomm's device file are the codec's, `/dev/video32` and `/dev/video33` |
   | `libmosquitto.so.1` from the board, read-only | the image lacks it, and `qtimsgpub` aborts without it |
   | `-e WAYLAND_DISPLAY=wayland-0` | Qualcomm's file says `wayland-1`; the desktop on my board is `wayland-0` |
   | your project folder | so you edit outside and run inside |

   To run the samples as well, mount them too: `-v $HOME/Downloads/qimsdk_samples:/home/qimsdk/Downloads/qimsdk_samples`, as [this script does](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/start_container.sh#L47-L54).

5. Check it. The first number should be [43](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/README.md?plain=1#L60) IMSDK elements (replace `qimsdk-smoke` with your container's name, `qimsdk21` if you took the luggage script):

   ```bash
   sudo docker exec qimsdk-smoke bash -c "gst-inspect-1.0 | grep -c qti; python3 -c 'import qimsdk; print(qimsdk.__file__)'"
   ```

**Gotcha: plug the camera in first.** The container only sees cameras that were there when it started. Plugged in later, it needs a new container.

**Gotcha: files owned by root.** The container runs as root, so everything it writes into your folder belongs to root. [Hand it back](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L232-L237) with `docker exec <name> chown -R $(id -u):$(id -g) <folder>`.

## Which pipeline do I copy?

| You have | Copy | What you get |
|---|---|---|
| a video file, and want boxes and tracks in Python | [Pipeline 1](#pipeline-1-a-file-in-boxes-and-tracks-in-python-an-mp4-out), `luggage_app.py` | tracked boxes, your rule, your overlay, an MP4 |
| a USB webcam | [Pipeline 2](#pipeline-2-a-usb-webcam-in), the same app with `--input camera` | the same, live on a monitor |
| a model that works on the crops of another model | [Pipeline 3](#pipeline-3-a-detector-into-a-pose-model), `fall_app.py` | a pose per person, joined to its box |
| a model IMSDK can't decode, or more than 50 boxes | [Pipeline 4](#pipeline-4-raw-tensors-into-python), `crowd_app.py` or `imsdk_source.py` | the raw output as float32 in NumPy |
| somebody else who needs the results | [Pipeline 5](#pipeline-5-mqtt-and-redis-out), `luggage_app.py --mqtt --redis` | JSON on a topic, class names included |

Before any of them, run Qualcomm's own sample on YOLOX. If this works, your NPU path works. It needs the luggage repo and [its container](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/start_container.sh), which mounts the samples. Pipelines 1, 2 and 5 use the same container:

```bash
git clone https://github.com/SamuelAlexander/dragonwing-unattended-luggage.git ~/luggage
~/luggage/scripts/start_container.sh
sudo docker exec qimsdk21 gst-ai-object-detection \
  --config-file=/home/qimsdk/luggage/configs/gst-ai-object-detection.json
```

The [config file](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/configs/gst-ai-object-detection.json) is a short JSON file: model, labels, video in, video out.

### Pipeline 1: a file in, boxes and tracks in Python, an MP4 out

```mermaid
flowchart TD
  F[MP4 file] --> D["v4l2h264dec<br/>video codec"]
  D --> T{{tee}}
  T --> V["qtimlvconverter<br/>GPU"]
  V --> N["qtimltflite, YOLOX<br/>NPU"]
  N --> P["qtimlpostprocess<br/>results=50"]
  P --> K["qtiobjtracker<br/>track IDs"]
  K --> S["appsink: your Python"]
  S -->|"appsrc: a transparent layer"| C["qtivcomposer<br/>GPU"]
  T -->|"the full frame"| C
  C --> E["v4l2h264enc, MP4"]
```

Script: [`luggage_app.py`](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L387-L549). For people, zones and lines, start from [`people_app.py`](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/people_app.py), which is the same pipeline and accepts more clips.

```bash
sudo docker exec qimsdk21 python3 /home/qimsdk/luggage/scripts/luggage_app.py \
  --input /home/qimsdk/luggage/test-data/aboda/aboda_v1.mp4 \
  --output /home/qimsdk/luggage/results/aboda_v1.mp4 \
  --events /home/qimsdk/luggage/results/aboda_v1_events
```

The clip has to be on the board first, [converted to H.264](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L210-L221). The middle of the app, in the Python App Builder, a little shortened:

```python
(p.add("queue", "qml")
  .add("qtimlvconverter", "pre")
  .add("queue", "qinf")
  .add("qtimltflite", "infer", "model", args.model, "delegate", "external",
       "external-delegate-path", "libQnnTFLiteDelegate.so",
       "external-delegate-options", "QNNExternalDelegate,backend_type=htp;")
  .add("queue", "qpost")
  .add("qtimlpostprocess", "post", "module", "yolov8", "labels", args.labels,
       "settings", json.dumps({"confidence": args.confidence}),
       "results", 50)
  .add_stream_filter("mltext", TextFilter())
  .add("qtiobjtracker", "tracker", "algo", "bytetrack"))
```

`module=yolov8` is right for YOLOX too. It takes [any detector with three outputs](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L84): boxes, scores and class numbers.

Pixels stay out of Python, apart from a snapshot per alert. It reads a few hundred bytes of text per frame, and hands back a transparent layer or changed text. That's why the trip through Python costs so little.

Four rules for the Python side:

1. **Send back exactly as many buffers as you got.** `qtimetamux` pairs frame N with data buffer N ([read](https://imsdkdocs.qualcomm.com/plugin-reference/qtimetamux), 26 Dec 2026). Skip a buffer and the video waits for it. Copy the timestamp across too, as [`_push`](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L241-L246) does.
2. **Catch every exception in the callback.** App Builder's `AppSink` turns it into a stopped pipeline [with no message](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L348). Print the traceback, then [push something neutral](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L226-L239).
3. **Set `async=false` on the appsink and on the last sink.** Otherwise the video waits for Python and Python waits for the video, and [nothing starts](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L439-L444).
4. **Copy the bytes out** with `get_raw_buffer().extract_dup(...)`. App Builder's `Buffer.data()` hands you a view that is [already unmapped](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L250-L252).

**Gotcha:** App Builder logs every element on every frame unless you tell it not to, tens of megabytes a run. [Two calls](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L610-L615) quiet it: `SetImsdkGstLogMode(ImsdkGstLogMode.GstLog)` and `SetImsdkLogLevel(ImsdkLogLevel.Warning)`.

**Gotcha:** add all elements first, then link. In App Builder every `Pipeline.add()` clears the "linked" flag, and an unlinked pipeline is [linked in the order you added things](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L240).

You can also draw with IMSDK's `qtivoverlay`: change the text and push it into `qtimetamux`. It's faster (see [the FPS table](05b-imsdk-in-depth.md#how-fast-is-each-app-end-to-end)) but the look is fixed. It has also let me down: with the App Builder pipeline the boxes held through a whole 73 s clip (measured, not published yet), and in a pipeline built with `Gst.parse_launch` they [came and went](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/board/readme_runs/README.md?plain=1#L27-L37). Look at frames from all over your clip before you trust it.

### Pipeline 2: a USB webcam in

Only the source changes:

```mermaid
flowchart TD
  C["v4l2src<br/>MJPEG, 1920x1080, 30 FPS"] --> J["jpegdec<br/>CPU"]
  J --> V["videoconvert to NV12<br/>CPU"]
  V --> Q["qtivtransform<br/>into hardware memory"]
  Q --> T{{tee}}
  T --> R["the rest of pipeline 1"]
```

```
v4l2src device=/dev/video2 ! image/jpeg,width=1920,height=1080,framerate=30/1
  ! jpegdec ! videoconvert ! video/x-raw,format=NV12 ! qtivtransform ! video/x-raw,format=NV12
```

Your device number may differ. Every step is there for a reason. The decoded JPEG sits in ordinary memory, which `qtimlvconverter` refuses, and `qtivtransform` [refuses the I420 format](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L396-L407) it comes in. So the CPU converts it, and `qtivtransform` copies it across.

```bash
sudo docker exec qimsdk21 python3 /home/qimsdk/luggage/scripts/luggage_app.py --input camera --display \
  --width 1920 --height 1080 --events /home/qimsdk/luggage/results/live
```

With a Logitech MX Brio at 1080p this ran at [29.0 FPS over 75 s and 29.9 FPS over 22 minutes](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/README.md?plain=1#L44-L45), start-up included (governor not noted). That is the camera's own rate, so the app wasn't the limit.

- **Set `sync=false` on `waylandsink`.** With sync on, the live view showed [7.8 FPS; with it off, 24.5](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L464-L468).
- **Encoding camera frames needs `output-io-mode=4`** on `v4l2h264enc`. For decoded files [use 5](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L472-L475).
- **A camera that offers NV12 skips the JPEG steps:** `v4l2src ! video/x-raw,... ! qtivtransform` [worked at 1280x720](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/crowd_app.py#L93-L94).
- **Drop old frames, never queue them.** A live branch wants `queue leaky=downstream`, as [`imsdk_source.py`](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/board/imsdk_source.py#L151-L156) does it.

Qualcomm's page warns that ["Camera is not supported in the container"](https://imsdkdocs.qualcomm.com/advanced/docker) (read 26 Dec 2026). USB webcams worked for me in 2.1.0. Cameras on the board's own camera connectors I haven't tried.

### Pipeline 3: a detector into a pose model

```mermaid
flowchart TD
  D["v4l2h264dec"] --> T0{{tee}}
  T0 --> V1["qtimlvconverter<br/>whole frame, 640x640"]
  V1 --> N1["qtimltflite: RTMDet<br/>NPU"]
  N1 --> P1["qtimlpostprocess<br/>module=yolov8"]
  P1 --> T3{{tee}}
  T3 --> A1["appsink: boxes"]
  T3 --> M["qtimetamux<br/>boxes onto the frame"]
  T0 -->|"the full frame"| M
  M --> T1{{tee}}
  T1 --> V2["qtimlvconverter<br/>mode=roi-batch-cumulative<br/>a crop per box, 192x256"]
  V2 --> N2["qtimltflite: HRNet<br/>NPU"]
  N2 --> P2["qtimlpostprocess<br/>module=hrnet"]
  P2 --> A2["appsink: poses"]
  T1 --> E["v4l2h264enc ! fakesink"]
```

Script: [`fall_app.py`](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/scripts/fall_app.py#L83-L131). This is its pipeline, with the paths shortened. For `<delegate options>`, see [below](#how-do-i-pass-delegate-options).

```
filesrc location=clip.mp4 ! qtdemux ! queue ! h264parse
 ! v4l2h264dec capture-io-mode=4 output-io-mode=4 ! video/x-raw,format=NV12 ! queue ! tee name=t0
t0. ! queue ! mux.
t0. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model=person_detector.tflite <delegate options> ! queue
 ! qtimlpostprocess module=yolov8 results=10 labels=yolox.json settings="{\"confidence\": 25.0}"
 ! text/x-raw ! tee name=td
td. ! queue ! mux.
td. ! queue ! appsink name=det emit-signals=true sync=false async=false max-buffers=0
qtimetamux name=mux ! queue ! tee name=t1
t1. ! queue ! qtimlvconverter mode=roi-batch-cumulative image-disposition=centre ! queue
 ! qtimltflite model=hrnet_pose_quantized.tflite <delegate options> ! queue
 ! qtimlpostprocess module=hrnet results=1 labels=hrnet_pose.json settings=hrnet_settings.json
 ! text/x-raw ! queue ! appsink name=pose emit-signals=true sync=false async=false max-buffers=0
t1. ! queue ! v4l2h264enc capture-io-mode=4 output-io-mode=5 ! fakesink sync=false async=false
```

The two models ran at [50.4 FPS](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L36-L38) on a 1080p clip, with 4.6 crops a frame. In those runs the last branch went through `qtivoverlay` and wrote an MP4, instead of ending in `fakesink`.

![How the fall app runs on the board. The decoded frame goes two ways: down through resize, detect and parse to find people, and straight on to the crop step, where each box becomes an input for the pose model. Python reads the result, and only text leaves over MQTT](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-fall-detection/8033340ec4646cebeff950838658bb14b3317e33/images/how-it-works.png)

*The same pipeline as an app. Each card says which part of the chip does the work. Person: [CAUCAFall](https://data.mendeley.com/datasets/7w7fccy7ky/5) by J. C. Eraso and others, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped and drawn on.*

What cost me time:

- **Build this pipeline with `Gst.parse_launch`.** In App Builder I set `mode` on `qtimlvconverter` as a number, and it stayed at its default without a word (measured, not published yet).
- **Boxes from Python never become crops.** I pushed the detector's own text back unchanged, through an `appsrc`: 202 pose buffers, [none from a real crop](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/board/readme_runs/metamux.log#L1). Tee the detector's text straight into `qtimetamux`, give Python a copy, and throw away what you don't want afterwards.
- **So every box gets a crop**, chairs and televisions included. I found no way to pick classes before the mux. Keep `results` low here.
- **Don't add a third branch in front of `qtimetamux`.** With a second detector on that tee, the crops came back empty after 200 to 470 frames. The same branch on the tee *after* the mux ran all 3,201 frames, twice (measured, not published yet). I never found the cause.
- **Join on `parent-id`.** You get a buffer per crop, not per frame. `parent-id` is the box's `id`, and the keypoints are fractions [of that box](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L101), not of the frame.
- **Lower the pose threshold.** Qualcomm's `hrnet_settings.json` drops poses under 51%, and people on the floor [score less](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L105).

### Pipeline 4: raw tensors into Python

`qtimlpostprocess` knows boxes, poses, masks and a few more. If your model's output isn't on its list, stop at the inference element:

```mermaid
flowchart TD
  D["v4l2h264dec"] --> T{{tee}}
  T --> V["qtimlvconverter"]
  V --> N["qtimltflite<br/>NPU"]
  N -->|"neural-network/tensors, FLOAT32"| A["appsink: np.frombuffer"]
  T --> Q["qtivtransform to BGR"]
  Q --> B["appsink: the picture, if you need it"]
```

```
... ! tee name=t
t. ! queue ! qtimlvconverter ! queue ! qtimltflite model=... <delegate options> ! queue
   ! neural-network/tensors,type=FLOAT32 ! appsink name=boxes
t. ! queue ! qtivtransform ! video/x-raw,format=BGR ! appsink name=picture
```

What arrives is already converted back to float32, even from an 8-bit model. All outputs come in a single buffer, back to back, so split it by the shapes you know.

| Copy | Model | What Python does with it |
|---|---|---|
| [`crowd_app.py`](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/crowd_app.py#L90-L106) | DM-Count, 960x544 | sums 8,160 density cells per zone |
| [`shelf_frames.py`](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/scripts/shelf_frames.py#L42-L52) | YOLOX-s, 640x640 | decodes up to [251 boxes](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L39) a frame |
| [`imsdk_source.py`](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/board/imsdk_source.py#L47-L88) | card detector, 1920x1088 | up to 150 boxes; also joins picture and boxes by timestamp |

Reading the boxes yourself isn't the slow way. On the 1920x1088 detector, a pipeline that stops at the network gave [58.3 FPS, and with `qtimlpostprocess` behind it 58.0](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/npu_modes.log#L5-L7) (mode `"1"`, untrained weights, governor not pinned), and the finished app's detector with its NumPy reader runs at [56](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/speed_trained.log#L15-L18) (mode `"1"`).

**Gotchas on this path**

- `module=tensor` sounds like the raw tap. It isn't: it's a reshaper for hand landmarks (measured, not published yet).
- The *input* tensor's buffer can be longer than the picture. At 416x416 it was [519,168 bytes of image in a 532,480-byte buffer](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L210). Read the first height x width x 3 bytes.
- The picture's lines are padded as well. Take the stride from the [video meta](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/board/imsdk_source.py#L176-L179).

### Pipeline 5: MQTT and Redis out

```mermaid
flowchart TD
  K["qtiobjtracker"] --> T{{tee}}
  T --> P["appsink: your Python"]
  T --> J["qtimlmetaparser module=json"]
  J --> T2{{tee}}
  T2 --> M["qtimsgpub: MQTT<br/>topic .../tracks"]
  T2 --> R["qtiredissink: Redis<br/>channel ...:tracks"]
  P -->|"add-publish signal"| M
```

The tracks go out on every frame without touching Python. Python adds only its events. Code: [`luggage_app.py`](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L498-L534).

```bash
sudo docker exec qimsdk21 python3 /home/qimsdk/luggage/scripts/luggage_app.py \
  --input /home/qimsdk/luggage/test-data/aboda/aboda_v1.mp4 \
  --output /home/qimsdk/luggage/results/aboda_v1.mp4 \
  --camera-name "CAM 05" --mqtt 127.0.0.1 --redis 127.0.0.1
mosquitto_sub -h 127.0.0.1 -t 'luggage/#' -v      # in another shell on the board
```

`qtimsgpub` wants a small config file: `mqtt_version = MQTTV311`, `id = ...` and `qos = 1`, [a line each](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L526-L532).

Nothing got lost on the way in the fall app, which publishes a message per frame from Python: a subscriber received [all 3,056 messages of a 3,056-frame clip](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/board/readme_runs/README.md?plain=1#L22-L25). It costs next to nothing too. The fall app ran at [49.6 FPS with MQTT](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L72-L75), against [49.8 to 50.8](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L55-L59) in its other runs. Those also wrote a debug MP4, so it isn't a clean comparison.

- **Don't use `qtimsgpub`'s own `json=true`.** It [drops the class names](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L268), so a subscriber can't tell a person from a bag. `qtimlmetaparser` keeps them.
- **But `qtimlmetaparser` loses poses.** For pose output it writes [only the timestamp](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L103). Parse the text and publish your own JSON.
- **Publish events with the `add-publish` signal**, `msgpub.emit("add-publish", topic, text)`. My first version pushed buffers through an `appsrc`. Once a video branch was in the pipeline, [nothing arrived](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board-app/README.md?plain=1#L34-L41), twice, without an error. The fall app does send its frames [through an `appsrc`](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/scripts/fall_app.py#L104-L114), and they all arrived. I don't know what makes the difference.
- **Redis here is live only.** `qtiredissink` uses `PUBLISH`, so nobody listening means [nothing kept](https://imsdkdocs.qualcomm.com/plugin-reference/qtiredissink) (read 26 Dec 2026).

## How do I pass delegate options?

As a single string. The options have the same names as in Python, but the type goes in front of the value and a semicolon closes the string:

```
delegate=external external-delegate-path=libQnnTFLiteDelegate.so
external-delegate-options="QNNExternalDelegate,backend_type=htp,htp_device_id=(string)0,htp_performance_mode=(string)1,cache_dir=/tmp/qnn_cache,model_token=mymodel-<size>-<mtime>;"
```

| Option | What it does | Rule |
|---|---|---|
| `backend_type=htp` | run on the NPU | always |
| `htp_device_id=(string)1` | second NPU core | `0` or `1` |
| `htp_performance_mode=(string)1` | faster NPU clock | a number, [never a word](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L24) |
| `cache_dir`, `model_token` | keep the prepared graph on disk | the folder [must exist](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/board/imsdk_source.py#L91-L99), or the option is ignored; put the file's size and time in the token |

The cache pays off quickly. A batch of 100 short clips went from about 40 s to about 6 s a clip (measured, not published yet).

**Gotcha: `Failed to set powerConfig with error 0x32ce`.** You'll see this line as soon as you set the performance mode in 2.1.0. The faster mode works anyway:

| Same pipeline | Mode not raised | Mode `"1"`, with the error line |
|---|---|---|
| Train app: three YOLOX runs a frame, 640x640, w8a8, 1080p file | [75.3 FPS](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/speed.txt#L17-L18) | [106.2 FPS](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/speed.txt#L5-L8), twice |
| Card detector alone, 1920x1088, w8a8, governor not pinned | [24.4 ms](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/npu_modes.log#L4) a frame | [17.0 ms](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/npu_modes.log#L5) a frame |

The line that does matter is `Replacing 317 out of 317 node(s) with delegate`. If the two numbers differ, part of your model runs on the CPU. What the modes mean is in [How fast is it](03-how-fast.md#which-performance-mode).

## Why do I only get 5 boxes?

Because `qtimlpostprocess` keeps [5 results by default](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/board_facts.log#L4-L7) and drops the rest, least confident first. Set `results=50`, the most it takes.

**Ask for more than 50 and you're back at 5.** In a `Gst.parse_launch` pipeline I set 150 and [got 5 again](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/README.md?plain=1#L141), with no error. When you need more than 50, use [pipeline 4](#pipeline-4-raw-tensors-into-python).

![The same crowded card table twice. With qtimlpostprocess 50 of 110 boxes come back and most cards have a corner missing. With my own reader all 110 are there](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-table-twin/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/images/fifty-boxes.png)

*Same frame, same network, on the board. Left: `qtimlpostprocess` at its limit. Right: the raw output, read in Python.*

In a dense crowd the cap hides itself well. I counted a stadium exit with up to 199 people using YOLOX on a computer, with the same limit of 50. The count [sat at 50 in 297 of 602 frames](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L49) and looked perfectly steady.

Boxes go missing for [other reasons](05b-imsdk-in-depth.md#other-reasons-boxes-go-missing) too: a label that starts with a digit, a box at the picture's edge, a space in a label, or a threshold you didn't set.

**Your model may have 8 outputs at most.** With 9 the process dies with `stack smashing detected`. [What to do](05b-imsdk-in-depth.md#can-my-model-have-more-than-8-outputs).

## What reaches Python

Text. A buffer per frame from the detector or tracker, unescaped here to be readable:

```
ObjectDetection, timestamp=(guint64)50966666666, bounding-boxes=(structure)<
  "person, confidence=(double)92.48, color=(uint)16711935, id=(uint)256,
   rectangle=(float)< 0.116, 0.170, 0.288, 0.813 >, tracking-id=(uint)29;" >;
```

| Field | Meaning |
|---|---|
| first word | the label, spaces turned into dots |
| `confidence` | percent, 0 to 100 |
| `rectangle` | x, y, width, height, as fractions of the frame |
| `id` | number within the frame. A pose's `parent-id` points here |
| `tracking-id` | added by `qtiobjtracker` |
| `color` | `0xRRGGBBAA`, used by `qtivoverlay` |
| `timestamp` | the frame's time in nanoseconds |

In the buffer each level is escaped again with backslashes, and a NUL byte closes it. Take my parser: [`imsdk_meta.py`](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/imsdk_meta.py) reads and writes this format, [`imsdk_pose.py`](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/scripts/imsdk_pose.py) reads poses. Neither needs GStreamer (the second wants NumPy), so you can test your rules on any computer.

**When the model's input is taller than the picture.** A 1080-line frame goes into a 1088-line input with 8 lines of padding. The boxes still come back as fractions of the [real 1080 lines](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/coordinates.log#L6), so there's nothing to correct. By default `qtimlvconverter` keeps the aspect ratio, puts the picture top left and [pads with black](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L141). Pad your calibration pictures the same way.

## When it doesn't start, or looks wrong

**The decoder refuses your clip?** Convert it like this. It's what [`to_h264.sh`](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/scripts/to_h264.sh) runs, and it was enough for two fall datasets in AVI and for the Pexels clips I used there:

```bash
ffmpeg -i in.avi -an -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p \
  -vf "scale='min(1920,iw)':-2" -movflags +faststart out.mp4
```

It doesn't touch the color tags. If the board still says no, or you don't want to re-encode, [this table](05b-imsdk-in-depth.md#why-does-the-decoder-refuse-my-clip) has every kind of clip I met.

| What you see | Most likely | More |
|---|---|---|
| `not-linked` or `not-negotiated` before the first frame | the clip's profile or color tag, or its sound track | [The clips](05b-imsdk-in-depth.md#why-does-the-decoder-refuse-my-clip) |
| `does not have FD memory` | a frame in ordinary memory reached an IMSDK element. End an unused video branch in `v4l2h264enc ! fakesink`, never in a bare `fakesink` | [Do and don't](05b-imsdk-in-depth.md#why-does-it-say-does-not-have-fd-memory) |
| Exactly 5 boxes a frame | `results` isn't set, or is over 50 | [Above](#why-do-i-only-get-5-boxes) |
| Some boxes or labels never show up | the label's name, the picture's edge, or the threshold | [The other reasons](05b-imsdk-in-depth.md#other-reasons-boxes-go-missing) |
| IDs jump from person to person | the tracker matches places, not looks | [Track IDs](05b-imsdk-in-depth.md#can-i-trust-the-track-ids) |
| Bags on the floor or people lying down aren't found | stock YOLOX never learned them | [Its blind spots](05b-imsdk-in-depth.md#what-does-stock-yolox-miss) |
| It runs, but slowly | your drawing, not the model | [FPS of each app](05b-imsdk-in-depth.md#how-fast-is-each-app-end-to-end) |
| Any other message | | [Error messages, word for word](08-error-index.md) |

## What I don't know yet

- **How image 2.2.0 behaves.** Qualcomm's [release notes](https://imsdkdocs.qualcomm.com/relnotes) for the IMSDK 2.1.1 in it list a new post-processor for rotated boxes and models with a batch size above 1. Everything here is from 2.1.0.
- **Why boxes pushed from Python draw reliably in one app** and come and go in another.
- **Why a third branch before `qtimetamux` empties the crops.**
- **4K input.** I always scaled it down to 1920 wide first. H.265, RTSP and the board's own camera connectors are untested as well.

---

[Contents](../README.md) | Back: [It runs, but the answers are wrong](04-right-answers.md) | Next: [IMSDK in depth](05b-imsdk-in-depth.md)
