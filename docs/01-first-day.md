# First day with the board: what to install, what to leave alone, and a first run on the NPU

Early on with this board I installed a graphics package, and the desktop stopped letting me in.

I typed the right password and the login page came back. It looked exactly like a wrong password. The cause was a driver made for Ubuntu Server, on a board that runs Ubuntu Desktop.

This chapter gets you from a board that boots to a model on the NPU, and keeps you away from that package.

## The short answers

| Question | Answer |
|---|---|
| What do I install, in which order? | Qualcomm's set-up page first. Then the QNN runtime, a hold on its version, and a Python environment per project. Docker only when you need IMSDK. [More](#what-do-i-install-in-which-order) |
| Which package breaks the desktop? | `qcom-adreno1`, on Ubuntu Desktop. It's meant for Server. [More](#which-packages-break-the-desktop) |
| Which packages move the QNN version? | `apt upgrade`, `qairt-libs`, `qairt-headers`, `libqnn-dev`, `libsnpe-dev`, and Qualcomm's install script. [More](#which-packages-move-the-qnn-version) |
| Why is my webcam not `/dev/video0`? | Other drivers make video nodes too, and the order changes. On my board the same webcam was `video2` in some runs and `video0` in others. Find it by name. [More](#why-is-my-webcam-not-devvideo0) |
| How do I show a window on the monitor from SSH? | Three variables in front of the command: `DISPLAY`, `XAUTHORITY` and `QT_QPA_PLATFORM=xcb`. And `opencv-python`, not the headless build. [More](#how-do-i-show-a-window-on-the-monitor-from-ssh) |
| How do I know the NPU is reachable? | Look for the device nodes and the delegate file, then time a model on the CPU and on the NPU. Mine took 16.29 ms and 6.00 ms. [More](#how-do-i-know-the-npu-is-reachable) |

![An IQ-9075 EVK in a purple case on a desk. On the monitor behind it, a webcam picture with a person and a chair in boxes, and "97.2 FPS inference (NPU)" in the corner](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/images/live-webcam.gif)

*Where the day ends: a webcam, a model on the NPU and a window on the monitor. The number in the corner counts the model alone.*

## How to read this guide

Every number links to the file it came from, at a fixed commit. Three labels tell you how far to trust a line:

| Label | What it means |
|---|---|
| **Measured** (or no label, with a link to a log) | I ran it on my own board. The link opens the log, or the guide that shows the output. |
| **Measured, not published yet** | I ran it on the same board, but the log isn't public. You have only my word for it. |
| **Read, not measured** | It's from a document or a package list. I give the link and the date, and I haven't tried it. |

All of it is about this setup, unless a line says otherwise:

| Part | Version | Where I read it |
|---|---|---|
| Board | Dragonwing IQ-9075 EVK | |
| System | Ubuntu 24.04.4 LTS, Desktop | [log, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L3) |
| Kernel | 6.8.0-1089-qcom, later 6.8.0-1093-qcom | [10 Dec](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L2), [24 Dec](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/board_env.log#L2) |
| QNN runtime (QAIRT) on the board itself | 2.46.0 | [10 Dec](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L4-L6), [24 Dec](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L22) |
| QNN runtime inside the IMSDK 2.1.0 container | 2.50.0 | [24 Dec](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L20-L21), [the same image under its 2.1.0 tag](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/results/imsdk/pinned-2.1.0.log#L7) |
| Python | 3.12.3 | [10 Dec](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L10) |
| LiteRT (`ai-edge-litert`) on the board itself | 2.1.6, 2.4.1 and 2.5.0, by project | [2.1.6](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L7), [2.4.1](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L8), [2.5.0](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/results/npu-models.json#L6) |

**Gotcha:** the board and the container each bring their own QNN runtime. If you quote a time, say which of the two it ran on.

QAIRT is Qualcomm's AI runtime. QNN is the part of it that talks to the NPU, and the delegate is the plug-in that hands a `.tflite` model to QNN.

## What do I install, in which order?

```mermaid
flowchart TD
    A[Qualcomm's set-up page:<br/>power, network, SSH, monitor] --> B[Write down the kernel<br/>and the QAIRT version]
    B --> C{Is the delegate file<br/>already there?}
    C -->|no| D[Install the QNN runtime]
    C -->|yes| E[Hold the QAIRT version]
    D --> E
    E --> F[Python environment<br/>for the project]
    F --> G[Time a model<br/>on the CPU and the NPU]
    G --> H[Docker and IMSDK,<br/>only when you need them]
```

**1. Set the board up.** Follow [Qualcomm's set-up page](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device) (read 26 Dec 2026) until SSH works. Plug the monitor in before you switch the board on, as the page asks.

**2. Write down what you have.** You'll want this the day a number changes.

```bash
grep PRETTY_NAME /etc/os-release; uname -r; python3 --version
dpkg -l | grep -E 'qairt|libqnn|libsnpe|qcom-adreno'
df -h /
```

Your kernel may differ from the page's. The set-up page shows 6.8.0-1057, and [the upgrade page](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/update-software/upgrade-ubuntu) 6.8.0-1064 (both read 26 Dec 2026). Mine is newer than both.

**3. Get the QNN runtime.** First look if it's there:

```bash
ls -l /usr/lib/libQnnTFLiteDelegate.so
grep -rs qcom-ppa /etc/apt/sources.list.d/
```

If the first line finds the file, go to step 4. If not, it's in the package `qairt-libs`, in Qualcomm's package archive. `libqnn1` is an empty package that brings it in. Run the first line below only if the `grep` found nothing:

```bash
sudo apt-add-repository -y ppa:ubuntu-qcom-iot/qcom-ppa
sudo apt install -y libqnn1
```

**Gotcha:** don't add the archive twice. [A Qualcomm tutorial](https://dragonwingdocs.qualcomm.com/tutorials/pi05-vla-on-dragonwing-npu) says the stock image already has it, and that apt stops with an error on a second entry (read, not measured, 26 Dec 2026).

You'll get 2.49, not my 2.46. [Which version should I take?](#should-i-take-246-or-249)

**4. Hold the version.** Now, before the next `apt upgrade`:

```bash
sudo apt-mark hold qairt-libs qairt-dsp-binaries
apt-mark showhold
```

If `dpkg` also listed `qairt-headers`, hold it too. These are normal Ubuntu commands. I have no public log of them on this board.

**5. Make a Python environment for each project.**

```bash
sudo apt install -y python3-venv git
python3 -m venv venv
venv/bin/pip install ai-edge-litert==2.1.6 opencv-python==5.0.0.93 numpy==2.5.1
```

These three ran together on Python 3.12.3 and QAIRT 2.46 ([log](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/board_env.log#L4-L10)). Write the versions into a `requirements.txt`. For my first projects I didn't, and today I can't say which LiteRT they ran on.

**6. Docker, only for IMSDK.** You don't need it to run a model from Python. When you want camera and video pipelines, go to [IMSDK pipelines that work](05-imsdk-pipelines.md).

The board ships without a compiler. If a project needs one, install `cmake` and `build-essential` ([the LLM guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L292-L296)).

## Which packages break the desktop?

`qcom-adreno1`. It swaps the graphics driver that the Ubuntu desktop runs on for Qualcomm's own.

| | |
|---|---|
| What you see | The right password brings you back to the login page. (Measured, not published yet.) |
| Check | `dpkg -l \| grep qcom-adreno` |
| Fix | Remove the package and restart, over SSH if you must. My desktop came back. (Measured in July 2026, not published yet.) Today there are [more parts to remove](#what-i-dont-know-yet). |
| Does the NPU need it? | No. After I removed it the NPU ran YOLOv11n again and found the same objects with the same scores: [6.92 ms](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L7) over 10 runs. |

That last row is YOLOv11n at 640x640, w8a8, in the delegate's default performance mode. The log doesn't name the QAIRT version or the CPU governor.

[Edge Impulse's page for this board](https://docs.edgeimpulse.com/hardware/boards/qualcomm-iq9075-evk) gives the same warning, and [Qualcomm's package page](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/Install_required_software_packages) marks the package "only for Ubuntu Server" (both read 26 Dec 2026).

### You can have OpenCL and keep the desktop

The driver now comes in parts. This is what the [package list](https://ppa.launchpadcontent.net/ubuntu-qcom-iot/qcom-ppa/ubuntu/dists/noble/main/binary-arm64/Packages.gz) for Ubuntu 24.04 said on 26 Dec 2026:

| Package | What it brings | On Ubuntu Desktop |
|---|---|---|
| `qcom-adreno-cl1` | OpenCL | Fine. The desktop came up after a restart. (Measured, not published yet, 5 Nov 2026.) |
| `qcom-adreno-common1` | Shared files. `qcom-adreno-cl1` needs it. | Fine, but it changes a setting for windows, [see below](#why-the-window-needs-these-three). |
| `qcom-adreno1` | All of it, with OpenGL, EGL and Vulkan | Leave it alone |
| `qcom-adreno-dev`, `qcom-ib2c`, `qcom-ib2c-dev` | They pull in `qcom-adreno1` | Leave them alone (read, not measured) |

For OpenCL, install `qcom-adreno-cl1` by name.

### Look before you install

Ask apt what it would do. `-s` only simulates:

```bash
sudo apt-get install -s PACKAGE | grep -E '^(Inst|Remv)'
```

If you see `qcom-adreno1`, or a `qairt` package you didn't ask for, stop.

**Gotcha:** right after a start, Ubuntu's automatic updates can hold the package lock for minutes. Let apt wait for it: `sudo apt-get -o DPkg::Lock::Timeout=900 install PACKAGE`. (Measured, not published yet.)

## Which packages move the QNN version?

I read this from the same package list, on 26 Dec 2026. I haven't tried each row.

| If you install | Your QAIRT | Why |
|---|---|---|
| `apt upgrade`, without a hold | Moves to the newest | |
| `qairt-libs` | Moves to the newest | It is the runtime |
| `qairt-headers` | Moves to the newest | The headers want the runtime of exactly their own version |
| `libqnn-dev`, `libsnpe-dev` | Moves, if the headers aren't installed yet | They bring in `qairt-headers` |
| `qairt-tools`, `qnn-tools`, `snpe-tools` | Stays, if `qairt-libs` is there, but the tools are newer than the runtime | They accept any `qairt-libs` |
| `libqnn1`, `libsnpe1` | Stays, if `qairt-libs` is there | They are empty packages that ask for `qairt-libs` 2.43 or newer |
| `tensorflow-lite-qcom-apps` | Stays | It doesn't ask for QAIRT. It does bring `qcom-adreno-cl1`. |

**Gotcha:** holding `libqnn1` alone protects nothing, because it's empty. Hold `qairt-libs` and `qairt-dsp-binaries`. The real files are in those two.

**Gotcha:** the install script on [Qualcomm's package page](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/Install_required_software_packages) moves the version too. It installs `libqnn-dev`, runs `apt-get upgrade -y` and restarts the board. On Ubuntu Desktop it leaves `qcom-adreno1` out, and it adds another archive to update Mesa. Read it before you run it. I haven't.

### Should I take 2.46 or 2.49?

On 26 Dec 2026 the archive offered only 2.49 for Ubuntu 24.04. All my published numbers from the board itself that name a version are from 2.46. I have never installed 2.49. I only ran two YOLO models against its unpacked files on 3 Nov 2026: they worked, and the default performance mode was still the slow one. (Measured, not published yet.)

- **Running float models?** 2.46 [computes two of my float detectors wrongly](04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu), without an error. 2.50, in the IMSDK container, gets them right. I don't know on which side 2.49 is, so compare with the CPU.
- **Starting something new?** Take what apt gives you, write the version down and hold it.
- **Repeating my numbers?** You want 2.46. Launchpad still had the [`qairt-libs`](https://launchpad.net/~ubuntu-qcom-iot/+archive/ubuntu/qcom-ppa/+files/qairt-libs_2.46.0-0ubuntu1~bpo24.04.1_arm64.deb) (93 MB) and [`qairt-dsp-binaries`](https://launchpad.net/~ubuntu-qcom-iot/+archive/ubuntu/qcom-ppa/+files/qairt-dsp-binaries_2.46.0-0ubuntu1~bpo24.04.1_arm64.deb) (33 MB) files that day. I checked that the links answer. I haven't installed the runtime from them.

## Why is my webcam not /dev/video0?

Because it isn't the only thing with a video node. Qualcomm's camera software makes some, and so do the video encoder and decoder. My start scripts [have to skip them](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/start_container.sh#L25-L36): `cam-req-mgr`, `cam_sync`, `/dev/video32` and `/dev/video33`. The webcam takes numbers that are free.

And they don't stay the same. This is the same Logitech MX Brio on the same board:

| Date | The webcam was | Log |
|---|---|---|
| 7 Dec 2026 | `/dev/video2` | [luggage](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/live/icon_session_2026-12-07.log#L2) |
| 9 Dec 2026 | `/dev/video2` | [luggage](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/live/mxbrio_1080p.log#L1) |
| 10 Dec 2026 | `/dev/video2` | [crowd density](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board-webcam/README.md?plain=1#L1), [V-JEPA](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L49) |
| 15 Dec 2026 | `/dev/video0` | [luggage](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/v4l2_parm.txt#L1) |
| 24 Dec 2026 | `/dev/video0` | [V-JEPA](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24/README.md?plain=1#L3) |

Some of my guides say that the webcam moves to `/dev/video2` once IMSDK is installed. The last two rows show that this isn't a rule. I haven't looked into what moved it back.

So look it up by name:

```bash
for d in /sys/class/video4linux/video*; do
  echo "/dev/$(basename "$d")  $(cat "$d/name")"
done
```

In Python:

```python
from pathlib import Path

import cv2

def find_camera(name, root="/sys/class/video4linux"):
    """Number of the first video node whose name contains `name`."""
    nodes = sorted(Path(root).glob("video*"), key=lambda p: int(p.name[5:]))
    for node in nodes:
        if name.lower() in (node / "name").read_text().lower():
            return int(node.name[5:])
    raise SystemExit(f"no camera called {name!r}, is it plugged in?")

cap = cv2.VideoCapture(find_camera("brio"))
```

A webcam often has two nodes with the same name ([log](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/results/imsdk/pinned-2.1.0.log#L2-L3)). My apps take the lower one that gives pictures. I tested this function on a copy of the folder, not on the board. A longer version that ran there asks each node what it can do: [`find_webcam`](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L74-L87).

No camera in the list? Check `lsusb`, then plug it in again. Mine has dropped off the USB bus before. (Measured, not published yet.)

### The picture is slow: about 10 frames a second

Ask for MJPG, and ask before you set the size:

```python
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # first
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
```

Without it my first webcam, a [Logitech C922](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L79), sent raw pictures, [near 10 a second at 720p](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L524). With MJPG, the MX Brio gave [30.00 a second at 1920x1080](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/v4l2_parm.txt#L21-L29), over 300 frames and with no model running.

A size that works in one app can fail in another. In one of mine the MX Brio [refused 1280x720](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/README.md?plain=1#L261). In another it [ran at that size](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board-webcam/README.md?plain=1#L1), as raw NV12. See what yours offers with `v4l2-ctl -d /dev/video0 --list-formats-ext`, from the package `v4l-utils`.

**Gotcha:** the USB ports hang on a shared hub, so all your USB 2 cameras share the 480 Mbit/s of a single USB 2 link. (Measured, not published yet.) Raw pictures from several cameras won't fit.

## How do I show a window on the monitor from SSH?

Log in on the monitor first, so that a desktop is running. Then, over SSH:

```bash
DISPLAY=:0 XAUTHORITY=$(ls /run/user/1000/.mutter-Xwaylandauth.*) \
  QT_QPA_PLATFORM=xcb venv/bin/python app.py
```

This is [the line from my depth guide](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L315). `1000` is the first user on the board. Check yours with `id -u`.

### Why the window needs these three

- **`DISPLAY=:0`** names the monitor. An SSH session has none.
- **`XAUTHORITY`** is the key to it. The end of the file name is new after every start, so look it up each time. (Measured, not published yet.)
- **`QT_QPA_PLATFORM=xcb`** is for OpenCV. The package `qcom-adreno-common1` sets this variable to `wayland` for the whole system, and OpenCV from pip can't open a window that way. (Measured, not published yet.)

**Gotcha:** the variable is set when you log in, but not when you run a single command with `ssh board command`. So the same app can work from your computer and crash from the board's own terminal. Always set it. (Measured, not published yet.)

**Gotcha:** `opencv-python-headless` can't open windows at all. Install `opencv-python` if you want a picture on the monitor ([YOLOv11 guide](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L187)). Install only one of the two. [Both use the same folder](https://pypi.org/project/opencv-python/), so they get in each other's way (read 26 Dec 2026).

**Gotcha:** don't take a screenshot with `gnome-screenshot` while the monitor is off or unplugged. The desktop crashed and took every open window with it. Check first that `cat /sys/class/drm/card*-*/status` says `connected`. (Measured, not published yet.)

The error text for each of these is in [Error messages, word for word](08-error-index.md).

### Saving video crashes Python

With `opencv-python` 5.0.0.93 on the board, asking `cv2.VideoWriter` for `avc1` [crashes the process](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L56-L57). Use `mp4v`, and convert the file with `ffmpeg` if you need H.264.

## How do I leave a job running, and stop it?

SSH can drop. Mine stopped answering while the board [read a 16.8 GB model from disk](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L376). So start long jobs on their own, with a log:

```bash
setsid venv/bin/python app.py > app.log 2>&1 < /dev/null &
pgrep -af app.py          # note the number in front
tail -f app.log
```

Stop it by that number:

```bash
kill 12345
```

**Gotcha:** don't use `pkill -f app.py` over SSH. It also matches your own SSH command and [cuts you off](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/scripts/stop_live.sh#L4-L5).

**Gotcha:** never use `kill -9` on an app that holds the NPU. Its memory [stays taken until the next restart](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/README.md?plain=1#L158). How that looks, and how to check it, is in [Stop the process cleanly](02-will-my-model-run.md#stop-the-process-cleanly).

So let your app close properly on Ctrl+C and on a plain `kill`. Python doesn't do the second by itself:

```python
import signal, threading

stop = threading.Event()
signal.signal(signal.SIGINT, lambda *_: stop.set())
signal.signal(signal.SIGTERM, lambda *_: stop.set())

while not stop.is_set():
    ...                    # a frame

del interpreter            # closes the delegate, which frees the NPU's memory
```

That's how [my V-JEPA app](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/scripts/wm_live.py#L364-L366) does it.

## How do I know the NPU is reachable?

Three checks, from quick to sure.

**1. Is the NPU there?**

```bash
ls -l /dev/fastrpc-cdsp /dev/fastrpc-cdsp1
```

You should see two, for the two NPU cores. If you may not open them, add yourself to their group with `sudo usermod -aG fastrpc $USER` and log in again. Both are from [Qualcomm's tutorial](https://dragonwingdocs.qualcomm.com/tutorials/pi05-vla-on-dragonwing-npu) (read, not measured, 26 Dec 2026).

**2. Is the delegate there?**

```bash
ls -l /usr/lib/libQnnTFLiteDelegate.so
```

**3. Does it run a model faster than the CPU?** This takes two small models from my YOLOv11 guide. The folder is 25 MB, instead of 223 MB for the whole guide:

```bash
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu.git first-run
cd first-run
git sparse-checkout set --no-cone '/scripts/' '/models/' '/test-data/bus.jpg'

python3 -m venv venv
venv/bin/pip install ai-edge-litert==2.1.6 opencv-python==5.0.0.93 numpy==2.5.1

cd scripts
M=../models/yolov11n_det_w8a8_qcs9075.tflite
../venv/bin/python bench.py --model $M --backend cpu --label first-day-cpu
../venv/bin/python bench.py --model $M --backend htp --label first-day-npu
```

`htp` is the NPU. Each run prints a time and what it found in a photo of a bus. Mine, from 13 July 2026:

| YOLOv11n, 640x640, w8a8 | Mean of 50 runs | In the photo | Log |
|---|---|---|---|
| CPU, 8 threads | 16.29 ms | 4 people, 1 bus | [row](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L5) |
| NPU | 6.00 ms | 4 people, 1 bus | [row](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L6) |

Only copying the input and the model itself are timed. The NPU ran in the delegate's default performance mode. The log doesn't name the QAIRT or LiteRT version, nor the CPU governor, so expect the same order, not the same decimals.

**You're done if** the second time is well below the first and both find the bus and the people. The NPU is reachable, and it gives this model the right answer on this photo.

Two things that look wrong and aren't:

- **A long log about stages, and a pause.** The delegate prepares the model for the NPU, once per start. It took [under a second for this file, and about 7 s for the float one](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L522).
- **A line about `rpcmem_init`.** It's [harmless](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L341), and useful: in my logs the path in it [names the QAIRT version](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board_run.log#L1) that loaded.

If it stops with an error, look it up in [Error messages, word for word](08-error-index.md). If you want your own model there, go to [Will my model run on the NPU?](02-will-my-model-run.md) And the NPU's default mode isn't its fastest: see [How fast is it?](03-how-fast.md)

## What's on the board

| Part | What it is | Source |
|---|---|---|
| CPU | 8 Arm cores, up to 2.36 GHz. The compiler target is Cortex-A78C. | [Qualcomm's overview](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/device-overview) (read), [LLM guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L308) |
| NPU | Two Hexagon cores, version v73. A model runs on a single core, [the same default core for every app](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L92-L97) unless you choose. | [v73 in a log](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/s8/run_8.log#L27), [both cores in use](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L87-L91) |
| GPU | Adreno 663 | [Qualcomm's overview](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/device-overview) (read) |
| Memory | 36 GB by Qualcomm's page, about 34 GB on my board | [Qualcomm's overview](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/device-overview) (read), [LLM guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L327) |
| Disk | 112 GB for the system. 53 GB were free on mine in August 2026. | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L2-L3) |
| Power in | 12 to 36 V, barrel plug | [Qualcomm's set-up page](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device) (read) |
| Power sensor | None that Linux can read. To know the watts, measure at the plug. | Measured, not published yet |
| Heat | 48.7 °C idle, 55.4 °C after a YOLOX-s benchmark with the CPU at full clock (hottest sensor on the chip) | [log](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/board_env.log#L3-L4) |

The disk fills faster than you'd think:

| What | Takes |
|---|---|
| The IMSDK 2.1 container | [3.99 GB](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/disk.log#L4) |
| Qualcomm's sample models and video | [691 MB](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/disk.log#L7) |
| V-JEPA: models, prepared NPU graphs, Python environment | [3.4 + 1.7 + 0.3 GB](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/README.md?plain=1#L122) |
| A 30B language model with its vision part | [16.8 + 1.4 GB](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L318) |

## What I don't know yet

- **Does anything change on QAIRT 2.49?** I ran two YOLO models against its unpacked files and never installed it.
- **Does 2.46 still install cleanly from the Launchpad files?** The links answer. That's all I checked.
- **Why did the webcam move from `video2` back to `video0`?** I have the logs, but not the reason.
- **How do you repair the desktop today?** In July 2026 I removed `qcom-adreno1` and that was it. Since then the driver comes in parts, and they may stay behind. By the package list, the ones to remove with it are `qcom-adreno-egl1`, `qcom-adreno-gles1`, `qcom-adreno-gles2` and `qcom-adreno-vulkan1`. I haven't tried that.
- **How many watts does it draw?** I have no measurement I can show you.
- **Do the cameras on the ribbon connectors work the same way?** All my runs used USB webcams or files.

---

[Contents](../README.md) | Next: [Will my model run on the NPU](02-will-my-model-run.md)
