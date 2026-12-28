# Error messages, word for word: cause, fix and where I met it

Search this page for a piece of your message, without the numbers in it.

These are messages I met myself, each with its cause and its fix. It isn't a full list of what the tools can print.

Before you search, two rules save time:

1. **Read the first complaint, not the last.** The last line of a Python traceback mostly tells you that something further up went wrong. [An example](#why-the-last-line-is-rarely-the-cause).
2. **`<E>` doesn't mean your app is broken.** The delegate prints it for things that don't matter too. If the answers are right and the app keeps running, start with the harmless messages below.

No message at all? Go to [Silent failures](#silent-failures).

## The short answers

### Harmless: carry on

| You see | It means |
|---|---|
| [`Starting stage: ...`](#starting-stage) | The model is being prepared for the NPU |
| [`dummy call to rpcmem_init`](#rpcmem) | Nothing |
| [`Failed to set powerConfig with error 0x32ce`](#powerconfig) | The faster mode works anyway |
| [`<E> ... 'GatherNd' ...`](#gathernd) | An operation stays on the CPU |
| [`DspTransport call failed`](#dsptransport), after the last frame | The frames are fine, but the shutdown may not be clean |
| [`PROVISIONING_DEVICE`](#provisioning) | A test job is waiting. Your file is ready |

### These stop you

| You see | First thing to try |
|---|---|
| **Loading and running a model** | |
| [`std::invalid_argument`, `what():  stoi`](#stoi) | Give the delegate option a number, not a word |
| [`Failed to modify graph with delegate!`](#modify-graph) | Too many models on the NPU core, or started all at once |
| [`Failed to create engine!`](#modify-graph) | The same |
| [`qnn_graph_execute failed. Error 6001`](#error-6001) | Restart the board, then close your app properly |
| [`Failed to prepare graph ... Error 1003`](#error-6001) | The same |
| [`Error Creating map -12`](#error-6001) in the kernel log | The same |
| [`Cannot set tensor: Dimension mismatch`](#dimension-mismatch) | Swap the input's layout |
| **AI Hub, on your computer** | |
| [`Something went wrong (an exception was thrown)`](#something-went-wrong) | Ask for the real error |
| [`Model cannot be published: no release assets available`](#release-assets) | Create the missing file |
| [`QAIRT version 2.38 is not supported`](#qairt-not-supported) | Use an arm64 Python |
| [`QAIRT version 2.45 is not supported`](#qairt-not-supported) | Add a profile option |
| [`OSError: [Errno 22]`](#errno-22) | Answer the hidden question |
| [`Model file has not yet been uploaded`](#not-yet-uploaded) | Wait and download again |
| [`cannot have output dtype 'uint16'`](#uint16) | Use w8a8 or float |
| [`No module named 'cv2'`](#no-module-cv2) | Install the model's extras |
| [`exceeded the maximum execution time`](#execution-time) | Compile ahead of time |
| **IMSDK and video** | |
| [`not-linked`](#not-linked) | Look at the clip's profile, sound and color tags |
| [`not-negotiated`](#not-negotiated) | Look at the clip's color tags |
| [`Buffer pool activation failed`](#pool-activation) | Encode the clip again as bt601 |
| [`does not have FD memory`](#fd-memory) | Look at the end of your pipeline |
| [`Unsupported format I420`](#i420) | Convert to NV12 first |
| [`Failed to submit request to converter`](#submit-request) | Add a `videoconvert` |
| [`Buffer ... not writable, skipping!`](#not-writable) | The overlay skipped this frame |
| [`stack smashing detected`](#stack-smashing) | Get the model under 9 outputs |
| [`Could not serialize list/array value of type 'GstStructure'`](#serialize) | Rename labels that start with a digit |
| [`gst_mosquitto_handler_init`](#mosquitto) | Lend the container `libmosquitto` |
| [`Failed to link static elements at index`](#link-static) | Add everything first, then link |
| [`buffer size 3133440 is smaller then negotiated size 7077888`](#smaller-then) | Start the streams a second apart |
| [`eos sent too early`](#eos-too-early) | Run fewer streams |
| [`HTTP 429`](#http-429), curl error 22 | Wait a few minutes, download again |
| [`Permission denied`](#permission-denied) in your own folder | Take the files back from root |
| **Desktop and Python** | |
| [A correct password is refused](#login) | Remove `qcom-adreno1` |
| [`Could not find the Qt platform plugin "wayland"`](#qt-wayland) | Set `QT_QPA_PLATFORM=xcb` |
| [`Could not load the Qt platform plugin "xcb"`](#qt-xcb) | Tell the app which monitor |
| [`The function is not implemented. Rebuild the library with`](#not-implemented) | Install `opencv-python`, not the headless build |
| [`terminate called without an active exception`](#active-exception) | Join your camera thread |
| **Language models** | |
| [`this custom template is not supported, try using --jinja`](#jinja) | Add `--jinja` |
| [HTTP 400 on a long prompt](#http-400) | Raise `-c` |
| [`content: ""`](#empty-content) | Raise `max_tokens` |
| [`cmake: command not found`](#cmake) | Install the build tools |

### Which "terminate called" is it?

Three messages in this list begin alike, and only the end tells them apart.

| After `terminate called` | Go to |
|---|---|
| `after throwing an instance of 'std::invalid_argument'` | [a word in a delegate option](#stoi) |
| `after throwing an instance of 'std::runtime_error'` | [a missing `--jinja`](#jinja) |
| `without an active exception` | [a thread that wasn't joined](#active-exception) |

## How to read an entry

**Proven** means that I changed the cause and the message went away, or that a log shows it. **Likely** means it fits, and that's all I have.

The text comes word for word from a public log or guide, and the entry links to it. Some logs were never published. There I checked the wording in the program's source code, or say **from my notes, no public log**. All links to other people's source code are read, not measured (26 Dec 2026). Three dots in a message mean I cut something out.

Everything except the AI Hub part ran on the Dragonwing IQ-9075 EVK with Ubuntu 24.04. "On the board" is QAIRT 2.46. "In the container" is Qualcomm's IMSDK 2.1 image, which [brings QAIRT 2.50](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/board_env.log#L21). Other versions may word a message differently.

## Loading and running a model

<a id="stoi"></a>
### `terminate called after throwing an instance of 'std::invalid_argument'`

```
terminate called after throwing an instance of 'std::invalid_argument'
  what():  stoi
exit status: 134
```

- **Cause, proven:** a delegate option holds a word where a number belongs, such as `"log_level": "error"` or `"htp_performance_mode": "burst"`. Python can't catch it.
- **Fix:** a number in quotes: `"1"`. `backend_type` takes a word, `cache_dir` a folder and `model_token` a name. [The table](02-will-my-model-run.md#how-do-i-load-it) has the common options.
- **Met:** [log, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/delegate_stoi.log#L1-L4), on the board. The `burst` case is in [another guide's notes](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L24).
- **More:** [How do I load it?](02-will-my-model-run.md#how-do-i-load-it)

<a id="modify-graph"></a>
### `Failed to modify graph with delegate!` and `Failed to create engine!`

```
ERROR: Restored original execution plan after delegate application failure.
... Failed to modify graph with delegate!
... Failed to create engine!
```

- **Cause, proven:** the NPU core is full. An 8th YOLOX pipeline (w8a8, 640x640) on the same core failed in [2 of 2 runs](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L95-L97) on 9 Dec 2026, and [again on 15 Dec](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L43) on kernel 6.8.0-1093. [6.8.0-1096 loads an 8th](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/262420a63a5e99687bf144ed3970a6fd7c012a78/README.md?plain=1#L328).
- **Another cause, likely:** 8 or more pipelines [started in the same instant](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L105-L108). I start them a second apart since then.
- **Fix:** put half of them on the other core with `htp_device_id=(string)1`, and start them a second apart.
- **Met:** [log, 9 Dec 2026](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/s8/run_8.log#L8-L10), in the container. The `<E>` lines that come with it, up to `Transport layer setup failed: 14001`, are [the same failure](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/s8/run_8.log#L26-L38).
- **More:** [How many streams fit?](05b-imsdk-in-depth.md#how-many-streams-fit)

<a id="error-6001"></a>
### `qnn_graph_execute failed. Error 6001`, `Error 1003`, `Error Creating map -12`

In your app, and after a while on every start:

```
qnn_graph_execute failed. Error 6001
Failed to prepare graph ... Error 1003
```

In the kernel's log, `sudo journalctl -k | grep fastrpc`:

```
Error Creating map -12
```

- **Cause, proven:** earlier runs ended without closing the delegate, and the NPU's memory is still taken. `kill -9`, `os._exit` and crashes do that.
- **Fix:** restart the board. Then let your app stop its threads, `del` the interpreter and leave normally.
- **Met:** [notes of the run, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L139-L149), on the board, LiteRT 2.1.6. Error 6001 also came [once with a freshly written graph cache](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-run-2026-12-10.md?plain=1#L110-L112) and was gone on the next try. I don't know why. My notes have the 1003 message ending in `through transport layer`.
- **More:** [Stop the process cleanly](02-will-my-model-run.md#stop-the-process-cleanly)

<a id="dimension-mismatch"></a>
### `ValueError: Cannot set tensor: Dimension mismatch`

- **Cause, proven:** the model wants the other layout. You send `1x640x640x3` and it expects `1x3x640x640`, or the reverse. The float and the 8-bit file of the same model can differ.
- **Fix:** read `get_input_details()[0]["shape"]` and transpose to match.
- **Met:** [YOLO26 guide](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L513), [depth guide](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L486), on the board.
- **More:** [Input layout](02-will-my-model-run.md#input-layout-read-it-dont-assume-it)

<a id="starting-stage"></a>
### `Starting stage: Graph Preparation Initializing`

```
Starting stage: Graph Preparation Initializing
Completed stage: Graph Preparation Initializing (227 us)
Starting stage: Graph Optimizations
```

- **Harmless.** The delegate prepares the model for the NPU, once per start.
- **To shorten it:** give the delegate a cache folder that exists.
- **Met:** [log, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench/float_htp_perf-default.log#L2-L25), on the board.
- **More:** [Why does the first inference take seconds?](03-how-fast.md#why-does-the-first-inference-take-seconds)

<a id="rpcmem"></a>
### `dummy call to rpcmem_init`

```
.../rpcmem_android.c:38:dummy call to rpcmem_init, rpcmem APIs will be used from libxdsprpc
```

- **Harmless.** It comes with every start, and `rpcmem_deinit` with every end.
- **Met:** [YOLO26 guide](https://github.com/SamuelAlexander/dragonwing-yolo26-cpu-to-npu/blob/5e5e97683da734af726fbf133030788f1d35206f/README.md?plain=1#L320), [log](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/bench/float_htp_perf-default.log#L1), on the board and in the container.
- **More:** [How do I know the NPU is reachable?](01-first-day.md#how-do-i-know-the-npu-is-reachable)

<a id="powerconfig"></a>
### `<E> Failed to set powerConfig with error 0x32ce`

- **Harmless in my measurements.** You get it in the container as soon as you set `htp_performance_mode`, and the pipeline [ran faster all the same](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/speed.txt#L5-L20). I don't know what the number stands for.
- **Check instead:** `Replacing 317 out of 317 node(s) with delegate`. Two equal numbers mean that the whole model is on the NPU.
- **Met:** [log, 24 Dec 2026](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/speed.txt#L5-L8), in the container.
- **More:** [How do I pass delegate options?](05-imsdk-pipelines.md#how-do-i-pass-delegate-options)

<a id="gathernd"></a>
### A wall of `<E>` lines about `GatherNd`

```
[1]  <E> Unsupported input/output datatypes requested for the HTP Op 'GatherNd' in the node 'node_id_0_op_type_GatherNd_op_count_0'. There is a mismatch for the combination of inputs and outputs.
```

- **Harmless.** The NPU can't run this operation, so it stays on the CPU. With a graph cache the lines appear only on the first start.
- **Met:** [log](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/board/m5/fall_app.log#L12) and [guide](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L420), RTMDet-m in w8a8, in the container.
- **More:** [Did every node go to the NPU?](02-will-my-model-run.md#did-every-node-go-to-the-npu)

<a id="dsptransport"></a>
### `<E> DspTransport call failed`, at the end of a run

```
 <E> DspTransport call failed, error 0x0000000f
 <E> Failed to delete context 1. Error (1003) through transport layer
 <E> Failed to cleanup device tranport: 1003
```

- **Harmless for that run.** All 200 frames were done before it came. (`tranport` is Qualcomm's spelling.)
- **Cause, likely:** the app doesn't close the delegate properly. After I fixed the shutdown, [nine later runs](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/tree/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-rerun-2026-12-24) printed no `<E>` line at all.
- **Fix:** close it as for [Error 6001](#error-6001), or that may be next.
- **Met:** [log, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-vjepa-world-model/blob/076868c0ed4af1e8b1ce95c9cb427c99ff4a1545/results/board-live-brio-grid.log#L20-L64), on the board, LiteRT 2.1.6.
- **More:** [Stop the process cleanly](02-will-my-model-run.md#stop-the-process-cleanly)

## AI Hub, on your computer

<a id="something-went-wrong"></a>
### `Something went wrong (an exception was thrown)`

- **Cause, proven:** the tool hides the real error.
- **Fix:** run it again with `QAIHM_CLI_VERBOSE_EXCEPTIONS=1` in front, and look up what you get then.
- **Met:** [gaze guide](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L149), `qai-hub-models` 0.58.0. The line is still in [the source of 0.59.0](https://github.com/qualcomm/ai-hub-models/blob/v0.59.0/cli/qai_hub_models_cli/cli.py#L542) (read 26 Dec 2026).
- **More:** [When the AI Hub command stops](02-will-my-model-run.md#when-the-ai-hub-command-stops)

<a id="release-assets"></a>
### `Model cannot be published: no release assets available`

- **Cause, proven:** you aren't publishing anything. The tool looks for a file, `release-assets.yaml`, that its own package doesn't contain.
- **Fix:** create it: `printf 'models: []\n' > <site-packages>/qai_hub_models/models/<model>/release-assets.yaml`
- **Met:** [gaze guide](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L149-L152), `qai-hub-models` 0.58.0, and [depth guide](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L399-L404), 0.59.0.
- **More:** [When the AI Hub command stops](02-will-my-model-run.md#when-the-ai-hub-command-stops)

<a id="qairt-not-supported"></a>
### `QAIRT version ... is not supported by AI Hub`

```
Scheduled compile job (...) successfully. To see the status and results:
...
ValueError: QAIRT version 2.38 is not supported by AI Hub.
```

The compile job has succeeded. Get the file with `hub.get_job("...").get_target_model().download("model.tflite")`. Then fix the cause, which depends on the number:

| Number | Cause, proven | Fix |
|---|---|---|
| `2.38` | An Intel Python on an Apple Silicon Mac. pip went back to an old `qai-hub-models`, 0.39.1. | An arm64 Python, 3.10 to 3.13 |
| `2.45`, ending in `by AI Hub Workbench` | `qai-hub-models` 0.59.0 asks for a version that the cloud has retired | `--profile-options="--qairt_version=default"` |

- **Met:** 2.38 in the [YOLOv11 guide](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L143-L148), July 2026. The cause is from my notes. 2.45 on 26 Dec 2026 with YOLO26 segmentation, measured, not published yet.
- **More:** [Set up Python without losing a day](02-will-my-model-run.md#set-up-python-without-losing-a-day)

<a id="errno-22"></a>
### `OSError: [Errno 22] Invalid argument`

It comes right after a question like this:

```
... requires external repo ... Ok to clone?
```

- **Cause, proven:** the tool asks before it clones a model's repository, and your script has no keyboard to answer with.
- **Fix:** put the loading code inside `with always_answer_prompts(True):`, from `qai_hub_models.utils.asset_loaders`. It clones without asking, so look at the address first.
- **Met:** [gaze guide](https://github.com/SamuelAlexander/dragonwing-gaze-attention/blob/99ae6a15fc8f1fce0a908399e40b22bd52180dd7/README.md?plain=1#L155-L162), EyeGaze, `qai-hub-models` 0.58.0. The words `Invalid argument` are from my notes, the question from [the source](https://github.com/qualcomm/ai-hub-models/blob/v0.58.0/src/qai_hub_models/utils/external_repo.py#L593).
- **More:** [When the AI Hub command stops](02-will-my-model-run.md#when-the-ai-hub-command-stops)

<a id="not-yet-uploaded"></a>
### `qai_hub.client.UserError: Model file has not yet been uploaded.`

- **Cause, proven:** you asked a few seconds too early. The job is fine.
- **Fix:** try again every 10 seconds for two minutes, as [this script](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/aihub_compile.py#L115-L125) does.
- **Met:** [log, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/aihub/compile_qnrf_960x544_float.log#L29).
- **More:** [When the AI Hub command stops](02-will-my-model-run.md#when-the-ai-hub-command-stops)

<a id="provisioning"></a>
### It hangs at `PROVISIONING_DEVICE`

- **Harmless.** The test run on a hosted board is waiting for its turn. The compile is done.
- **Fix:** press Ctrl+C. Next time add `--skip-profiling --skip-inferencing`.
- **Met:** [depth guide](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L490).
- **More:** [When the AI Hub command stops](02-will-my-model-run.md#when-the-ai-hub-command-stops)

<a id="uint16"></a>
### `QuantizeLinear layer ... cannot have output dtype 'uint16'`

```
When targeting TF-Lite, QuantizeLinear layer 'QcQuantizeOp_images_q' cannot have output dtype 'uint16'.
```

- **Cause, proven:** you quantized to w8a16 and asked for a `.tflite`. This compile takes no 16-bit activations there.
- **Fix:** w8a8 or float. For w8a16 you have to leave the TFLite route.
- **Met:** [log, 10 Dec 2026](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/results/yolo26_w8a16.log#L5), YOLO26n-depth.
- **More:** [When 8 bits aren't enough](04-right-answers.md#when-8-bits-arent-enough-w8a16)

<a id="no-module-cv2"></a>
### `No module named 'cv2'`, during an export

- **Cause, likely:** since 0.64.0 `qai-hub-models` no longer installs a model's extras through the name in square brackets.
- **Fix:** `qai-hub-models install <model> --yes`, or pin 0.59.0 and install `ultralytics` yourself.
- **Met:** `qai-hub-models` 0.70.0, 26 Dec 2026, YOLO26 segmentation. From my notes, no public log.
- **More:** [Set up Python without losing a day](02-will-my-model-run.md#set-up-python-without-losing-a-day)

<a id="execution-time"></a>
### `The process ended because it exceeded the maximum execution time.`

```
The process ended because it exceeded the maximum execution time. Consult the runtime log for more details.
```

- **Cause, likely:** the graph is too big to be prepared in the time a hosted board gives it.
- **Fix:** compile ahead of time with `--target_runtime precompiled_qnn_onnx`.
- **Met:** a Mask2Former as a `.tflite` on AI Hub's hosted IQ-9075, Dec 2026. Measured, not published yet.
- **More:** [What if the graph is too big?](02-will-my-model-run.md#what-if-the-graph-is-too-big)

## IMSDK and video

<a id="not-linked"></a>
### `streaming stopped, reason not-linked (-1)`

- **Cause, proven for my clips:** the hardware decoder doesn't accept what the file says about itself: `progressive-high`, an sRGB transfer tag, 10 bits (measured, not published yet), or [no H.264 at all](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L474). A sound track can do it too, if your code links the wrong pad.
- **Fix:** ask the file with `ffprobe`, then relabel or re-encode it. `ffprobe` can't show you `progressive-high`, so take the second command in the chapter for that. The table there has a cure for each type.
- **Met:** [cards guide](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/README.md?plain=1#L132-L133), [people guide](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L171), in the container.
- **More:** [Why does the decoder refuse my clip?](05b-imsdk-in-depth.md#why-does-the-decoder-refuse-my-clip)

If App Builder prints `[NOT_LINKED] parse:sink`, look further up first. It may only be [the echo of another failure](#why-the-last-line-is-rarely-the-cause).

<a id="not-negotiated"></a>
### `streaming stopped, reason not-negotiated (-4)`

- **Cause, proven, before the first frame:** the clip was made from JPEG pictures. It's full range and has no color tags.
- **Fix:** [convert it to limited range and tag it BT.709](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L475-L495).
- **Another cause before the first frame:** color tags the decoder doesn't take, such as [an sRGB transfer with no matrix](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L475). Rewrite the tags, no re-encoding needed.
- **After some frames, likely:** too many streams. With 13 of them, [the encoder refused the format](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench-2026-12-15/s13_split/run_13.log#L28-L46) first.
- **Met:** [crowd guide](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L227), [people guide](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L275), in the container.
- **More:** [Why does the decoder refuse my clip?](05b-imsdk-in-depth.md#why-does-the-decoder-refuse-my-clip)

<a id="pool-activation"></a>
### `Buffer pool activation failed`

- **Cause, likely:** the color tag. Files tagged `bt709` failed in a pipeline that relabels `bt470bg` clips. I can't explain it.
- **Fix:** encode the clip again as bt601.
- **Met:** [warehouse guide](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L178), Dec 2026, in the container. The text is GStreamer's: [source](https://github.com/GStreamer/gstreamer/blob/3e29c9a77650d5d1b860d5538aa9d41883f9f258/subprojects/gst-plugins-good/sys/v4l2/gstv4l2videodec.c#L573-L575) (read 26 Dec 2026).
- **More:** [Why does the decoder refuse my clip?](05b-imsdk-in-depth.md#why-does-the-decoder-refuse-my-clip)

<a id="fd-memory"></a>
### `Buffer ... does not have FD memory!`

- **Cause, proven in the first two:** a frame in ordinary memory reached an element that needs hardware memory. I caused it with a bare `fakesink` at the end of the camera path, with a `tee` after `qtivoverlay`, and with decoded JPEG frames.
- **Fix:** end the path in `v4l2h264enc ! fakesink`, take snapshots with a pad probe, and send JPEG frames through `videoconvert` and `qtivtransform`.
- **Met:** [notes of the run](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/board/readme_runs/README.md?plain=1#L13-L16), 9 Dec 2026, and [luggage app](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L113-L118), in the container. The JPEG case is from my notes. The whole line is in [Qualcomm's source](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-base/gst/video/gles-video-converter.cc#L569).
- **More:** [Why does it say "does not have FD memory"?](05b-imsdk-in-depth.md#why-does-it-say-does-not-have-fd-memory)

<a id="i420"></a>
### `Unsupported format I420!`

- **Cause, proven:** `qtivtransform` doesn't take I420, and that's what `jpegdec` gives for a USB webcam.
- **Fix:** `jpegdec ! videoconvert ! video/x-raw,format=NV12 ! qtivtransform`
- **Met:** from my notes, no public log. The cure is in the [luggage app](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L396-L407), in the container. The wording matches [Qualcomm's source](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-base/gst/video/gles-video-converter.cc#L302).
- **More:** [A USB webcam in](05-imsdk-pipelines.md#pipeline-2-a-usb-webcam-in)

<a id="submit-request"></a>
### `Failed to submit request to converter!`

- **Cause, proven:** you feed `qtivcomposer` a layer made in Python. It lives in ordinary memory.
- **Fix:** a `videoconvert` between your `appsrc` and the composer.
- **Met:** [luggage guide](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L137), in the container.
- **More:** [Why does it say "does not have FD memory"?](05b-imsdk-in-depth.md#why-does-it-say-does-not-have-fd-memory)

<a id="not-writable"></a>
### `Buffer ... not writable, skipping!`

```
... qtivoverlay overlay.c:2214:gst_overlay_transform_ip:<voverlay0> Buffer 0xffff0c005140 not writable, skipping!
```

- **It means:** `qtivoverlay` didn't draw on this frame. The pipeline goes on, so your boxes come and go. [The source](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-voverlay/overlay.c#L2436-L2439) says so plainly. Its line numbers differ from the log's, so I read another version than the one I ran.
- **Cause, likely:** another branch of your pipeline still holds the same frame.
- **Fix, not tried:** draw in a branch that shares the frame with nobody, or draw your own layer.
- **Met:** [log, 9 Dec 2026](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/pipeline_1080p.log#L30), in the container: 2,601 such lines in a run of [3,056 frames](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/pipeline_1080p.log#L2633).
- **More:** [Boxes and tracks in Python](05-imsdk-pipelines.md#pipeline-1-a-file-in-boxes-and-tracks-in-python-an-mp4-out)

<a id="stack-smashing"></a>
### `stack smashing detected`

- **Cause, proven:** the model has more than 8 outputs. IMSDK has [room for 8](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-base/gst/ml/ml-type.h#L42).
- **Fix:** join outputs that share a scale, inside the `.tflite`. [This script](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/scripts/merge_outputs.py) does it.
- **Met:** [gate guide](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L131), a head detector with 9 outputs, Dec 2026, in the container.
- **More:** [Can my model have more than 8 outputs?](05b-imsdk-in-depth.md#can-my-model-have-more-than-8-outputs)

<a id="serialize"></a>
### `Could not serialize list/array value of type 'GstStructure'`

- **Cause, proven:** a label starts with a digit, like `10H`. IMSDK drops every box with that label, and this line is the only sign.
- **Fix:** name the labels `n0`, `n1` and so on, and put the real names back in Python.
- **Met:** from my notes, no public log, 24 Dec 2026, in the container. The cure is in the [cards app](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/board/imsdk_source.py#L38-L51). The text is GStreamer's: [source](https://github.com/GStreamer/gstreamer/blob/3e29c9a77650d5d1b860d5538aa9d41883f9f258/subprojects/gstreamer/gst/gstvalue.c#L420).
- **More:** [Why do I only get 5 boxes?](05-imsdk-pipelines.md#why-do-i-only-get-5-boxes)

<a id="mosquitto"></a>
### `gst_mosquitto_handler_init: Assertion ...`

```
gst_mosquitto_handler_init: Assertion `NULL != mosquitto_handler->lib_handle' failed.
```

- **Cause, proven:** the container has no `libmosquitto.so.1`, and `qtimsgpub` needs it for MQTT.
- **Fix:** install `mosquitto` on the board and mount its library into the container, as [this script](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/start_container.sh#L38-L45) does.
- **Met:** [luggage guide](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L350), [falls guide](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L416). The line above is put together from [Qualcomm's source](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-msgbroker/protocol/mqtt/mqtt.c#L266) and my notes. Yours has the program and the file in front.
- **More:** [Start it](05-imsdk-pipelines.md#start-it)

<a id="link-static"></a>
### `Failed to link static elements at index 13 and 14`

- **Cause, proven:** you added an element after the last `link()`. In App Builder every `add()` makes it forget your links.
- **Fix:** add everything first, then link.
- **Met:** [smoke guide](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L352), in the container. Your two numbers will differ.
- **More:** [Boxes and tracks in Python](05-imsdk-pipelines.md#pipeline-1-a-file-in-boxes-and-tracks-in-python-an-mp4-out)

<a id="smaller-then"></a>
### `buffer size 3133440 is smaller then negotiated size 7077888`

- **Cause, likely:** 8 or more pipelines started in the same instant and raced for the decoder. (`then` is GStreamer's spelling.)
- **Fix:** start them a second apart. [This script](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/streams.sh) does.
- **Met:** [notes of the benchmark](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L105-L108), Dec 2026, in the container. GStreamer [goes on to blame the driver](https://github.com/GStreamer/gstreamer/blob/3e29c9a77650d5d1b860d5538aa9d41883f9f258/subprojects/gst-plugins-good/sys/v4l2/gstv4l2allocator.c#L342-L344).
- **More:** [How many streams fit?](05b-imsdk-in-depth.md#how-many-streams-fit)

<a id="eos-too-early"></a>
### `eos sent too early: bug in decoder -- please file a bug`

```
dec: 8 frames 281-291 left undrained after CMD_STOP, eos sent too early: bug in decoder -- please file a bug
```

- **Cause, likely:** too many streams. I only saw it with 13 at once, and all 13 stopped early.
- **Fix:** run fewer.
- **Met:** [log, 15 Dec 2026](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench-2026-12-15/s13_split/run_7.log#L76), [table](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L49), in the container.
- **More:** [How many streams fit?](05b-imsdk-in-depth.md#how-many-streams-fit)

<a id="http-429"></a>
### `HTTP 429`, or curl stops with error 22

- **Cause, proven:** the server with Qualcomm's device files limits how often you may download.
- **Fix:** wait a few minutes, then run the line again. Keep `-f` in the curl command, or it saves the error page as your file.
- **Met:** [luggage guide](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L158), [smoke guide](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/README.md?plain=1#L156), [gate guide](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L104).
- **More:** [Start it](05-imsdk-pipelines.md#start-it)

<a id="permission-denied"></a>
### `Permission denied`, in your own project folder

- **Cause, proven:** the container runs as root, so the files it wrote belong to root.
- **Fix:** `docker exec <name> chown -R $(id -u):$(id -g) <folder>`
- **Met:** [falls guide](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L418).
- **More:** [Start it](05-imsdk-pipelines.md#start-it)

## Desktop and Python

<a id="login"></a>
### The login refuses a correct password

You don't get a message. The login page just comes back, as with a wrong password.

- **Check:** `sudo grep gdm-password /var/log/auth.log`. If the log took your password, the desktop crashed after it.
- **Cause, proven:** the package `qcom-adreno1`, which is made for Ubuntu Server.
- **Fix:** remove it over SSH and restart.
- **Met:** July 2026, on the board. From my notes, no public log.
- **More:** [Which packages break the desktop?](01-first-day.md#which-packages-break-the-desktop)

<a id="qt-wayland"></a>
### `Could not find the Qt platform plugin "wayland"`

- **Cause, proven:** `qcom-adreno-common1`, which comes with IMSDK's packages, sets `QT_QPA_PLATFORM=wayland` for the whole system. OpenCV from pip only brings the `xcb` plugin.
- **Fix:** put `QT_QPA_PLATFORM=xcb` in front of your command.
- **Met:** on the board, after I installed IMSDK's Ubuntu packages on 5 Nov 2026, with exit status 134. From my notes, no public log. The wording follows [Qt's source](https://github.com/qt/qtbase/blob/466c39658ace54a0b1787e4fc78406cb72212efa/src/gui/kernel/qguiapplication.cpp#L1361-L1363), which adds a folder at the end.
- **More:** [Why the window needs these three](01-first-day.md#why-the-window-needs-these-three)

<a id="qt-xcb"></a>
### `Could not load the Qt platform plugin "xcb"`, `could not connect to display`

- **Cause, proven:** you're on SSH, and the app doesn't know which monitor to use.
- **Fix:** set `DISPLAY` and `XAUTHORITY`, or start it from the board's own desktop.
- **Met:** [YOLOv11 guide](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/README.md?plain=1#L520), on the board.
- **More:** [How do I show a window on the monitor from SSH?](01-first-day.md#how-do-i-show-a-window-on-the-monitor-from-ssh)

<a id="not-implemented"></a>
### `The function is not implemented. Rebuild the library with ...`

```
The function is not implemented. Rebuild the library with Windows, GTK+ 2.x or Cocoa support. If you are on Ubuntu or Debian, install libgtk2.0-dev and pkg-config, then re-run cmake or configure script
```

- **Cause, proven:** `opencv-python-headless` is installed, and it can't open windows.
- **Fix:** don't rebuild anything. `pip uninstall opencv-python-headless`, then `pip install opencv-python`.
- **Met:** described in the [depth guide](https://github.com/SamuelAlexander/dragonwing-monocular-depth/blob/0c387ed4706008a8557a308d398989df17b465bc/README.md?plain=1#L194). The text is from [the source of OpenCV 5.0.0](https://github.com/opencv/opencv/blob/5.0.0/modules/highgui/src/window.cpp#L1190-L1195), because I kept no log.
- **More:** [How do I show a window on the monitor from SSH?](01-first-day.md#how-do-i-show-a-window-on-the-monitor-from-ssh)

<a id="active-exception"></a>
### `terminate called without an active exception`

- **Cause, likely:** Python is ending while a background thread is still inside OpenCV, for example reading the camera.
- **Fix:** tell the thread to stop, `join()` it, and only then leave. [This app](https://github.com/SamuelAlexander/dragonwing-exploded-face/blob/91e0d7b173bd8d7c8ca0fd67d5890a4e0c08c894/scripts/live.py#L201-L206) does.
- **Met:** on the board, 26 Dec 2026. From my notes, no public log.
- **More:** [How do I leave a job running, and stop it?](01-first-day.md#how-do-i-leave-a-job-running-and-stop-it)

## Language models

<a id="jinja"></a>
### `this custom template is not supported, try using --jinja`

```
terminate called after throwing an instance of 'std::runtime_error'
  what(): this custom template is not supported, try using --jinja
```

- **Cause, proven:** the model's chat template needs llama.cpp's template engine, and it's off. In this build the picture tool has it [off by default](https://github.com/ggml-org/llama.cpp/blob/dd1ea524333b1e697489067d7a4c39c60d32beee/common/arg.cpp#L1338-L1339) (read, not measured).
- **Fix:** add `--jinja`. Pictures and tool calls need it.
- **Met:** [LLM guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L351), [and again](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L378), llama.cpp `dd1ea52`, Aug 2026, on the board.
- **More:** [The flags that matter](07-language-and-vision-models.md#the-flags-that-matter)

<a id="http-400"></a>
### HTTP 400 on a long prompt

- **Cause, proven:** the prompt is longer than the context of its slot.
- **Fix:** raise `-c`, and add `--parallel 1`.
- **Look at the body of the answer too.** The server's source has a clear sentence for this: [`request (%d tokens) exceeds the available context size (%d tokens), try increasing it`](https://github.com/ggml-org/llama.cpp/blob/dd1ea524333b1e697489067d7a4c39c60d32beee/tools/server/server-context.cpp#L3206-L3209) (read, not measured). My notes only have the 400.
- **Met:** [LLM guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L382), llama.cpp `dd1ea52`, on the board.
- **More:** [The flags that matter](07-language-and-vision-models.md#the-flags-that-matter)

<a id="empty-content"></a>
### `content: ""`

- **Cause, proven:** the model used up `max_tokens` while it was thinking. The thoughts are in `reasoning_content`.
- **Fix:** raise `max_tokens`. If `finish_reason` says `tool_calls`, nothing is wrong.
- **Met:** [LLM guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L372), llama.cpp `dd1ea52`, on the board.
- **More:** [Why is the answer empty?](07-language-and-vision-models.md#why-is-the-answer-empty)

<a id="cmake"></a>
### `cmake: command not found`

- **Cause, proven:** the board comes without build tools.
- **Fix:** `sudo apt update && sudo apt install -y cmake build-essential libcurl4-openssl-dev`
- **Met:** [LLM guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L384), Aug 2026. The install line is [its Step 1](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L295).
- **More:** [Run it on the CPU](07-language-and-vision-models.md#run-it-on-the-cpu)

## Silent failures

These print nothing useful. Go by what you see.

| What you see | Likely place to look |
|---|---|
| **The model's answers** | |
| All zeros, or class 1 for every box | [Why is the output all zeros?](04-right-answers.md#why-is-the-output-all-zeros) |
| Garbage boxes on the NPU, good boxes on the CPU | [Why does the float model give garbage on the NPU?](04-right-answers.md#why-does-the-float-model-give-garbage-on-the-npu) |
| Wrong on the CPU too | [Is it my preprocessing?](04-right-answers.md#is-it-my-preprocessing) |
| Scores never go over 0.50 | [Why do my scores stop at 0.50?](04-right-answers.md#why-do-my-scores-stop-at-050) |
| Boxes jump in steps | [Boxes that move in steps](04-right-answers.md#boxes-that-move-in-steps) |
| **Speed** | |
| Slower than AI Hub said | [Why is my number slower than AI Hub's?](03-how-fast.md#why-is-my-number-slower-than-ai-hubs) |
| The cache folder stays empty, every start is slow | `cache_dir` doesn't exist: [Keep the prepared graph](03-how-fast.md#keep-the-prepared-graph) |
| The webcam gives about 10 pictures a second | [The picture is slow](01-first-day.md#the-picture-is-slow-about-10-frames-a-second) |
| The live view lags further and further behind | [How do I run several models without falling behind?](06-live-cameras-and-robots.md#how-do-i-run-several-models-without-falling-behind) |
| The live view stutters, the pipeline is fast | `sync=false` on `waylandsink`: [A USB webcam in](05-imsdk-pipelines.md#pipeline-2-a-usb-webcam-in) |
| **Boxes and labels in IMSDK** | |
| Exactly 5 boxes a frame | [Why do I only get 5 boxes?](05-imsdk-pipelines.md#why-do-i-only-get-5-boxes) |
| 5 boxes again, after you asked for more than 50 | [The same section](05-imsdk-pipelines.md#why-do-i-only-get-5-boxes) |
| Some labels never appear, or `cell phone` never matches | [Other reasons boxes go missing](05b-imsdk-in-depth.md#other-reasons-boxes-go-missing) |
| The second model's crops go empty after a while | A third branch before `qtimetamux`: [A detector into a pose model](05-imsdk-pipelines.md#pipeline-3-a-detector-into-a-pose-model) |
| People vanish when they lie down | [Can I trust the track IDs?](05b-imsdk-in-depth.md#can-i-trust-the-track-ids) and [What does stock YOLOX miss?](05b-imsdk-in-depth.md#what-does-stock-yolox-miss) |
| Timers start again, alerts flicker | [Why does my alert flicker?](06-live-cameras-and-robots.md#why-does-my-alert-flicker) |
| **The app** | |
| The pipeline stops after a frame or two | An exception in your callback: [the four rules](05-imsdk-pipelines.md#pipeline-1-a-file-in-boxes-and-tracks-in-python-an-mp4-out) |
| The pipeline never starts | `async=false` is missing: [the same rules](05-imsdk-pipelines.md#pipeline-1-a-file-in-boxes-and-tracks-in-python-an-mp4-out) |
| MQTT messages arrive without class names, or not at all | [MQTT and Redis out](05-imsdk-pipelines.md#pipeline-5-mqtt-and-redis-out) |
| No camera, or the wrong one | [Why is my webcam not /dev/video0?](01-first-day.md#why-is-my-webcam-not-devvideo0) |
| Python dies when it starts to write a video | [Saving video crashes Python](01-first-day.md#saving-video-crashes-python) |
| The board stops answering while an LLM loads | [Why did the board stop responding?](07-language-and-vision-models.md#why-did-the-board-stop-responding) |

## Why the last line is rarely the cause

This is [a real log](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/s8/run_8.log#L7-L38) from the 8th stream on a full NPU core, shortened:

```
ERROR: Restored original execution plan after delegate application failure.
... Failed to modify graph with delegate!                         <- the cause
... Failed to create engine!
[PIPELINE][NOT_LINKED] parse:sink ...
RuntimeError: Failed to set pipeline to PLAYING                   <- where Python stops
 <E> Transport layer setup failed: 14001
 <E> Failed to parse platform config: 14001                       <- the last line
```

Search for the last line and you end up in the NPU's drivers. Search for `NOT_LINKED` and you start to convert a clip that has nothing wrong with it. The answer was in the second line: this core can't take another model.

So list the complaints in order, and begin at the top:

```bash
python3 app.py > app.log 2>&1
grep -nE "ERROR|Error|Failed|<E>|terminate" app.log | head
```

The `2>&1` matters. Several messages on this page only go to the error output, and without it they never reach your file.

If the top line is about something harmless, go to the next. In the full log above, the first hit is the video encoder failing to `probe pixel aspect ratio`, and that doesn't matter. If there are no complaints and the process is gone, print its exit status with `echo $?` right after it ends. 134 means it aborted itself, and then a `terminate called` line or an assertion should stand somewhere above.

## What I don't know yet

- **What the numbers mean.** I know when `0x32ce`, `6001` and `14001` turn up, but I have no list that explains them.
- **Why Error 6001 came once without the memory problem.** The retry worked, and I couldn't repeat it.
- **If `DspTransport call failed` is always harmless.** I have a single log with it.
- **How to stop `not writable, skipping!`.** I read the reason in the source but haven't tried a cure.
- **Why `bt709` files fail to start the decoder's buffer pool** in one app and play in others.
- **The exact line for a few messages.** Where an entry says "from my notes, no public log", trust the cause more than the punctuation.
- **What newer versions say.** All of this comes from QAIRT 2.46 on the board and IMSDK 2.1 in the container. I haven't installed QAIRT 2.49 or run IMSDK image 2.2.0.

---

[Contents](../README.md) | Back: [Language and vision-language models](07-language-and-vision-models.md)
