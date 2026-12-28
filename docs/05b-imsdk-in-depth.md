# IMSDK in depth: picky clips, missing boxes, track IDs and many streams

You have a pipeline from [IMSDK pipelines that work](05-imsdk-pipelines.md), and now something is odd, or you want more of it.

| Question | Answer |
|---|---|
| Why does the decoder refuse my clip? | Usually the H.264 profile or a color tag, not the picture. [More](#why-does-the-decoder-refuse-my-clip) |
| Why does it say "does not have FD memory"? | A frame in ordinary memory reached an element that wants hardware memory. [More](#why-does-it-say-does-not-have-fd-memory) |
| Why are boxes missing, when `results` is set? | The label's name, the picture's edge, or the threshold. [More](#other-reasons-boxes-go-missing) |
| Can my model have more than 8 outputs? | No. [More](#can-my-model-have-more-than-8-outputs) |
| Can I trust the track IDs? | For a person or two, mostly. In a crowd, no. [More](#can-i-trust-the-track-ids) |
| What does stock YOLOX miss? | Bags on floors, people lying down, small people. [More](#what-does-stock-yolox-miss) |
| How many streams fit? | Ten 1080p streams at 30 FPS or more, on both NPU cores, with my overlay. [More](#how-many-streams-fit) |
| How fast is a whole app? | 144 to 172 FPS for a detector with tracking on a 1080p file. [More](#how-fast-is-each-app-end-to-end) |
| Can I use the Ubuntu packages? | Yes, with four surprises. [More](#if-you-install-the-ubuntu-packages-anyway) |

The numbers mean the same as [in chapter 5](05-imsdk-pipelines.md#how-to-read-the-numbers-here): Dragonwing IQ-9075 EVK, Ubuntu 24.04, IMSDK in the 2.1.0 container with QAIRT 2.50, a w8a8 model on the NPU, delegate mode not set, CPU governor pinned to `performance`, FPS for the whole pipeline from a file, unless a row says otherwise. "Read, not measured" comes from Qualcomm's documentation or source code. "Measured, not published yet" is my own run, and its log isn't public.

## Why does the decoder refuse my clip?

`v4l2h264dec` is picky about what the file *says*, before it looks at a picture. A mismatch stops the pipeline before the first frame, and the message (`not-linked` or `not-negotiated`) names neither the profile nor the tag. So look first:

```bash
ffprobe -v error -select_streams v:0 -show_entries \
  stream=codec_name,profile,pix_fmt,color_range,color_space,color_transfer,color_primaries \
  -of default=nw=1 clip.mp4
```

**Gotcha: `ffprobe` can't show you the most common cause.** It prints `profile=High` for a `progressive-high` clip as well. The difference is a single flag in the stream header, so ask for the flag:

```bash
ffmpeg -nostdin -i clip.mp4 -c copy -bsf:v trace_headers -frames:v 1 -f null - 2>&1 | grep -m1 constraint_set4_flag
```

A line ending in `= 1` means `progressive-high`, if `ffprobe` said High. I checked both commands on a computer, with a clip where I set that flag by hand.

Every row here is a clip type I met:

| Clip | What it says | What happened | What worked |
|---|---|---|---|
| Most stock clips (Pexels) | profile `progressive-high` | `not-linked` | [Relabel it as High](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/people_app.py#L502-L513) with `capssetter`, no re-encoding. The decoder lists baseline, main, high and constrained-high |
| Any clip with sound | an audio track | `not-linked`, some of the time | [Link only the `video` pad](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/people_app.py#L496-L513) of `qtdemux`, or strip the sound with `ffmpeg -an` |
| MPEG-4 Part 2 in AVI (ABODA) | not H.264 | `v4l2h264dec` only takes H.264 | [Convert to H.264](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L210-L221) |
| Video made from JPEG frames (MOT17) | full range, no color tags | `not-negotiated` | [Convert to limited range and tag BT.709](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/mot_eval.py#L73-L82) |
| Rendered warehouse dataset | `bt470bg` | refused | [Relabel as bt709 in the pipeline](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/app/detect.py#L86) with `capssetter`, no re-encoding |
| Files tagged `bt709`, through that same relabeling pipeline | `bt709` | `Buffer pool activation failed` | [Encode them as bt601](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/README.md?plain=1#L178) |
| AI-generated clip | sRGB transfer curve | `not-linked` | [Re-encode with `setparams=color_trc=bt709`](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/README.md?plain=1#L132-L133). Rewriting the tag in the stream wasn't enough |
| Limited-range clip, sRGB transfer, no matrix | sRGB transfer curve | `not-negotiated` | [Rewrite the tags as bt709](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/README.md?plain=1#L475-L490) with `h264_metadata`, no re-encoding |
| Phone or camera takes, 10-bit or 4:2:2 | 10-bit or 4:2:2 | `not-linked` | Re-encode to `yuv420p` (measured, not published yet) |
| 8-bit clip with `smpte240m` transfer | `smpte240m` | `not-linked` | Re-encode with `setparams`. `-color_trc` alone doesn't change the tag (measured, not published yet) |

**Don't make a rule out of the color rows.** Projects found opposite cures: BT.709 for clips built from JPEG frames, bt601 for files sent through the warehouse pipeline. New tags were enough for one sRGB clip and not for another. Each is true for its own clips. I can't tell you why, so try a clip from each new source before you convert a hundred.

The relabeling for stock clips is an extra element between the parser and the decoder:

```
... ! h264parse ! capssetter caps="video/x-h264,profile=(string)high" ! v4l2h264dec capture-io-mode=4 output-io-mode=4 ! ...
```

If you don't care about re-encoding, start with [the plain conversion in chapter 5](05-imsdk-pipelines.md#when-it-doesnt-start-or-looks-wrong). If the board still says no, come back to the table.

## Why does it say "does not have FD memory"?

Because a frame in ordinary memory reached an element that only takes hardware memory. IMSDK elements hand each other a file descriptor (FD) to a hardware buffer, and what you hang on the end of a pipeline can change which kind the decoder gives out. So the error shows up far from its cause.

| Do | Don't |
|---|---|
| Set `capture-io-mode=4 output-io-mode=4` on `v4l2h264dec`, then `video/x-raw,format=NV12` | rely on the default modes, which I haven't tested |
| End an unused video branch in `v4l2h264enc ! fakesink` | end it in a [bare `fakesink`](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L137): every frame failed |
| Take a snapshot with a [pad probe](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L113-L140) on the overlay's output | put a `tee` [after `qtivoverlay`](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage_app.py#L113-L118) |
| Get pictures into Python through `qtivtransform ! video/x-raw,format=BGR ! appsink` | hang an NV12 `appsink` on the decoder's tee (measured, not published yet) |
| Put a `videoconvert` between your `appsrc` layer and `qtivcomposer` | feed it [straight in](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L137): `Failed to submit request to converter` |

The exact strings, with every cause I met, are in [Error messages, word for word](08-error-index.md).

## Other reasons boxes go missing

First set `results=50`: [Why do I only get 5 boxes?](05-imsdk-pipelines.md#why-do-i-only-get-5-boxes) If boxes are still missing, look here.

| What you see | Why | What to do |
|---|---|---|
| Never a box of some classes | The label starts with a digit, like `10H`. IMSDK stores each box as a structure named after its label, and such a name isn't allowed | Name the labels `n0`, `n1`, ... and [put the real names back](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/board/imsdk_source.py#L38-L51) in Python. With that, [1,726 of 1,726 boxes](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/coordinates.log#L6) matched the raw output |
| Boxes at the picture's edge are missing | With three output tensors, any box with a corner outside the picture is [thrown away](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-mlpostprocess/modules/object-detection/ml-postprocess-yolov8.cc#L346-L351), not cut. With one or two tensors it's [cut to fit](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-mlpostprocess/modules/object-detection/ml-postprocess-yolov8.cc#L186-L191) (read, not measured) | Cut the boxes 2 px inside the picture in the model's last step, as [my export does](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/scripts/export_aihub.py#L6) |
| `cell phone` never matches | Spaces in labels become dots: it arrives as [`cell.phone`](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/caviar_zoom/caviar_atchair_tracks.jsonl#L847) | `label.replace(".", " ")` |
| Weak detections are gone | Without a `settings` threshold the source starts at [0.70](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-mlpostprocess/modules/object-detection/ml-postprocess-yolov8.cc#L10) (read, not measured) | Pass `settings="{\"confidence\": 15}"`. It's in percent |
| The same object twice, under two names | Overlaps are only removed [between boxes of the same label](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-mlpostprocess/modules/object-detection/ml-postprocess-yolov8.cc#L104-L112) (read, not measured) | Merge across classes in Python |

## Can my model have more than 8 outputs?

No. IMSDK has [room for 8 tensors](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-base/gst/ml/ml-type.h#L42), and `qtimltflite` fills that list [without checking its length](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-mltflite/ml-tflite-engine-c-api.cc#L849-L871) (read, not measured). What I did measure: a head detector with 9 outputs died with [`stack smashing detected`](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/README.md?plain=1#L131) and no other hint.

YOLOX-style models hit this easily, with a box, a score and a class output for each of three grids. Join the outputs that share a scale. [`merge_outputs.py`](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/scripts/merge_outputs.py) does it inside the `.tflite`, 9 down to 6, and compares every value before and after. Only join outputs with the same quantization, or you'll meet the problem in [It runs, but the answers are wrong](04-right-answers.md).

## Can I trust the track IDs?

For a person or two in view, mostly (measured, not published yet). In a crowd, no. In a busy station clip [25 of the tracker's 52 IDs](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L131) were a person at one moment and a bag at another.

`qtiobjtracker` runs ByteTrack, which matches boxes by where they are, not by what they look like. When two people cross, the ID can walk off with the other person. If your rule remembers something by its ID, also check that the box could have got there. The luggage app does that in [a few lines](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/scripts/luggage.py#L183-L200).

**Weak boxes vanish in the tracker.** It only [starts a track from a confident box](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/scripts/fall_app.py#L20-L22). A person lying on the floor often scores 0.25 to 0.45, so once a fall broke the track, the person was gone. Two ways out:

- Leave the tracker out and match boxes in Python. The fall app does, in a [short file](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/scripts/tracker.py).
- Lower the threshold. The source starts tracks at [0.6](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-objtracker/algorithm/bytetrack/bytetrack-objtracker.cc#L24-L29), and the element has a `parameters` property. If you use it, give [all five values](https://github.com/qualcomm/qimsdk/blob/a7ecc9cd318808b06de8ca01e5c0b85805a1fe3e/gstreamer/gst-plugin-objtracker/algorithm/bytetrack/bytetrack-objtracker.cc#L30-L60): `frame-rate`, `track-buffer`, `wh-smooth-factor`, `track-thresh` and `high-thresh`. Leave any out and no tracker is created (read, not measured, and I haven't tried it).

Either way, run the detector lower than you think and decide in Python. A backpack scored up to 65% in its owner's hand and [never more than 42%](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L131) once it lay flat. So the app needs 25% to believe in a new bag, and 12% to keep it.

## What does stock YOLOX miss?

The YOLOX in Qualcomm's samples learned from COCO photos: things seen from the side, held or standing. It's a good first model and it has blind spots.

| Not seen | How bad | What helped |
|---|---|---|
| Bags on the floor | The luggage app caught 4 of 9 left bags in one dataset, and most misses were bags YOLOX never saw. Under an overhead camera, [none of the bags](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L318), even in crops enlarged 4 times | Nothing in the pipeline. Train on bags on floors |
| People lying on the floor | On the last frame of 17 missed falls its best person score had a [median of 0.04](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/README.md?plain=1#L53) (0.06 in float), so quantizing isn't to blame. Run on a computer | RTMDet-m, the person detector that AI Hub ships with HRNet: median 0.39 on the same frames |
| Small people in a wide shot | On a frame of a street crossing filmed from a high building, it found [none of them](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L352) once the frame was shrunk to 640x640. Run on a computer | A density model, or tiles (not tried) |

RTMDet goes into the same pipeline with `module=yolov8`. It costs more: [12.2 ms against 5.15 ms](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L19-L20) an inference (QAIRT 2.46, on the board itself). More models are in [Will my model run on the NPU?](02-will-my-model-run.md)

## How many streams fit?

Ten, if each has to hold 30 FPS and you draw your own overlay. That's with both NPU cores in use. Each stream is a complete app in its own process: decode, YOLOX at 640x640, tracking, rules, overlay, encode.

| 1080p streams | NPU cores | Overlay | Slowest stream |
|---|---|---|---|
| 6 | default core | mine, in Python | 37.8 FPS |
| 7 | default core | mine | 32.4 FPS |
| 8 | default core | mine | [the 8th doesn't start](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L43) on kernel 6.8.0-1093; [on 6.8.0-1096 it does](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/262420a63a5e99687bf144ed3970a6fd7c012a78/README.md?plain=1#L328), below 30 FPS |
| 6 | both | mine | 54.0 FPS |
| 8 | both | mine | 39.0 FPS |
| 9 | both | mine | 34.2 FPS |
| **10** | **both** | **mine** | **30.7 and 30.8 FPS** |
| 11 | both | mine | 26.9 and 28.6 FPS |
| 12 | both | mine | 25.6 FPS |
| **12** | **both** | **IMSDK's `qtivoverlay`** | **32.8 FPS** |
| 13 | both | mine | [all of them stopped early](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L49) |
| 14 | both | IMSDK's | [7 stopped, 7 hung](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L88) |

[Measured on 25 Dec 2026](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L12-L24), counting only the seconds when all streams were running. The rows for 8 on a single core, 13 and 14 are from other days. These are files read as fast as possible, not live cameras. Ten leaves 2% to spare, so for a product I'd plan on eight.

Three limits, in the order you meet them:

1. **An NPU core shares out about [220 of these inferences a second](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L55-L56)** in the default mode. Seven streams at 30 FPS use that up.
2. **Seven YOLOX sessions on a core.** Up to kernel 6.8.0-1093 the 8th process fails with `Failed to modify graph with delegate!` and then `Failed to create engine!`, every time I tried. [Kernel 6.8.0-1096 loads an 8th](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/262420a63a5e99687bf144ed3970a6fd7c012a78/README.md?plain=1#L328), but then none of them holds 30 FPS. Give half the streams `htp_device_id=(string)1`.
3. **Then the CPU, mostly your drawing.** My Python overlay takes 3.8 to 3.9 ms a frame with a single stream and [17.6 to 21.7 ms with twelve](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L26-L27). IMSDK's overlay is why twelve fit.

**Gotcha: start them a second apart.** Eight or more in the same instant race each other. Delegates fail to load, or the decoder reports [`buffer size 3133440 is smaller then negotiated size 7077888`](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L105-L108). [`streams.sh`](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/scripts/streams.sh) waits a second and alternates the cores:

```bash
sudo docker exec qimsdk-people bash -c "cd /home/qimsdk/people && scripts/streams.sh 10 door results/bench/s10 --split"
```

You don't need a process per camera. The warehouse app runs [two cameras per process, a process per core](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/app/detect.py#L80-L97): four 1080p videos at camera speed, 900 frames each at 30.0 FPS, 0 not delivered ([core 0](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/live_020/core0.txt#L49-L50), [core 1](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/live_020/core1.txt#L49-L50)), next to a 3D view. That is a 960x544 w8a8 detector in mode `"1"`, with the governor [on `schedutil`](https://github.com/SamuelAlexander/dragonwing-near-miss-twin/blob/809bff587f57b06a15ffed724060e18161e3e159/results/live_020/board.txt#L1).

## How fast is each app, end to end?

From a file to the last step, everything included:

| App and what runs on each frame | Video | FPS | Source |
|---|---|---|---|
| Luggage: YOLOX 640x640, tracker, Python overlay, MP4 | 1080p | 172.0 | [log](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/six_streams/one_1080p/run_1.log#L42), 7 Dec |
| People: the same, with zones and lines | 1080p | 144.3, median of 3 | [table](https://github.com/SamuelAlexander/dragonwing-people-analytics/blob/cf93055785104d68ccd1fe421b4f47e8d721cdd3/results/bench/README.md?plain=1#L26), 25 Dec |
| Smoke and fire: YOLOX-s 640x640, `qtivoverlay`, MP4 | 1080p | 158.8 | [table](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench/README.md?plain=1#L60-L64), 10 Dec |
| Smoke and fire: the same with a Python overlay, 7.5 boxes a frame | 1080p | 99.7 and 99.9 | [table](https://github.com/SamuelAlexander/dragonwing-smoke-fire/blob/623afdf2a6cb5068922d4e99b27cec9187f0accf/results/bench/README.md?plain=1#L60-L64), 10 Dec |
| Gate: head detector 640x640, raw tensors, no picture written | 720x720 | 212 | [log](https://github.com/SamuelAlexander/dragonwing-fare-gate/blob/a1779566c87ea5404fbcdf227331df6bd8995dc4/results/paint/take1/speed.log#L1), 26 Dec, governor not noted |
| Trains: three YOLOX runs 640x640, mode `"1"` | 1080p | 106.2 | [log](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/speed.txt#L5-L15), 24 Dec |
| Trains: the same, default mode | 1080p | 75.3 | [log](https://github.com/SamuelAlexander/dragonwing-train-countdown/blob/3e951bc31cd67b64c705534c741d69ff08fabfa1/results/app/speed.txt#L17-L18), 24 Dec |
| Shelf: YOLOX-s 640x640, raw tensors, rules in Python | 1440x1080 | 55.2, three runs | [table](https://github.com/SamuelAlexander/dragonwing-shelf-monitor/blob/9ad57f13bc6bdc181afcb0b452113c3dc30e809b/results/bench/README.md?plain=1#L32-L36), 24 Dec |
| Falls: RTMDet 640x640 into HRNet 192x256, 4.6 crops a frame, MP4 | 1080p | 50.4 | [table](https://github.com/SamuelAlexander/dragonwing-fall-detection/blob/8033340ec4646cebeff950838658bb14b3317e33/results/bench/README.md?plain=1#L34-L38), 9 Dec |
| Crowd: DM-Count 960x544, zones, MQTT | 1080p | 47.75 | [table](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board-app/README.md?plain=1#L4-L7), 24 Dec |
| Crowd: the same, heat map drawn in Python and an MP4 | 1080p | 7.01 | [table](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/results/board-app/README.md?plain=1#L4-L7), 24 Dec |
| Cards: detector 1920x1088, stack reader, hands, JPEG, mode `"1"` | 1080p and 720p | 23.9 to 25.4 | [log](https://github.com/SamuelAlexander/dragonwing-table-twin/blob/658a21bfd8f3ad4ba95903da27c8ab8736d4bf2b/results/board/speed_trained.log#L4-L11), 25 Dec |
| A face chain of four models, MP4 | 1080p | 129.5 | [table](https://github.com/SamuelAlexander/dragonwing-driver-monitoring/blob/bb1f935bf37dec6284f2afe31848d580581a0b63/results/bench/README.md?plain=1#L40-L45), 9 Dec |

Read the pairs. In the smoke app, drawing in Python took the pipeline from 159 to 100 FPS. In the crowd app it took it from 48 to 7, because Python drew over every pixel of a 1080p frame and [OpenCV wrote the MP4](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/scripts/crowd_app.py#L292-L293), not the video codec. The model was the same both times. If your app is slow, turn the drawing off before you touch the model.

The luggage app shows the cheap way to draw: clear and redraw [only the parts that change](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/README.md?plain=1#L135), and let `qtivcomposer` blend. That's [3.7 ms a frame](https://github.com/SamuelAlexander/dragonwing-unattended-luggage/blob/33348aea42e9b15fc31a8fac0e2313460772b0b3/results/bench/six_streams/one_1080p/run_1.log#L42).

How to time your own app without fooling yourself is in [How fast is it](03-how-fast.md).

## If you install the Ubuntu packages anyway

I did, on 5 Nov 2026, and four things surprised me. The runtime and the window trap are measured, not published yet.

- **The runtime step can move QAIRT.** Qualcomm's instructions then had `tensorflow-lite-qcom-apps`, `libqnn-dev` and `libsnpe-dev` in a single `apt install`. On my board that would have taken QAIRT from 2.46 to 2.49, underneath every number I had measured. The plugins don't need that step. [The page](https://imsdkdocs.qualcomm.com/installation) names other packages now (read 26 Dec 2026), so check each one in [Which packages move the QNN version?](01-first-day.md#which-packages-move-the-qnn-version)
- **Your webcam may move.** With IMSDK installed mine became [`/dev/video2`](https://github.com/SamuelAlexander/dragonwing-crowd-density/blob/aa096f2dda4f1f69d5ee851dfcc82ca9aeec7b9e/README.md?plain=1#L290), and later it was `/dev/video0` again. [Look it up by name](01-first-day.md#why-is-my-webcam-not-devvideo0).
- **Qt windows break.** The install sets `QT_QPA_PLATFORM=wayland` for the whole system, and a pip-installed OpenCV can't open a window with that. Start such a script with `QT_QPA_PLATFORM=xcb`.
- **The monthly update is for another Ubuntu.** The same page has a repository for 2.1.1 with `Suites: resolute`, the code name of Ubuntu 26.04. My board runs 24.04 (read 26 Dec 2026, not tried).

Dry-run anything from the PPA first, with `apt-get install -s`. What breaks the desktop is in [First day with the board](01-first-day.md#which-packages-break-the-desktop).

## What I don't know yet

- **Whether ten live cameras behave like ten files.** I ran at most four at camera speed, and those were files too.
- **How many streams fit in mode `"1"`.** The stream table uses the default mode. The train app got 318.7 inferences a second out of a single core in mode `"1"`, against 225.8 in the default, so there may be room.
- **Why 14 streams hang** when each core has only seven, which works on a single core.
- **The real rule behind the color tags.** I have a list of clips, not an explanation.
- **Whether the tracker's `parameters` rescue weak boxes.** I went around the tracker and never tried them.

---

[Contents](../README.md) | Back: [IMSDK pipelines that work](05-imsdk-pipelines.md) | Next: [From boxes to decisions](06-live-cameras-and-robots.md)
