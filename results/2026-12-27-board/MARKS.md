# Marks for the board run of 27 Dec 2026, written before it

`compare.py` keeps its printed marks: at most 1% of the values off by over 5% of the range, correlation 0.999 or more.

| Run | It confirms the guide if | Otherwise |
|---|---|---|
| `time_model.py`, YOLO26n float and w8a8 | it runs unchanged on the CPU, in the default mode and in modes 1 and 2, all nodes on the NPU, and mode 1 lands within 10% of 8.10 and 4.50 ms | chapter 3 or the script is wrong |
| `time_model.py`, YOLOX w8a8 | it gives a time alone, to replace the 3.1 ms I worked out from the train app | - |
| `compare.py`, YOLO26n float, 20 pictures | every line passes | chapter 4's marks or the script are wrong |
| `compare.py`, YOLOX float, 20 pictures | scores fail, as in the train project | the failure isn't general |
| `compare.py`, YOLOX w8a8, 20 pictures | I expect passes, but 8-bit files may differ between CPU and NPU | say so in chapter 4 |
| YOLO26n w8a8, class scores joined before the sigmoid | no score over 0.50, on the CPU and the NPU | the 0.50 story is wrong |
| YOLO26n w8a8, sigmoid first | scores over 0.80 on `bus.jpg`, on the CPU and the NPU | the fix doesn't work |
| `bytes`, `picture_cast`, `class_cast` | all zeros on the NPU, right on the CPU | the cause isn't general, chapter 4 has to say so |
| `picture_io`, `class_int`, `class_bytes` | right on both | the fix doesn't work |

# What came out

The board's clock runs on UTC, so the logs say 26 Dec, 17:21 to 17:30. By my clock (UTC+7) it was 27 Dec.

| Run | Result |
|---|---|
| `time_model.py`, YOLO26n | confirmed: 60 of 60 runs ended well, mode 1 gave 7.75 and 4.11 ms (8.16 and 4.51 with tensor copies) |
| `time_model.py`, YOLOX w8a8 | 3.36 ms in mode 1, 5.56 with no mode set |
| `compare.py`, YOLO26n float | **not confirmed at first.** The script failed 26 of 60 lines of a good model (`compare_first_version.log`). I changed the script and the chapter, and ran it again: it passes |
| `compare.py`, YOLOX float | fails, as expected. It passes on QAIRT 2.50 in the container, which I hadn't expected |
| `compare.py`, YOLOX w8a8 | boxes and class numbers pass, the scores fail at correlation 0.992 |
| YOLO26n w8a8, join first | confirmed: 0.50 at most, on both |
| YOLO26n w8a8, sigmoid first | confirmed: 0.91 on both |
| `bytes`, `picture_cast`, `class_cast` | **not confirmed.** Wrong on the NPU, but not zeros: every byte except 0 becomes 1. Chapter 4 says so now |
| `picture_io`, `class_int`, `class_bytes` | confirmed: right on both |

Added on the way, without a mark written first: the head detector and Face Attributes in float, and everything again on QAIRT 2.50.

The files: `time_model`, `compare`, `flat_scores`, `zeros` and `look` are the board's own QAIRT 2.46, `container_*` is 2.50. I took the carriage returns out of the raw logs, so that line numbers mean the same everywhere. `scores.log` and `scales.log` were worked out on a computer from the answers saved on the board and from the model files. The scripts are in `sources/checks/04`, the runs start from `board_run.sh` and `container_run.sh`.
