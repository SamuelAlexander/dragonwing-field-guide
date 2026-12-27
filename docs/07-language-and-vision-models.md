# Language and vision-language models: what fits, how fast it talks, what waits

The first time I ran a 30B model on this board, it took the board down. SSH dropped and nothing answered.

The model wasn't too big. I had left out a short flag.

With the flag it runs: 30 billion parameters, pictures included, nothing sent to a cloud. It also takes three and a half minutes to look at a photo. This chapter helps you decide, before a 17 GB download, if that's any use to you.

## The short answers

| Question | Answer |
|---|---|
| Can the board run an LLM? | Yes. A 16.76 GB model ran on the CPU with llama.cpp. It looked at pictures, called a tool and read a long manual. [More](#can-the-board-run-an-llm) |
| Will a 7B model run? | It should, but I haven't run one. An 8B file of 5 GB [fits with room to spare](#will-my-llm-fit-a-worksheet) and can write at most 10 tokens/s on the CPU. For a 7B vision model on the NPU, Qualcomm publishes [7.38 to 9.56 tokens/s](#read-not-measured-what-qualcomm-publishes) (read, not measured). |
| How many tokens a second? | For a dense model, at most 52 divided by the file size in GB. For 16.76 GB that's 3.1, and I measured 2.84. [More](#how-many-tokens-a-second-should-i-expect) |
| Will mine fit? | Add the files and the context, and compare with 34 GB. There's [a worksheet](#will-my-llm-fit-a-worksheet). |
| NPU or CPU? | All my numbers are from the CPU. Qualcomm publishes NPU builds of smaller models with faster rates. I haven't run them. [More](#npu-or-cpu) |
| How long does it take to look at an image? | 34.0 s to encode it at 512 px, 212.2 s from start to verdict. [More](#how-long-does-it-take-to-look-at-an-image) |
| Why did the board stop responding? | Most likely `-c` was missing, or 17 GB is still loading. [More](#why-did-the-board-stop-responding) |
| Why is the answer empty? | The model spent its whole token budget thinking, or it answered with a tool call. [More](#why-is-the-answer-empty) |

![A time scale from one millisecond to one hour. YOLOv11 detection sits at 6 ms, encoding an image at 34 s, a question about a document already read at 51 to 134 s, a tool call and an inspection verdict just over 200 s, and reading a 26,000-token manual at 3,999 s](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-muse-glimmer-30b/7d3e0661940855cc10c4838f9e7554cf640af45f/images/cadence.png)

*The scale is logarithmic. The detector on the left runs on the NPU. Everything on the right is the 30B model on the CPU.*

## How to read the numbers here

I've measured **a single** language model on this board, so this chapter is narrow. All of my own numbers share this setup:

| Part | Version |
|---|---|
| Board, system | Dragonwing IQ-9075 EVK, Ubuntu 24.04, about 34 GB of memory |
| Runtime | llama.cpp build [`dd1ea52`](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/dflash_A.log#L13), CPU only, 8 threads |
| Model | Muse Glimmer 30B from Meta, [Q4_K Medium](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/dflash_A.log#L15), [16.76 GB](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L16) |
| Vision half | a second file, `mmproj`, [1.40 GB](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L15) |
| CPU governor | `performance` for the 8.13 and 2.84 benchmark and for the 52 GB/s (measured, not published yet), and for the [drafter runs](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/dflash_timings.log#L1). Most other logs don't say what it was during the run. |
| Date | 10 and 11 August 2026 |

Most rows are a single run, not a mean of many. "From the guide" means the number is in [my guide's README](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L386-L400) but its raw log isn't public. "Worked out" means I calculated it. "Read, not measured" means somebody else's page says so.

**No language model of mine has run on the NPU, and I haven't measured any speech model.**

## Can the board run an LLM?

Yes, if you can wait for it.

| What I asked for | Time | Source |
|---|---|---|
| Reading, 512-token prompt | 8.13 tokens/s | [from the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L253-L256) |
| Writing, 64 tokens | 2.84 tokens/s | [from the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L253-L256) |
| Same model in two chat runs | 7.3 reading, 2.7 and 2.8 writing | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/dflash_timings.log#L9-L10), [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L21) |
| A tool call: 588 tokens in, 354 out | 205.4 s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/tool_calling.log#L5-L20) |
| Photo to verdict, 512 px, low reasoning | 212.2 s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/inspect_timings.log#L11-L13) |
| Photo to verdict, 512 px, high reasoning | 277.7 s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/inspect_timings.log#L20-L22) |
| Reading a manual of 26,285 tokens | 3,999 s, over an hour | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/manual_qa.log#L6) |
| Four questions about it afterwards | 51 to 134 s each | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/manual_qa.log#L9-L40) |

A model reads your prompt first, then writes. Reading is called prefill and writing is called decode or generation. They run at different speeds, so ask for both numbers.

At 2.84 tokens/s, 100 tokens of reply take 35 seconds. Muse Glimmer also thinks before it answers, and you wait for those tokens too.

**A long context slows both down.** The manual was read at 6.6 tokens/s, not 8.13. The answers that followed came at about 1.6 tokens/s, not 2.84. I worked both out from [the log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/manual_qa.log#L6-L40).

## How many tokens a second should I expect?

A dense model uses all its weights for every token it writes. So the board has to read the whole file from memory, once per token.

> **tokens per second, at most = 52 ÷ model size in GB**

The 52 is GB/s, the best read speed I got from the CPU. For 16.76 GB the rule gives 3.1. I measured 2.84, which is 92% of it. That leaves little for software tuning to win.

| Model file | Ceiling, dense model |
|---|---|
| 2.5 GB | 21 tokens/s |
| 5 GB | 10 tokens/s |
| 8.7 GB | 6 tokens/s |
| 16.76 GB | 3.1 tokens/s, measured 2.84 |
| 26 GB | 2 tokens/s |

Only the 16.76 GB row has a measurement behind it. The others are arithmetic. Small models may land further below their ceiling, because the calculating starts to count.

**Where the 52 comes from.** I wrote [a small probe](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/scripts/membw.c) that only reads memory. The run that gave 52 GB/s at 4 threads is [a line in the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L394), and its log isn't public. A later run on a warm board is logged, and it's lower:

| Threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Read speed, [logged run](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L35-L42) | 21.4 GB/s | 38.7 GB/s | 49.0 GB/s | 46.1 GB/s |

With 49 the ceiling for my model is 2.9 instead of 3.1. Run the probe on your own board:

```bash
gcc -O3 -pthread membw.c -o membw && ./membw 4 8    # 4 GiB buffer, up to 8 threads
```

**Use 8 threads.** The probe peaks at 4, so I expected 4 to be best for the model too. It wasn't ([from the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L253-L256)):

| Threads | Reading | Writing |
|---|---|---|
| 4 | 4.20 tokens/s | 2.02 tokens/s |
| 8 | 8.13 tokens/s | 2.84 tokens/s |

**The way past the ceiling is a different kind of model.** A Mixture-of-Experts (MoE) model wakes only some of its weights for each token. OpenAI's gpt-oss-20b, for example, has [21B parameters and 3.6B active](https://huggingface.co/openai/gpt-oss-20b) (read, not measured, 26 Dec 2026). For those models, divide by the active part, not by the file. I haven't run any on this board.

**A heavier quantization buys little.** The smallest of [Unsloth's files of this model](https://huggingface.co/unsloth/Muse-Glimmer-30B-GGUF/tree/faa5b025c584459c13febfa5c59883516710ae39) is 10.75 GB and the largest quantized file 32.3 GB (read, not measured, 26 Dec 2026). By the rule, that whole range is worth 4.8 down to 1.6 tokens/s, and you pay for the speed in quality.

## Will my LLM fit? A worksheet

Do this before the download. You need the file sizes from the model page and three numbers from its `config.json`. If it also lists a `sliding_window`, read the note on step 4.

| Step | What to work out | Muse Glimmer 30B | Qwen3-8B, Q4_K_M |
|---|---|---|---|
| 1 | Model file | 16.76 GB | [5.03 GB](https://huggingface.co/Qwen/Qwen3-8B-GGUF/tree/7c41481f57cb95916b40956ab2f0b139b296d974) |
| 2 | Vision file and drafter, if you use them | 1.40 + 1.63 GB | none |
| 3 | Bytes of context per token: layers × `num_key_value_heads` × `head_dim` × 4 | [52 × 2 × 128 × 4](https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/1b461a261934254dc8f8a1cdce71687c72498b50/config.json) = 53,248 | [36 × 8 × 128 × 4](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) = 147,456 |
| 4 | Context you want × step 3 | about 1.8 GB for all 131,072 tokens (see below) | 4.8 GB for 32,768 tokens |
| 5 | Add 1, 2 and 4 | 21.6 GB | 9.9 GB |
| 6 | Does it stay well under 34 GB? | yes | yes |
| 7 | Writing speed, at most: 52 ÷ step 1 | 3.1 tokens/s | 10 tokens/s |
| 8 | Your wait: tokens in ÷ reading speed + tokens out ÷ writing speed | 588 ÷ 8.13 + 354 ÷ 2.84 = 197 s | measure the reading speed first |

The Qwen column is arithmetic from its model page (read 26 Dec 2026). I haven't run it.

**Step 3** is the memory of the conversation, called the KV cache. The 4 is two values, key and value, at 2 bytes each. I could check the formula: a saved cache of 66 tokens was [3,517,508 bytes](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/slot_save_restore.log#L4), so 53,296 per token.

**Step 4 is small for Muse Glimmer** because 39 of its 52 layers [only remember the last 2,048 tokens](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L165-L171). Most models have no such window, and there the context grows quickly.

**Step 8 worked for the tool call.** It says 197 s and the clock said 205.4. It fails for long prompts: for the manual it says 54 minutes, and it took 67. To guess your tokens, count characters: that English manual had [96,951 characters](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/manual_qa.log#L4), so 3.7 per token.

**Gotcha:** the 1.8 and 21.6 GB are worked out, not measured. The largest context in my logs is [32,768 tokens](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/manual_qa.log#L3). A run that really asked for all 131,072 tokens is the run that took the board down.

Leave a few GB free for the desktop, the runtime's own buffers and your app. For the disk, plan about 20 GB for this model.

## NPU or CPU?

| Your model | Where to start |
|---|---|
| It's in Qualcomm's AI Hub with an IQ-9075 download | The NPU, with Qualcomm's runtime. Read the gotcha below first. |
| Any other GGUF file | llama.cpp on the CPU. It's what I ran, and it needs only a compiler. |
| A GGUF, and you want to try the NPU | llama.cpp's Hexagon backend or GenieX. I've only read about both. |

I'd expect the NPU to help most with reading. That part is limited by arithmetic: twice the threads read the prompt almost twice as fast. Writing a dense model's reply is limited by memory, and the NPU [uses the same memory](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/docs/backend/snapdragon/developer.md?plain=1#L29) as the CPU (read, not measured). But I measured the 52 GB/s from the CPU. What the NPU reaches, I don't know.

### Read, not measured: what Qualcomm publishes

These rates are Qualcomm's, for smaller models in other formats. I didn't run them. **Don't hold them against my numbers above:** the model, size, runtime and test all differ.

Both cards say IQ-9075, release v0.70.0, changed 18 Dec 2026. I read them on 26 Dec 2026. The data files name GenieX 0.12.0 with QAIRT 2.51 for the w4a16 GenieX rows and GenieX 0.13.0 for the q4_0 rows. They name no version for the Genie row.

| Model | Runtime, precision, on the NPU | Context | Writing | Reading |
|---|---|---|---|---|
| [Qwen3-VL-4B](https://huggingface.co/qualcomm/Qwen3-VL-4B-Instruct/blob/6d05a2aa10c917cf1d9d052d59d5adc193b3b710/README.md#L152-L161) | GenieX with QAIRT, w4a16 | 512 | 15.24 tokens/s | [1,325 tokens/s](https://github.com/qualcomm/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/qwen3_vl_4b_instruct/perf.yaml#L26-L49) |
| | | 2,048 | 13.36 tokens/s | 1,099 tokens/s |
| | | 4,096 | 11.45 tokens/s | 884 tokens/s |
| [Qwen3-VL-4B](https://huggingface.co/qualcomm/Qwen3-VL-4B-Instruct/blob/6d05a2aa10c917cf1d9d052d59d5adc193b3b710/README.md#L114-L125) | GenieX with llama.cpp, q4_0 | 512 | 21.19 tokens/s | [1,864 tokens/s](https://github.com/qualcomm/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/qwen3_vl_4b_instruct/perf.yaml#L531-L561) |
| | | 4,096 | 15.58 tokens/s | 1,521 tokens/s |
| [Qwen2.5-VL-7B](https://huggingface.co/qualcomm/Qwen2.5-VL-7B-Instruct/blob/4aa93eaad653cf9f2142f24bd7c2b99153b4eae7/README.md#L86) | Genie, w4a16 | 2,048 | 8.34 tokens/s | [202 tokens/s](https://github.com/qualcomm/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/qwen2_5_vl_7b_instruct/perf.yaml#L31-L39) |
| [Qwen2.5-VL-7B](https://huggingface.co/qualcomm/Qwen2.5-VL-7B-Instruct/blob/4aa93eaad653cf9f2142f24bd7c2b99153b4eae7/README.md#L152-L158) | GenieX with QAIRT, w4a16 | 512 | 9.56 tokens/s | [878 tokens/s](https://github.com/qualcomm/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/qwen2_5_vl_7b_instruct/perf.yaml#L40-L56) |
| | | 2,048 | 7.38 tokens/s | 749 tokens/s |

The Qwen3-VL-4B card lists the q4_0 rate three times per context without saying why. The linked data file explains it: CPU, GPU and NPU. My table shows the NPU.

The same files give the vision part of each model its own time on the NPU: [134 ms](https://github.com/qualcomm/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/qwen3_vl_4b_instruct/perf.yaml#L266-L276) for Qwen3-VL-4B and [246 ms](https://github.com/qualcomm/ai-hub-models/blob/v0.70.0/src/qai_hub_models/models/qwen2_5_vl_7b_instruct/perf.yaml#L288-L297) for Qwen2.5-VL-7B. They don't say which image size was used.

What else I read, all on 26 Dec 2026:

- **Genie is on its way out.** Both cards say: "Genie support will be deprecated soon." They point to [GenieX](https://github.com/qualcomm/GenieX) instead, which calls itself a developer preview. Its latest release was 0.14.0, on 21 Dec 2026.
- **GenieX takes two kinds of model:** ready-made bundles from AI Hub, and GGUF files. For GGUF on the NPU it recommends `Q4_0`. It lists the [IQ-9075 as a supported chip](https://geniex.aihub.qualcomm.com/en/get-started/platforms).
- **llama.cpp has its own NPU backend, ggml-hexagon.** [Its docs](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/docs/backend/snapdragon/linux.md) cover Arm Linux, and it builds a library for [v73](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/docs/backend/snapdragon/developer.md?plain=1#L21), this board's NPU. The documented way is to cross-compile it in a Docker container on another computer.
- **Its limits have moved.** An NPU session sees about [3.5 GB](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/docs/backend/snapdragon/developer.md?plain=1#L39-L49) at a time. [In August](https://github.com/ggml-org/llama.cpp/blob/dd1ea524333b1e697489067d7a4c39c60d32beee/docs/backend/snapdragon/developer.md?plain=1#L36-L45) you had to split a larger model yourself, and only `Q4_0`, `Q8_0` and `MXFP4` were repacked for the NPU. Today the docs say it swaps larger models in and out on its own, and they [list the K-quants too](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/docs/backend/snapdragon/developer.md?plain=1#L67). `GGML_HEXAGON_NDEV`, which older guides use, is [deprecated](https://github.com/ggml-org/llama.cpp/blob/9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe/docs/backend/snapdragon/README.md?plain=1#L346-L348).
- **Two GenieX problems on this chip were still open.** Other users reported both on 3 Nov 2026, with GenieX 0.9.3 and 0.10.0 on Qualcomm Linux, not Ubuntu: a server that [hangs for good](https://github.com/qualcomm/GenieX/issues/1649) after hours on the llama.cpp route, and a llama.cpp model that [slows down](https://github.com/qualcomm/GenieX/issues/1650) once a QAIRT model has run, until you reboot.

**Gotcha: GenieX's install page asks for the package that breaks the desktop.** For Linux, [the page](https://geniex.aihub.qualcomm.com/en/run/cli/install) has you run `sudo apt-get install -y qcom-adreno1 qcom-fastrpc1 libqnn1`, and the Docker page sends you to the same step. On Ubuntu Desktop, `qcom-adreno1` locked me out of my login. And if you have no QNN runtime yet, `libqnn1` brings in the newest. Read [Which packages break the desktop?](01-first-day.md#which-packages-break-the-desktop) first. I haven't found a tested way around it.

## Run it on the CPU

Build llama.cpp on the board, [about 10 minutes](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L10):

```bash
sudo apt update && sudo apt install -y cmake build-essential libcurl4-openssl-dev
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON
cmake --build build -j8
```

That gives you today's version, not my `dd1ea52`. Then the model. The big file took me [about 29 minutes](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L318):

```bash
mkdir -p ~/models && cd ~/models
BASE=https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/resolve/93769bc7ab5ad1e9cd22d857e3138cf5d977ae81
curl -L -C - -O $BASE/muse-glimmer-30B-kquant-17gb.gguf    # 16.76 GB
curl -L -C - -O $BASE/mmproj-kquant.gguf                   # 1.40 GB, the vision half
```

**Gotcha: the names changed.** Meta [renamed the files on 12 August](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/commit/43c7eadd41352a299ea8e0a36b3157978dd63596) and [removed the old names on 18 August 2026](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF/commit/70bf1b61ac09f91b24d39038091b41c582bc5d7a). The long number in the address pins the version I measured, and it still answered on 26 Dec 2026. The new files also carry a repaired chat template. Use the pinned files to repeat my numbers, and the new ones for your own work.

Start the server so that it survives a lost connection. This is [the command from my walkthrough](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L43) with two changes: `--parallel 1`, and an address that only the board itself can reach.

```bash
cd ~/llama.cpp
setsid ./build/bin/llama-server -m ~/models/muse-glimmer-30B-kquant-17gb.gguf \
  -t 8 -c 4096 --parallel 1 --jinja --host 127.0.0.1 --port 8080 \
  > ~/llama.log 2>&1 < /dev/null &
```

Then ask it something:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Reply with exactly: hello from the board"}],"max_tokens":250}'
```

It should answer [`hello from the board`](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L28-L31).

### The flags that matter

| Flag | Why |
|---|---|
| `-c 4096` | The size of the context. Leave it out and llama.cpp asks for the model's full 131,072. **Always set it.** |
| `-t 8` | All eight cores. |
| `--jinja` | Needed for pictures and for tools. Without it the picture tool stops with `this custom template is not supported, try using --jinja`. |
| `--parallel 1` | A single conversation slot, so you know where your context is. |
| `-st` | For a script with `llama-cli`: answer once, then exit. `-no-cnv` didn't do that in my build. It opened the chat anyway, and with no keyboard attached it filled a log with prompts. |
| `-n 500` | The most tokens it may write, thinking included. |
| `Reasoning strength: low.` | Not a flag. It's a line in the system message. |

The `-c`, `--jinja` and `-no-cnv` rows are from the guide, [here](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L327), [here](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L351) and [here](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L380).

**About `--parallel 1`.** My guide says the server gives each of its four slots a quarter of `-c`. I've since read the source of that build, and it's only half right. If you set nothing, the four slots [share the whole context](https://github.com/ggml-org/llama.cpp/blob/dd1ea524333b1e697489067d7a4c39c60d32beee/tools/server/server.cpp#L151-L156). If you ask for `--parallel 4` yourself, each gets [a quarter](https://github.com/ggml-org/llama.cpp/blob/dd1ea524333b1e697489067d7a4c39c60d32beee/src/llama-context.cpp#L290-L294). The start of the log tells you what you have: [`n_slots = 1, n_ctx_slot = 32768`](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/manual_qa.log#L3).

**About thinking.** `--reasoning off`, `--reasoning-budget 0` and `--chat-template-kwargs '{"enable_thinking":false}'` changed nothing for me ([from the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L353)). [Meta's page](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) now says it too: reasoning can't be switched off, only turned down. It suggests `--reasoning-budget N` as a hard limit, which I've only tried with 0 (read 26 Dec 2026). In the system message, low took 212.2 s and high 277.7 s for the same photo, so low saved 24%. That's a single run of each. Meta's page adds that the older files, the ones I used, could leave a second line saying `high` in the prompt. So the gap may be bigger with the new files.

### Read once, ask many times

The hour spent on the manual isn't lost. The model keeps what it read, and each question afterwards took 51 to 134 s. Start the server with `--slot-save-path ~/slots` and you can save that state to disk:

```bash
mkdir -p ~/slots    # before you start the server
curl -X POST "http://127.0.0.1:8080/slots/0?action=save" \
  -H "Content-Type: application/json" -d '{"filename":"manual.bin"}'
```

`action=restore` loads it again. With 66 tokens, [saving took 2.4 ms and restoring 1.5 ms](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/slot_save_restore.log#L3-L13). I haven't tried it with the full manual.

**Gotcha:** look at `n_saved` in the reply. Mine once said [`"n_saved":0`](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/readme_walkthrough.log#L33) and gave no error, because my context sat in another slot. `--parallel 1` prevents that.

### Speculative decoding didn't pay

A small drafter model guesses the next tokens, and the big model checks them. Meta ships such a drafter, 1.63 GB. I tried it with a single prompt per setting:

| Setting | Writing | Source |
|---|---|---|
| No drafter | 2.8 tokens/s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/dflash_timings.log#L9-L10) |
| Drafter, default settings | 2.9 tokens/s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/dflash_timings.log#L11-L12) |
| Drafter, up to 5 guesses, greedy | 1.9 tokens/s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/dflash_timings.log#L14-L15) |

If you try it, add `--spec-type draft-dflash`. In my build `-md` alone did nothing ([from the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L258)).

## How long does it take to look at an image?

| Step, for a 512x384 photo | Time |
|---|---|
| Loading the model | 37 s |
| Encoding the photo | [34.0 s](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/inspect_low_bentpin.log#L14-L15) |
| Reading the prompt, thinking and answering | 141 s |
| **All of it** | **[212.2 s](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/inspect_low_bentpin.log#L28)** |

The first and third rows are worked out from the log's time stamps. A server that stays up pays for the load only once. At this pace the board gives you about 17 verdicts an hour.

**Send a smaller picture.** This is the setting that saves you the most:

| Photo | Encoding | Whole run | Source |
|---|---|---|---|
| 512x384 | 34.0 s | 189.4 s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/vision_bentpin512.log#L14-L20) |
| 1024x768 | 131.9 s | 380.2 s | [log](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/vision_bentpin1024.log#L14-L26) |

Twice the width is four times the pixels, and about four times the encoding. The larger photo also turns into more tokens that the model has to read, which cost another 93 s. Both runs hit their reply limit before the verdict, so compare the times and not the answers.

**What about `--image-max-tokens`?** My guide says it does nothing: 189.4 s without it, [189.2 s](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/vision_timings.log#L17-L18) with a limit of 256. I've looked at that test again, and it was a poor test. By [the source of my build](https://github.com/ggml-org/llama.cpp/blob/dd1ea524333b1e697489067d7a4c39c60d32beee/tools/mtmd/mtmd-image.cpp#L1624-L1660), a 512x384 photo is only about 266 tokens to begin with, so the limit had almost nothing to cut. Try it on a large photo. Until I've done that, I'd shrink the picture instead.

### How far can you trust what it sees?

![Three panels: a small circuit board as designed, the same board soldered by hand with brown residue and a burn mark, and the model's answer, which names D6, R5, R4 and D4 and rates the fault high](https://raw.githubusercontent.com/SamuelAlexander/dragonwing-muse-glimmer-30b/7d3e0661940855cc10c4838f9e7554cf640af45f/images/lumo-voice.jpg)

*The fault is real and the area is right. But this board has no D6. The model made that part up.*

I gave it no examples of this board, and it still found the damage. The trap is that the wrong detail sounds as sure as the right ones. In another run I asked it to count bent pins. While thinking it wrote [`Could be 4 or 5. Let's assume 4`](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/inspect_retask_pins.log#L19), and then it answered 4 without a hint of doubt. Four was right, but you couldn't tell from the answer that it had guessed.

Use it to say what kind of problem it sees and roughly where. Check every name and every count yourself.

## Let the NPU watch and the slow model think

A detector takes a mean of [6.00 ms](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu/blob/e6e76b3656edc9877ce79f1a579d13ab71b3ead1/results/bench_log.csv#L6) per frame on the NPU (YOLOv11n, 640x640, w8a8, inference only, delegate's default mode, 50 runs). It can't tell you what's wrong with the thing it found. The 30B model can, minutes later. So use both, and let the fast model decide when to wake the slow model:

```mermaid
flowchart TD
    A[Camera] --> B[Detector on the NPU<br/>6 ms per frame]
    B -->|every frame| C[Act now:<br/>count, stop, alarm]
    B -->|something new| D[Queue of a few photos<br/>drop the oldest when full]
    D --> E[Language model on the CPU<br/>about 200 s per photo]
    E --> F[Write a report<br/>or suggest a setting]
```

**I haven't built this loop.** Both halves ran on this board, but never together. Three things I'd plan for:

- **The queue.** At 17 photos an hour, events pile up. Decide what you drop.
- **The CPU.** The model takes all eight cores, and your camera code needs some of them. I'd start with 6 threads for the model and time both. That's a guess, not a measurement.
- **Safety.** Anything that has to stop in time belongs in the fast half.

For models that see and move a robot, go to [From boxes to decisions](06-live-cameras-and-robots.md).

## Why did the board stop responding?

| What you did | What's going on | What to do |
|---|---|---|
| Started llama.cpp without `-c` | It asked for the model's full context. In my first run the free memory went to zero and SSH dropped. | Start again with `-c 4096`. |
| Started it with `-c`, and SSH hangs | 16.8 GB is coming off the disk. The first load took about 90 s. | Wait. Use `setsid` and a log file, so a lost connection doesn't kill the job. |
| Sent a request, and nothing comes back | It's probably working. My tool call was silent for 205 s, and the manual for 67 minutes. | Look at `top`. Eight busy cores mean it's thinking. |
| Ran `llama-cli` in a script without `-st` | It opened a chat with nobody there. | Add `-st`, and delete the huge log. |

The first two rows are [from the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L327-L329). There was no out-of-memory message in `dmesg` when it happened (measured, not published yet), so don't count on finding it there.

If you get back in, stop the model by its process number: `pgrep -a llama`, then `kill` that number.

I still owe you an explanation. By the worksheet, the full context should have fitted in 21.6 GB. In practice llama.cpp went for about 30. I never found out what took the rest.

For error messages word for word, see [the error index](08-error-index.md).

## Why is the answer empty?

It looks like a broken model. So far it never was.

| What you see | Cause | Fix |
|---|---|---|
| `content: ""` and text in `reasoning_content` | Thinking counts against `max_tokens`, and it used them all. My request came back empty at 40. At 250 it answered, using 117 ([from the guide](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L372)). | Raise `max_tokens`. Set the reasoning to low. |
| `content: ''` and `finish_reason: tool_calls` | Nothing is wrong. [The answer is the tool call](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/tool_calling.log#L7-L19). | Read `tool_calls`. |
| `llama-mtmd-cli` stops in the middle of a thought | [It reached `-n`](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/results/vision_bentpin512.log#L16-L18) before the verdict. | `-n 500` was enough for my photos. |
| Nothing at all, and no error | The context ran full. [Meta's page](https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF) warns about this (read, not measured, 26 Dec 2026). | Raise `-c`. |

So have your code check `finish_reason` and `reasoning_content` before it reports an empty answer. And if the server returns HTTP 400 on a long document, your prompt is probably longer than the slot's context: [raise `-c`](https://github.com/SamuelAlexander/dragonwing-muse-glimmer-30b/blob/7d3e0661940855cc10c4838f9e7554cf640af45f/README.md?plain=1#L382).

## What I don't know yet

- **How any LLM runs on this board's NPU in my own hands.** Qualcomm's rates are above, but I haven't repeated them. The same goes for GenieX and ggml-hexagon.
- **How to install GenieX on Ubuntu Desktop** without `qcom-adreno1`.
- **Any speech model.** I haven't measured speech to text, or text to speech.
- **How small and MoE models do against the rule.** I have a single point, at 16.76 GB.
- **What the NPU can read from memory.** My 52 GB/s is from the CPU, and that run has no public log.
- **Where the 30 GB went** when I left out `-c`, and whether the full 131,072 tokens really fit in 21.6 GB.
- **If `--image-max-tokens` helps with large photos.**
- **If saving and restoring works for a long document.** I only tried 66 tokens.
- **How a detector on the NPU and an LLM on all eight cores get along** at the same time.
- **Power and heat** over hours of generating.

---

[Contents](../README.md) | Back: [From boxes to decisions](06-live-cameras-and-robots.md) | Next: [Error messages, word for word](08-error-index.md)
