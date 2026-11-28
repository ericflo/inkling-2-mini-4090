# Inkling 2 Mini on one RTX 4090

<!-- catch-up -->
## Current best result

- **One Pi agent with images.** Bare `./run.sh` read a 4K screenshot at **261,320 input tokens** with **23,974 MiB** peak board memory. At 259K, asking about the same screenshot again took **0.33 s to the first token**, down from 83.39 s.
- **Four active clients.** `PROFILE=batched ./run.sh` decoded four short requests together at **190.9 aggregate output tokens/s** during the fully occupied part of the run. All four lanes share a 262,144-token pool.
- **Text reference.** Stock Pi passed all **18/18 checks** in the 42-file repair at 245,363 input tokens in **234.46 s**. Its fastest fresh read of the 68-file attachment was **5,584 input tokens/s**.

## Current research

**The remaining image bottleneck is encoding a fresh 4K screenshot while a long history occupies the card.** The same size took 1.07 s in the encoder-only test and 5.69 s after a 259K conversation. Temporarily lending more of the live cache’s VRAM to the image encoder is the next hypothesis. The shipped memory optimization already releases invalidated cache pages when the conversation changes. The launcher and stock Pi verification runs are complete.
<!-- end-catch-up -->

## Images and simultaneous clients

A label rendered into a PNG is the only source of the answer in the image tests. The first image-enabled launcher read the labels on both 640×480 pictures, detected a same-size replacement and selected the requested picture in a two-image conversation. Stock Pi also read a 3840×2160 attachment. The raw HTTP test sent that same file through Inkling’s 4,080-row path. Pi may resize its attachments before sending them.

| Isolated RTX 4090 image encode | Original median | Updated median | Embedding comparison |
|---|---:|---:|---|
| 640×480, 192 rows | 236 ms | 118 ms | Byte-identical |
| 1920×1080, 1,296 rows | 285 ms | 207 ms | Byte-identical |
| 3840×2160, 4,080 rows | 1,090 ms | 1,068 ms | Byte-identical |

Each column is the median of three encodes per size with the language model unloaded. The new encoder reads weights directly from a file mapping and releases both its GPU weights and its scratch space after the picture. These times exclude HTTP and language generation.

**Multi-turn image history.** Both servers used the same source snapshot and image files, normal reasoning and their ordinary output allowance. Sampled reply lengths varied. Time to first token includes server-side preparation and prefill.

| Image turn | Original cached tokens | Current cached tokens | Original first token | Current first token |
|---|---:|---:|---:|---:|
| First screenshot with 259K source tokens | 0 | 0 | 46.45 s | 48.00 s |
| Same screenshot, follow-up question | 0 | 259,360 | 83.39 s | 0.33 s |
| Replace first screenshot with a new label | 0 | 0 | 115.42 s | 47.78 s |
| Append a second screenshot | 0 | 259,340 | 132.03 s | 0.55 s |

Each final answer contained the expected label. Swapping the first image correctly forced a fresh read. Unchanged image rows can reuse the live cache or its recurrent checkpoint after a byte-for-byte comparison. Image histories stay out of the text-only disk and host branch caches. Pi’s ordinary file reader also returned a PNG successfully, and the model read both parts of its label.

The original worker had already encoded both screenshots before the test. The current worker started with an empty image cache. On the replacement turn it released 4,352 MiB of invalidated KV pages. An intermediate build that reused identical images but retained those pages needed 72.63 s to produce the first replacement token. The current build needed 47.78 s. These are measurements of individual turns on a Windows-shared GPU.

**Near the context limit.** The full-Q8 worker read a 3840×2160 screenshot and 257,200 source tokens in one request. The server counted **261,320 input tokens**, including 4,080 image rows. It returned the correct label, with 55.99 s to first token and 58.17 s to the complete answer. At 200 ms sampling intervals, peak total board usage was **23,974 of 24,564 MiB**, including the Windows desktop. The image encode accounted for 5.69 s.

Stock Pi independently attached a 1080p screenshot and a source snapshot. At **255,485 input tokens** it correctly returned both the image label and the first source path. A separate request used Pi’s read tool to obtain a PNG on the next turn. GPU allocation failure was tested separately by denying the projector’s 639,324,160-byte allocation. The automatic CPU retry returned all 192 image rows byte-identically to explicit CPU encoding.

**Proxy concurrency.** Four simultaneous text requests to the initial Xolotl image server all returned HTTP 200. One ran while three waited. They finished at 9.01, 12.77, 19.00 and 25.36 s from dispatch, including their different-length replies. Use one active upstream request if the proxy queues clients. Four upstream connections also work if those clients can wait. Set `./run.sh --max-queue 3` to bound the server at one active plus three waiting calls.

**Four-way continuous batching.** With `PROFILE=batched ./run.sh`, NInfer schedules four independent conversation states, sharing 262,144 KV positions across the server. During 19 half-second telemetry intervals with a full four-row decode batch, aggregate decoding ranged from 175.1 to 204.8 tokens/s (median 190.9). All four requests completed, generating 481–954 tokens each. The entire burst returned 2,715 output tokens in 18.54 s, about 146 aggregate tokens/s including startup of the requests and the tail as shorter replies finished. These prompts had 34 tokens each. This is a short-context throughput measurement. The same server read a fresh 640×480 screen label in 1.15 s.

A second run through the shipped launcher returned HTTP 200 to all four clients and sustained a median 183.6 aggregate output tokens/s across 21 fully occupied intervals. The same run read the image over HTTP. Stock Pi also returned the correct label, after choosing to inspect local files with tools.

On this shared desktop, 512-row prefill and four-lane CUDA graph reservation exceeded the memory planner’s budget. The working launch used 256-row prefill, eager execution, a rotated four-bit KV cache and dynamic vision. It reported 389.67 MiB of free device memory after startup. One long sequence can consume most of the shared pool, and a fresh image also needs room for the encoder lease. Use a proxy limit of four for this profile and one for the default full-Q8 single-session profile.

**Text replay on the installed binary.** Two fresh servers ran the same eight recorded Pi turns, first with the previous text-only executable, then with the installed image-enabled release. They returned **8/8 identical response hashes**, covering reasoning, tool-call arguments and 796 generated tokens. Both read 239,225 tokens cold and then reused the same seven prefixes. Wall time was 57.66 s for the previous executable and 57.27 s for this release. After serving an image, the installed release repeated the replay and matched the same **8/8** hashes. An intermediate development executable had matched 4/8 in a mixed-history run. The existing deterministic text replay has a fixed 128-token comparison horizon. The Pi image sessions above used the client’s normal settings.

To repeat the image and concurrency probes, run these commands against the corresponding local server. The image probe uses the pinned source corpus from setup. Its follow-up check requires a hit across the original image and a miss when the pixels change.

```sh
.venv/bin/python tuning/vision_turns.py --source-tokens 259000 --check-reuse
.venv/bin/python tuning/vision_turns.py --source-tokens 257200 --size 3840 2160 --first-only
.venv/bin/python tuning/parallel_clients.py --clients 4
```

**Run Pi against Inkling 2 Mini with a 262,144-token window on one 24 GB RTX 4090.** The [README](README.md) covers installation and the first launch.

### Running at 262,144 tokens

| Command | When to use it |
|---|---|
| `./run.sh` | Current stock Pi reference. It uses full Q8 global keys and values, FP16 sliding attention and history-based speculative decoding. |
| `PROFILE=q8-seeded ./run.sh` | Try the neural drafter for longer outputs. It generated a 725-token cached coding reply at 121.4 tokens/s in a fixed engine test. The stock Pi repair is a separate measurement. |
| `PROFILE=q8-packed ./run.sh` | Try the neural drafter with losslessly compressed BF16 output weights. It saves about 213 MiB on the GPU. |
| `INKLING_BRANCH_PAGES=2 INKLING_BRANCH_PIN=1 ./run.sh` | Keep two histories in page-locked host memory for repeated switches. A five-turn replay matched all five reference replies. Allow about 4.3 GiB of page-locked RAM. |

These profiles keep eight-bit global keys and values and FP16 sliding attention. On the 4,096-token held-out code suffix, the deployed XL/Q8 combination had perplexity **3.2761** and agreed on **97.31%** of greedy predictions with the original publisher GGUF using FP16 cache (perplexity **3.2670**). The default makes proposals using the conversation history. The seeded profile uses a Q8 neural drafter, with the target verifying its proposals. To release the default profile’s host allocation, set `INKLING_BRANCH_MIB=0`.

## Use it from a code checkout

The benchmark harness uses the same GPU as the local server. Outside an exclusive benchmark, start Pi from the repository you want it to explore.

```sh
pi --model inkling-4090/inkling-2-mini
```

Run `./run.sh` from the root of this project. Stop the running server before switching profiles. Use `PROFILE=code ./run.sh` for the mixed-cache drafter that generated 625 cached coding tokens at 110.4 tokens/s. `PROFILE=long` selects 524,288 tokens and `PROFILE=max` selects 1,048,576.

The default server launch registers its capabilities in Pi’s standard `models.json`. Pi controls its own reasoning, tools, reply allowances and compaction. The benchmark harness also has a `pi.sh` wrapper for isolated sessions.

The API endpoint is `http://127.0.0.1:18422/v1` and the model ID is `inkling-2-mini`. The provider advertises the window reported by the server. Pi’s ordinary command-line options and existing preferences apply.

The measurements below predate the correction to named thinking levels. In those Xolotl runs, an explicit `minimal` request disabled thinking and `high` selected 0.99. Those requests now select the Inkling template’s 0.1 and 0.9, respectively.

## November 26 optimization log

The working targets are **7,500 fresh tokens/s**, **130 cached coding tokens/s** and a **1.25 s median** on the seven warm turns of an eight-request Pi replay. The reference rerun gave **1.79 s**. All timing tables use real token counts. The repair benchmark lets Pi choose its actions, while the replay holds each request fixed.

### Fitting the neural drafter in 24 GB

The balanced neural profile passed the 42-file repair in 312.55 seconds. Its 39 HTTP requests spent **206.9 seconds generating 7,239 tokens** and **94.9 seconds reading 460,950 new tokens**. The default completed the same repair in 167.17 seconds. Pi chose its own actions in each run.

A matched 729-token coding reply took roughly 19 milliseconds per token with the original output weights. Packing the same BF16 weights into **670 MiB**, a saving of **213 MiB**, brought it to **8.45 milliseconds per token (118.3 tokens/s)**. The standard multiplication on unpacked stripes reproduced all 1,024 greedy predictions and all 1,024 held-out token log probabilities exactly at positions 261,120–262,143. The direct multiplication reached 117.3 tokens/s with the same predictions and a maximum log-loss difference of 0.011. Both coding runs accepted 516 draft tokens from 697 proposals.

The packed neural configuration finished the same repair in **169.70 s**, down from **312.55 s** with the original neural configuration. It recalled all six facts, read all 42 files and passed the repair tests at 240,225 peak input tokens using 58 tool calls. Its HTTP requests spent **67.65 s** generating 7,131 tokens and **90.97 s** prefilling. The default history profile still holds the fastest passing run at 167.17 s. On the frozen eight-request replay, packed and unpacked weights produced **eight identical replies** (790 output tokens). Their seven warm medians were **1.525 s** and **1.523 s**, respectively.

Smaller input batches produced 109.4–117.6 cached tokens/s, with different generated lengths. On the matched 729-token reply, delaying the initial touch of host memory yielded 52.0 tokens/s, sharing a 480 MiB GPU workspace yielded 53.1, and releasing the prompt backend yielded 79.4.

The public `PROFILE=q8-packed ./run.sh` entry point read the 259,014-token prompt in **48.01 s** and generated the same 729-token reply at **115.5 tokens/s**. In an independent near-window exploration it answered all nine questions and supplied all five citation groups at **258,964 input tokens** in **74.28 s**, using 23 tool calls and zero compactions.

### Using the last few thousand tokens in Pi

**Highest complete recall test.** Pi began with **260,672 input tokens** and reached **261,676**. It recovered the attachment-only method name, read the requested source file and made two additional grep calls. It returned all four exact answers and both citations in **61.00 s** with zero compactions.

**One-read recall test.** With **260,672 input tokens on its first request**, Pi recovered the attachment-only method name, made the instructed file read, and returned all four exact answers with both correct citations at **261,011 input tokens**. That took **53.09 s** with zero compactions. The codebase exploration below let Pi choose its own search path.

On a broader task Pi investigated prompt reuse in llama.cpp, using **16 tool calls** across 68 attached source files. It answered **all nine facts**, supplied **all five citation groups**, and reached **258,817 input tokens** with zero compactions in **72.32 s**. It began at 247,378 input tokens. A comparison that began about 7,500 tokens deeper ran out of room after a file read.

Two repeats of the broader exploration started at 247,375 tokens with the same 68 source files. Each made a tool request that exceeded the window before the final answer. Their rejected inputs measured **262,493** and **262,247 tokens**. The 9/9 figure above is the fastest fully passing run. The filename attached to Pi varied across these trials. With both the filename and contents held fixed, Pi passed all nine questions with a 4 KiB tool-result cap. With a 2 KiB cap it called the tools 28 times and finished without a scored answer.

**Working result.** Pi answered all four code questions with both source locations correct at **260,786 input tokens**. It started at 259,674, searched the checkout, opened the option registration and returned a cited JSON answer in **62.45 s**, with zero compactions. Its final call generated 329 reasoning tokens and 134 answer or formatting tokens. It also searched for the declaration from the start of the attachment, so this run establishes successful tool use near the window limit. At **261,455 input tokens**, Pi then recalled the complete eight-character suffix of a new method name from the first attached file. The checkout held the original name. It cited both sources and scored **3/4** on the exact-string test because it answered the final field as `n_cache_reuse` where the scorer requires `params.n_cache_reuse`.

The first nine-question run reached **258,989** input tokens. Pi then requested exactly **one output token**, even though the server had room for another 3,147. A second task reproduced the failure at **259,907** tokens after a repository tool call. Both returned an empty final answer. Pi 1.6.1 applies a 4,096-token safety margin to its estimate before sending a request.

The local adapter now preserves the caller’s requested reply limit when the server advertises exact fitting. The server counts the fully rendered input, keeps its eight-token engine margin and fits the response to the actual space remaining. The same Pi executable sent a 128-token allowance in a controlled test, versus one token on the original path. In the live two-question rerun, Pi reached **261,114 input tokens**. The server honored its 768-token allowance, but Pi spent all 768 on reasoning and returned no final answer. The trace also showed that the isolated offline Pi session could open files but could not launch its installed search utilities. The launcher now exposes the installed search tools to the isolated Pi state. That historical experiment also reserved half of a short reply for the answer. The current launcher removes that intervention and those runs are excluded from the records.

### Historical application experiments with tool catalogs

These are three frozen requests from a Pi repository session with a 64-token greedy allowance. Pi first has its tools, loses them for recall, and gets them back for repair. The candidate saves the original full-Q8 attention state in system RAM before processing the recall prompt.

| Time including the response | GPU cache only | One history saved in RAM |
|---|---:|---:|
| Read with tools | 41.69 s | 42.41 s |
| Recall without tools | 42.18 s | 53.47 s |
| Return to tools | 42.33 s | 2.28 s |
| **All three** | **126.19 s** | **98.16 s** |

Restoration reused 239,229 tokens. Saving 3,971 MiB of cache took 10.40 s. The first two replies matched byte for byte. The third greedy reply differed from the cold read. The GPU-resident control reused the same 239,229 tokens and produced exactly the same reply as the restored host copy. Its repair turn took 1.59 s. Reading the full sequence cold changes how the engine groups tokens during prefill. The real Pi exercise finished in **173.48 s**, compared with **202.05 s** in the previous deployment. Pi read all 42 files, recalled all six facts with tools disabled, repaired the bug and passed its tests at 241,108 peak input tokens. Pi chose its own tool calls in each run.

**The transfer microbenchmark missed a startup cost.** In isolation, registering 3 GiB took 0.35 s and copying it took 0.27 s. In the loaded server, the first synchronous save took **24.49 s**. The three-turn sequence took **111.88 s**, slower than the first host-cache implementation’s 98.16 s. Preparing the host allocation while the GPU read the original prompt reduced the first save to 1.62 s. The CPU finished allocating in 13.23 s, before the copy was needed. Later two-way exchanges took 1.16–1.21 s each inside the engine.

### Reading the Q8 cache during draft verification

A lossless codec measured on this real Pi request saved **3.15% of key bytes** and **0.64% of value bytes** across 64 sampled pages of each kind. All pages decoded byte for byte. The measurement includes full FP16 scales and page and group offsets. An independent zlib comparison saved about 3.6% on each. These samples give little headroom for this particular encoding.

At a 259,014-token depth, a CUDA prototype loaded one cache row for two query positions together. For eight proposed tokens the attention kernel took **1.40 ms**, down from **1.90 ms**. For two tokens the existing kernel was faster at **0.65 ms** versus **0.94 ms**. All partial outputs were bit-identical in this synthetic test. The end-to-end test enabled the new path for four or more positions.

The first engine replay with two-position tiles reproduced all eight original reply hashes. Its seven warm turns took a median **1.87 s**, against **1.79 s** in the reference rerun. This test isolates the attention change.

### How much attention a sparse cache would discard

A diagnostic read the real queries and full Q8 keys at the end of held-out source code. It measured 576 query heads across 24 layer visits and nearby positions. Each page held 64 tokens. The page budget always included the first page and the recent relative-attention window. Ranking older pages by their mean logit gave the following shares of the original attention probability.

| Share of pages read | Median head | Worst observed head |
|---|---:|---:|
| 25% | 96.1% | 36.9% |
| 50% | 98.9% | 63.1% |
| 75% | 99.8% | 84.3% |

Even an oracle choosing the pages with the largest true attention mass kept only 63.7% for the worst head at a 50% budget. The production profiles still visit every page. The diagnostic draws on the query-dependent page-selection approach described in [Quest](https://proceedings.mlr.press/v235/tang24l.html).

### Drafting from the repository history

A new draft generator finds earlier occurrences of both short and long token sequences and votes on how they continue. On one held-out Pi transcript it needed 3,071 target verification steps to reproduce 6,756 recorded output tokens. The current generator needed 3,596. This is an offline replay of canonicalized history. The real-engine comparison measures whether the fewer steps save time once longer drafts and verification costs are included.

### Where the latest kernel time went

The reordered Q8 cache reproduced every greedy prediction and every token score in the last **1,024 positions**, with no extra GPU cache allocation. On the 725-token coding reply it accepted exactly the same 516 proposals as the seeded reference. Target verification took **5.84 s** over 209 steps, up from **4.96 s**. The standalone attention test had favored the reordered layout. The end-to-end result keeps the original layout as the default.

The fresh-input experiments measure individual prompt chunks across eight 32k-token depth ranges, fuse the routed expert sum with its convolution and residual addition, and combine each distant attention result with its preceding stripes inside the attention kernel. Each candidate still evaluates the full context. Fixed-input runs record GPU temperature, clocks and NVIDIA's accumulated thermal and power-limiting times to help interpret small timing differences.

### What limits fresh input speed

An Nsight Systems trace captured four 2,048-token prefill batches starting at position 245,760. Far attention used 32.7% of GPU kernel time, routed NVFP4 expert multiplication used 24.8%, and converting the cache for attention used 4.9%. The deployed profile uses paired Q8 cache conversion and a 64-query-row thread block. These percentages describe GPU activity near the end of a long input.

Today's reference replay started with zero cached tokens. Its cold turn took 42.28 s, all eight turns took 53.51 s, and the engine generated 796 tokens. Individual reply hashes and timings are in `logs/round2/r3-live-reference-replay.json`.

**Why the hybrid drafter slowed down.** At 259k, the new suffix and DSpark combination accepted 2.24 extra tokens per verification step but produced only 16.8 tokens/s. The device reported 24,121 MiB in use. The staged attention ring and packed output weights recovered decoding speed in the measured full-Q8 neural profiles. The same input with 4,096-row batches also slowed to 3,920 fresh tokens/s. Smaller batches currently win on this card.

**Smaller attention warps.** Processing 16 query rows per warp instead of 32 reduced one 512-row attention operation from 445 to 342 µs. At 2,048 rows the corresponding change was 1,062 to 1,012 µs. Both the output matrix and every log-normalizer were bit-identical in the CUDA test. The full engine read 259,014 tokens at 5,539 tokens/s. All eight Pi reply hashes matched the reference. Its 1.81 s warm median was close to the reference’s 1.79 s.

**Expert multiplication.** A standalone Marlin W4A16 grouped kernel with balanced routing reached 150–152 TFLOP/s on the 2,304 × 2,304 projection. This measurement uses prepacked synthetic weights and excludes routing and layout conversion. The integrated ggml profile spends 24.8% of deep-prefill GPU time on the routed multiplications. A second prototype expanded NVFP4 weights inside an FP8 tensor-core kernel. Its best balanced gate projection reached 64 TFLOP/s. Marlin was substantially faster in the same synthetic workload. [vLLM Marlin implementation](https://github.com/vllm-project/vllm/tree/main/csrc/moe/marlin_moe_wna16)

Using the actual first-layer weights and the same uneven expert assignments on both backends, Marlin took 1.688 ms for the gate/up projection and 0.913 ms for the down projection. The deployed ggml operators took 1.847 ms and 1.045 ms. Across 964 independent FP32 checks per projection, relative RMS errors were about 0.00021 for Marlin and 0.0053 for ggml. The Marlin timings here exclude constructing its routing lists and converting activations. A second test captures both routing and activations from Pi itself and includes those costs.

The second test used the **actual 2,048 Pi input rows at position 245,760**, including the model’s real eight expert choices per token. Marlin’s 32-row down kernel took 0.905 ms alone. With GPU routing, FP32-to-FP16 input conversion and output conversion back to FP32 it took **1.316 ms**, against **1.074 ms** for the deployed operator. Gate/up took **2.052 ms** end to end against **1.866 ms**. Fusing the conversions with neighboring operations is a candidate for further testing.

### A smaller output layer with identical stored weights

The 201,024-row output matrix contains 463 million BF16 weights. Encoding common exponents in four bits and keeping explicit exceptions reduced its GPU representation from **883.41 to 670.12 MiB**. In a matched CUDA matrix-vector test, all 201,024 one-token logits and all 804,096 four-token logits matched. With four tokens the operation fell from 987 to 751 µs. At eight tokens it took 1,057 µs against 1,003 µs. These comparisons use our own arithmetic on both sides. Expanding stripes into BF16 for the original ggml operation subsequently reproduced all 1,024 held-out greedy choices and log probabilities exactly.

### Why the full-Q8 neural drafter needs headroom

With 1,024-row prefill batches, full-Q8 DSpark generated the same 691 coding tokens at **110.7 tokens/s**. It spent 5.19 s verifying proposals, 0.68 s drafting and 0.36 s committing accepted rows. With 2,048-row batches, releasing an entire dedicated prefill backend still left zero reported free VRAM and only **22.7 tokens/s**. Verification alone took 31.14 s. Keeping 1,280 permanent rows for each sliding window and staging the current prompt batch cut the allocation. With 2,048-row batches, sustained cached coding recovered to **105.8 tokens/s** and fresh input measured **5,438 tokens/s**. The final 4,096 held-out tokens had identical predictions and log probabilities. The 3,072-row neural test exhausted GPU memory.

A second Nsight trace followed individual CUDA graph nodes over 12 verification steps. With 1,024-row prefill batches the full-Q8 attention kernels used 37% of GPU kernel time, and routed NVFP4 matrix-vector operations used 21%. In the slower 2,048-row control, each routed NVFP4 operation took 1.30 ms on average, up from 0.060 ms. Global attention averaged 1.27 ms against 1.17 ms. The measured slowdown was concentrated in expert weight access.

### Reducing the cost of each neural draft

The target scores all 200,058 tokens. The proposal model can search a smaller vocabulary because the target checks every proposed token and can produce any token itself. A 16,384-token shortlist built from a separate source tree covered 95.2%–96.4% of assistant tokens in four historical Pi transcripts. Taking the first 16,384 token IDs covered only 57.4%–61.5%. At 259,071 input tokens the 4k, 16k and 32k shortlists generated **79.1, 92.4 and 99.4 tokens/s**. Full-vocabulary drafting with its hidden states retained on the GPU reached **112.8 tokens/s**. That configuration reproduced the control’s 691-token reply and accepted the same 479 of 727 proposals. It also reproduced all three short sampling controls, including two seeded, nonzero-temperature requests. The 16k shortlist changed one of the three short replies.

Giving the drafter the first token already selected by the target raised cached coding to **121.4 tokens/s**. It generated 725 tokens and the target accepted **516 of 693** proposals (74.5%). The earlier GPU-resident full-vocabulary run accepted **479 of 727** (65.9%). The reply lengths differ, and controlled repeats are queued. The independent exploration scores nine answers and five citation groups against the pinned source tree.

We are also testing whether one distant-history scan can serve multiple proposed tokens. The prototype groups their query heads and checks the returned attention and log normalizers against a double-precision calculation on captured keys and values. The near-history bias still requires separate computation. [FlashInfer decode documentation](https://docs.flashinfer.ai/generated/flashinfer.decode.single_decode_with_kv_cache.html)

<!-- round3-results -->
### Measured end-to-end results

Each replay uses the same eight recorded Pi inputs. The timing includes the HTTP server and generation. A longer reply can raise latency even when decoding is faster.

<details markdown="1">
<summary>Eight-turn replay results for each configuration</summary>

| Full-Q8 configuration | Cold | Median warm | Output tokens | Reply hashes matching the reference |
|---|---:|---:|---:|---:|
| Reference rerun | 42.28 s | 1.79 s | 796 | 8/8 |
| Two-position verification | 43.47 s | 1.87 s | 796 | 8/8 |
| Suffix voting | 43.89 s | 1.95 s | 825 | 6/8 |
| Both changes | 43.80 s | 1.93 s | 825 | 6/8 |
| Faster HTTP scan and original drafts | 52.57 s | 2.15 s | 796 | 8/8 |
| DSpark and suffix voting | 48.72 s | 8.37 s | 802 | 2/8 |
| DSpark, compact projections and short window | 48.73 s | 4.64 s | 769 | 2/8 |
| Fused convolution rollback | 45.39 s | 2.18 s | 796 | 8/8 |
| DSpark with retained projections and device transfers | 52.42 s | 1.86 s | 857 | 4/8 |
| 16,384-token neural draft vocabulary | 51.34 s | 1.90 s | 857 | 4/8 |
| Staged sliding window | 45.34 s | 1.71 s | 790 | 4/8 |
| 16 query rows per warp | 44.44 s | 1.81 s | 796 | 8/8 |
| Initial proposal-depth fit | 52.44 s | 2.69 s | 857 | 3/8 |
| Calibrated proposal depth on held-out Pi requests | 51.86 s | 1.81 s | 857 | 3/8 |
| In-place reordered Q8 cache | 52.90 s | 1.82 s | 857 | 4/8 |
| Separate verification backends | 45.63 s | 1.52 s | 790 | 4/8 |
| Shared verification backend | 46.09 s | 1.55 s | 790 | 4/8 |
| Packed neural profile with the original message scanner | 46.05 s | 1.62 s | 790 | 4/8 |
| Packed neural profile with a single literal scan and tool-name index | 45.40 s | 1.66 s | 790 | 4/8 |
| Neural profile with the original BF16 head | 45.58 s | 1.52 s | 790 | 4/8 |
| Same neural profile with the packed BF16 head | 46.33 s | 1.53 s | 790 | 4/8 |
| Tool-input attention scheduling control | 46.52 s | 1.64 s | 790 | 4/8 |
| Attention scheduling selected for the seven real tool-input lengths | 45.98 s | 1.58 s | 814 | 2/8 |
| Parallel greedy verification | 45.30 s | 1.83 s | 796 | 8/8 |
| Staged cache, 16-row warps and target-seeded drafting | 45.04 s | 1.58 s | 790 | 4/8 |
| Neural drafter, 0-row incremental cache (zero reserves all memory) | 45.73 s | 1.55 s | 790 | 4/8 |
| Neural drafter, 4,096-row incremental cache (zero reserves all memory) | 46.53 s | 1.52 s | 790 | 4/8 |
| Dynamic draft residuals, score gap 0 (zero computes all residuals) | 47.00 s | 1.71 s | 790 | 4/8 |
| Dynamic draft residuals, score gap 16 (zero computes all residuals) | 45.88 s | 1.65 s | 790 | 4/8 |

</details>

The fresh-input benchmark reads 259,014 new tokens. The follow-up uses the same inventory and asks for code. Each row reports the generated length because the model can finish early.

<details markdown="1">
<summary>Fresh input and cached coding results for each configuration</summary>

| GPU configuration | Fresh input, tokens/s | Cached code, tokens/s | Code output tokens |
|---|---:|---:|---:|
| Previous live profile | 5,495 | 79.9 | 727 |
| Suffix votes and tiled verification | 5,641 | 82.9 | 768 |
| Paired conversion, 2,048-row batches | 5,658 | 79.7 | 727 |
| Paired conversion, 3,072-row batches | 5,582 | 80.2 | 745 |
| Paired conversion, 4,096-row batches | 3,920 | 52.6 | 661 |
| DSpark and suffix voting | 5,378 | 16.8 | 768 |
| Hybrid, prompt workspace released | 5,450 | 24.6 | 768 |
| DSpark, prompt workspace released | 5,665 | 26.6 | 735 |
| History drafts, prompt workspace released | 5,732 | 79.5 | 727 |
| Tensor-core Q8 verification | 5,665 | 81.4 | 732 |
| Full Q8 DSpark, 1,024-row control | 4,831 | 110.7 | 691 |
| Full Q8 DSpark, dedicated prefill backend | 5,476 | 22.7 | 735 |
| Dedicated backend, five-row verification | 5,514 | 20.5 | 768 |
| Shared controller weights, 2,048-row batches | 5,390 | 27.5 | 735 |
| Device tap transfer and retained projection graphs | 4,695 | 112.8 | 691 |
| Shared weights, device taps and dedicated prefill backend | 5,620 | 27.7 | 735 |
| 4,096-token draft vocabulary | 4,910 | 79.1 | 687 |
| 16,384-token draft vocabulary | 4,975 | 92.4 | 768 |
| 32,768-token draft vocabulary | 4,898 | 99.4 | 768 |
| 16,384 draft tokens, 2,048-row prefill | 5,451 | 21.9 | 768 |
| Staged sliding window, 2,048-row prefill | 5,438 | 105.8 | 733 |
| Staged sliding window with history drafting | 5,509 | 81.7 | 708 |
| 16 query rows per warp | 5,539 | 78.5 | 727 |
| Staged cache, 16-row warps and target-seeded drafting | 5,538 | 120.2 | 729 |
| Prompt plan control | 5,562 | 79.2 | 727 |
| Reusable long-prompt plan | 5,313 | 78.0 | 727 |
| Fixed 2,048-row batches on the held-out prompt | 5,448 | 79.8 | 638 |
| Depth-dependent batches on the held-out prompt | 5,345 | 81.5 | 768 |
| Serial far-cache conversion | 5,460 | 78.0 | 727 |
| Prepare the next attention stripe on a second stream | 5,432 | 78.4 | 727 |
| Initial proposal-depth fit | 4,796 | 53.9 | 725 |
| Calibrated proposal depth on the held-out coding input | 4,801 | 116.2 | 691 |
| Standalone attention stripe merge | 5,455 | 79.3 | 727 |
| Attention stripe merge in registers | 5,439 | 79.7 | 727 |
| Separate GPU state for each verification width | 5,364 | 53.8 | 729 |
| One GPU backend for all verification widths | 5,433 | 40.5 | 729 |
| In-place reordered Q8 cache | 4,746 | 106.1 | 725 |
| Target-seeded full-vocabulary drafter | 5,038 | 121.4 | 725 |
| Target-seeded 16k drafter | 4,979 | 109.5 | 717 |
| Target-seeded 16k drafter with indexed head | 4,917 | 105.5 | 717 |
| Q4 proposal weights and 2,048-row prefill | 5,455 | 103.1 | 716 |
| Q5 proposal weights and 2,048-row prefill | 5,459 | 104.2 | 712 |
| Original staged engine, 0 MiB host cache | 5,443 | 53.3 | 729 |
| Original staged engine, 4,608 MiB host cache | 5,402 | 53.0 | 729 |
| Current verification engine, 0 MiB host cache | 5,453 | 51.2 | 729 |
| Staged neural profile, 1,024-row microbatch | 4,863 | 110.3 | 661 |
| Staged neural profile, 1,280-row microbatch | 5,013 | 116.7 | 668 |
| Staged neural profile, 1,536-row microbatch | 5,049 | 109.4 | 768 |
| Staged neural profile, 1,792-row microbatch | 5,212 | 117.6 | 715 |
| Staged neural profile with packed head 1 | 5,410 | 117.3 | 729 |
| Staged neural profile with packed head 2 | 5,394 | 118.3 | 729 |
| Reserve host cache without pre-touching pages | 5,306 | 52.0 | 729 |
| Shared 480 MiB prompt and verification arena | 5,396 | 53.1 | 729 |
| Release dedicated prompt backend after input | 5,360 | 79.4 | 729 |
| Fuse activation and expert quantization | 5,393 | 38.8 | 729 |
| 64 attention splits, 1,024-row prefill | 4,712 | 101.3 | 768 |
| 128 attention splits, 1,024-row prefill | 4,762 | 109.2 | 752 |
| 256 attention splits, 1,024-row prefill | 4,697 | 102.9 | 768 |
| 64 attention splits, 2,048-row prefill | 5,384 | 21.3 | 768 |
| 128 attention splits, 2,048-row prefill | 5,348 | 21.6 | 768 |
| 256 attention splits, 2,048-row prefill | 5,432 | 25.8 | 768 |
| First-layer Marlin comparison control | 5,429 | 77.5 | 727 |
| Marlin in the first expert layer on 2,048-row batches | 5,493 | 78.2 | 768 |
| q8-packed with 0-row cache increments (zero reserves all memory) | 5,396 | 116.4 | 729 |
| q8-packed with 4,096-row cache increments (zero reserves all memory) | 5,323 | 116.4 | 729 |
| q8-seeded with 0-row cache increments (zero reserves all memory) | 4,892 | 117.1 | 725 |
| q8-seeded with 4,096-row cache increments (zero reserves all memory) | 4,794 | 117.2 | 725 |
| On-demand exact cache, 0-row steps (zero reserves all memory) | 5,375 | 53.8 | 729 |
| On-demand exact cache, 4,096-row steps (zero reserves all memory) | 5,324 | 78.9 | 729 |
| On-demand exact cache, 16,384-row steps (zero reserves all memory) | 5,456 | 83.2 | 729 |
| Dynamic draft residual screen, score gap 0 (zero scores all candidates) | 5,356 | 117.6 | 729 |
| Dynamic draft residual screen, score gap 12 (zero scores all candidates) | 5,394 | 119.6 | 719 |
| Dynamic draft residual screen, score gap 16 (zero scores all candidates) | 5,422 | 119.0 | 729 |
| Dynamic draft residual screen, score gap 20 (zero scores all candidates) | 5,434 | 116.2 | 729 |
| Packed head with 0 warps per row (0 = original) | 5,291 | 117.0 | 729 |
| Packed head with 2 warps per row (0 = original) | 5,352 | 116.6 | 729 |
| Decode experts with 0 row blocks per band (0 = original) | 5,378 | 118.7 | 729 |

</details>

The CUDA converter took **37.2 µs** per 16,384-token stripe, versus **141.6 µs**, with all 33,562,624 output bytes equal. The HTTP change cut median warm prompt preparation from **149 ms to 48 ms** in an instrumented CPU replay, preserving all eight token-ID sequences. Changing draft length can change the greedy reply through the engine’s verification batch numerics.

At positions 258,048–262,143 of held-out code, paired conversion and the 64-row attention geometry reproduced **all 4,096 top predictions and all 4,096 negative log probabilities bit for bit**. Perplexity on that suffix was **3.2761**.

The tensor-core decode experiment agreed on **999/1,024** greedy next tokens. Both engines processed the scored suffix in four-token verification batches. Perplexity was **3.74759** against **3.74947** with the original Q8 arithmetic.

### Alternating between two long Pi histories

The candidate prepares host RAM while the GPU reads the first prompt. It exchanges the incoming and outgoing histories using one host allocation and a 16 MiB transfer buffer.

| Catalog turn | Input | Reused | Elapsed |
|---|---:|---:|---:|
| read | 239,230 | 0 | 43.95 s |
| recall | 238,325 | 0 | 44.98 s |
| repair | 240,686 | 239,229 | 3.14 s |
| recall-again | 239,781 | 238,324 | 2.93 s |
| repair-again | 241,561 | 240,685 | 2.99 s |

In grouped replays using the same server and warm initial caches, **5/5 reply hashes matched**.

The independent Pi repair run took **167.17 s** with **238,350 peak input tokens**. Pi read **42** required source files. The harness exit code was **0**.

On the independent llama.cpp exploration, Pi answered **9/9 questions** and cited matching source locations for **5/5 implementation details**. It used 15 read-only calls and reached **239,044 input tokens** in **71.08 s**.

Two additional controls each started a new engine with the host cache disabled. Both first turns had zero cached tokens. **5/5** reply hashes matched the alternating-history run.

The 16-row query warps agreed with the reference on **4,096/4,096** greedy tokens. Its maximum absolute change in negative log probability was **0**.

The reusable long-prompt plan agreed with the reference on **4,096/4,096** greedy tokens. Its maximum absolute change in negative log probability was **0**.

The in-place Q8 cache layout agreed with the reference on **1,024/1,024** greedy tokens. Its maximum absolute change in negative log probability was **0**.

The inline attention stripe merge agreed with the reference on **4,096/4,096** greedy tokens. Its maximum absolute change in negative log probability was **0**.

Direct lossless-head multiplication agreed with the reference on **1,024/1,024** greedy tokens. Its maximum absolute change in negative log probability was **0.0109673**.

The lossless head using the standard ggml multiply agreed with the reference on **1,024/1,024** greedy tokens. Its maximum absolute change in negative log probability was **0**.

Staged cache and target-seeded drafting took **191.93 s** on the live Pi repair. Pi read all 47 required files using 62 tool calls, reached 242,530 input tokens, and the independent harness returned exit code 0.

The q8-balanced launch profile took **312.55 s** on the live Pi repair. Pi read all 42 required files using 57 tool calls, reached 242,590 input tokens, and the independent harness returned exit code 0.

The balanced neural profile with packed output weights took **169.70 s** on the live Pi repair. Pi read all 42 required files using 58 tool calls, reached 240,225 input tokens, and the independent harness returned exit code 0.

The short sliding-window allocation agreed on **4,096/4,096** held-out predictions. The largest absolute change in negative log probability was **0**.

In a separate Pi test with 241,806 attached source tokens, the largest model request reached **258,989**. The test requires 256,000. Pi answered **0/9** and supplied **0/5** source citation groups in **58.95 s**.

In a separate Pi test with 241,806 attached source tokens, the largest model request reached **260,384**. The test requires 256,000. Pi answered **0/9** and supplied **0/5** source citation groups in **165.35 s**.

In a separate Pi test with 252,931 attached source tokens, the largest model request reached **261,471**. The test requires 256,000. Pi answered **0/9** and supplied **0/5** source citation groups in **57.44 s**.

In a separate Pi test with 245,433 attached source tokens, the largest model request reached **258,817**. The test requires 256,000. Pi answered **9/9** and supplied **5/5** source citation groups in **72.32 s**.

In a separate Pi test with 252,931 attached source tokens, the largest model request reached **262,052**. The test requires 259,000. Pi answered **0/9** and supplied **0/5** source citation groups in **74.19 s**.

The original bounded test began with **259,672 input tokens** and peaked at **259,907**. Pi answered **0/4** first-file and live-lookup facts and supported **0/2** source locations. Pi used its tools 1 time. Pi did not read the option registration. Compactions during the run: 0. The run took 53.14 s.

The bounded test with exact reply fitting began with **259,674 input tokens** and peaked at **261,114**. Pi answered **0/4** first-file and live-lookup facts and supported **0/2** source locations. Pi used its tools 3 times. Pi read the option registration. Compactions during the run: 0. The run took 63.27 s.

The bounded test with working search tools and reserved answer space began with **259,674 input tokens** and peaked at **260,786**. Pi answered **4/4** first-file and live-lookup facts and supported **2/2** source locations. Pi used its tools 3 times. Pi read the option registration. Compactions during the run: 0. The run took 62.45 s.

The first-file recall test with an attachment-only rename began with **260,219 input tokens** and peaked at **261,455**. Pi answered **3/4** first-file and live-lookup facts and supported **2/2** source locations. Pi used its tools 3 times. Pi read the option registration. Compactions during the run: 0. The run took 60.39 s.

A new attachment-only rename and an explicit request for the full assignment target began with **260,132 input tokens** and peaked at **260,132**. Pi answered **0/4** first-file and live-lookup facts and supported **0/2** source locations. Pi used its tools 1 time. Pi did not read the option registration. Compactions during the run: 0. The run took 52.02 s.

The same renamed attachment with bounded tool results began with **260,133 input tokens** and peaked at **262,075**. Pi answered **0/4** first-file and live-lookup facts and supported **0/2** source locations. Pi used its tools 10 times. Pi read the option registration. Compactions during the run: 0. The run took 62.25 s.

An attachment-only rename with one instructed live lookup began with **260,672 input tokens** and peaked at **261,011**. Pi answered **4/4** first-file and live-lookup facts and supported **2/2** source locations. Pi used its tools 1 time. Pi read the option registration. Compactions during the run: 0. The run took 53.09 s.

A second attachment-only rename with one instructed live lookup began with **260,672 input tokens** and peaked at **261,676**. Pi answered **4/4** first-file and live-lookup facts and supported **2/2** source locations. Pi used its tools 3 times. Pi read the option registration. Compactions during the run: 0. The run took 61.00 s.

Page-based serial copying returned the final three histories in **2.78 s, 2.24 s, 2.23 s**. **5/5** replies matched independently cold-started catalog controls.

Two-stream page exchange returned the final three histories in **2.24 s, 2.11 s, 2.30 s**. **5/5** replies matched independently cold-started catalog controls.

Two-stream exchange with registered host pages returned the final three histories in **1.76 s, 1.61 s, 1.63 s**. **5/5** replies matched independently cold-started catalog controls.

Incremental GPU cache backing with the host history exchange returned the final three histories in **2.51 s, 2.43 s, 2.65 s**. **5/5** replies matched independently cold-started catalog controls.

Without a profiler attached, the median time to prepare the seven warm HTTP prompts fell from **32.26 ms** to **13.25 ms**. All eight request token sequences matched exactly. The original and revised renderers also agreed on 480 additional input comparisons. These figures measure CPU preparation only.

All **89,053,344 bytes** of output and softmax state matched across sequential preparation, two-stream overlap and replay through a CUDA graph. Across eight input sizes the kernel totals were 86.89, 87.50 and 85.81 ms, respectively. The full fresh-prompt comparison is in the throughput table.

Calibration on captured expert routing at batch offset 512 yielded **0.528 ms** across eight cold-cache projection shapes with the original order and **0.509 ms** with the selected order (row band 32, where zero selects the original). Selection requires bit-identical outputs at all four verification lengths.

Held-out comparison on captured expert routing at batch offset 1020 yielded **0.568 ms** across eight cold-cache projection shapes with the original order and **0.568 ms** with the selected order (row band 0, where zero selects the original). Selection requires bit-identical outputs at all four verification lengths.

Across the seven real Pi tool-input lengths, the standalone attention sweep reduced the sum of kernel times from **59.82 ms** to **54.92 ms**. The selected setting used 32,768-token stripes and 4 attention splits. The median individual kernel time was 6.48 ms with the control and 6.59 ms with the selected setting. The eight-request replay table reports the complete Pi timings.

Using 2 warps per vocabulary row reduced the sum of seven isolated packed-output projection times from **5.866 ms** to **5.497 ms**. The test used the actual model weights and captured final-layer hidden states. It preserved 30/30 top choices. The maximum relative RMS change across these comparisons was 1.6e-07.

The q8-packed launcher answered **9/9** questions with **5/5** citation groups in the independent codebase exploration. Pi reached **258,964 tokens** after 23 tool calls, with 0 compactions. Elapsed time was **74.28 s**.

The default with first-layer expert capture answered **0/9** questions with **0/5** citation groups in the independent codebase exploration. Pi reached **260,647 tokens** after 15 tool calls, with 0 compactions. Elapsed time was **64.12 s**.

#### Historical experiments with shortened tool results (excluded from performance records)

These runs used identical source bytes and the same attachment pathname. Each started at 247,378 input tokens. The cap applies to individual read and search results within 16,384 tokens of the limit. A failed run can end earlier than a successful investigation.

| Max bytes per result | Remaining tokens at answer reminder | Correct answers | Citation groups | Peak accepted input | Tool calls | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Unlimited | — | 0/9 | 0/5 | 256,781 | 9 | 55.60 s |
| 4,096 | 2,048 | 9/9 | 5/5 | 259,184 | 23 | 78.33 s |
| 2,048 | 2,048 | 0/9 | 0/5 | 261,754 | 28 | 86.82 s |
| 4,096 | 2,048 | 9/9 | 5/5 | 256,920 | 15 | 67.32 s |
| 2,048 | 4,096 | 8/9 | 4/5 | 255,739 | 17 | 74.94 s |
| 4,096 | 4,096 | 9/9 | 5/5 | 260,150 | 22 | 84.41 s |
| 2,048 | 6,144 | 9/9 | 5/5 | 256,631 | 18 | 76.59 s |
| 4,096 | 2,048 | 0/9 | 0/5 | 261,870 | 29 | 84.06 s |

On 2,048 rows captured from Pi, the complete first-layer expert computation took **3.007 ms** with ggml, **2.838 ms** with Marlin, and **2.981 ms** on the ggml repeat. The timings include token routing for the grouped multiply, activation, both matrix multiplies and the weighted output. The relative RMS difference from ggml was 0.863% over 4,718,592 outputs. This measures one layer.

Across 16 recorded neural-drafter steps in the coding test, reranking just the top 256 initial scores would include **64/64** of the full-vocabulary winners. The worst observed confidence error with the other entries left at their initial score was **0.1516**.

Across 16 recorded neural-drafter steps in the tools test, reranking just the top 256 initial scores would include **64/64** of the full-vocabulary winners. The worst observed confidence error with the other entries left at their initial score was **0.1462**.

Incremental full-Q8 cache allocation matched **4,096/4,096** greedy choices and **4,096/4,096** log-probability bit patterns across the held-out source suffix starting at position 258,048. Perplexity was **3.276146**.

Marlin execution of the first expert layer matched **3,974/4,096** greedy choices and **0/4,096** log-probability bit patterns across the held-out source suffix starting at position 258,048. Perplexity was **3.276713**.

The default agent with 4,096-row incremental cache allocation completed the 42-file repair in **159.43 s** at **240,399 peak input tokens**. It passed **18/18** checks.

The default agent with ordinary cache allocation completed the 42-file repair in **203.10 s** at **244,893 peak input tokens**. It passed **18/18** checks.

Pi took different paths in the cache-allocation comparison. It made **56 tool calls**, read 458,629 uncached tokens across requests and generated 5,965 tokens with on-demand allocation. The ordinary-allocation control made **59 tool calls**, read 523,275 tokens and generated 10,063. The 43.67-second difference includes the extra agent work. The fixed-transcript comparison below isolates timing on identical replies.

A GPU kernel directly exchanged a one-GiB history with mapped, page-locked host memory in **62.31 ms**, compared with **82.86 ms** using overlapping CUDA copies. It transferred **17.23 GB/s in each direction**. The test checked every 32-bit word after multiple swaps. The native five-request test measures whether that gain reaches a four-GiB history.

**Physical six- and seven-bit cache test.** A full attention operation scanned 259,072 rows built from recorded cache pages. Each table entry gives the compact time divided by the matched full-Q8 time in milliseconds. The reconstructed values in ordinary eight-bit storage produced bit-identical partial attention outputs to the compact format on every row. The change in model predictions is measured separately.

| Key / value bits | Verify one position | Two | Four | Eight |
|---|---:|---:|---:|---:|
| 7 / 7 | 0.691 / 0.664 | 0.699 / 0.675 | 1.258 / 0.793 | 2.414 / 1.381 |
| 8 / 6 | 0.589 / 0.665 | 0.602 / 0.669 | 0.974 / 0.782 | 1.968 / 1.417 |
| 6 / 8 | 0.567 / 0.668 | 0.573 / 0.670 | 0.769 / 0.787 | 1.430 / 1.355 |
| 6 / 6 | 0.623 / 0.663 | 0.632 / 0.680 | 1.101 / 0.785 | 2.170 / 1.396 |

Six-bit keys with full-eight-bit values won at one and two positions. At eight positions the original Q8 path was faster in every tested layout. This timing exercises grouped-query attention with position-dependent bias and original FP16 block scales.

FlashInfer’s decode path scanned 258,048 distant rows from preconverted cache storage. On one position, its best FP8 layout took **0.578 ms**, versus **1.119 ms** in FP16. Grouping eight positions into additional query heads took **2.653 ms** in FP8 and **1.617 ms** in FP16. The FP8 output differed by up to 0.76% relative RMS from an independent FP64 calculation on repeated real cache rows and synthetic queries. Those timings exclude format conversion and near-history attention.

Timing four microbatch sizes in eight consecutive 32,768-token parts of a training prompt selected **2,048, 2,048, 4,096, 2,048, 2,048, 2,048, 2,048, 2,048** rows from the start through the end of the prompt. Only the third part favored a change large enough to justify a different schedule.

On a separate 259,014-token input, fixed 2,048-row batches reached **5,447.5 tokens/s** and the trained schedule reached **5,344.9 tokens/s**. The two schedules retrieved 3/3 and 3/3 source facts.

FlashInfer’s tensor-core attention on the same preconverted distant rows took **0.564, 0.565, 0.571 and 0.600 ms** for one, two, four and eight query positions. The eight-position decode kernel took 2.653 ms. Relative RMS output error against the independent FP64 calculation reached 0.76%. The next integration cost is reading the model’s block-scaled Q8 cache and including its nearby position bias. [FlashInfer tensor-core prefill](https://docs.flashinfer.ai/generated/flashinfer.prefill.single_prefill_with_kv_cache.html)

**Complete FlashInfer attention on the recorded Q8 cache.** This test uses 258,048 FP8 distant rows and a 1,024-row Q8 tail at each of eight KV heads. It includes the learned relative-position computation with synthetic coefficients, causal masking, sink and the model’s ordinary split reduction. Timings are for one global layer.

| Verify positions | Original Q8 | Converted far cache and Q8 tail | Output RMS difference |
|---:|---:|---:|---:|
| 1 | 0.942 ms | 0.603 ms | 0.20% |
| 2 | 0.955 ms | 0.591 ms | 0.20% |
| 4 | 0.905 ms | 0.597 ms | 0.20% |
| 8 | 1.513 ms | 0.669 ms | 0.20% |

Converting the full far history once cost **1.356 ms** for this layer. Converting the next 128 rows cost **32.9 µs**. The timed attention reads from the converted history. Full-model speed also depends on storing that history within 24 GiB.

We tested whether the GPU could safely skip 64-token pages using upper bounds from their minimum and maximum keys. With a 1% upper limit on omitted softmax mass, the three query heads sharing a KV head could jointly skip **0.00%** of pages across 192 recorded groups. The bound was too loose to save reads on this workload. [Quest’s query-aware page selection](https://proceedings.mlr.press/v235/tang24l.html)

On complete held-out attention tensors from global visit 1, eight-position verification took **1.534 ms** with original Q8 and **0.690 ms** with the converted far cache and original Q8 tail. Every query, key, value, sink and relative-position coefficient came from the 262k code review. The relative RMS difference across the full output was **1.511%**.

For global visit 1, reading half the distant pages and using four mean key/value pairs for each remaining page produced **8.42%** output error at the 95th percentile, versus **8.92%** when simply dropping the remaining pages. These are numerical simulations over 192 real head/position pairs. [SparQ’s mean-value correction](https://arxiv.org/abs/2312.04985)

On complete held-out attention tensors from global visit 8, eight-position verification took **1.533 ms** with original Q8 and **0.705 ms** with the converted far cache and original Q8 tail. Every query, key, value, sink and relative-position coefficient came from the 262k code review. The relative RMS difference across the full output was **1.338%**.

For global visit 8, reading half the distant pages and using four mean key/value pairs for each remaining page produced **6.96%** output error at the 95th percentile, versus **7.95%** when simply dropping the remaining pages. These are numerical simulations over 192 real head/position pairs. [SparQ’s mean-value correction](https://arxiv.org/abs/2312.04985)

With FP16 tensor-core subtotals the 2,048-row distant attention operation fell from **27.80 to 23.59 ms**. The complete 259,014-token request reached **6,185 tokens/s** and retrieved **0/3** source facts. The FP32 subtotal control retrieved all three. All 4,096 held-out log probabilities were nonfinite. We are testing overflow detection and a smaller scale for the FP8 softmax weights.

Sequential page copies took **2.782, 2.245, 2.227 seconds** for three successive returns to the two 239k-token histories, including their 64-token replies. The five requests reproduced **5/5** reference replies.

Overlapped page copies took **2.243, 2.111, 2.295 seconds** for three successive returns to the two 239k-token histories, including their 64-token replies. The five requests reproduced **5/5** reference replies.

Overlapped copies with page-locked host memory took **1.762, 1.607, 1.627 seconds** for three successive returns to the two 239k-token histories, including their 64-token replies. The five requests reproduced **5/5** reference replies.

On two actual requests from Pi, 76 of 77 conversation messages were identical when tools were disabled. The opening system message and the advertised tools changed. In the server tokenizer, ordinary rendering shared **1 initial token**. Rendering the previous tool declaration as history and explicitly withdrawing the tools before the recall question shared **224,188 initial tokens**. The client advertised zero active tools. The repair runs below measure the effect on recall and completion time.

**What changed on the 42-file Pi repair?** Each run began in a fresh copy at the same checkout path. Pi reviewed the source, answered six questions with all tools disabled, then edited and tested the checkout. The table pairs each recall event with the server request that processed it.

| Configuration | Entire repair | Tool calls | Tool-free recall | Reused tokens on recall | New tokens on recall | Checks |
|---|---:|---:|---:|---:|---:|---:|
| Original catalog rendering | 168.36 s | 55 | 47.525 s | 0 | 223,272 | 18/18 |
| Retained prefix, first run | 117.80 s | 54 | 7.546 s | 224,196 | 700 | 18/18 |
| Retained prefix, repeat | 161.61 s | 58 | 7.831 s | 224,406 | 700 | 18/18 |
| Normal Pi launcher | 125.39 s | 57 | 7.695 s | 224,298 | 700 | 18/18 |

Moving the tool change to the recall turn preserved more than 224,000 tokens of the original history. Pi chose different actions across runs, so the recall measurement gives a more repeatable estimate of the saving than the entire repair.

On a second set of tool-free questions near the limit, the original catalog run reached **257,141 input tokens**. Pi recalled **6/6** facts and cited **4/4** source paths, using 0 tools. Its answer reused 0 tokens and read 257,141 new tokens. The Pi command took **58.47 s** including startup.

On a second set of tool-free questions near the limit, the retained catalog run reached **258,654 input tokens**. Pi recalled **6/6** facts and cited **4/4** source paths, using 0 tools. Its answer reused 257,934 tokens and read 720 new tokens. The Pi command took **9.50 s** including startup.

On a second set of tool-free questions near the limit, the repeat catalog run reached **258,667 input tokens**. Pi recalled **6/6** facts and cited **4/4** source paths, using 0 tools. Its answer reused 257,947 tokens and read 720 new tokens. The Pi command took **9.04 s** including startup.

With 16-fold smaller weights, the FP16 subtotal experiment read **5,557 tokens/s** and retrieved **3/3** source facts on the 259,014-token input.

The held-out score with 16-fold smaller weights was **3.278015 perplexity** and **3,990/4,096** greedy predictions matched the original Q8 configuration.

With 256-fold smaller weights, the FP16 subtotal experiment read **5,553 tokens/s** and retrieved **3/3** source facts on the 259,014-token input.

The held-out score with 256-fold smaller weights was **3.265801 perplexity** and **3,982/4,096** greedy predictions matched the original Q8 configuration.

With FP32 retry on FP16 overflow, the FP16 subtotal experiment read **4,720 tokens/s** and retrieved **3/3** source facts on the 259,014-token input.

The held-out score with FP32 retry on FP16 overflow was **3.267754 perplexity** and **3,984/4,096** greedy predictions matched the original Q8 configuration.

**Stock Pi wire check.** The launcher only registers connection and model metadata in Pi’s standard models.json. Running it and invoking Pi directly produced 2 identical request bodies, including all 18,899 source bytes from a tool. With a simulated prior input of 250,000 tokens, Pi itself chose medium reasoning and reply allowances of 16,384, 2,624. These are observations from an interface check, never benchmark settings.

**Identical tokens from a real stock Pi tool turn.** Both the prompt and the entire sampled reply were recorded from the native engine. Each run scores exactly the same tokens. Target-forward timing includes transferring logits to the CPU and excludes prefill, sampling, Pi and display. Eight-position verification measures batched target work. It does not assume that a drafter would correctly propose eight tokens at every step.

| Engine experiment | Positions per call | Actual input | Complete reply | Target-forward time | Greedy choices matching native batch 8 | Perplexity |
|---|---:|---:|---:|---:|---:|---:|
| stock-tokens-late-8 | 8 | 256,572 | 264 | 7.882 s | 264/264 | 1.34782 |
| stock-tokens-native-1 | 1 | 256,572 | 264 | 6.635 s | 262/264 | 1.34828 |
| stock-tokens-native-8 | 8 | 256,572 | 264 | 1.476 s | 264/264 | 1.34809 |
| graph-stock-native | 8 | 256,572 | 264 | 1.276 s | 264/264 | 1.34809 |
| graph-stock-prepared-eager | 8 | 256,572 | 264 | 7.663 s | 264/264 | 1.34819 |
| graph-stock-prepared-graph | 8 | 256,572 | 264 | 7.549 s | 264/264 | 1.34819 |
| head-single-1-direct | 1 | 256,572 | 264 | 3.813 s | 262/264 | 1.34828 |
| head-single-1-raw | 1 | 256,572 | 264 | 3.852 s | 262/264 | 1.34828 |
| head-single-8-direct | 8 | 256,572 | 264 | 1.298 s | 264/264 | 1.34809 |
| head-single-8-raw | 8 | 256,572 | 264 | 1.249 s | 264/264 | 1.34809 |

**42-file repairs through stock Pi.** The task asks Pi to review the checkout, answer six factual questions with its tools explicitly disabled for that phase, and then edit the repository and run tests. The benchmark driver never changes the model's thinking effort or reply allowance. Every active tool declaration uses the original server prompt renderer.

| Server profile | Elapsed | Peak input | Tool calls | Reasoning tokens | All generated tokens | Checks |
|---|---:|---:|---:|---:|---:|---:|
| pi | 234.46 s | 245,363 | 60 | 5,425 | 13,496 | 18/18 |

**Skipping intermediate vocabulary scores while reading a long prompt.** The engine usually computes a 201,024-entry score vector after each input batch. Only the final vector is used to choose a token. On the same 256,571 input positions, the ordinary graph took 48.196 s and the state-only graph 48.608 s. Both ran every transformer layer and updated its recurrent state. Across the complete subsequent stock Pi turn, 264/264 greedy choices and 264/264 log-probability bit patterns matched.

**How much smaller can the original Q8 cache get without losing a bit?** We measured 1,024-row pages after an 8,192-row calibration prefix on two real global layers. Each decoder reproduced every byte. Within each page, grouping rows by their existing token IDs, then storing channel differences, improved compression. The last column includes CPU decompression, reconstruction and reordering. Ratios include page length fields. The table reports stored size as a percentage of raw size. LoomKV demonstrated related lossless cache compression on BF16 and FP8. This experiment measures Inkling's block-scaled integer Q8. [LoomKV paper](https://arxiv.org/abs/2611.32954)

| Global layer | Cache | Ordinary Zstd | Token-order differences and Zstd | CPU reconstruction |
|---|---|---:|---:|---:|
| 1 | K | 94.0% | 91.2% | 0.23 GB/s |
| 1 | V | 94.1% | 91.9% | 0.22 GB/s |
| 8 | K | 95.3% | 93.5% | 0.23 GB/s |
| 8 | V | 95.5% | 91.8% | 0.23 GB/s |

**Live stock Pi, same-build cold prefill.** On four identical first requests with 247,361 tokens and zero cache hits, the ordinary graph read at 5,513.6 and 5,480.7 tokens/s. The graph that omits unused intermediate vocabulary scores read at 5,553.3 and 5,584.4 tokens/s. Median throughput improved **1.30%**. The order was control, candidate, candidate, control. Task completion is scored independently.

**Single-token logits from losslessly packed output weights.** Across 3,216,384 vocabulary logits on 16 recorded model positions, the direct kernel matched both the ordinary BF16 projection and expansion in stripes bit for bit. Median GPU times were 1.007 ms for ordinary BF16, 1.827 ms for stripes and 0.799 ms for direct multiplication. This measures the output projection in isolation.

**68-file exploration with complete Pi tool results.** All trials start on the identical attachment path with 245,433 source tokens. Pi receives the original task and can use its normal read and search tools. The stock client chooses its reasoning effort, reply allowance and compaction. Each profile receives the same task. This fixed fixture runs offline in a clean Pi state with optional context files, extensions, skills and MCP disabled. The production launcher loads the operator’s configuration. Compaction is counted as part of the session. A passing near-window result also requires a 256k input and zero compactions.

| Configuration | Elapsed | Peak input | Tool calls | Compactions | Facts | Citations |
|---|---:|---:|---:|---:|---:|---:|
| graph-converted | 66.98 s | 258,939 | 9 | 0 | 0/9 | 0/5 |
| graph-native | 66.22 s | 262,131 | 8 | 0 | 0/9 | 0/5 |
| packed | 94.25 s | 260,396 | 9 | 0 | 0/9 | 0/5 |
| pi-a | 62.71 s | 261,299 | 7 | 0 | 0/9 | 0/5 |
| pi-b | 65.92 s | 260,664 | 10 | 0 | 0/9 | 0/5 |
| prefill-full | 60.71 s | 260,519 | 10 | 0 | 0/9 | 0/5 |
| prefill-full-repeat | 61.76 s | 258,455 | 9 | 0 | 0/9 | 0/5 |
| prefill-state | 63.42 s | 260,803 | 13 | 0 | 0/9 | 0/5 |
| prefill-state-repeat | 65.08 s | 261,228 | 10 | 0 | 0/9 | 0/5 |
| restart-cold | 63.63 s | 258,688 | 11 | 0 | 0/9 | 0/5 |
| restart-mapped | 50.44 s | 259,949 | 10 | 0 | 0/9 | 0/5 |
| restart-mapped-repeat | 21.26 s | 258,986 | 6 | 0 | 0/9 | 0/5 |
| restart-read | 63.42 s | 261,299 | 11 | 0 | 0/9 | 0/5 |
| restart-read-committed | 36.71 s | 258,791 | 9 | 0 | 0/9 | 0/5 |
| restart-write | 68.08 s | 259,225 | 10 | 0 | 0/9 | 0/5 |
| restart-write-committed | 79.52 s | 259,411 | 11 | 0 | 0/9 | 0/5 |

**Combining neural drafting with the faster Pi recall.** Both profiles use 4,096-row GPU allocation and retain the previous tools as history for tool-free turns. Exploration uses the same 4 KiB cap.

| Drafter | Real Pi task | Elapsed | Peak input | Tool calls | Result |
|---|---|---:|---:|---:|---|
| q8-packed | repair | 133.51 s | 241,932 | 57 | 18/18 checks |
| q8-packed | explore | 85.11 s | 260,634 | 17 | 9/9 facts and 5/5 citations |
| q8-seeded | repair | 126.60 s | 239,208 | 53 | 18/18 checks |
| q8-seeded | explore | 91.98 s | 261,042 | 17 | 9/9 facts and 5/5 citations |

**Benchmark correction.** Earlier Pi experiments changed the reply allowance, tool-result size, reasoning effort or historical tool declarations. The 67.32-second exploration and the 113.36- and 117.80-second repairs are historical application experiments. None counts as an inference-engine record. Stock Pi chooses its own request parameters. Engine timings use a fixed workload, with the prompt, output and any cache reuse identified.

With FP8 FlashInfer distant attention enabled in all global layers during the last 512 positions, **495/512** held-out greedy choices matched the original decode kernels. Perplexity was **2.574330**, compared with **2.564213** using Q8 throughout. The diagnostic kept the original cache and converted it afresh per layer to measure quality.

**One converted layer inside the server.** At a 259,071-token prompt, the eager Q8 control generated at 45.7 tokens/s. Retaining the converted distant prefix for the last global layer inside a request delivered 48.2 tokens/s. The 727-token reply matched the control byte for byte. Graph capture was disabled for both measurements. The production profiles use CUDA graphs.

The first writer was interrupted during shutdown, before its asynchronous index commit. The first reader correctly reported zero cached tokens. The rerun waits for the index after the scored task and includes only fully committed histories in the restart comparison.

**Reopening a stock Pi exploration on a new server process.** The first measured request is created by Pi itself on the same attached checkout. Time to first token includes disk validation and cache restoration on a hit. The launch-to-first-token column also includes loading the model and Pi preparing the attachment. Earlier rows use the native startup log rounded to a second. Different runs can return different numbers of tokens.

| Native disk setting | Actual prompt | Exact cached prefix | Request to first token | Launch to first token | Generated tokens | Peak anonymous RAM |
|---|---:|---:|---:|---:|---:|---:|
| restart-cold | 247,361 | 0 | 45.83 s | 61.5 s | 136 | 1.69 GiB |
| restart-mapped | 247,361 | 247,360 | 27.23 s | 126.3 s | 305 | 1.69 GiB |
| restart-mapped-repeat | 247,361 | 247,360 | 6.89 s | 55.8 s | 192 | 1.69 GiB |
| restart-read | 247,361 | 0 | 45.68 s | 64.0 s | 71 | 1.69 GiB |
| restart-read-committed | 247,361 | 247,360 | 20.95 s | 118.1 s | 303 | 5.07 GiB |
| restart-write | 247,361 | 0 | 50.66 s | 64.8 s | 70 | 5.64 GiB |
| restart-write-committed | 247,361 | 0 | 51.72 s | 65.8 s | 83 | 5.61 GiB |

**Checking a saved 4.34 GB prefix.** On six interleaved reads of the same file, buffered FNV validation took a median of 5.44 s. Memory-mapped XXH3 checked the same number of bytes in 1.06 s. Each algorithm returned the same digest on all its repeats. End-to-end restart time also includes loading the state onto the GPU.

**Can calibration keep the fast FP8 kernel closer to Q8?** We fitted per-channel means, scales and rounding corrections on 2,048 rows from a separate Pi session. The measurements below compare complete attention outputs on 262,119 held-out rows and 192 query heads/positions per layer. Smaller error is better. Centering is motivated by [SageAttention2](https://proceedings.mlr.press/v267/zhang25ae.html).

| Global layer | Existing scale | Subtract mean | Fit channel scales and bias | Both changes |
|---|---:|---:|---:|---:|
| 1 | 1.51% | 1.39% | 1.81% | 1.26% |
| 8 | 1.34% | 1.60% | 1.42% | 1.66% |

The combined change reduced first-layer error from 1.51% to 1.26%. On the last layer it increased error from 1.34% to 1.66%. Applying one correction to every layer would hide that difference.

**Correcting a small subset of FP8 attention rows with their original Q8 values.** Four preceding positions nominated rows for the next four, across 96 query heads/positions in each layer. The final column uses the new queries’ full attention scores to select rows. Its selection cost is excluded and it represents a numerical upper bound. Entries are relative RMS output errors on 262,119 real cache rows.

| Global layer | No correction | 1,024 rows from earlier queries | 4,096 from earlier queries | 1,024 selected using the new scores |
|---|---:|---:|---:|---:|
| 1 | 1.73% | 1.62% | 1.63% | 0.11% |
| 8 | 1.28% | 0.74% | 0.37% | 0.10% |

**Can a partial read find attention rows worth correcting?** We ranked rows using 16, 32 or 64 of each new query's 128 dimensions, then corrected the top 1,024 rows with their original Q8 keys and values. The table reports relative RMS error on the same four held-out positions. The full-score column uses all 128 dimensions to select rows. The GPU cost of ranking and correction is still unmeasured.

| Global layer | Ordinary FP8 | 16 dimensions | 32 dimensions | 64 dimensions | Full-score selection |
|---|---:|---:|---:|---:|---:|
| 1 | 1.731% | 1.194% | 0.916% | 0.294% | 0.105% |
| 8 | 1.279% | 0.672% | 0.384% | 0.193% | 0.102% |

**Where does FP8 distant attention change the model?** Each row changes only the named global layers during eight-position verification. The other global layers, the near cache and dense prefill use their original settings.

| Converted global layers | Matching Q8 greedy choices | Perplexity |
|---|---:|---:|
| 1, 2 | 494/512 | 2.557572 |
| 3, 4 | 502/512 | 2.568309 |
| 5, 6 | 509/512 | 2.562141 |
| 7, 8 | 511/512 | 2.565841 |

**Restarting Pi on a previously read source history.** Each row starts a fresh server process on the same eight captured Pi turns. The catalogue stores full Q8 on the local disk. The first-request time includes restoring or building the cache and generating the response.

| Fresh process | First request | Reused first-request tokens | Exact full reply hashes | Peak anonymous host RAM |
|---|---:|---:|---:|---:|
| cold | 45.49 s | 0 | 8/8 | 1.69 GiB |
| write | 59.70 s | 0 | 8/8 | 5.51 GiB |
| read | 19.50 s | 239,224 | 8/8 | 4.93 GiB |
| repeat | 14.45 s | 239,224 | 8/8 | 4.84 GiB |

With the original expert computation, the full model read 259,014 new tokens at **5,428.8 tokens/s**. The first-layer substitution affects only full 2,048-row batches.

With the Marlin first layer, the full model read 259,014 new tokens at **5,493.4 tokens/s**. The first-layer substitution affects only full 2,048-row batches.

Position-specific residual scoring on the identical eight recorded Pi turns changed the seven-turn warm median from **1.7108 to 1.6541 s**. The two runs had **8/8 identical replies**.

On-demand GPU cache pages on the identical eight recorded Pi turns changed the seven-turn warm median from **1.5548 to 1.5231 s**. The two runs had **8/8 identical replies**.

Using three bits for seven common exponents plus an exact exception table reduced the BF16 output head from **670.12 to 630.68 MiB**. The GPU decoder reproduced all **463,159,296** original BF16 values.

At verification lengths two through eight, decoding the packed weights inside ggml’s tensor-core multiply matched **14,071,680 individual FP32 logits bit for bit** over two input captures. Median GPU operation time across the 14 comparisons was **1.425 ms**, compared with **1.851 ms** to expand stripes and then multiply.

Splitting distant keys across two warps (geometry 2) took **21.427 ms** at the 2,048-row input, against **19.111 ms** with the original geometry. Across eight input lengths the maximum relative RMS output difference was 0.117%.

Splitting distant keys across two warps (geometry 3) took **26.793 ms** at the 2,048-row input, against **19.111 ms** with the original geometry. Across eight input lengths the maximum relative RMS output difference was 0.117%.

A learned projection using 768 of the existing 2,304 output-weight columns placed **128/128** recorded draft winners in the first 8,192 candidates. It needs about 6.8 MiB for the projection and shares the original vocabulary weights. This measures shortlist coverage on captured positions.

For energy-768 with 4,096 candidates per position, the complete four-position screen and rescore took **0.622 ms** versus **0.772 ms** for the original projection. With the real draft corrections, the result preserved **124/128** final winners. The maximum absolute confidence error was 0.2437.

For energy-768 with 8,192 candidates per position, the complete four-position screen and rescore took **0.685 ms** versus **0.772 ms** for the original projection. With the real draft corrections, the result preserved **128/128** final winners. The maximum absolute confidence error was 0.0455.

For energy-768 with 16,384 candidates per position, the complete four-position screen and rescore took **0.820 ms** versus **0.772 ms** for the original projection. With the real draft corrections, the result preserved **128/128** final winners. The maximum absolute confidence error was 0.0317.

For pivot-1024 with 4,096 candidates per position, the complete four-position screen and rescore took **0.809 ms** versus **0.771 ms** for the original projection. With the real draft corrections, the result preserved **128/128** final winners. The maximum absolute confidence error was 0.0687.

For pivot-1024 with 8,192 candidates per position, the complete four-position screen and rescore took **0.881 ms** versus **0.771 ms** for the original projection. With the real draft corrections, the result preserved **128/128** final winners. The maximum absolute confidence error was 0.0408.

For pivot-1024 with 16,384 candidates per position, the complete four-position screen and rescore took **1.012 ms** versus **0.771 ms** for the original projection. With the real draft corrections, the result preserved **128/128** final winners. The maximum absolute confidence error was 0.0208.

<!-- end-round3-results -->

## What a real Pi session accomplished

Pi worked in a fresh checkout of NInfer with a seeded bug in a real throughput-reporting script. It traced the C++ request log into its Python consumer, edited the calculation, wrote tests and ran them. The harness independently checked partial cache hits and zero-duration input. Pi also had to read 42 source files through its own tools in eleven waves, then recall six facts from early, middle and late files with tools disabled. The tool-list change forces a second cold read. Restoring the original tools can reuse the initial history when host caching is enabled.

| 42-file recall and repair | Peak input | Tool calls | Elapsed | Checks |
|---|---|---|---|---|
| Tuned Q8 | 244,368 | 60 | 247.2 s | 6/6, passed |
| Q8 with five-token history drafts | 237,256 | 52 | 202.7 s | 6/6, passed |
| Rotated Q4 with four-token DSpark | 239,339 | 58 | 219.9 s | 6/6, passed |
| Mixed cache, compact five-token DSpark | 241,546 | 55 | 281.1 s | 6/6, passed |
| Mixed cache, larger five-token DSpark | 243,949 | 57 | 239.1 s | 6/6, passed |
| Mixed cache, shared projections and compact drafter | 237,733 | 51 | 212.6 s | 6/6, passed |
| Earlier deployment | 237,013 | 56 | 202.1 s | 6/6, passed |
| Host history cache | 241,108 | 58 | 173.5 s | 6/6, passed |
| Two-way history cache | 238,350 | 54 | 167.2 s | 6/6, passed |

Pi chooses its own sequence of reads, edits and tests, so two runs can do different amounts of work. The history-draft run generated 6,005 tokens and accepted 2,601 of 4,495 proposals. Its end-to-end time includes file access, tool execution and model thinking.

**Independent llama.cpp exploration.** Pi started with 60 real source files (221,867 tokens). The four implementation files used by the answer key were excluded from the attachment. Pi used 17 read-only repository calls to trace slot selection, RAM prompt-cache reuse and shifted KV reuse. It reached **243,408 input tokens** in **69.4 seconds**. It answered **9/9 factual questions** and cited a supporting source location for **4/5 checked implementation details**.

Pi correctly reported the 0.25 RAM-cache retention threshold. Its citation pointed to line 1835, a blank line 13 lines above the condition. The scorer accepts a citation within 12 lines of the supporting code. [Threshold in the pinned source](https://github.com/ggml-org/llama.cpp/blob/6050b467c07a95c7b87debd4ddac2f8ba8d9b807/tools/server/server-task.cpp#L1848)

With the server running, repeat that exercise with `.venv/bin/python tuning/pi_explore.py --label local-llama-exploration`. The complete answer, citations, timings and score stay in the named log directory.

### Identical Pi tool histories

The replay sends eight recorded requests from the 42-file session, spanning **239,225–244,368 input tokens**, in the same order to each engine. Each gets a 128-token output allowance and greedy sampling. The next request always uses the recorded history, so different generated replies cannot change its input. The first turn starts cold. The other seven may reuse a prefix or restore a checkpoint.

| Configuration | Cold turn | Median warm turn | All eight turns | Output tokens |
|---|---|---|---|---|
| Tuned Q8, no drafting | 45.75 s | 2.45 s | 62.18 s | 822 |
| Tuned Q8, eight-token history drafts | 44.40 s | 1.88 s | 55.63 s | 796 |
| Mixed cache, compact drafter | 45.21 s | 1.30 s | 56.63 s | 728 |
| Mixed cache, larger drafter | 48.92 s | 1.75 s | 60.82 s | 768 |
| Full Q8, shared projections and compact drafter | 53.17 s | 2.05 s | 66.67 s | 857 |
| Mixed cache, shared projections and compact drafter | 45.64 s | 1.35 s | 57.14 s | 728 |

A second replay used a fixed seed and temperature 1.0 on the mixed-cache engine. Batching GPU verification reproduced all eight response digests, including reasoning and tool arguments, and all 857 output tokens. Median warm time moved from 2.172 to 2.127 s, but total time moved from 58.41 to 58.96 s. The batch sampler remains an experimental switch.

On a separate test of nine short source-review turns at 241K–245K, median request-to-first-content latency fell from **536 ms to 329 ms**. The final path returned exactly the requested ID on 9/9 turns. Two older branch points also reproduced their previous replies exactly, reusing 243,731/243,732 and 243,332/243,333 tokens.

## Speed with 259,014 real tokens in the cache

The speed fixture is a seeded inventory that the engine tokenizes and reads in full. Each cold request buries three random records at 3%, 49% and 94% of the input. The 259,014-token prompt leaves 3,130 positions for the reply and follow-up. Each warm request reuses the accepted history and asks the model to write code using those records. Every displayed run retrieved all three in order on both requests. Prefill and decode are engine timings. Warm code can differ between profiles, so the output length is shown.

| Configuration | Cold prefill | Input tok/s | Warm code tok/s | Output tokens |
|---|---|---|---|---|
| Earlier XL, Q8 | 79.54 s | 3,256 | 69.3 | 751 |
| Tuned XL, Q8 | 46.73 s | 5,543 | 68.1 | 768 |
| Q8 with five-token history drafts | 47.69 s | 5,431 | 76.6 | 744 |
| Q8 with eight-token history drafts | 47.25 s | 5,481 | 80.2 | 727 |
| Mixed cache, compact five-token DSpark | 46.40 s | 5,582 | 105.3 | 625 |
| Full Q8, packed projections, 1,024-row batches | 53.86 s | 4,809 | 109.7 | 691 |
| Full Q8, packed projections, 1,536-row batches | 52.56 s | 4,928 | 25.4 | 768 |
| Full Q8, packed projections, 2,048-row batches | 50.61 s | 5,118 | 21.9 | 735 |
| Mixed cache, seven-token DSpark | 46.39 s | 5,583 | 98.5 | 661 |
| Mixed cache, three-token DSpark | 46.80 s | 5,534 | 95.4 | 717 |
| Mixed cache, retained drafter block | 46.98 s | 5,513 | 110.4 | 625 |
| Mixed cache, shared projections | 46.57 s | 5,561 | 107.9 | 625 |
| Restored dense weights, Q4 and history drafts | 47.91 s | 5,406 | 86.5 | 768 |
| Original weights with offloaded experts | 85.86 s | 3,016 | 35.9 | 768 |
| Live profile | 47.14 s | 5,495 | 79.9 | 727 |

**Cache precision.** Q8 stores global keys and values at eight bits. The mixed cache keeps eight-bit keys and uses rotated four-bit values. These profiles retain FP16 for the sliding-window layers. XL is the publisher’s 17.61 GB NVFP4-XL GGUF. History drafting proposes tokens seen in the conversation. DSpark uses a small proposal model. The target verifies the proposals. Short unpredictable answers may slow down with drafting. The 15-token lookup in the mixed-cache five-token run generated at 28.0 tokens/s.

## Quality at the end of 262,144 tokens

The reference uses Xylolabs’ 22.92 GB NVFP4 GGUF and FP16 cache, with weights spilling to host memory as needed. The model’s published configuration specifies native NVFP4 quantization. The first test scores the actual next token at each of the final 2,048 positions of pinned C++/CUDA source, feeding the known source token back after each prediction. The second scores 4,096 held-out tokens sampled from eight documentation, Python and C++ test files at positions 258,048–262,143. Lower perplexity means the model assigns higher probability to the actual continuation. Agreement is the percentage of positions with the reference’s most likely next token.

| Weights and cache | Source PPL | Agreement | Review PPL | Agreement |
|---|---|---|---|---|
| Original GGUF, FP16 | 1.1738 | 100.00% | 3.2670 | 100.00% |
| XL, FP16 | 1.1736 | 99.07% | — | — |
| XL, mixed cache | 1.1747 | 98.97% | 3.2834 | 96.80% |
| XL, Q8 | 1.1799 | 98.78% | 3.2761 | 97.31% |
| XL, rotated Q4 | 1.1724 | 98.63% | 3.2825 | 96.48% |
| Higher-precision experts, rotated Q4 | 1.1726 | 98.63% | — | — |
| Restored dense weights, rotated Q4 | 1.1718 | 98.63% | 3.3005 | 96.19% |

The agreement percentages apply to these two source passages. In a separate sampling check, moving speculative verification onto the GPU reproduced the former verifier’s full greedy reply and two seeded sampled replies, including all draft counts.

## Where the speed came from

- **Long-history attention.** A CUDA trace at position 259,072 attributed 40.8% of GPU kernel time to eight global Q8 attention scans. The tuned kernel uses Ada tensor cores for distant tokens and preserves the learned relative bias near the query, the attention sink and the softmax normalization. Small tool requests use padded query tiles and parallel splits over the long history. [SageAttention](https://github.com/thu-ml/SageAttention) · [Kiln](https://github.com/ericflo/kiln)
- **Routed experts.** Compact matrix scheduling and 64-column tiles cut a 32,768-token kernel test from 6.58 to 5.91 seconds with bit-identical final logits. Fusing controller normalization and projection preparation brought it to 5.70 seconds. The grouped FP16 expert alternative took 9.43 seconds.
- **Memory residency.** Sixteen layers now have the option to share 306 MiB of projection storage. Packed and duplicated weights produced bit-identical values for all 200,058 final logits and the same 32 generated IDs in the 32K test. At 259K, the full-Q8 compact-drafter coding benchmark rose from 23.3 to 109.7 tokens/s with identical output and draft counts.
- **Tool turns and drafts.** Packed token transport, compact checkpoints and device-side sampling reduced tool latency. The DSpark experiments vary window, confidence threshold, number of proposals, weight format and which graphs stay allocated between steps. Runtime gains depend on accepted proposals and free VRAM.

**Native engine comparison.** NInfer’s three-token DSpark failed to allocate at 262K with the four-bit key cache. Its smaller `rk2v4-e8` cache fit and retrieved all three cold records, but needed 1,061.45 s for 259,012 new tokens (244 tokens/s). The warm request reused 259,012 tokens and generated 768 at 35.0 tokens/s. It reached the limit before returning a visible code answer. The earlier native no-draft run read 259,012 tokens at 1,297 tokens/s.

**Stock llama.cpp comparison.** The official b12777 CUDA 12.8 Linux release loaded the same XL weights with one 262,144-token slot, Q8 keys, Q4 values, flash attention and automatic placement. It reported 2,058 cold tokens in 58.73 s (35.0 tokens/s). This trial was stopped early. The optimized Xolotl comparison on this page measures the entire 259K prompt. [Official binary release](https://github.com/ggml-org/llama.cpp/releases/tag/b12777)

Forcing every layer onto the GPU with a 512-row microbatch reached the context allocator. The stock engine requested a further 25,557 MiB of compute scratch and CUDA returned out of memory.

Reducing the stock microbatch to 32 made all-GPU placement fit. It reached 47,114 processed prompt tokens after 100.01 seconds wall time (471 tokens/s). The trial stopped at its declared 1,200-tokens/s cutoff.

## Other context windows

| Profile | Window | Fresh input | Earlier input tok/s | Tuned input tok/s |
|---|---|---|---|---|
| 128K measurement | 131K-class | 131,097 | 4,456 | 6,275 |
| `PROFILE=long` | 524,288 | 521,030 | 2,420 | 4,401 |
| `PROFILE=max` | 1,048,576 | 1,046,016 | 1,305 | 2,354 |

The published model configuration declares a maximum length of 1,048,576. At that length the cold read took 444.30 seconds. The next request reused 1,046,030 tokens and generated 680 tokens at 30.1 tokens/s, up from 23.1. At 512K, a separate Pi session with 217 repository files attached completed the real repair in 178.1 seconds and reached 475,286 input tokens. All three buried records passed at each tested depth.

## Reproduce the measurements

The optimized Xolotl server also passed 28 upstream prompt-encoding, request-accounting, draft configuration and tool-result tests.

The machine runs Ubuntu under WSL2 on a Ryzen 7 5800X3D with 23 GiB of Linux RAM, a stock 450 W RTX 4090, PCIe 4.0 ×16 and CUDA 13.3. Pi was version 1.6.1. The Windows desktop shares the GPU. During the sustained sweep NVIDIA reported its software thermal limiter active at 85 °C and 2,445 MHz. Memory pressure, clock speed, the source text and generated length can all affect a repeat.

From the installation directory, `./setup.sh both` rebuilds the pinned backends and verifies model hashes. Set `PRECISION_WEIGHTS=1` to additionally download the original GGUF and derive the two higher-precision alternatives. With both backends and the experimental checkpoints installed, this machine uses about 93 GiB for model files. With the normal server stopped, the following commands run the measured workloads on the default profile.

```sh
.venv/bin/python trial.py local-speed 259000 --seed 20 --output 768 --continue-code
.venv/bin/python trial.py local-pi 214000 --pi --ingest recall
.venv/bin/python trial.py local-replay 200000 --pi-replay
.venv/bin/python trial.py local-tools 241024 --tool-turns
.venv/bin/python tuning/quality262.py k8v4-sage --corpus review
```

Each run writes its outputs under the local `logs/` directory. The speed harness records answers, cache hits, output lengths and timings in `results.jsonl`, along with a separate `<label>.config.json`. Pi writes scores to `pi-results.jsonl` and keeps the session, edited checkout and tests in its fixture directory. The quality runs save distributions and reference arrays under `quality-262/` and `quality-review/`. For an eight-turn replay on a new checkout, run the Pi recall command above first to capture a local session.

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Quantized weights](https://huggingface.co/Xylolabs/Inkling-2-Mini-GGUF) · [Xolotl](https://github.com/Indras-Mirror/Xolotl) · [NInfer](https://github.com/tensorninja/ninfer-4090) · [Strix Halo project](https://github.com/ericflo/inkling-2-mini-loom)
