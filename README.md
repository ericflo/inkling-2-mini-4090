# Inkling 2 Mini on one RTX 4090

Run Inkling 2 Mini with a **262,144-token context on a single 24 GB RTX 4090**. This repo includes a local OpenAI-compatible server launcher, CUDA patches for the Ada GPU, and the benchmarks used to test how well Pi can work across a large checkout.

| Workload | Measured result |
| --- | --- |
| Repair a bug across a 42-file code review | Stock Pi passed **18/18 checks in 234.46 s**. The session peaked at 245,363 input tokens and compacted once. |
| Read a 68-file attachment from a cold cache | Up to **5,584 input tokens/s** on a 247,361-token request. |
| Generate code with a 259K-token history already cached | **121.4 output tokens/s** over a 725-token reply with the optional Q8 neural drafter. |

The independent near-limit exploration was harder. Across 16 stock Pi runs at 258K–262K input tokens, none returned all nine answers with all five required citation groups. The [benchmark report](PROGRESS.md) gives the workload definitions, quality comparisons and reproduction commands.

## Run it

Tested on Ubuntu 24.04 under WSL2 with CUDA 13.3. Setup uses Git, curl, uv, the CUDA toolkit and a C++ compiler. For Pi, install Node.js 22.19 or newer with npm. Setup downloads the pinned weights and tokenizer, verifies the model hashes and builds the patched Xolotl backend.

```sh
git clone https://github.com/ericflo/inkling-2-mini-4090.git
cd inkling-2-mini-4090
./setup.sh
./run.sh
```

The server listens at `http://127.0.0.1:18422/v1` and serves model ID `inkling-2-mini`. To use Pi, open a second terminal in the checkout you want it to work on and run `/path/to/inkling-2-mini-4090/pi.sh`. Run `./run.sh --help` for the other profiles, including the 524,288- and 1,048,576-token configurations.
