# Inkling 2 Mini on one RTX 4090

Run Inkling 2 Mini with a **262,144-token context on a single 24 GB RTX 4090**. This repo includes a local OpenAI-compatible server launcher, CUDA patches for the Ada GPU, and the benchmarks used to test how well Pi can work across a large checkout.

| Workload | Measured result |
| --- | --- |
| Read a 4K screenshot with a near-full context | **261,320 input tokens**, correct image label, **23,974 MiB** peak sampled board usage. |
| Follow up on a screenshot in a 259K-token session | **0.33 s** to first token, with **259,360 tokens** reused. |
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

The server listens at `http://127.0.0.1:18422/v1`. Run `./run.sh --help` for other profiles, including the 524,288- and 1,048,576-token configurations.

## Connect stock Pi

The default server launch registers the active model in Pi’s `~/.pi/agent/models.json`. In any checkout, run `pi` and select **inkling-4090/inkling-2-mini** with `/model`. You can also select it on the command line.

```sh
pi --model inkling-4090/inkling-2-mini
```

Use `/thinking` for off, minimal, low, medium, high, xhigh or max. Inkling gives xhigh and max the same effort (0.99). The default profile accepts text and images. For example, run the following in a checkout containing a screenshot.

```sh
pi --model inkling-4090/inkling-2-mini @screenshot.png "What does the error dialog say?"
```

For an existing installation, rerun `./setup.sh` once to install the hash-verified F16 image projector and update the engine. Restart `./run.sh` and reopen Pi’s model selector. The GPU encodes new images on demand. `VISION=cpu ./run.sh` selects CPU encoding and `VISION=off ./run.sh` serves text only.

The default worker generates one response at a time. Set the proxy to **one active upstream request** if the proxy owns the queue. A limit of four admits three waiters while one request runs. To bound the server queue itself, `./run.sh --max-queue 3` allows one active and three waiting.

For **four active requests**, install the included NInfer backend with `./setup.sh native`, stop the running server and start `PROFILE=batched ./run.sh`. Set the proxy limit to **4** for this profile. NInfer shares one 262,144-token KV pool across the four lanes and borrows part of it to encode images. The profile uses rotated four-bit KV and a 256-token prefill chunk. Bare `./run.sh` uses Q8 global KV and a 2,048-token chunk for a single long Pi session.

Inspect the active configuration with `curl -s http://127.0.0.1:18422/v1/models/inkling-2-mini`. The model card lists `supported_reasoning_efforts`, `context_window` and `max_output_tokens`. Input and output share the context. Xolotl also reserves eight tokens, so a prompt of 200,000 tokens in a 262,144-token window leaves 62,136 tokens for the reply.

On the default loopback address, switching server profiles refreshes the Pi entry. Reopen `/model` in an existing Pi session to reload it. For another port, start the server with `INKLING_REGISTER_PI=1 PORT=18500 ./run.sh`. Set `INKLING_REGISTER_PI=0` to skip registration.

For Pi on another machine, `python3 pi_config.py --print` prints the stock provider definition for the running server. Copy the `inkling-4090` entry into the client’s `models.json` under `providers` and set `baseUrl` to the address the client uses. Refresh that entry if you change the server’s context. Custom OpenAI-compatible providers in Pi 1.6.1 read these settings from `models.json`. [Pi model configuration](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/models.md#configure-a-compatible-endpoint)
