#!/usr/bin/env bash
# Rebuild/re-download either measured backend on this Ubuntu 24.04 / CUDA 13.3 machine.
set -euo pipefail
cd -- "$(dirname "$0")"
root=$PWD
engine=${1:-xolotl}
case "$engine" in native|xolotl|both) ;; *) echo 'Usage: ./setup.sh [native|xolotl|both]' >&2; exit 2;; esac
mkdir -p logs vendor models .tools
[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'cmake==4.4.5' 'ninja==1.13.2' 'huggingface_hub==2.4.0' 'tokenizers==0.23.3'
checkout() {
    local url=$1 dir=$2 rev=$3
    if [[ ! -d $dir/.git ]]; then
        git init -q "$dir"
        git -C "$dir" fetch --depth 1 "$url" "$rev"
        git -C "$dir" checkout --detach FETCH_HEAD
    fi
    [[ $(git -C "$dir" rev-parse HEAD) == "$rev" ]]
}
apply_once() {
    local tree=$1 patch=$2
    # The llama.cpp tarball has no .git directory of its own.
    local GIT_CEILING_DIRECTORIES="$root/vendor"
    export GIT_CEILING_DIRECTORIES
    if ! git -C "$tree" apply --reverse --check "$root/$patch" 2>/dev/null; then
        git -C "$tree" apply "$root/$patch"
    fi
}
# Reuse the installed Pi binary on this workstation. A new checkout can keep Pi private to the launcher.
if ! command -v pi >/dev/null && [[ ! -x .tools/pi/node_modules/.bin/pi ]]; then
    npm install --no-audit --no-fund --prefix "$root/.tools/pi" '@earendil-works/pi-coding-agent@1.6.1'
fi
.venv/bin/hf download thinkingmachines/Inkling-2-Mini tokenizer.json tokenizer_config.json special_tokens_map.json config.json chat_template.jinja --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --local-dir models/official
# The Pi and cache quality benchmarks also read this pinned checkout.
checkout https://github.com/tensorninja/ninfer-4090 vendor/ninfer 1538070e593372b9242c35b8eb4f73f2436d9798
if [[ $engine != xolotl ]]; then
    if [[ ! -x .tools/media/bin/pkg-config ]]; then
        curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/2.10.0 | tar -xj -C .tools bin/micromamba
        MAMBA_ROOT_PREFIX="$root/.tools/mamba" .tools/bin/micromamba create -y -p "$root/.tools/media" -f media-linux-64.lock
    fi
    apply_once vendor/ninfer ninfer-model-metadata.patch
    ./build-native.sh
    .venv/bin/hf download tensorninja2/Inkling-2-Mini-NInfer inkling2_mini.ninfer --revision 8334fc8b0681e3940ffc29f0308a502b2d66f8bd --local-dir models
    echo '32c785c7d7f91a4445103d8ca5612ca124b859df9378c20494e9c1696ed3c92a  models/inkling2_mini.ninfer' | sha256sum -c
fi
if [[ $engine != native ]]; then
    checkout https://github.com/Indras-Mirror/Xolotl vendor/xolotl b23abcdc07e0120b31677c4a67c65f438087ce4d
    if ! git -C vendor/xolotl apply --reverse --check "$root/xolotl-vision.patch" 2>/dev/null; then
        if ! git -C vendor/xolotl apply --reverse --check "$root/xolotl-ada.patch" 2>/dev/null; then
            for patch in k4v4.patch hot-loops.patch nll-tail.patch xolotl-ada.patch; do
                apply_once vendor/xolotl "$patch"
            done
        fi
        apply_once vendor/xolotl xolotl-model-metadata.patch
        apply_once vendor/xolotl xolotl-vision.patch
    fi
    apply_once vendor/xolotl xolotl-image-kv.patch
    kiln_rev=c0898db64747c88b823a6d9ff3998b43348b0f56
    if [[ ! -f vendor/kiln-fa/.inkling-revision || $(<vendor/kiln-fa/.inkling-revision) != "$kiln_rev" ]]; then
        mkdir -p vendor/kiln-fa
        curl -fsSL "https://codeload.github.com/ericflo/kiln/tar.gz/$kiln_rev" |
            tar xz --strip-components=4 -C vendor/kiln-fa "kiln-$kiln_rev/crates/kiln-flash-attn/csrc"
        printf '%s\n' "$kiln_rev" >vendor/kiln-fa/.inkling-revision
    fi
    checkout https://github.com/thu-ml/SageAttention vendor/sageattention d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5
    apply_once vendor/sageattention sage-ada.patch
    if [[ ! -f vendor/llama-pinned/.inkling-patched ]]; then
        mkdir -p vendor/llama-pinned
        curl -fsSL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/6050b467c07a95c7b87debd4ddac2f8ba8d9b807 | tar xz --strip-components=1 -C vendor/llama-pinned
        (cd vendor/llama-pinned && GIT_CEILING_DIRECTORIES="$root/vendor" git apply ../xolotl/tools/xolotl/ggml/xolotl-ggml.patch)
        touch vendor/llama-pinned/.inkling-patched
    fi
    apply_once vendor/llama-pinned ggml-ada.patch
    uv pip install --python .venv/bin/python -r vendor/xolotl/requirements.txt
    .venv/bin/python vendor/xolotl/tools/inkling/export_tokenizer.py models/official models/tokenizer
    ./build-xolotl.sh
    mkdir -p build-serving
    install -m755 build-xolotl/xolotl-inkling build-serving/xolotl-inkling.new
    mv build-serving/xolotl-inkling.new build-serving/xolotl-inkling
    .venv/bin/hf download Xylolabs/Inkling-2-Mini-GGUF Inkling-2-Mini-NVFP4-XL.gguf --revision 703c360b166e0d4718cd72fef4e0852332aef27d --local-dir models
    .venv/bin/hf download unsloth/Inkling-2-Mini-GGUF dspark/dspark-Inkling-2-Mini-BF16.gguf mmproj-F16.gguf --revision 8078d149286eec7193795413b9e0643da6d11fa1 --local-dir models
    sha256sum -c <<'SUMS'
4debd715558327bf914966dfc97d6c6ec43357efd7cf676109601e37909338aa  models/Inkling-2-Mini-NVFP4-XL.gguf
b8985695c949a4e3270666b44b65959a8c3a599c6e599e0e3e5028f8c217f7b2  models/dspark/dspark-Inkling-2-Mini-BF16.gguf
3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f  models/mmproj-F16.gguf
SUMS
    .venv/bin/cmake --build build-xolotl --target mixed_weights
    draft_src=models/dspark/dspark-Inkling-2-Mini-BF16.gguf
    draft_q8=models/dspark/dspark-Inkling-2-Mini-Q8.gguf
    if [[ ! -e $draft_q8 ]]; then
        build-xolotl/mixed_weights draft-q8 "$draft_src" "$draft_src" "$draft_q8"
    fi
    echo '4de386d5b860212c80cfa8a1d34a25d042a28958fda6a103ded5e0d77e7a1320  models/dspark/dspark-Inkling-2-Mini-Q8.gguf' | sha256sum -c
    if [[ ${PRECISION_WEIGHTS:-0} == 1 ]]; then
        .venv/bin/hf download Xylolabs/Inkling-2-Mini-GGUF Inkling-2-Mini-NVFP4.gguf --revision 703c360b166e0d4718cd72fef4e0852332aef27d --local-dir models
        echo '0addc86ab9977b32648608cae58d94df0d53b679278fd1fe86f0d7736e929d7e  models/Inkling-2-Mini-NVFP4.gguf' | sha256sum -c
        for kind in q8-experts restored; do
            output="models/Inkling-2-Mini-$kind.gguf"
            if [[ ! -e $output ]]; then
                build-xolotl/mixed_weights "$kind" models/Inkling-2-Mini-NVFP4-XL.gguf models/Inkling-2-Mini-NVFP4.gguf "$output"
            fi
        done
        sha256sum -c <<'MIXED'
cac02e0100665eb76bd2fe4bd921526e547ba206bef2cccc383da61fcd27b3c7  models/Inkling-2-Mini-q8-experts.gguf
8a14a79c6b0ee8ffa970776fa5af3cd695ec32dae0efb4cf94154cb5890decb3  models/Inkling-2-Mini-restored.gguf
MIXED
    fi
fi
