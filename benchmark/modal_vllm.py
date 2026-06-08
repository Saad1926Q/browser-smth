import modal

vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.21.0")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",  # faster model transfers
            "VLLM_LOG_STATS_INTERVAL": "1",  # more frequent metrics logging
            "OMP_NUM_THREADS": "1",  # avoid CPU contention during image preprocessing
        }
    )
)


MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"

FAST_BOOT = False

hf_cache_vol = modal.Volume.from_name(
    "huggingface-cache", create_if_missing=True
)  # we want to cache weights so we don’t have to download them every time our server starts.

vllm_cache_vol = modal.Volume.from_name(
    "vllm-cache", create_if_missing=True
)  # cache some of vLLM’s JIT compilation artifacts in a Modal Volume.

app = modal.App("example-vllm")

N_GPU = 1
MINUTES = 60  # seconds
VLLM_PORT = 8000


@app.function(
    image=vllm_image,
    gpu=f"L4:{N_GPU}",
    scaledown_window=15 * MINUTES,  # how long should we stay up with no requests
    timeout=10 * MINUTES,  # how long should we wait for container start
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
)
@modal.concurrent(  # how many requests can one replica handle? tune carefully!
    max_inputs=100,
)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    import subprocess

    cmd = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--served-model-name",
        MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--uvicorn-log-level=info",
        "--async-scheduling",
    ]

    # enforce-eager disables both Torch compilation and CUDA graph capture
    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]

    cmd += ["--tensor-parallel-size", str(N_GPU)]

    cmd += ["--limit-mm-per-prompt", "image=1,video=0"]

    cmd += ["--max-model-len", "32768"]

    cmd += ["--gpu-memory-utilization", "0.90"]

    cmd += ["--mm-processor-cache-gb", "0"]

    print(*cmd)
    subprocess.Popen(" ".join(cmd), shell=True)
