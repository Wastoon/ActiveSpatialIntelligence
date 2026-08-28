import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[1]


def download_models(download_dir=None):
    download_dir = Path(download_dir or REPO_ROOT / "weights").expanduser().resolve()
    download_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. 下载 SigLIP 模型权重
    print("Downloading SigLIP model...")
    siglip_dir = download_dir / "siglip-base-patch16-224"
    snapshot_download(
        repo_id="google/siglip-base-patch16-224",
        local_dir=str(siglip_dir),
        ignore_patterns=["*.msgpack", "*.h5", "coreml/*"]
    )
    print(f"SigLIP model downloaded to {siglip_dir}")
    
    # 2. 下载 GPT-2 (用作 Generative Spatial Brain 的底座示例)
    print("Downloading GPT-2 model (Brain base)...")
    gpt2_dir = download_dir / "gpt2"
    snapshot_download(
        repo_id="gpt2",
        local_dir=str(gpt2_dir),
        allow_patterns=["config.json", "pytorch_model.bin", "tokenizer.json", "vocab.json", "merges.txt", "tokenizer_config.json", "generation_config.json", "README.md"]
    )
    print(f"GPT-2 model downloaded to {gpt2_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default=str(REPO_ROOT / "weights"), help="Download directory")
    args = parser.parse_args()
    
    download_models(args.dir)
