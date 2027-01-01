"""Pre-fetch Cactus Needle 3 runtime and model weights during container build."""

from __future__ import annotations

import os
import shutil

os.environ.setdefault("CACTUS_TELEMETRY", "0")


def main() -> None:
    from cactus.agent import fetch

    variant = os.environ.get("MODEL_VARIANT", "base").strip() or "base"
    repo = os.environ.get("MODEL_REPO", "Cactus-Compute/needle3").strip() or "Cactus-Compute/needle3"
    file_name = os.environ.get("MODEL_FILE", "needle3.cact").strip() or "needle3.cact"
    models_dir = os.environ.get("MODELS_DIR", "/home/needle/models")

    os.makedirs(models_dir, exist_ok=True)
    lib_path = fetch.fetch_library(dest_dir=fetch.cache_dir(3), generation=3)
    print(f"Prefetched Needle 3 library: {lib_path}")

    if variant == "base" and repo == "Cactus-Compute/needle3":
        weights_path = fetch.fetch_weights(generation=3)
        print(f"Prefetched base weights: {weights_path}")
    else:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=repo, filename=file_name, repo_type="model")
        dest = os.path.join(models_dir, f"{variant}.cact")
        shutil.copyfile(cached, dest)
        print(f"Prefetched variant weights ({variant}): {dest}")


if __name__ == "__main__":
    main()
