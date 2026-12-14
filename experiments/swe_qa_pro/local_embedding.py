# 文件用途：为 SWE-QA-Pro 本地检索实验加载本地 SentenceTransformers Embedding 模型（默认 Qwen3-Embedding-0.6B）。
"""Local embedding model used only by the frozen SWE-QA-Pro local RAG experiments.

The application itself embeds through SiliconFlow (see retrieval_models.py). The model
is loaded on first encode: ``hf download`` checks/fills the cache, then SentenceTransformers
loads the local snapshot; later calls in the same process reuse the instance.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any


class LocalEmbeddingModel:
    """使用本地 SentenceTransformers 模型生成向量。"""

    def __init__(
        self,
        model_name: str,
        cache_dir: str | Path | None = None,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        configured_device = os.getenv("EMBEDDING_DEVICE", "auto") if device is None else device
        self.device = configured_device.strip().lower() or "auto"
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "缺少本地 Embedding 依赖，请先执行：python -m pip install -r requirements.txt"
            ) from exc
        requested_device = self.device
        if requested_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif requested_device == "cpu":
            device = "cpu"
        elif requested_device == "cuda" or (
            requested_device.startswith("cuda:")
            and requested_device.removeprefix("cuda:").isdigit()
        ):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "EMBEDDING_DEVICE 指定了 CUDA，但当前 PyTorch 无法使用 CUDA。"
                )
            device = requested_device
        else:
            raise ValueError("EMBEDDING_DEVICE 只能是 auto、cpu、cuda 或 cuda:N。")
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import snapshot_download

            cli_name = "hf.exe" if os.name == "nt" else "hf"
            cli_path = Path(sys.executable).with_name(cli_name)
            if not cli_path.is_file():
                raise FileNotFoundError(
                    "找不到当前 Python 环境中的 hf CLI，请使用项目虚拟环境安装 requirements.txt。"
                )
            workers = int(os.getenv("HF_DOWNLOAD_WORKERS", "8"))
            if workers < 1:
                raise ValueError("HF_DOWNLOAD_WORKERS 必须是正整数。")
            cache_dir = str(self.cache_dir) if self.cache_dir else None
            command = [
                str(cli_path),
                "download",
                self.model_name,
                "--max-workers",
                str(workers),
            ]
            if cache_dir:
                command.extend(["--cache-dir", cache_dir])
            print("Embedding：通过 hf download 检查/下载缓存……", flush=True)
            subprocess.run(command, check=True, env=os.environ.copy())
            snapshot_path = snapshot_download(
                repo_id=self.model_name,
                cache_dir=cache_dir,
                local_files_only=True,
            )
            print(f"Embedding：从本地快照加载权重（{device}）……", flush=True)
            self._model = SentenceTransformer(
                snapshot_path,
                device=device,
                cache_folder=str(self.cache_dir) if self.cache_dir else None,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"无法加载 Embedding 模型 {self.model_name}。首次运行会从 Hugging Face 下载，"
                f"请检查网络、磁盘空间和模型名称。原因：{exc}"
            ) from exc
        return self._model

    def encode(self, texts: list[str], *, is_query: bool = False, batch_size: int = 32) -> Any:
        if not texts:
            return []
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size 必须是正整数。")
        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("缺少 numpy，请先执行：python -m pip install -r requirements.txt") from exc
        model = self._load()
        kwargs = {
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
            "batch_size": batch_size,
        }
        # 仅使用模型已定义的 query prompt；不吞掉其他编码错误。
        if is_query and "query" in model.prompts:
            kwargs["prompt_name"] = "query"
        vectors = model.encode(texts, **kwargs)
        array = np.asarray(vectors, dtype="float32")
        if array.ndim == 1:
            array = array.reshape(1, -1)
        return array

    def warm_up(self) -> int:
        """加载/下载模型并返回向量维度。"""

        return int(self.encode(["模型下载测试"], is_query=True).shape[1])
