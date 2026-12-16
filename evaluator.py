import base64
import hashlib
import importlib.metadata
import json
import math
import os
import zlib
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Union
import subprocess
import sys
from datetime import datetime
from packaging import version
import gc

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from helpers import TokenizerBytesConverter


@dataclass
class EvaluationConfig:
    model_name_or_path: str
    tokenizer_name: str
    model_type: str
    data: list

    model_args: Dict[Any, Any] = field(default_factory=dict)  # other arguments that can be passed to the Hugging Face AutoModelForCausalLM
    tokenizer_args: Dict[Any, Any] = field(default_factory=dict)  # other arguments that can be passed to the Hugging Face AutoTokenizer

    requirements: list = field(default_factory=list)  # list of packages, will be installed automatically

    bos_mode: str = (
        "add_default_bos"  # how to handle the bos token, only work for hf models, use bos_mode_finder.py to find the best bos mode unless you know what you are doing
    )
    log_path: str = "./logs/"  # path to save the evaluation results
    cache: str = None  # cache directory for the models
    enable_chunking: bool = True  # whether to enable chunking
    chunk_size: int = 4000  # input tokens will be split into chunks of this size
    batch_size: int = 1  # batch size for inference, batch size > 1 is buggy and not supported yet
    track_byte_wise_data: bool = False  # whether to track legacy position-averaged byte-wise data
    track_single_sample_byte_wise_data: bool = False  # whether to track legacy verbose per-sample byte losses + top5 predictions
    track_single_sample_compression_rate: bool = True  # whether to record one compression rate for each sample
    track_compact_byte_bpb: bool = True  # whether to store compact per-sample per-byte bpb (float16+zlib+base64 + byte_offsets) in the log JSON
    compact_byte_bpb_dtype: str = "float16"  # "float16" (~35MB/15 cats, 1e-6 pp err) or "float32" (~55MB/15 cats)
    style_control_mask: Optional[Union[str, Dict[str, str]]] = None  # optional path to mask .npy/.npz or {category_or_dataset: mask_path}

    def __post_init__(self):

        assert self.batch_size == 1, "Batch size > 1 is buggy and not supported yet"
        assert self.chunk_size > 2, "Chunk size must be greater than 2"
        if self.track_byte_wise_data:
            assert not self.enable_chunking, "Chunking must be disabled to track byte-wise data"
        if self.track_single_sample_byte_wise_data:
            assert not self.enable_chunking, "Chunking must be disabled to track single sample byte-wise data"
            assert self.track_byte_wise_data, "track_byte_wise_data must be enabled to track single sample byte-wise data"
        if self.style_control_mask is not None:
            assert self.track_compact_byte_bpb, "track_compact_byte_bpb must be enabled when style_control_mask is set"
        assert self.compact_byte_bpb_dtype in ["float16", "float32"], "compact_byte_bpb_dtype must be 'float16' or 'float32'"

        assert self.bos_mode in [
            "add_default_bos",
            "add_default_eos",
            "add_newline_token",
            "replace_with_bos",
            "replace_with_eos",
            "replace_with_newline_token",
        ], "Invalid bos mode"

        default_model_args = {"device_map": "auto", "trust_remote_code": True}
        self.model_args = {**default_model_args, **self.model_args}

        default_tokenizer_args = {"trust_remote_code": True}
        self.tokenizer_args = {**default_tokenizer_args, **self.tokenizer_args}

        if not os.path.exists(self.model_name_or_path):
            self.original_model_name_or_path = self.model_name_or_path
            if ".pth" in self.model_name_or_path and "rwkv" in self.model_name_or_path.lower() and self.cache:
                self.model_name_or_path = os.path.join(self.cache, self.model_name_or_path.split("/")[-1])

        if not self.enable_chunking:
            self.chunk_size = int(1e30)


class Evaluator:
    def __init__(self):
        pass

    @staticmethod
    def load_list_from_json(file_path):
        if file_path.endswith(".jsonl"):
            with open(file_path, "r", encoding="utf-8") as file:
                data = [line for line in file]
            return [json.loads(line)["content"] for line in data]
        else:
            with open(file_path, "r", encoding="utf-8") as file:
                return json.load(file)

    @staticmethod
    def default_serializer(obj):
        if hasattr(obj, "isoformat"):
            return obj.isoformat()
        elif hasattr(obj, "tolist"):
            return obj.tolist()
        elif hasattr(obj, "__dict__"):
            return obj.__dict__
        else:
            return str(obj)

    @staticmethod
    def install_requirements(requirements: list):
        """
        Installs or upgrades packages and reloads them if already imported.

        :param requirements: List of packages with potential version specifiers.
        """
        for requirement in requirements:
            package_info = (
                requirement.split("==")
                if "==" in requirement
                else (requirement.split(">=") if ">=" in requirement else (requirement.split("<=") if "<=" in requirement else [requirement]))
            )
            package_name = package_info[0]
            required_version_spec = requirement[len(package_name) :]

            try:
                # Check if the package is already installed
                dist = importlib.metadata.distribution(package_name)
                installed_version = version.parse(dist.version)
                needs_reload = False

                if required_version_spec:
                    # Extract the operator and the version from requirement
                    operator = required_version_spec[:2] if required_version_spec[1] in ["=", ">"] else required_version_spec[0]
                    required_version = version.parse(required_version_spec.lstrip(operator))

                    # Version comparison based on the operator
                    if (
                        (operator == "==" and installed_version == required_version)
                        or (operator == ">=" and installed_version >= required_version)
                        or (operator == "<=" and installed_version <= required_version)
                    ):
                        print(f"Package {package_name} already installed and meets the requirement {requirement}.")
                    else:
                        needs_reload = True
                        print(f"Package {package_name} version {installed_version} does not meet the requirement {requirement}, upgrading...")
                        subprocess.check_call([sys.executable, "-m", "pip", "install", f"{package_name}{required_version_spec}"])
                else:
                    print(f"Package {package_name} is already installed.")

                if needs_reload:
                    # Reload the package if it was already imported
                    if package_name in sys.modules:
                        importlib.reload(sys.modules[package_name])
                        print(f"Reloaded {package_name}")
            except importlib.metadata.PackageNotFoundError:
                # Package is not installed, install it with the specified version
                print(f"Package {package_name} is not installed, installing {requirement}...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", requirement])
            except subprocess.CalledProcessError as e:
                raise RuntimeError(f"Error installing or upgrading package {package_name}: {e}")

    @staticmethod
    def print_model_parameters_in_billions(model):
        total_params = sum(p.numel() for p in model.parameters())

        total_params_billion = total_params / 1e9

        print(f"Model parameters: {total_params_billion:.3f} billion")

    @staticmethod
    def print_rwkv7_parameters_in_billions(rwkv_model):
        total_params = 0
        for param in rwkv_model.z.values():
            total_params += param.numel()
        print(f"Model parameters: {total_params / 1e9:.3f} billion")

    @staticmethod
    def print_rwkv_parameters_in_billions(rwkv_model):
        total_params = 0
        for param in rwkv_model.w.values():
            total_params += param.numel()
        print(f"Model parameters: {total_params / 1e9:.3f} billion")

    def load_hf_model(self, config: EvaluationConfig):
        from transformers import AutoTokenizer, AutoModelForCausalLM

        hf_tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, cache_dir=config.cache, **config.tokenizer_args)
        # if config.track_byte_wise_data:
        #     hf_tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, cache_dir=config.cache, **config.tokenizer_args, use_fast=False)
        # else:
        #     hf_tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name, cache_dir=config.cache, **config.tokenizer_args)
        hf_model = AutoModelForCausalLM.from_pretrained(config.model_name_or_path, cache_dir=config.cache, **config.model_args).eval()

        self.print_model_parameters_in_billions(hf_model)

        return hf_model, hf_tokenizer

    def load_rwkv(self, config: EvaluationConfig):
        os.environ["RWKV_JIT_ON"] = "1"
        os.environ["RWKV_CUDA_ON"] = "1"
        os.environ["RWKV_V7_ON"] = "0"

        from rwkv.model import RWKV
        from rwkv.utils import PIPELINE

        if config.model_args.get("strategy") is not None:
            rwkv_model = RWKV(model=config.model_name_or_path, strategy=config.model_args.get("strategy"))
        else:
            rwkv_model = RWKV(model=config.model_name_or_path, strategy="cuda fp16")
        rwkv_pipeline = PIPELINE(rwkv_model, config.tokenizer_name)
        rwkv_tokenizer = rwkv_pipeline.tokenizer

        self.print_rwkv_parameters_in_billions(rwkv_model)

        return rwkv_model, rwkv_tokenizer

    def load_rwkv7(self, config: EvaluationConfig):
        os.environ["RWKV_JIT_ON"] = "1"
        os.environ["RWKV_CUDA_ON"] = "1"
        os.environ["RWKV_V7_ON"] = "1"

        from rwkv.model import RWKV
        from rwkv.utils import PIPELINE

        if config.model_args.get("strategy") is not None:
            rwkv_model = RWKV(model=config.model_name_or_path.replace(".pth", ""), strategy=config.model_args.get("strategy"))
        else:
            rwkv_model = RWKV(model=config.model_name_or_path.replace(".pth", ""), strategy="cuda fp16")
        rwkv_pipeline = PIPELINE(rwkv_model, config.tokenizer_name)
        rwkv_tokenizer = rwkv_pipeline.tokenizer

        self.print_rwkv7_parameters_in_billions(rwkv_model)

        return rwkv_model, rwkv_tokenizer

    def load_rwkv7a(self, config: EvaluationConfig):
        os.environ["RWKV_JIT_ON"] = "1"
        os.environ["RWKV_CUDA_ON"] = "1"
        os.environ["RWKV_V7_ON"] = "1"
        os.environ["RWKV_DE_VERSION"] = "1"

        from rwkv.model import RWKV
        from rwkv.utils import PIPELINE

        if config.model_args.get("strategy") is not None:
            rwkv_model = RWKV(model=config.model_name_or_path.replace(".pth", ""), strategy=config.model_args.get("strategy"))
        else:
            rwkv_model = RWKV(model=config.model_name_or_path.replace(".pth", ""), strategy="cuda fp16")
        rwkv_pipeline = PIPELINE(rwkv_model, config.tokenizer_name)
        rwkv_tokenizer = rwkv_pipeline.tokenizer

        self.print_rwkv7_parameters_in_billions(rwkv_model)

        return rwkv_model, rwkv_tokenizer

    def load_mamba(self, config: EvaluationConfig):
        # state-spaces/mamba-2.8b-slimpj
        # pip install mamba-ssm
        # pip install causal-conv1d>=1.2.0
        from transformers import AutoTokenizer
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)
        model = MambaLMHeadModel.from_pretrained(config.model_name_or_path, device="cuda", dtype=torch.float16)
        model.device = torch.device("cuda")

        self.print_model_parameters_in_billions(model)

        return model, tokenizer

    def load_mistral(self, config: EvaluationConfig):
        from transformers import Mistral3ForConditionalGeneration, MistralCommonBackend

        model = Mistral3ForConditionalGeneration.from_pretrained(config.model_name_or_path, cache_dir=config.cache, **config.model_args).eval()
        tokenizer = MistralCommonBackend.from_pretrained(config.tokenizer_name, cache_dir=config.cache, **config.tokenizer_args)

        self.print_model_parameters_in_billions(model)

        return model, tokenizer

    def load_modelscope(self, config: EvaluationConfig):
        from transformers import AutoTokenizer, AutoModelForCausalLM

        # Import ModelScope's snapshot_download to download models from ModelScope
        try:
            from modelscope.hub.snapshot_download import snapshot_download

            # Download model from ModelScope if not already cached
            if not os.path.isdir(config.model_name_or_path):
                model_path = snapshot_download(config.model_name_or_path, cache_dir=config.cache)
            else:
                model_path = config.model_name_or_path
        except ImportError:
            raise ImportError("ModelScope is not installed. Please install it with: pip install modelscope")
        except Exception as e:
            print(f"Warning: Failed to download from ModelScope, falling back to direct path: {e}")
            model_path = config.model_name_or_path

        # Load tokenizer and model using the ModelScope downloaded path
        tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=config.cache, **config.tokenizer_args)
        model = AutoModelForCausalLM.from_pretrained(model_path, cache_dir=config.cache, **config.model_args).eval()

        self.print_model_parameters_in_billions(model)

        return model, tokenizer

    @staticmethod
    def calculate_log_sum(logits, target_token_ids, reduction="none"):
        # return F.cross_entropy(logits[:-1].float(), target_token_ids[1:], reduction=reduction)
        return F.cross_entropy(logits[:-1].to(torch.bfloat16), target_token_ids[1:], reduction=reduction)

    @staticmethod
    def _extract_topk_predictions(logit, target_ids, k=10):
        """
        Extract top-k predictions from logits.

        Args:
            logit: [seq_length, vocab_size] logit tensor
            target_ids: [seq_length] actual target token IDs
            k: number of top predictions to extract (default: 10)

        Returns:
            list: [[actual_id, rank, [[id1, prob1], [id2, prob2], ...]], ...]
        """
        probs = F.softmax(logit, dim=-1)
        top_probs, top_ids = torch.topk(probs, k, dim=-1)

        results = []
        for pos in range(logit.shape[0]):
            target_id = target_ids[pos].item()
            actual_prob = probs[pos, target_id].item()
            rank = (probs[pos] > actual_prob).sum().item() + 1

            topk_list = [[top_ids[pos, i].item(), round(top_probs[pos, i].item(), 6)] for i in range(k)]
            results.append([target_id, rank, topk_list])

        return results

    @staticmethod
    def count_rwkv_parameters_in_billions(rwkv_model):
        total_params = 0
        if hasattr(rwkv_model, "z"):
            for param in rwkv_model.z.values():
                total_params += param.numel()
        if hasattr(rwkv_model, "w"):
            for param in rwkv_model.w.values():
                total_params += param.numel()
        return total_params / 1e9

    @staticmethod
    def count_model_parameters_in_billions(model):
        total_params = sum(p.numel() for p in model.parameters())

        total_params_billion = total_params / 1e9

        return total_params_billion

    @staticmethod
    def get_string_byte_size(input_string):
        # Encode the string into bytes using UTF-8 encoding
        byte_array = input_string.encode("utf-8")
        # Calculate the length of the byte array
        byte_size = len(byte_array)
        return byte_size

    @classmethod
    def _build_single_sample_compression_rates(cls, texts, neg_log_prob_sums):
        if len(texts) != len(neg_log_prob_sums):
            raise ValueError("The number of texts and negative log probability sums must match")

        factor = (1.0 / math.log(2.0)) * 0.125 * 100.0
        records = []
        for sample_index, (sample, neg_log_prob_sum) in enumerate(zip(texts, neg_log_prob_sums)):
            byte_count = cls.get_string_byte_size(sample)
            if byte_count == 0:
                raise ValueError(f"Sample {sample_index} is empty; compression rate is undefined")

            records.append(
                {
                    "sample_index": sample_index,
                    "byte_count": byte_count,
                    "neg_log_prob_sum": neg_log_prob_sum,
                    "compression_rate": neg_log_prob_sum / byte_count * factor,
                }
            )

        return records

    @staticmethod
    def encode_compact_byte_bpb(byte_bpb: np.ndarray, dtype: str = "float16") -> str:
        """Encode 1D byte_bpb array as base64(zlib(float16/float32 bytes)) for single-JSON storage."""
        np_dtype = np.float16 if dtype == "float16" else np.float32
        raw = np.ascontiguousarray(byte_bpb, dtype=np_dtype).tobytes()
        return base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")

    @staticmethod
    def decode_compact_byte_bpb(b64_str: str, dtype: str = "float16") -> np.ndarray:
        """Decode base64(zlib(float16/float32 bytes)) back into a 1D numpy float32 array."""
        np_dtype = np.float16 if dtype == "float16" else np.float32
        raw = zlib.decompress(base64.b64decode(b64_str.encode("ascii")))
        return np.frombuffer(raw, dtype=np_dtype).astype(np.float32)

    @classmethod
    def load_log_byte_bpb(cls, json_path: str):
        """Load (byte_bpb, offsets, log_dict) from a single-file evaluator JSON log."""
        with open(json_path, "r", encoding="utf-8") as fh:
            log = json.load(fh)
        dtype = log.get("byte_bpb_dtype", "float16")
        key = "byte_bpb_f16_zlib_b64" if "byte_bpb_f16_zlib_b64" in log else "byte_bpb_zlib_b64"
        byte_bpb = cls.decode_compact_byte_bpb(log[key], dtype=dtype)
        offsets = np.asarray(log["byte_offsets"], dtype=np.int64)
        return byte_bpb, offsets, log

    @staticmethod
    def _compute_texts_sha256(texts) -> str:
        h = hashlib.sha256()
        for t in texts:
            h.update(t.encode("utf-8"))
        return h.hexdigest()

    @staticmethod
    def _smear_token_bpb_by_lengths(tok_bpb: np.ndarray, lengths: list, expected_len: int) -> np.ndarray:
        """Smear per-token bits onto UTF-8 bytes given per-token byte counts, handling 0-byte tokens."""
        out = np.zeros(expected_len, dtype=np.float32)
        cursor = 0
        pending = 0.0
        for val, n_b in zip(tok_bpb, lengths):
            v = float(val) + pending
            pending = 0.0
            if n_b <= 0:
                pending = v
                continue
            out[cursor : cursor + n_b] = v / n_b
            cursor += n_b
        if pending != 0.0 and cursor > 0:
            out[cursor - 1] += pending
        if cursor != expected_len:
            raise ValueError(f"Byte smearing cursor mismatch: {cursor} vs {expected_len}")
        return out

    @classmethod
    def _align_token_losses_to_bytes(
        cls,
        sample: str,
        token_losses_nats: np.ndarray,
        tokenizer=None,
        token2bytes_convert_func=None,
        token_ids=None,
        is_rwkv: bool = False,
    ):
        """Map per-token NLL (nats) onto exact UTF-8 bytes (bits/byte) with 3-tier fallback.

        Tier 1: Exact token->bytes mapping (RWKV decodeBytes or TokenizerBytesConverter).
        Tier 2: Fast tokenizer return_offsets_mapping=True (handles NFKC / dummy prefix / <unk>).
        Tier 3: Proportional smear fallback (always conserves total bits).
        """
        raw_bytes = sample.encode("utf-8")
        expected_len = len(raw_bytes)
        tok_bpb = np.asarray(token_losses_nats, dtype=np.float64) / math.log(2.0)

        # Tier 1a: RWKV native byte tokenizer
        if is_rwkv and token_ids is not None and hasattr(tokenizer, "decodeBytes"):
            try:
                tok_bytes = [tokenizer.decodeBytes([t]) for t in token_ids]
                lengths = [len(b) for b in tok_bytes]
                if len(lengths) == len(tok_bpb) and b"".join(tok_bytes) == raw_bytes:
                    return cls._smear_token_bpb_by_lengths(tok_bpb, lengths, expected_len), "exact_rwkv_bytes"
            except Exception:
                pass

        # Tier 1b: HuggingFace TokenizerBytesConverter
        if token2bytes_convert_func is not None:
            try:
                per_token_bytes = token2bytes_convert_func(sample)
                lengths = [len(b) for b in per_token_bytes]
                if len(lengths) == len(tok_bpb) and b"".join(bytes(b) for b in per_token_bytes) == raw_bytes:
                    return cls._smear_token_bpb_by_lengths(tok_bpb, lengths, expected_len), "exact_converter_bytes"
            except Exception:
                pass

        # Tier 2: Fast tokenizer character offset mapping -> UTF-8 byte spans
        if tokenizer is not None and not is_rwkv:
            try:
                enc = tokenizer(sample, add_special_tokens=False, return_offsets_mapping=True)
                offsets_map = enc.get("offset_mapping")
                if offsets_map is not None and len(offsets_map) == len(tok_bpb):
                    char_to_byte = [0] * (len(sample) + 1)
                    b_pos = 0
                    for ci, ch in enumerate(sample):
                        b_pos += len(ch.encode("utf-8"))
                        char_to_byte[ci + 1] = b_pos

                    out = np.zeros(expected_len, dtype=np.float64)
                    pending = 0.0
                    last_end = 0
                    for val, (cs, ce) in zip(tok_bpb, offsets_map):
                        v = float(val) + pending
                        pending = 0.0
                        bs = char_to_byte[max(0, min(cs, len(sample)))]
                        be = char_to_byte[max(0, min(ce, len(sample)))]
                        if be <= bs:
                            pending = v
                            continue
                        out[bs:be] += v / (be - bs)
                        last_end = be
                    if pending != 0.0 and expected_len > 0:
                        target_pos = max(0, min(last_end - 1, expected_len - 1))
                        out[target_pos] += pending
                    return out.astype(np.float32), "offsets_mapping"
            except Exception:
                pass

        # Tier 3: Proportional smear fallback (strictly conserves total bits)
        T = len(tok_bpb)
        out = np.zeros(expected_len, dtype=np.float64)
        pending = 0.0
        for k, val in enumerate(tok_bpb):
            v = float(val) + pending
            pending = 0.0
            bs = (k * expected_len) // T
            be = ((k + 1) * expected_len) // T
            if be <= bs:
                pending = v
                continue
            out[bs:be] += v / (be - bs)
        if pending != 0.0 and expected_len > 0:
            out[-1] += pending
        return out.astype(np.float32), "proportional_fallback"

    @staticmethod
    def _resolve_style_control_mask(
        style_control_mask,
        data_name: str,
        expected_bytes: int,
        category: Optional[str] = None,
        expected_sha256: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Resolve an optional Style Control mask array matching expected_bytes and optional bytes_sha256."""
        if style_control_mask is None:
            return None
        mask_path = None
        if isinstance(style_control_mask, dict):
            base_name = os.path.basename(data_name)
            stem_name = os.path.splitext(base_name)[0]
            candidates = [data_name]
            if category is not None:
                candidates.append(category)
            candidates.extend([base_name, stem_name])
            for key in candidates:
                if key in style_control_mask:
                    mask_path = style_control_mask[key]
                    break
            if mask_path is None:
                raise KeyError(
                    f"No exact Style Control mask entry found for data_name='{data_name}', category='{category}'. "
                    f"Checked keys: {list(dict.fromkeys(candidates))}; available keys: {list(style_control_mask.keys())}"
                )
        elif isinstance(style_control_mask, str):
            mask_path = style_control_mask
        else:
            raise TypeError(f"style_control_mask must be str, dict, or None; got {type(style_control_mask).__name__}")

        mask_sha256 = None
        if mask_path.endswith(".npy"):
            arr = np.load(mask_path, mmap_mode="r")
        elif mask_path.endswith(".npz"):
            with np.load(mask_path) as zf:
                arr = zf["mask"] if "mask" in zf.files else zf[zf.files[0]]
                if "bytes_sha256" in zf.files:
                    mask_sha256 = str(zf["bytes_sha256"].item() if np.ndim(zf["bytes_sha256"]) == 0 else zf["bytes_sha256"])
        else:
            raise ValueError(f"Unsupported style_control_mask format: {mask_path}")

        # Check optional companion `<mask_stem>_meta.json` for bytes_sha256 alignment verification
        if mask_sha256 is None:
            meta_candidate = os.path.splitext(mask_path)[0] + "_meta.json"
            if os.path.isfile(meta_candidate):
                with open(meta_candidate, "r", encoding="utf-8") as mf:
                    mask_meta = json.load(mf)
                per_cat_hashes = mask_meta.get("per_cat_bytes_sha256")
                if category is not None and isinstance(per_cat_hashes, dict) and category in per_cat_hashes:
                    if mask_meta.get("n_bytes") != expected_bytes or mask_meta.get("bytes_sha256") is None:
                        mask_sha256 = per_cat_hashes[category]
                    else:
                        mask_sha256 = mask_meta["bytes_sha256"]
                elif "bytes_sha256" in mask_meta:
                    mask_sha256 = mask_meta["bytes_sha256"]

        if arr.shape != (expected_bytes,):
            raise ValueError(
                f"Style Control mask shape {arr.shape} != expected 1D shape ({expected_bytes},) for dataset '{data_name}'. "
                "Ensure the mask is a 1D array matching this exact dataset split/category."
            )
        if expected_sha256 is not None and mask_sha256 is not None and mask_sha256 != expected_sha256:
            raise ValueError(
                f"Style Control mask bytes_sha256 mismatch for dataset '{data_name}': "
                f"mask has {mask_sha256[:16]}..., dataset has {expected_sha256[:16]}.... "
                "Sample order or text content does not match the mask."
            )
        w64 = np.asarray(arr, dtype=np.float64)
        if not np.isfinite(w64).all():
            raise ValueError(f"Style Control mask '{mask_path}' contains non-finite (NaN/Inf) values.")
        if (w64 < 0.0).any():
            raise ValueError(f"Style Control mask '{mask_path}' contains negative weights.")
        if float(w64.sum()) <= 0.0:
            raise ValueError(f"Style Control mask '{mask_path}' has non-positive total weight.")
        return w64

    @staticmethod
    def _score_with_style_control_mask(byte_bpb: np.ndarray, offsets: np.ndarray, mask: np.ndarray) -> dict:
        """Compute weighted Style Control compression rate (%) overall and per sample."""
        bpb64 = np.asarray(byte_bpb, dtype=np.float64)
        w64 = np.asarray(mask, dtype=np.float64)
        if bpb64.ndim != 1 or w64.shape != bpb64.shape:
            raise ValueError(f"Mask shape {w64.shape} must match 1D byte_bpb shape {bpb64.shape}.")
        if not np.isfinite(w64).all() or (w64 < 0.0).any() or float(w64.sum()) <= 0.0:
            raise ValueError("Style Control mask must be finite, non-negative, and have positive total weight.")
        idx = offsets[:-1]
        doc_w = np.add.reduceat(w64, idx)
        doc_bits = np.add.reduceat(w64 * bpb64, idx)
        total_w = float(doc_w.sum())
        weighted_bpb = float(doc_bits.sum() / total_w)
        per_sample_rates = [
            float(bits / w * 12.5) if w > 0.0 else None
            for bits, w in zip(doc_bits.tolist(), doc_w.tolist())
        ]
        return {
            "style_control_bpb": weighted_bpb,
            "style_control_compression_rate": weighted_bpb * 12.5,
            "style_control_single_sample_compression_rates": per_sample_rates,
        }

    def eval_rwkv(
        self,
        model,
        tokenizer,
        texts,
        chunk_size,
        bos_mode,
        track_byte_wise_data,
        track_single_sample_byte_wise_data=False,
        track_single_sample_compression_rate=False,
        track_compact_byte_bpb=False,
        compact_byte_bpb_dtype="float16",
    ):
        rwkv_test_data = []
        rwkv_token_length_list = []
        char_count = []
        chunking_warning_shown = False

        if track_byte_wise_data:
            max_byte_size = max(len(text.encode("utf-8")) for text in texts)
            byte_wise_loss_sum = [0.0 for _ in range(max_byte_size)]
            byte_wise_counts = [0 for _ in range(max_byte_size)]

        if track_single_sample_byte_wise_data:
            single_sample_texts = []
            single_sample_byte_wise_losses = []
            single_sample_top5_predictions = []

        if track_compact_byte_bpb:
            compact_offsets = np.zeros(len(texts) + 1, dtype=np.int64)
            for i, text in enumerate(texts):
                compact_offsets[i + 1] = compact_offsets[i] + len(text.encode("utf-8"))
            compact_byte_bpb = np.empty(int(compact_offsets[-1]), dtype=np.float32)
            alignment_modes: Dict[str, int] = {}

        for idx, sample in tqdm(enumerate(texts), total=len(texts)):

            char_count.append(len(sample))

            tokenized = tokenizer.encode(sample)
            if hasattr(tokenized, "ids"):
                input_seq = tokenized.ids  # RWKV v4pile
            else:
                input_seq = tokenized  # RWKV world

            input_length = len(input_seq)

            if not chunking_warning_shown and input_length > chunk_size:
                print(
                    f"Warning: Test sequence length ({input_length}) exceeds chunk_size ({chunk_size}). "
                    "This may be unfair when comparing models with different tokenizers."
                )
                chunking_warning_shown = True

            neg_log_prob_temp = 0
            sample_chunk_losses = [] if track_compact_byte_bpb else None
            for begin in range(0, input_length, chunk_size):

                input_chunk = [0] + input_seq[begin : begin + chunk_size]

                if hasattr(tokenized, "ids"):
                    logit = model.forward(input_chunk, None, full_output=True)[0]
                else:
                    CHUNK_LEN = 1024
                    state = None
                    logit = torch.empty((0, 65536), device="cuda")
                    while len(input_chunk) > 0:
                        out, state = model.forward(input_chunk[:CHUNK_LEN], state, full_output=True)
                        if len(input_chunk) == 1:
                            out = out.unsqueeze(0)
                        input_chunk = input_chunk[CHUNK_LEN:]
                        logit = torch.concat((logit, out), dim=0)

                    input_chunk = [0] + input_seq[begin : begin + chunk_size]

                if len(input_chunk) == 1:
                    logit = logit.unsqueeze(0)

                loss = self.calculate_log_sum(logit, torch.tensor(input_chunk).cuda())

                neg_log_prob_temp += loss.float().sum().item()
                if track_compact_byte_bpb:
                    sample_chunk_losses.append(loss.detach().float().cpu().numpy())

            if track_compact_byte_bpb:
                full_tok_losses = np.concatenate(sample_chunk_losses)
                doc_bpb, align_mode = self._align_token_losses_to_bytes(
                    sample=sample,
                    token_losses_nats=full_tok_losses,
                    tokenizer=tokenizer,
                    token_ids=input_seq,
                    is_rwkv=True,
                )
                compact_byte_bpb[int(compact_offsets[idx]) : int(compact_offsets[idx + 1])] = doc_bpb
                alignment_modes[align_mode] = alignment_modes.get(align_mode, 0) + 1

            rwkv_token_length_list.append(input_length)
            rwkv_test_data.append(neg_log_prob_temp)

            byte_index = 0
            if track_byte_wise_data:  # track byte-wise data is not compatible with chunking, so here we will get the whole sequence's loss
                token_bytes = [tokenizer.decodeBytes([token]) for token in input_chunk[1:]]

                # Extract topk predictions if enabled
                if track_single_sample_byte_wise_data:
                    sample_topk = self._extract_topk_predictions(logit[:-1], torch.tensor(input_chunk[1:]).cuda())
                    single_sample_top5_predictions.append(sample_topk)

                sample_byte_losses = []  # for single sample tracking
                for l, byte_values in zip(loss.tolist(), token_bytes):
                    per_byte_loss = l / len(byte_values)
                    for _ in range(len(byte_values)):
                        byte_wise_loss_sum[byte_index] += per_byte_loss
                        byte_wise_counts[byte_index] += 1
                        byte_index += 1
                        if track_single_sample_byte_wise_data:
                            sample_byte_losses.append(per_byte_loss)

                if track_single_sample_byte_wise_data:
                    single_sample_texts.append(sample)
                    single_sample_byte_wise_losses.append(sample_byte_losses)

        avg_byte_wise_loss = []
        if track_byte_wise_data:
            for s, c in zip(byte_wise_loss_sum, byte_wise_counts):
                if c > 0:
                    avg_byte_wise_loss.append(s / c)
                else:
                    break

        data_dict = {
            "neg_log_prob_sum": sum(rwkv_test_data) / len(rwkv_test_data),
            "avg tokens": sum(rwkv_token_length_list) / len(rwkv_token_length_list),
            "avg character count": sum(char_count) / len(char_count),
            "parameters count": self.count_rwkv_parameters_in_billions(model),
            "avg bytes": sum([self.get_string_byte_size(text) for text in texts]) / len(texts),
            "sample_count": len(texts),
        }

        if track_byte_wise_data:
            data_dict["byte_wise_loss"] = avg_byte_wise_loss
            data_dict["byte_wise_counts"] = byte_wise_counts
            factor = (1.0 / math.log(2.0)) * 0.125 * 100.0
            data_dict["byte_wise_compression_rate"] = [loss_val * factor for loss_val in avg_byte_wise_loss]

        if track_single_sample_byte_wise_data:
            data_dict["single_sample_texts"] = single_sample_texts
            data_dict["single_sample_byte_wise_losses"] = single_sample_byte_wise_losses
            data_dict["single_sample_top5_predictions"] = single_sample_top5_predictions

        if track_single_sample_compression_rate:
            data_dict["single_sample_compression_rates"] = self._build_single_sample_compression_rates(texts, rwkv_test_data)

        if track_compact_byte_bpb:
            data_dict["byte_bpb_dtype"] = compact_byte_bpb_dtype
            data_dict["byte_alignment_modes"] = alignment_modes
            data_dict["bytes_sha256"] = self._compute_texts_sha256(texts)
            data_dict["byte_offsets"] = compact_offsets.tolist()
            data_dict["byte_bpb_f16_zlib_b64"] = self.encode_compact_byte_bpb(compact_byte_bpb, dtype=compact_byte_bpb_dtype)
            data_dict["_compact_byte_bpb_array"] = compact_byte_bpb
            data_dict["_compact_offsets_array"] = compact_offsets

        return data_dict

    @torch.no_grad()
    def eval_hf_model(
        self,
        model,
        tokenizer,
        texts,
        chunk_size,
        bos_mode,
        track_byte_wise_data,
        token2bytes_convert_func,
        track_single_sample_byte_wise_data=False,
        track_single_sample_compression_rate=False,
        track_compact_byte_bpb=False,
        compact_byte_bpb_dtype="float16",
    ):
        data = []
        token_length_list = []
        char_count = []
        chunking_warning_shown = False

        if bos_mode in ["add_default_bos", "replace_with_bos"]:
            bos_token = tokenizer.bos_token_id
        elif bos_mode in ["add_default_eos", "replace_with_eos"]:
            bos_token = tokenizer.eos_token_id
        elif bos_mode in ["add_newline_token", "replace_with_newline_token"]:
            bos_token = tokenizer.encode("\n")[0]
        bos_tensor = torch.tensor([bos_token], device=model.device).unsqueeze(0)

        if track_byte_wise_data:
            max_byte_size = max(len(text.encode("utf-8")) for text in texts)
            byte_wise_loss_sum = [0.0 for _ in range(max_byte_size)]
            byte_wise_counts = [0 for _ in range(max_byte_size)]

        if track_single_sample_byte_wise_data:
            single_sample_texts = []
            single_sample_byte_wise_losses = []
            single_sample_top5_predictions = []

        if track_compact_byte_bpb:
            compact_offsets = np.zeros(len(texts) + 1, dtype=np.int64)
            for i, text in enumerate(texts):
                compact_offsets[i + 1] = compact_offsets[i] + len(text.encode("utf-8"))
            compact_byte_bpb = np.empty(int(compact_offsets[-1]), dtype=np.float32)
            alignment_modes: Dict[str, int] = {}

        for idx, sample in tqdm(enumerate(texts), total=len(texts), desc="Evaluating"):

            inputs = tokenizer(sample, return_tensors="pt", add_special_tokens=False)
            inputs = inputs.to(model.device)
            seq_length = inputs["input_ids"].shape[-1]
            assert seq_length > 1, f"Sequence {sample} is too short"

            if not chunking_warning_shown and seq_length > chunk_size:
                print(
                    f"Warning: Test sequence length ({seq_length}) exceeds chunk_size ({chunk_size}). "
                    "This may be unfair when comparing models with different tokenizers."
                )
                chunking_warning_shown = True

            neg_log_prob_temp = 0
            sample_chunk_losses = [] if track_compact_byte_bpb else None
            for begin in range(0, seq_length, chunk_size):
                input_chunk = inputs["input_ids"][:, begin : begin + chunk_size].clone()
                if bos_mode in ["add_default_bos", "add_default_eos", "add_newline_token"]:
                    input_chunk = torch.cat([bos_tensor, input_chunk], dim=-1)
                if bos_mode in ["replace_with_bos", "replace_with_eos", "replace_with_newline_token"]:
                    input_chunk[0, 0] = bos_token
                logit = model.forward(input_ids=input_chunk).logits[0, :, :]
                loss = self.calculate_log_sum(logit, input_chunk.squeeze(0))
                loss_sum = loss.float().sum().item()
                neg_log_prob_temp += loss_sum
                if track_compact_byte_bpb:
                    loss_np = loss.detach().float().cpu().numpy()
                    if bos_mode in ["replace_with_bos", "replace_with_eos", "replace_with_newline_token"]:
                        loss_np = np.concatenate([np.zeros(1, dtype=np.float32), loss_np])
                    sample_chunk_losses.append(loss_np)

            if track_compact_byte_bpb:
                full_tok_losses = np.concatenate(sample_chunk_losses)
                doc_bpb, align_mode = self._align_token_losses_to_bytes(
                    sample=sample,
                    token_losses_nats=full_tok_losses,
                    tokenizer=tokenizer,
                    token2bytes_convert_func=token2bytes_convert_func,
                    is_rwkv=False,
                )
                compact_byte_bpb[int(compact_offsets[idx]) : int(compact_offsets[idx + 1])] = doc_bpb
                alignment_modes[align_mode] = alignment_modes.get(align_mode, 0) + 1

            byte_index = 0
            if track_byte_wise_data:  # track byte-wise data is not compatible with chunking, so here we will get the whole sequence's loss
                per_token_bytes = token2bytes_convert_func(sample)
                all_bytes = [byte for token in per_token_bytes for byte in token]
                assert all_bytes == list(
                    sample.encode("utf-8")
                ), "All bytes are the same as the original string, this model and tokenizer are not compatible with tracking byte-wise data mode"
                assert len(per_token_bytes) == loss.shape[0], "Number of tokens and loss are not the same"

                # Extract topk predictions if enabled
                if track_single_sample_byte_wise_data:
                    sample_topk = self._extract_topk_predictions(logit[:-1], input_chunk.squeeze(0)[1:])
                    single_sample_top5_predictions.append(sample_topk)

                sample_byte_losses = []  # for single sample tracking
                # Why this so complicated?
                # This is to handle the edge case of empty byte lists from some tokenizers.
                # When text starts with some fancy characters, some tokenizers
                # produces a standalone '▁' token that maps to empty bytes after strip_leading_space.
                # This '▁' token has a valid loss but no corresponding original text bytes.
                # Solution: Merge empty token's loss into the next non-empty token, preserving
                # total loss as joint probability: -log P(▁, next_token | context).

                pending_loss = 0.0  # Accumulated loss from empty tokens to be merged

                for l, byte_values in zip(loss, per_token_bytes):
                    current_loss = l.item() + pending_loss
                    pending_loss = 0.0

                    if len(byte_values) == 0:
                        # Empty token (e.g., '▁' stripped to empty), accumulate its loss
                        pending_loss = current_loss
                        continue

                    per_byte_loss = current_loss / len(byte_values)
                    for _ in range(len(byte_values)):
                        byte_wise_loss_sum[byte_index] += per_byte_loss
                        byte_wise_counts[byte_index] += 1
                        byte_index += 1
                        if track_single_sample_byte_wise_data:
                            sample_byte_losses.append(per_byte_loss)

                if track_single_sample_byte_wise_data:
                    single_sample_texts.append(sample)
                    single_sample_byte_wise_losses.append(sample_byte_losses)

                if pending_loss > 0:
                    print(f"Warning: Unassigned loss at end of sequence: {pending_loss}")

                # Simpler version without empty byte handling, works for most tokenizers:
                # for l, byte_values in zip(loss, per_token_bytes):
                #     per_byte_loss = l.item() / len(byte_values)  # ZeroDivisionError if empty
                #     for _ in range(len(byte_values)):
                #         byte_wise_loss_sum[byte_index] += per_byte_loss
                #         byte_wise_counts[byte_index] += 1
                #         byte_index += 1

            token_length_list.append(seq_length)
            data.append(neg_log_prob_temp)
            char_count.append(len(sample))

        avg_byte_wise_loss = []
        if track_byte_wise_data:
            for s, c in zip(byte_wise_loss_sum, byte_wise_counts):
                if c > 0:
                    avg_byte_wise_loss.append(s / c)
                else:
                    break

        data_dict = {
            "neg_log_prob_sum": sum(data) / len(data),
            "avg tokens": sum(token_length_list) / len(token_length_list),
            "avg character count": sum(char_count) / len(char_count),
            "parameters count": self.count_model_parameters_in_billions(model),
            "avg bytes": sum([self.get_string_byte_size(text) for text in texts]) / len(texts),
            "sample_count": len(texts),
        }

        if track_byte_wise_data:
            data_dict["byte_wise_loss"] = avg_byte_wise_loss
            data_dict["byte_wise_counts"] = byte_wise_counts
            factor = (1.0 / math.log(2.0)) * 0.125 * 100.0
            data_dict["byte_wise_compression_rate"] = [loss_val * factor for loss_val in avg_byte_wise_loss]

        if track_single_sample_byte_wise_data:
            data_dict["single_sample_texts"] = single_sample_texts
            data_dict["single_sample_byte_wise_losses"] = single_sample_byte_wise_losses
            data_dict["single_sample_top5_predictions"] = single_sample_top5_predictions

        if track_single_sample_compression_rate:
            data_dict["single_sample_compression_rates"] = self._build_single_sample_compression_rates(texts, data)

        if track_compact_byte_bpb:
            data_dict["byte_bpb_dtype"] = compact_byte_bpb_dtype
            data_dict["byte_alignment_modes"] = alignment_modes
            data_dict["bytes_sha256"] = self._compute_texts_sha256(texts)
            data_dict["byte_offsets"] = compact_offsets.tolist()
            data_dict["byte_bpb_f16_zlib_b64"] = self.encode_compact_byte_bpb(compact_byte_bpb, dtype=compact_byte_bpb_dtype)
            data_dict["_compact_byte_bpb_array"] = compact_byte_bpb
            data_dict["_compact_offsets_array"] = compact_offsets

        return data_dict

    def make_log(self, data_dict, folder_path):
        if not os.path.exists(folder_path):
            try:
                os.makedirs(folder_path)
                print(f"Directory created at {folder_path}")
            except Exception as e:
                print(f"Error creating directory: {e}")
                return

        model_name = data_dict["model_name_or_path"].split("/")[-1].replace(".pth", "")
        dataset_name = data_dict["data_path"].split("/")[-1]
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        file_name = f"{model_name}-{dataset_name}-{timestamp}.json"
        file_path = os.path.join(folder_path, file_name)

        try:
            with open(file_path, "w") as file:
                json.dump(data_dict, file, indent=4, default=self.default_serializer)
            print(f"Log saved successfully to {file_path}")
        except Exception as e:
            print(f"Error saving dictionary: {e}")

    @staticmethod
    def load_data_smart(dataset_name_or_path):

        if dataset_name_or_path.endswith(".jsonl"):
            with open(dataset_name_or_path, "r", encoding="utf-8") as file:
                data = [line for line in file]
            stem = os.path.splitext(os.path.basename(dataset_name_or_path))[0]
            return [{"name": dataset_name_or_path, "category": stem, "texts": [json.loads(line)["content"] for line in data]}]
        elif dataset_name_or_path.endswith(".json"):
            with open(dataset_name_or_path, "r", encoding="utf-8") as file:
                stem = os.path.splitext(os.path.basename(dataset_name_or_path))[0]
                return [{"name": dataset_name_or_path, "category": stem, "texts": json.load(file)}]
        else:
            from datasets import load_dataset
            from datasets.exceptions import DatasetNotFoundError

            try:
                from collections import defaultdict

                dataset = load_dataset(dataset_name_or_path)["test"]
                category_map = defaultdict(list)
                for row in dataset:
                    raw_cat = row["category"]
                    content = row["content"]
                    category_map[raw_cat].append(content)
                return [
                    {"name": f"{dataset_name_or_path}-{raw_cat}", "category": raw_cat, "texts": texts}
                    for raw_cat, texts in category_map.items()
                ]
            except DatasetNotFoundError:
                print(f"Error: '{dataset_name_or_path}' is neither a local path nor a valid Hugging Face dataset name.")
                return []
            except FileNotFoundError:
                print(f"Error: '{dataset_name_or_path}' is neither a local path nor a valid Hugging Face dataset name.")
                return []
            except Exception as e:
                print(f"An error occurred while attempting to load dataset from Hugging Face: {e}")
                return []

    def evaluate(self, config: EvaluationConfig):

        # install requirements
        print(f"Installing requirements: {config.requirements}")
        if len(config.requirements) > 0:
            self.install_requirements(config.requirements)

        # load model
        print(f"Loading model {config.model_name_or_path}")
        if config.model_type == "hf":
            model, tokenizer = self.load_hf_model(config)
        elif config.model_type == "rwkv":
            model, tokenizer = self.load_rwkv(config)
        elif config.model_type == "rwkv7":
            model, tokenizer = self.load_rwkv7(config)
        elif config.model_type == "rwkv7a":
            model, tokenizer = self.load_rwkv7a(config)
        elif config.model_type == "mamba":
            model, tokenizer = self.load_mamba(config)
        elif config.model_type == "mistral":
            model, tokenizer = self.load_mistral(config)
        elif config.model_type == "modelscope":
            model, tokenizer = self.load_modelscope(config)
        else:
            raise NotImplementedError

        # load TokenizerBytesConverter if byte-level tracking is enabled
        if (config.track_byte_wise_data or config.track_compact_byte_bpb) and config.model_type in ["hf", "mamba", "mistral", "modelscope"]:
            try:
                tokenizer_bytes_converter = TokenizerBytesConverter(config.tokenizer_name, config.cache, tokenizer=tokenizer, **config.tokenizer_args)
                token2bytes_convert_func = tokenizer_bytes_converter.encode_to_bytes
            except Exception as e:
                if config.track_byte_wise_data:
                    raise
                print(f"Warning: TokenizerBytesConverter unavailable ({e}); will use offsets_mapping/proportional fallback for compact byte bpb.")
                tokenizer_bytes_converter = None
                token2bytes_convert_func = None
        else:
            tokenizer_bytes_converter = None
            token2bytes_convert_func = None

        for dataset_name_or_path in config.data:

            dataset = self.load_data_smart(dataset_name_or_path)

            for data in dataset:

                data_name = data["name"]
                data_category = data.get("category")
                texts = data["texts"]

                print("-" * 80)
                print(f"Evaluating {config.model_name_or_path} on {data_name}")

                # eval
                if config.model_type in ["hf", "mamba", "mistral", "modelscope"]:
                    if config.batch_size > 1:
                        raise NotImplementedError
                    else:
                        results = self.eval_hf_model(
                            model=model,
                            tokenizer=tokenizer,
                            texts=texts,
                            chunk_size=config.chunk_size,
                            bos_mode=config.bos_mode,
                            track_byte_wise_data=config.track_byte_wise_data,
                            token2bytes_convert_func=token2bytes_convert_func,
                            track_single_sample_byte_wise_data=config.track_single_sample_byte_wise_data,
                            track_single_sample_compression_rate=config.track_single_sample_compression_rate,
                            track_compact_byte_bpb=config.track_compact_byte_bpb,
                            compact_byte_bpb_dtype=config.compact_byte_bpb_dtype,
                        )
                elif config.model_type in ["rwkv", "rwkv7", "rwkv7a"]:
                    results = self.eval_rwkv(
                        model=model,
                        tokenizer=tokenizer,
                        texts=texts,
                        chunk_size=config.chunk_size,
                        bos_mode=config.bos_mode,
                        track_byte_wise_data=config.track_byte_wise_data,
                        track_single_sample_byte_wise_data=config.track_single_sample_byte_wise_data,
                        track_single_sample_compression_rate=config.track_single_sample_compression_rate,
                        track_compact_byte_bpb=config.track_compact_byte_bpb,
                        compact_byte_bpb_dtype=config.compact_byte_bpb_dtype,
                    )
                else:
                    raise NotImplementedError

                results["model_name_or_path"] = config.model_name_or_path
                results["tokenizer_name"] = config.tokenizer_name
                results["data_path"] = data_name
                if data_category is not None:
                    results["category"] = data_category
                results["chunk_size"] = config.chunk_size
                results["bos_mode"] = config.bos_mode
                results["model_args"] = config.model_args
                results["tokenizer_args"] = config.tokenizer_args
                results["requirements"] = config.requirements
                results["batch_size"] = config.batch_size
                results["enable_chunking"] = config.enable_chunking
                results["bpc"] = (results["neg_log_prob_sum"] / results["avg character count"]) * (1 / math.log(2))
                results["bpb"] = (results["neg_log_prob_sum"] / results["avg bytes"]) * (1 / math.log(2))
                results["compression_rate"] = results["neg_log_prob_sum"] / results["avg bytes"] * (1 / math.log(2)) * 0.125 * 100
                results["enable_chunking"] = config.enable_chunking
                results["track_byte_wise_data"] = config.track_byte_wise_data
                results["track_single_sample_byte_wise_data"] = config.track_single_sample_byte_wise_data
                results["track_single_sample_compression_rate"] = config.track_single_sample_compression_rate
                results["track_compact_byte_bpb"] = config.track_compact_byte_bpb

                # Optional on-the-fly Style Control v1 weighted scoring
                compact_arr = results.pop("_compact_byte_bpb_array", None)
                compact_off = results.pop("_compact_offsets_array", None)
                if config.style_control_mask is not None and compact_arr is not None and compact_off is not None:
                    n_fallback = results.get("byte_alignment_modes", {}).get("proportional_fallback", 0)
                    if n_fallback > 0:
                        raise ValueError(
                            f"Cannot apply style_control_mask on '{data_name}': {n_fallback} sample(s) fell back to "
                            "'proportional_fallback' byte alignment, which does not preserve exact byte positions."
                        )
                    sc_mask = self._resolve_style_control_mask(
                        config.style_control_mask,
                        data_name,
                        len(compact_arr),
                        category=data_category,
                        expected_sha256=results.get("bytes_sha256"),
                    )
                    if sc_mask is not None:
                        results.update(self._score_with_style_control_mask(compact_arr, compact_off, sc_mask))

                # Keep large array fields at the bottom of the JSON so top-level summary remains human-readable
                tail_keys = [
                    "single_sample_compression_rates",
                    "style_control_single_sample_compression_rates",
                    "byte_offsets",
                    "byte_bpb_f16_zlib_b64",
                    "byte_wise_loss",
                    "byte_wise_counts",
                    "byte_wise_compression_rate",
                    "single_sample_texts",
                    "single_sample_byte_wise_losses",
                    "single_sample_top5_predictions",
                ]
                for tk in tail_keys:
                    if tk in results:
                        results[tk] = results.pop(tk)

                self.make_log(results, config.log_path)

                print(f"Finished evaluating {config.model_name_or_path} on {data_name}")
                skip_keys = {
                    "byte_wise_loss",
                    "byte_wise_counts",
                    "byte_wise_compression_rate",
                    "single_sample_texts",
                    "single_sample_byte_wise_losses",
                    "single_sample_top5_predictions",
                    "single_sample_compression_rates",
                    "style_control_single_sample_compression_rates",
                    "byte_offsets",
                    "byte_bpb_f16_zlib_b64",
                }
                filtered_results = {k: v for k, v in results.items() if k not in skip_keys}
                print(json.dumps(filtered_results, indent=4, ensure_ascii=False, default=self.default_serializer))
                print("-" * 80)

        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()
