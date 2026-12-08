#!/usr/bin/env python3
"""Collect CPU reference decisions from a trusted DanLM macOS checkout."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import importlib
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import traceback

import numpy as np
import torch


CHECKPOINT = "ckpts/DanLM_v1/dansformer_v1_best_eval.pt"
SEED = 42
FIXTURES = ((42, 2, 0), (1729, 7, 2))  # deal seed, level, first player
TOLERANCES = {"atol": 1e-5, "rtol": 1e-4}
FORWARD_ARGS = ("token_ids", "seq_lens", "hand", "action", "self_abs")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def seed_cpu():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def tensor_record(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError(f"unsupported or non-finite tensor ({array.dtype})")
    return {"dtype": str(array.dtype), "shape": list(array.shape), "values": array.tolist()}


def api_description(function):
    try:
        signature = str(inspect.signature(function))
    except (TypeError, ValueError):
        signature = None
    return {"signature": signature, "doc": inspect.getdoc(function)}


def record_api(output):
    exports = {
        "danzero.engine.cards": ("deal_hands", "CARD_INT_TO_STR"),
        "danzero.engine.game": ("GuanDanRound", "GuanDanRound.get_observation",
                                "GuanDanRound.step"),
        "danzero.encoding.tokenizer": ("tokenize_state", "tokenize_state_prefix",
                                      "tokenize_play_entry", "tokenize_play"),
        "danzero.encoding": ("get_encoder",),
        "danzero.model.transformer": ("TransformerQNetwork.forward",
                                      "TransformerQNetwork.encode"),
        "danzero.eval.agents": ("create_agent_from_model", "TransformerAgent.get_q_values",
                               "TransformerAgent.select_play"),
        "ui.ui_agent": ("_load_model", "UIAgent.get_q_values"),
    }
    result = {}
    for module, names in exports.items():
        try:
            imported = importlib.import_module(module)
        except ImportError as error:
            result[module] = {"import_error": str(error)}
            continue
        result[module] = {}
        for name in names:
            obj = imported
            for part in name.split("."):
                obj = getattr(obj, part, None)
            result[module][name] = api_description(obj) if obj is not None else None
    write_json(output / "interfaces.json", result)


def forward_inputs(args, kwargs):
    supplied = dict(zip(FORWARD_ARGS, args))
    supplied.update({key: kwargs[key] for key in FORWARD_ARGS if key in kwargs})
    if not {"token_ids", "hand", "action"} <= supplied.keys():
        raise RuntimeError(f"unexpected model forward arguments: {len(args)} positional, {list(kwargs)}")
    return {name: tensor_record(value) if value is not None else None
            for name, value in supplied.items()}


def tensor_output(value):
    if isinstance(value, torch.Tensor):
        return tensor_record(value)
    if isinstance(value, (tuple, list)):
        return [tensor_output(item) for item in value]
    if isinstance(value, dict):
        return {str(key): tensor_output(item) for key, item in value.items()}
    if value is not None:
        return {"python_type": type(value).__name__}
    return None


@contextmanager
def capture(model):
    """Scope hooks to get_q_values so selection cannot add duplicate calls."""
    calls = []
    stack = []
    handles = []

    def enter(_, args, kwargs):
        call = {"inputs": forward_inputs(args, kwargs), "layers": defaultdict(list)}
        calls.append(call)
        stack.append(call)

    def leave(_, args, value):
        stack.pop()["output"] = tensor_output(value)

    def layer_hook(name):
        def hook(_, args, value):
            if stack:
                stack[-1]["layers"][name].append({
                    "input": tensor_output(args[0]) if args else None,
                    "output": tensor_output(value),
                })
        return hook

    handles.append(model.register_forward_pre_hook(enter, with_kwargs=True))
    handles.append(model.register_forward_hook(leave))
    original_encode = model.encode
    had_instance_encode = "encode" in vars(model)

    def observe_encode(*args, **kwargs):
        value = original_encode(*args, **kwargs)
        if stack:
            stack[-1].setdefault("encode_returns", []).append(tensor_output(value))
        return value

    model.encode = observe_encode
    named_modules = dict(model.named_modules())
    # These checkpoint-bearing modules establish the cross-implementation boundaries.
    for name, layer in named_modules.items():
        if name:
            handles.append(layer.register_forward_hook(layer_hook(name)))
    try:
        yield calls
    finally:
        for handle in handles:
            handle.remove()
        if had_instance_encode:
            model.encode = original_encode
        else:
            del model.encode


def annotate_forward(call):
    layers = call["layers"]
    for required in ("token_emb", "hand_mlp.0", "final_norm", "q_head.0"):
        if len(layers.get(required, ())) != 1:
            raise RuntimeError(f"expected one {required} hook per forward; observed {list(layers)}")
    embedded_ids = np.asarray(layers["token_emb"][0]["input"]["values"])
    lengths = call["inputs"].get("seq_lens")
    valid = np.asarray(lengths["values"]) if lengths is not None else np.count_nonzero(embedded_ids, axis=1)
    hidden_record = layers["final_norm"][0]["output"]
    hidden = np.asarray(hidden_record["values"], dtype=hidden_record["dtype"])
    if hidden.shape[:2] != embedded_ids.shape or np.any((valid < 1) | (valid > hidden.shape[1])):
        raise RuntimeError("cannot associate encoder output with token IDs and lengths")
    call["tokenizer"] = {
        "absolute_ids": call["inputs"]["token_ids"],
        "embedding_ids": layers["token_emb"][0]["input"],
        "valid_lengths": tensor_record(valid),
    }
    call["encoder"] = {
        "hidden": layers["final_norm"][0]["output"],
        "last_valid": tensor_record(hidden[np.arange(len(valid)), valid - 1]),
        "encode_returns": call.pop("encode_returns", []),
    }
    call["candidate_features"] = layers["hand_mlp.0"][0]["input"]


def collect(checkpoint, output):
    from danzero.encoding.tokenizer import tokenize_state
    from danzero.engine.actions import play_type_of
    from danzero.engine.cards import CARD_INT_TO_STR, deal_hands
    from danzero.engine.game import GuanDanRound
    from danzero.eval.agents import create_agent_from_model
    from ui.ui_agent import AGENT_REGISTRY, _load_model

    config = dict(AGENT_REGISTRY["danlm_v1"], path=str(checkpoint))
    model, representation, extra = _load_model(config)
    model.cpu().eval()
    write_json(output / "modules.json", {name: type(module).__name__
                                       for name, module in model.named_modules()})
    cases = []
    with torch.inference_mode():
        for seed, level, first_player in FIXTURES:
            hands = deal_hands(seed=seed)
            initial_hands = tensor_record(hands)
            agents = [create_agent_from_model(model, representation, **extra) for _ in range(4)]
            for seat, agent in enumerate(agents):
                agent.reset(seat, level)
                agent.notify_tribute([], anti_tribute_abs=None)
            rnd = GuanDanRound(level=level, hands=hands, first_player=first_player,
                               team_levels=(level, level))
            for seat, agent in enumerate(agents):
                agent.notify_start(rnd.state.hands[seat].copy())
            obs = rnd.get_observation()
            history = []
            for turn in range(5):
                player = int(obs.player)
                agent = agents[player]
                plays = np.asarray(obs.legal_plays).copy()
                if plays.ndim != 2 or plays.shape[1] != 80 or not len(plays):
                    raise RuntimeError(f"expected a nonempty [N,80] legal list, got {plays.shape}")
                kinds = [play_type_of(row) for row in plays]
                hand = tensor_record(rnd.state.hands[player])
                with capture(model) as calls:
                    q = np.asarray(agent.get_q_values(obs, rnd)).copy()
                if q.shape != (len(plays),) or not calls:
                    raise RuntimeError(f"Q shape {q.shape}, legal count {len(plays)}, forward calls {len(calls)}")
                for call in calls:
                    annotate_forward(call)
                selected = int(agent.select_play(obs, rnd))
                if not 0 <= selected < len(plays):
                    raise RuntimeError(f"agent selected invalid candidate {selected}")
                cases.append({
                    "id": f"{seed}:{turn}",
                    "input": {"deal_seed": seed, "level": level, "first_player": first_player,
                              "initial_hands": initial_hands, "player": player, "hand": hand,
                              "is_leading": bool(obs.is_leading), "history": history.copy(),
                              "tribute_records": []},
                    "legal": {"rows": tensor_record(plays), "types": kinds},
                    "q": tensor_record(q),
                    "selected_index": selected,
                    "selected_row": tensor_record(plays[selected]),
                    "forwards": calls,
                    "public_tokenizer_empty_history": (
                        tensor_record(tokenize_state(level, [], [], player)) if not history else None
                    ),
                })
                # Drive the fixture independently of the model's selections.
                index = kinds.index("pass") if "pass" in kinds else 0
                row = plays[index].copy()
                obs = rnd.step(index)
                new_trick = bool(obs is not None and obs.is_leading)
                history.append({"player": player, "index": index, "kind": kinds[index],
                                "row": tensor_record(row), "new_trick_after": new_trick})
                for observer in agents:
                    observer.observe_action(player, row, new_trick)
                if obs is None or rnd.done:
                    break
    return {"card_names": [CARD_INT_TO_STR[i] for i in range(54)], "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-commit")
    parser.add_argument("--expected-weight-sha256")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    root = args.upstream.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        if (output / "reference.json").exists():
            raise ValueError("choose a fresh output directory")
        if platform.system() != "Darwin" or platform.machine() != "arm64" or sys.version_info[:2] != (3, 12):
            raise RuntimeError("the published extensions require macOS ARM64 with Python 3.12")
        if os.environ.get("PYTHONHASHSEED") != str(SEED):
            raise RuntimeError(f"launch Python with PYTHONHASHSEED={SEED}")
        sys.path.insert(0, str(root))
        record_api(output)
        if args.inspect_only:
            return
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if args.expected_commit and commit != args.expected_commit.lower():
            raise RuntimeError(f"checkout commit mismatch: {commit}")
        checkpoint = root / CHECKPOINT
        digest = sha256(checkpoint)
        if args.expected_weight_sha256 and digest != args.expected_weight_sha256.lower():
            raise RuntimeError(f"checkpoint SHA256 mismatch: {digest}")
        provenance = {
            "commit": commit, "checkpoint": CHECKPOINT, "weight_sha256": digest,
            "python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(), "device": "cpu", "threads": 1,
            "runner_image": {key: os.environ.get(key) for key in ("ImageOS", "ImageVersion")},
            "dependencies": {name: metadata.version(name)
                             for name in ("torch", "numpy", "onnxruntime")},
            "seed": SEED, "python_hash_seed": SEED, "tolerances": TOLERANCES,
        }
        write_json(output / "provenance.json", provenance)
        seed_cpu()
        payload = collect(checkpoint, output)
        write_json(output / "reference.json", {"schema": 1, "provenance": provenance, **payload})
        print(f"Collected {len(payload['cases'])} decisions from {commit}")
    except Exception as error:
        (output / "probe-error.txt").write_text(f"{type(error).__name__}: {error}\n")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
