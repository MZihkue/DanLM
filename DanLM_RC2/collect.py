#!/usr/bin/env python3
"""Collect original DanLM CPU trajectories on macOS ARM64."""
import argparse
from collections import Counter
import gzip
from importlib.metadata import version
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from unittest.mock import patch

from common import CHECKPOINT, COMMIT, RANKS, SCHEMA, WEIGHT, emit, sha256

FORWARD_ARGS = ("token_ids", "seq_lens", "hand", "action", "self_abs", "return_ntp_logits")
FIXTURES = (
    ("two-wild-plate", "plate", "7", "H2 H2 S6 C6 S7 C7"),
    ("two-wild-tube", "tube", "7", "H2 H2 S5 C5 S6 C7"),
    ("fullhouse-low", "fullhouse", "4", "H2 S5 C4 C4 D5"),
    ("fullhouse-high", "fullhouse", "5", "H2 S5 C4 C4 D5"),
    ("straight-low", "straight", "6", "H2 C3 C4 C6 D5"),
    ("straight-high", "straight", "7", "H2 C3 C4 C6 D5"),
    ("straight-wheel", "straight", "5", "SA C2 C3 C4 D5"),
    ("same-cards-straight", "straight", "7", "H2 S4 S5 S6 S7"),
    ("same-cards-flushbomb", "flushbomb", "7", "H2 S4 S5 S6 S7"),
    ("two-wild-six-bomb", "normalbomb", "6", "H2 H2 S6 C6 D6 D6"),
    ("four-jokers", "jokerbomb", None, "SB SB HR HR"),
    ("declared-single", "single", "3", "H2"),
)


def tensor(value):
    if value is None or isinstance(value, bool):
        return value
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
        raise ValueError(f"invalid model tensor {array.dtype}")
    return {"dtype": str(array.dtype), "shape": list(array.shape), "values": array.tolist()}


def scripted_hands(labels, cards, dtype):
    target = Counter(labels.split())
    deck = [card for card in cards for _ in range(2 - target[card])]
    random.Random(42).shuffle(deck)
    deck = list(target.elements()) + deck
    if len(deck) != 108 or Counter(deck) != {card: 2 for card in cards}:
        raise ValueError(f"invalid fixture {labels}")
    return np.array([[deck[i:i+27].count(card) for card in cards]
                     for i in range(0, 108, 27)], dtype=dtype)


def snapshot(rnd, obs):
    return {
        "hands": np.asarray(rnd.state.hands).tolist(),
        "seat": None if obs is None else int(obs.player),
        "leading": None if obs is None else bool(obs.is_leading),
        "finish_order": [int(seat) for seat in rnd.finish_order] if rnd.done else
                        [int(seat) for seat in rnd.state.finish_order],
        "done": bool(rnd.done),
    }


def probe_tie(agent, obs, rnd, rows, q):
    other = next((i for i in range(len(rows) - 1, 0, -1)
                  if not np.array_equal(rows[i], rows[0])), None)
    if other is None:
        return None
    tied_q = np.zeros_like(q)
    tied_q[[0, other]] = 1
    try:
        override = patch.object(type(agent), "get_q_values", return_value=tied_q)
        intercept = override.start()
    except (AttributeError, TypeError) as error:
        return {"available": False, "reason": str(error)}
    try:
        choice = int(agent.select_play(obs, rnd))
    finally:
        override.stop()
    return {"available": bool(intercept.call_count), "maxima": [0, other], "choice": choice}


def record_game(stream, model, agent_factory, hands, first, name, seed, fixture, cards):
    from danzero.encoding.tokenizer import tokenize_play, tokenize_state
    from danzero.engine.actions import play_type_of
    from danzero.engine.game import GuanDanRound

    rnd = GuanDanRound(level=2, hands=hands.copy(), first_player=first, team_levels=(2, 2))
    agents = [agent_factory() for _ in range(4)]
    for seat, agent in enumerate(agents):
        agent.reset(seat, 2)
        agent.notify_tribute([], anti_tribute_abs=None)
        agent.notify_start(rnd.state.hands[seat].copy())

    emit(stream, {"event": "game", "id": name, "seed": seed, "first": first,
                  "initial_hands": hands.tolist(), "fixture": fixture})
    obs = rnd.get_observation()
    for turn in range(3000):
        before = snapshot(rnd, obs)
        seat = before["seat"]
        agent = agents[seat]
        rows = np.asarray(obs.legal_plays).copy()
        if rows.ndim != 2 or rows.shape[1] != 80 or not len(rows):
            raise ValueError(f"{name}:{turn}: invalid candidate shape {rows.shape}")
        kinds = [play_type_of(row) for row in rows]
        calls = []

        def capture_forward(_, args, kwargs):
            inputs = dict(zip(FORWARD_ARGS, args))
            inputs.update(kwargs)
            if not {"token_ids", "hand", "action"} <= inputs.keys():
                raise ValueError(f"unexpected forward arguments {list(inputs)}")
            calls.append({"inputs": {key: tensor(value) for key, value in inputs.items()},
                          "embedding_ids": []})

        def capture_embedding(_, args):
            calls[-1]["embedding_ids"].append(tensor(args[0]))

        with model.register_forward_pre_hook(capture_forward, with_kwargs=True), \
                model.token_emb.register_forward_pre_hook(capture_embedding):
            q = np.asarray(agent.get_q_values(obs, rnd)).copy()
        if q.shape != (len(rows),) or not np.isfinite(q).all() or not calls or any(
                len(call["embedding_ids"]) != 1 for call in calls):
            raise ValueError(f"{name}:{turn}: incomplete scoring capture")

        selected = int(agent.select_play(obs, rnd))
        if selected not in range(len(rows)):
            raise ValueError(f"{name}:{turn}: invalid decision {selected}")
        index = selected
        offers = None
        if turn == 0 and fixture:
            _, kind, rank, labels = fixture
            counts = Counter(labels.split())
            physical = [counts[card] for card in cards]
            offers = [
                i for i, row in enumerate(rows)
                if row[:54].tolist() == physical and kinds[i] == kind
                and (rank is None or np.flatnonzero(row[65:]).tolist() == [RANKS.index(rank)])
            ]
            if offers:
                index = offers[0]
        tie = probe_tie(agent, obs, rnd, rows, q) if turn == 0 and fixture else None
        played = rows[index].copy()
        next_obs = rnd.step(index, obs)
        after = snapshot(rnd, next_obs)
        if after["done"] != (next_obs is None):
            raise ValueError(f"{name}:{turn}: terminal observation inconsistent")
        wind = bool(next_obs is not None and next_obs.is_leading
                    and next_obs.player == rnd.state.lead_player)
        for observer in agents:
            observer.observe_action(seat, played.copy(), wind)
        emit(stream, {
            "event": "turn", "turn": turn, "before": before, "after": after,
            "rows": rows.tolist(), "types": kinds, "q": q.tolist(), "selected": selected,
            "played": index, "new_trick_after": wind, "fixture_offers": offers,
            "forwards": calls, "controlled_tie": tie,
            "public_play_tokens": [int(token) for token in tokenize_play(played, seat, 0)],
            "public_initial_tokens": [int(token) for token in tokenize_state(2, [], [], seat)]
                                     if turn == 0 else None,
        })
        if after["done"]:
            if sorted(after["finish_order"]) != list(range(4)):
                raise ValueError(f"{name}: invalid final finish order")
            return turn + 1
        obs = next_obs
    raise RuntimeError(f"{name}: exceeded turn limit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "validation", "smoke"), required=True)
    args = parser.parse_args()
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ("Darwin", "arm64", (3, 12)):
        parser.error("requires native macOS ARM64 Python 3.12")
    if os.environ.get("PYTHONHASHSEED") != "42":
        parser.error("set PYTHONHASHSEED=42")
    root = args.upstream.resolve()
    checkpoint = root / CHECKPOINT
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain",
                                     "--untracked-files=all"], text=True)
    if commit != COMMIT or sha256(checkpoint) != WEIGHT or dirty:
        parser.error("expected a clean checkout of the pinned commit and original checkpoint")
    if args.output.exists():
        parser.error("choose a new output file")
    sys.path.insert(0, str(root))

    global np
    import numpy as np
    import torch
    from danzero.engine.cards import CARD_INT_TO_STR, deal_hands
    from danzero.eval.agents import create_agent_from_model
    from ui.ui_agent import AGENT_REGISTRY, _load_model

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, representation, extra = _load_model(dict(AGENT_REGISTRY["danlm_v1"], path=str(checkpoint)))
    model.cpu().eval()
    cards = [CARD_INT_TO_STR[i] for i in range(54)]
    minimum, start = {"dev": (800, 42000), "validation": (300, 1729000),
                      "smoke": (1, 42)}[args.split]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    with partial.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=3, mtime=0) as archive:
        import io
        with io.TextIOWrapper(archive, encoding="utf-8") as stream, torch.inference_mode():
            emit(stream, {
                "event": "header", "schema": SCHEMA, "split": args.split, "commit": commit,
                "weight_sha256": WEIGHT, "level": 2, "tribute_records": [], "card_names": cards,
                "python": platform.python_version(), "platform": platform.platform(),
                "runner_image": {key: os.environ.get(key) for key in ("ImageOS", "ImageVersion")},
                "dependencies": {name: version(name) for name in ("torch", "numpy", "onnxruntime")},
                "device": "cpu", "threads": 1, "seed": 42, "python_hash_seed": 42,
                "collector_sha256": sha256(Path(__file__)), "format_sha256": sha256(Path(__file__).with_name("common.py")),
            })
            natural = games = total = 0

            def collect(name, hands, first, seed=None, fixture=None):
                nonlocal games, total
                turns = record_game(stream, model, lambda: create_agent_from_model(model, representation, **extra),
                                    hands, first, name, seed, fixture, cards)
                games += 1
                total += turns
                print(f"{name}: {turns} original decisions", flush=True)
                return turns

            while natural < minimum and games < 100:
                seed = start + games
                natural += collect(f"deal-{seed}", np.asarray(deal_hands(seed=seed)), seed % 4, seed)
            if natural < minimum:
                raise RuntimeError(f"only collected {natural} natural decisions")
            if args.split == "dev":
                for fixture in FIXTURES:
                    collect(fixture[0], scripted_hands(fixture[3], cards, np.asarray(deal_hands(seed=42)).dtype), 0, fixture=fixture)
            emit(stream, {"event": "complete", "games": games, "turns": total, "natural_turns": natural})
    partial.replace(args.output)
    print(f"SHA256 {sha256(args.output)}  {args.output}")


if __name__ == "__main__":
    main()
