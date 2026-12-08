"""Train Tic-Tac-Toe 9x9 (5-in-a-row) MCTS-PUCT heuristic & search weights via (1 + lambda)-ES.

Works identically on local machines (Windows/Linux/macOS) and Google Colab,
with automatic JSON checkpointing and resume support.

Usage:
    python -m train.train_w --weights models/tictactoe_weights.json --generations 30
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algorithms.mcts import mcts_search
from src.algorithms.minimax import alphabeta_search
from src.games.tictactoe import TicTacToeState

DEFAULT_TICTACTOE_WEIGHTS = {
    "generation": 0,
    "sigma": 0.25,
    "best_vs_ab": 0.0,
    "mcts": {
        "exploration_c": 1.414,
        "prior_decay": 0.35,
        "cutoff_steps": 4,
    },
    "tictactoe": {
        "open_4": 100000.0,
        "closed_4": 12000.0,
        "open_3": 8000.0,
        "closed_3": 600.0,
        "open_2": 300.0,
        "closed_2": 40.0,
        "atk_weight": 1.10,
        "tempo_own": 1.15,
        "tempo_opp": 1.25,
        "sigmoid_scale": 4000.0,
    },
}

BOUNDS = {
    "exploration_c": (0.3, 3.0),
    "prior_decay": (0.05, 1.5),
    "atk_weight": (0.7, 2.0),
    "tempo_own": (1.0, 1.8),
    "tempo_opp": (1.0, 2.0),
    "sigmoid_scale": (500.0, 20000.0),
}


def load_weights(path: Path) -> dict:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        # Ensure all expected keys exist if resuming from an older checkpoint
        merged = copy.deepcopy(DEFAULT_TICTACTOE_WEIGHTS)
        merged.update({k: v for k, v in data.items() if k not in ("mcts", "tictactoe")})
        merged["mcts"].update(data.get("mcts", {}))
        merged["tictactoe"].update(data.get("tictactoe", {}))
        return merged
    return copy.deepcopy(DEFAULT_TICTACTOE_WEIGHTS)


def save_weights(path: Path, weights: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(weights, indent=2), encoding="utf-8")
    tmp.replace(path)


def mutate_weights(parent: dict, sigma: float, rng: random.Random) -> dict:
    child = copy.deepcopy(parent)
    for section in ("mcts", "tictactoe"):
        for k, v in child[section].items():
            if k == "cutoff_steps":
                if rng.random() < 0.25:
                    child[section][k] = max(2, min(8, int(v) + rng.choice([-1, 1])))
                continue
            new_v = float(v) * math.exp(rng.gauss(0.0, sigma))
            if k in BOUNDS:
                lo, hi = BOUNDS[k]
                new_v = max(lo, min(hi, new_v))
            child[section][k] = round(new_v, 4)
    return child


def _play_one_game(task: dict) -> float:
    rng = random.Random(task["seed"])
    state = TicTacToeState(size=task["board_size"], win_length=5, candidate_radius=2)

    # Khai cuộc ngẫu nhiên 2 nước để không học vẹt 1 bàn cờ cố định
    for _ in range(2):
        moves = state.legal_moves()
        state = state.apply_move(rng.choice(moves))

    cand_side = task["cand_side"]
    while not state.is_terminal():
        if state.current_player == cand_side:
            w = task["cand_weights"]
            state.weights = w["tictactoe"]
            res = mcts_search(
                state,
                iterations=task["iterations"],
                exploration=w["mcts"]["exploration_c"],
                uct_variant="puct",
                rollout_policy="value_cutoff",
                cutoff_steps=int(w["mcts"]["cutoff_steps"]),
                prior_decay=w["mcts"]["prior_decay"],
                tactical_root=True,
                seed=rng.randint(0, 2**31 - 1),
            )
            move = res.best_move
        else:
            if task["opponent"] == "alphabeta":
                state.weights = None
                move = alphabeta_search(
                    state, depth=2, use_move_ordering=True, use_tt=True
                ).best_move
            else:
                w = task["parent_weights"]
                state.weights = w["tictactoe"]
                res = mcts_search(
                    state,
                    iterations=task["iterations"],
                    exploration=w["mcts"]["exploration_c"],
                    uct_variant="puct",
                    rollout_policy="value_cutoff",
                    cutoff_steps=int(w["mcts"]["cutoff_steps"]),
                    prior_decay=w["mcts"]["prior_decay"],
                    tactical_root=True,
                    seed=rng.randint(0, 2**31 - 1),
                )
                move = res.best_move
        state = state.apply_move(move)

    winner = state.winner()
    if winner == 0 or winner is None:
        return 0.5
    return 1.0 if winner == cand_side else 0.0


def evaluate_candidate(
    pool: ProcessPoolExecutor,
    cand: dict,
    parent: dict,
    games_per_opp: int,
    iterations: int,
    board_size: int,
    base_seed: int,
) -> tuple[float, float, float]:
    tasks = []
    for i in range(games_per_opp):
        side = 1 if i % 2 == 0 else -1
        for opp in ("parent", "alphabeta"):
            tasks.append(
                {
                    "cand_weights": cand,
                    "parent_weights": parent,
                    "opponent": opp,
                    "cand_side": side,
                    "iterations": iterations,
                    "board_size": board_size,
                    "seed": base_seed + i,
                }
            )
    scores = list(pool.map(_play_one_game, tasks))
    vs_parent = sum(scores[0::2]) / games_per_opp
    vs_ab = sum(scores[1::2]) / games_per_opp
    total = 0.5 * vs_parent + 0.5 * vs_ab
    return total, vs_parent, vs_ab


def train_loop(args: argparse.Namespace) -> None:
    weights_path = Path(args.weights)
    parent = load_weights(weights_path)
    sigma = float(parent.get("sigma", 0.25))
    rng = random.Random(args.seed + int(parent.get("generation", 0)))
    workers = args.workers or (os.cpu_count() or 2)

    print(
        f"Starting (1+{args.pop_size})-ES | board={args.size}x{args.size} | "
        f"it={args.iterations} | games={args.games}x2 | workers={workers} | "
        f"resume_gen={parent['generation']} | weights={weights_path}",
        flush=True,
    )

    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in range(args.generations):
                t0 = time.perf_counter()
                gen = int(parent["generation"]) + 1
                candidates = [mutate_weights(parent, sigma, rng) for _ in range(args.pop_size)]

                best_cand, best_total, best_p, best_ab = None, -1.0, 0.0, 0.0
                for idx, cand in enumerate(candidates):
                    total, vs_p, vs_ab = evaluate_candidate(
                        pool,
                        cand,
                        parent,
                        args.games,
                        args.iterations,
                        args.size,
                        base_seed=gen * 1000 + idx * 100,
                    )
                    if total > best_total:
                        best_cand, best_total, best_p, best_ab = cand, total, vs_p, vs_ab

                dt = time.perf_counter() - t0
                if best_cand is not None and best_p >= 0.55 and best_ab >= parent.get("best_vs_ab", 0.0) - 0.05:
                    parent = best_cand
                    parent["generation"] = gen
                    parent["best_vs_ab"] = round(best_ab, 4)
                    sigma = min(0.30, sigma * 1.05)
                    parent["sigma"] = round(sigma, 4)
                    save_weights(weights_path, parent)
                    print(
                        f"[Gen {gen:3d}] UPDATED! vs_parent={best_p:6.2%}, vs_AB={best_ab:6.2%}, "
                        f"sigma={sigma:.3f} ({dt:.1f}s)",
                        flush=True,
                    )
                else:
                    parent["generation"] = gen
                    sigma = max(0.04, sigma * 0.92)
                    parent["sigma"] = round(sigma, 4)
                    save_weights(weights_path, parent)
                    print(
                        f"[Gen {gen:3d}] kept parent (best vs_parent={best_p:6.2%}, vs_AB={best_ab:6.2%}), "
                        f"sigma={sigma:.3f} ({dt:.1f}s)",
                        flush=True,
                    )
    except KeyboardInterrupt:
        print(f"\nInterrupted by user. Latest checkpoint safely saved at: {weights_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Tic-Tac-Toe 9x9 (5-in-a-row) MCTS-PUCT heuristic weights.")
    ap.add_argument("--weights", default="models/tictactoe_weights.json")
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--pop-size", type=int, default=6)
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--size", type=int, default=9)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_loop(args)


if __name__ == "__main__":
    main()
