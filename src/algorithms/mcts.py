from __future__ import annotations

import math
import random
import time
from typing import Any, Optional



class RootChildStats:
    def __init__(self, move, wins, visits, win_rate, uct_score, prior):
        self.move = move
        self.wins = wins
        self.visits = visits
        self.win_rate = win_rate
        self.uct_score = uct_score
        self.prior = prior

class MCTSResult:
    # result output form
    def __init__(self, best_move, root_visits, tree_nodes, elapsed_ms, root_stats=None):
        self.best_move = best_move
        self.root_visits = root_visits
        self.tree_nodes = tree_nodes
        self.elapsed_ms = elapsed_ms
        self.root_stats = root_stats if root_stats is not None else []


class MCTSNode:
    __slots__ = (
        "state",
        "parent",
        "move",
        "player_just_moved",
        "prior",
        "children",
        "untried_moves",
        "untried_priors",
        "visits",
        "wins",
        "sum_sq",
    )

    def __init__(self, state: Any, parent: Optional["MCTSNode"] = None, move: Any = None, player_just_moved: Optional[int] = None, prior: float = 1.0, use_priors: bool = False, prior_decay: float = 0.35) -> None:
        self.state = state
        self.parent = parent
        self.move = move
        self.player_just_moved = player_just_moved
        self.prior = prior
        self.children: list[MCTSNode] = []
        self.visits: int = 0
        self.wins: float = 0.0
        self.sum_sq: float = 0.0

        self.untried_moves: Optional[list[Any]] = None
        self.untried_priors: list[float] = []

    def ensure_moves(self, use_priors: bool, prior_decay: float) -> None:
        if self.untried_moves is not None:
            return
        if self.state.is_terminal():
            self.untried_moves = []
            return
        if use_priors:
            ordered = self.state.ordered_moves()
            n = len(ordered)
            weights = [math.exp(-prior_decay * rank) for rank in range(n)]
            total_w = sum(weights) or 1.0
            self.untried_moves = list(reversed(ordered))
            self.untried_priors = list(reversed([w / total_w for w in weights]))
        else:
            self.untried_moves = list(self.state.legal_moves())

    def selection_score(self, exploration: float, variant: str = "uct") -> float:
        if self.visits == 0:
            return math.inf

        n_i = self.visits
        q_i = self.wins / n_i
        n_p = max(self.parent.visits if self.parent is not None else 1, 1)

        if variant == "uct":
            return q_i + exploration * math.sqrt(math.log(n_p) / n_i)
        elif variant == "no_sqrt":
            return q_i + exploration * (math.log(n_p) / n_i)
        elif variant == "no_ln":
            return q_i + exploration * math.sqrt(1.0 / n_i)
        elif variant == "linear":
            return q_i + exploration / n_i
        elif variant == "greedy":
            return q_i
        elif variant == "ucb1_tuned":
            ln_p = math.log(n_p)
            empirical_var = max(0.0, (self.sum_sq / n_i) - q_i * q_i)
            v_i = empirical_var + math.sqrt(2.0 * ln_p / n_i)
            # Standard UCB1-Tuned uses factor min(1/4, V_i); scale by exploration/sqrt(2) so c=sqrt(2) is canonical
            scale = exploration / math.sqrt(2.0)
            return q_i + scale * math.sqrt((ln_p / n_i) * min(0.25, v_i))
        elif variant == "puct":
            # AlphaZero-style PUCT: Q + c * P(s,a) * sqrt(N_p) / (1 + N_i)
            return q_i + exploration * self.prior * math.sqrt(n_p) / (1.0 + n_i)
        else:
            raise ValueError(f"Unknown UCT variant: {variant}")


def _simulate(
    state: Any,
    rollout_policy: str,
    rng: random.Random,
    max_rollout_steps: int,
    cutoff_steps: int,
) -> float:
    fast_fn = getattr(state, "fast_rollout", None)
    if fast_fn is not None:
        return fast_fn(
            policy=rollout_policy,
            rng=rng,
            max_steps=max_rollout_steps,
            cutoff_steps=cutoff_steps,
        )

    curr = state
    steps = 0

    if rollout_policy == "value_cutoff":
        while not curr.is_terminal() and steps < cutoff_steps:
            move = curr.rollout_move(rng)
            curr = curr.apply_move(move)
            steps += 1
        return curr.rollout_value(perspective=1)

    while not curr.is_terminal() and steps < max_rollout_steps:
        if rollout_policy == "heuristic":
            move = curr.rollout_move(rng)
        elif rollout_policy == "random":
            moves = curr.legal_moves()
            move = rng.choice(moves)
        else:
            raise ValueError(f"Unknown rollout policy: {rollout_policy}")
        curr = curr.apply_move(move)
        steps += 1

    w = curr.winner()
    if w is None:
        return curr.rollout_value(perspective=1) if rollout_policy == "heuristic" else 0.5
    if w == 0:
        return 0.5
    return 1.0 if w == 1 else 0.0


def _select_best_child(parent: MCTSNode, exploration: float, variant: str) -> MCTSNode:
    n_p = max(parent.visits, 1)
    ln_p = math.log(n_p) if variant in ("uct", "no_sqrt", "ucb1_tuned") else 0.0
    sqrt_p = math.sqrt(n_p) if variant == "puct" else 0.0
    tuned_scale = exploration / math.sqrt(2.0) if variant == "ucb1_tuned" else 0.0

    best_child = parent.children[0]
    best_score = -math.inf
    for ch in parent.children:
        n_i = ch.visits
        if n_i == 0:
            return ch
        q_i = ch.wins / n_i
        if variant == "uct":
            s = q_i + exploration * math.sqrt(ln_p / n_i)
        elif variant == "puct":
            s = q_i + exploration * ch.prior * sqrt_p / (1.0 + n_i)
        elif variant == "ucb1_tuned":
            emp_var = max(0.0, (ch.sum_sq / n_i) - q_i * q_i)
            v_i = emp_var + math.sqrt(2.0 * ln_p / n_i)
            s = q_i + tuned_scale * math.sqrt((ln_p / n_i) * min(0.25, v_i))
        elif variant == "no_sqrt":
            s = q_i + exploration * (ln_p / n_i)
        elif variant == "no_ln":
            s = q_i + exploration * math.sqrt(1.0 / n_i)
        elif variant == "linear":
            s = q_i + exploration / n_i
        elif variant == "greedy":
            s = q_i
        else:
            raise ValueError(f"Unknown UCT variant: {variant}")

        if s > best_score:
            best_score = s
            best_child = ch
    return best_child


def mcts_search(
    root_state: Any,
    iterations: int = 1000,
    exploration: float = math.sqrt(2.0),
    uct_variant: str = "uct",
    rollout_policy: str = "random",
    final_selection: str = "robust",
    seed: Optional[int] = None,
    max_rollout_steps: int = 100,
    cutoff_steps: int = 6,
    prior_decay: float = 0.35,
    tactical_root: bool = False,
    time_limit_ms: Optional[float] = None,
) -> MCTSResult:
    start = time.perf_counter()
    rng = random.Random(seed)
    use_priors = uct_variant == "puct"

    root = MCTSNode(root_state)
    root.ensure_moves(use_priors, prior_decay)
    if not root.untried_moves:
        raise RuntimeError("No legal moves available for MCTS search.")

    # Optional tactical root safeguard: take immediate win or block immediate loss
    if tactical_root and hasattr(root_state, "is_winning_move"):
        cur_p = root_state.current_player
        for m in root.untried_moves:
            if root_state.is_winning_move(m, cur_p):
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return MCTSResult(
                    best_move=m,
                    root_visits=1,
                    tree_nodes=1,
                    elapsed_ms=elapsed_ms,
                    root_stats=[RootChildStats(m, 1.0, 1, 1.0, 1.0, 1.0)],
                )
        for m in root.untried_moves:
            if root_state.is_winning_move(m, -cur_p):
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return MCTSResult(
                    best_move=m,
                    root_visits=1,
                    tree_nodes=1,
                    elapsed_ms=elapsed_ms,
                    root_stats=[RootChildStats(m, 0.5, 1, 0.5, 0.5, 1.0)],
                )

    tree_nodes = 1

    for i in range(iterations):
        if time_limit_ms is not None and i > 0 and (i & 15) == 0:
            if (time.perf_counter() - start) * 1000.0 >= time_limit_ms:
                break

        node = root

        while node.untried_moves is not None and not node.untried_moves and node.children:
            node = _select_best_child(node, exploration, uct_variant)

        node.ensure_moves(use_priors, prior_decay)
        if node.untried_moves:
            if use_priors:
                move = node.untried_moves.pop()
                prior = node.untried_priors.pop()
            else:
                idx = rng.randrange(len(node.untried_moves))
                node.untried_moves[idx], node.untried_moves[-1] = (
                    node.untried_moves[-1],
                    node.untried_moves[idx],
                )
                move = node.untried_moves.pop()
                prior = 1.0 / max(len(node.children) + len(node.untried_moves) + 1, 1)

            next_state = node.state.apply_move(move)
            child = MCTSNode(
                state=next_state,
                parent=node,
                move=move,
                player_just_moved=node.state.current_player,
                prior=prior,
            )
            node.children.append(child)
            node = child
            tree_nodes += 1

        # 3. Simulation (reward from player +1's perspective)
        reward_p1 = _simulate(
            node.state,
            rollout_policy=rollout_policy,
            rng=rng,
            max_rollout_steps=max_rollout_steps,
            cutoff_steps=cutoff_steps,
        )

        # 4. Backpropagation
        curr: Optional[MCTSNode] = node
        while curr is not None:
            curr.visits += 1
            if curr.player_just_moved is not None:
                r = reward_p1 if curr.player_just_moved == 1 else (1.0 - reward_p1)
                curr.wins += r
                curr.sum_sq += r * r
            curr = curr.parent

    if not root.children:
        raise RuntimeError("MCTS did not expand any child from root.")

    if final_selection == "robust":
        best_child = max(root.children, key=lambda ch: (ch.visits, ch.wins / max(ch.visits, 1)))
    elif final_selection == "max_winrate":
        best_child = max(root.children, key=lambda ch: (ch.wins / max(ch.visits, 1), ch.visits))
    else:
        raise ValueError(f"Unknown final_selection: {final_selection}")

    root_stats = [
        RootChildStats(
            move=ch.move,
            wins=ch.wins,
            visits=ch.visits,
            win_rate=ch.wins / ch.visits if ch.visits else 0.0,
            uct_score=ch.selection_score(exploration, uct_variant),
            prior=ch.prior,
        )
        for ch in sorted(root.children, key=lambda c: c.visits, reverse=True)
    ]

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return MCTSResult(
        best_move=best_child.move,
        root_visits=root.visits,
        tree_nodes=tree_nodes,
        elapsed_ms=elapsed_ms,
        root_stats=root_stats,
    )
