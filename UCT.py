import math
import random
import time
from typing import Dict, List, Optional, Tuple

# Ký hiệu trên bàn cờ
EMPTY = "."
HUMAN = "X"  # Người chơi
AI = "O"     # Máy

# Hằng số phần thưởng (theo góc nhìn của AI)
REWARD_WIN = 1.0
REWARD_DRAW = 0.5
REWARD_LOSE = 0.0


class _Node:
    """Một nút trong cây tìm kiếm MCTS/UCT."""

    __slots__ = (
        "ai_bits",
        "human_bits",
        "player",
        "last_idx",
        "parent",
        "move",
        "depth",
        "children",
        "untried",
        "visits",
        "wins",
        "terminal",
        "winner",
    )

    def __init__(
        self,
        ai_bits: int,
        human_bits: int,
        player: str,
        last_idx: Optional[int],
        parent: Optional["_Node"] = None,
        move: Optional[int] = None,
        depth: int = 0,
    ):
        self.ai_bits = ai_bits
        self.human_bits = human_bits
        self.player = player
        self.last_idx = last_idx
        self.parent = parent
        self.move = move
        self.depth = depth
        self.children: List["_Node"] = []
        self.untried: List[int] = []
        self.visits = 0
        self.wins = 0.0
        self.terminal = False
        self.winner: Optional[str] = None


class TicTacToe9x9UCT:
    """
    Tìm nước đi tối ưu bằng UCT (Upper Confidence bounds applied to Trees) -
    một biến thể của Monte Carlo Tree Search (MCTS).

    Có thể dùng thay thế trực tiếp cho ``TicTacToe9x9AI`` (Minimax + Alpha-Beta)
    trong ``Minimax_Cattia.py`` vì giữ nguyên giao diện công khai:
    ``find_best_move(board)`` và ``check_winner(board)``.

    Bốn pha lặp lại của UCT:
        1. Selection   : đi xuống cây theo công thức UCB1.
        2. Expansion   : mở rộng một nút lá chưa được thử.
        3. Simulation  : chơi ngẫu nhiên có định hướng tới khi kết thúc.
        4. Backprop    : cập nhật thống kê thắng/thua ngược lên gốc.
    """

    def __init__(
        self,
        board_size: int = 9,
        win_length: int = 5,
        time_limit: float = 1.5,
        max_iterations: int = 200000,
        exploration: float = 1.414,
        rollout_depth: int = 30,
        max_branch: int = 20,
        max_depth: int = 6,  # giữ để tương thích, UCT không cần độ sâu cố định
    ):
        self.size = board_size
        self.win_length = win_length
        self.time_limit = time_limit
        self.max_iterations = max_iterations
        self.exploration = exploration
        self.rollout_depth = rollout_depth
        self.max_branch = max_branch
        self.max_depth = max_depth  # không dùng, chỉ để tương thích tham số

        self.cell_count = board_size * board_size
        self.full_mask = (1 << self.cell_count) - 1
        self.cell_bits = [1 << idx for idx in range(self.cell_count)]

        self.center_weights_flat = [
            12 - abs(r - board_size // 2) - abs(c - board_size // 2)
            for r in range(board_size)
            for c in range(board_size)
        ]

        self.windows = self._generate_windows(win_length)
        self.win_masks: List[int] = []
        self.win_masks_by_cell: List[List[int]] = [[] for _ in range(self.cell_count)]
        for window in self.windows:
            mask = 0
            for r, c in window:
                mask |= self._bit(r, c)
            self.win_masks.append(mask)
            for r, c in window:
                self.win_masks_by_cell[r * board_size + c].append(mask)

        # Bitboard các ô lân cận (bán kính 1) quanh mỗi ô.
        self.radius1_masks: List[int] = []
        for r in range(board_size):
            for c in range(board_size):
                near = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < board_size and 0 <= nc < board_size:
                            near |= self._bit(nr, nc)
                self.radius1_masks.append(near)

        self.rng = random.Random()

        # Thống kê lần tìm kiếm gần nhất.
        self.iterations = 0
        self.nodes_created = 0
        self.max_tree_depth = 0
        self.timed_out = False

    # ------------------------------------------------------------------
    # Tiện ích bàn cờ / bitboard
    # ------------------------------------------------------------------
    def _bit(self, r: int, c: int) -> int:
        return 1 << (r * self.size + c)

    def _index_to_coord(self, idx: int) -> Tuple[int, int]:
        return divmod(idx, self.size)

    def _board_to_bits(self, board: List[List[str]]) -> Tuple[int, int]:
        """Chuyển bàn cờ 2 chiều sang 2 bitboard: (bitboard AI, bitboard HUMAN)."""
        ai_bits = 0
        human_bits = 0
        for r in range(self.size):
            row = board[r]
            base = r * self.size
            for c in range(self.size):
                piece = row[c]
                if piece == AI:
                    ai_bits |= 1 << (base + c)
                elif piece == HUMAN:
                    human_bits |= 1 << (base + c)
        return ai_bits, human_bits

    def _generate_windows(self, length: int) -> List[List[Tuple[int, int]]]:
        """Sinh tất cả các cửa sổ thắng (ngang, dọc, chéo) độ dài ``length``."""
        windows = []
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for r in range(self.size):
            for c in range(self.size):
                for dr, dc in directions:
                    end_r = r + (length - 1) * dr
                    end_c = c + (length - 1) * dc
                    if 0 <= end_r < self.size and 0 <= end_c < self.size:
                        windows.append(
                            [(r + i * dr, c + i * dc) for i in range(length)]
                        )
        return windows

    def _winner_bits(
        self,
        ai_bits: int,
        human_bits: int,
        last_idx: Optional[int] = None,
    ) -> Optional[str]:
        """Kiểm tra thắng bằng bitboard; chỉ quét các đường đi qua ``last_idx``."""
        if last_idx is not None:
            bit = self.cell_bits[last_idx]
            if ai_bits & bit:
                for mask in self.win_masks_by_cell[last_idx]:
                    if (ai_bits & mask) == mask:
                        return AI
            elif human_bits & bit:
                for mask in self.win_masks_by_cell[last_idx]:
                    if (human_bits & mask) == mask:
                        return HUMAN
            else:
                return None
        else:
            for mask in self.win_masks:
                if (ai_bits & mask) == mask:
                    return AI
                if (human_bits & mask) == mask:
                    return HUMAN

        if (ai_bits | human_bits) == self.full_mask:
            return "DRAW"
        return None

    def check_winner(
        self,
        board: List[List[str]],
        last_move: Optional[Tuple[int, int]] = None,
    ) -> Optional[str]:
        """Kiểm tra người thắng; nếu có ``last_move`` chỉ quét các đường qua ô đó."""
        ai_bits, human_bits = self._board_to_bits(board)
        last_idx = None
        if last_move is not None:
            r, c = last_move
            last_idx = r * self.size + c
            if not ((ai_bits | human_bits) & self.cell_bits[last_idx]):
                return None
        return self._winner_bits(ai_bits, human_bits, last_idx)

    def _would_win(self, bits: int, idx: int) -> bool:
        """Đánh vào ``idx`` có tạo thành đường thắng ngay không."""
        bits |= self.cell_bits[idx]
        for mask in self.win_masks_by_cell[idx]:
            if (bits & mask) == mask:
                return True
        return False

    def _winning_cells(self, bits: int, occupied: int) -> int:
        """Bitboard các ô trống mà điền vào sẽ thắng ngay."""
        empty = self.full_mask & ~occupied
        winning = 0
        for mask in self.win_masks:
            missing = mask & ~bits
            if missing & (missing - 1):
                continue  # còn từ 2 ô trống trở lên
            if missing & empty:
                winning |= missing
        return winning

    def _best_cell_by_center(self, cells: int) -> int:
        """Chọn ô có trọng số trung tâm cao nhất trong một bitboard."""
        best_idx = -1
        best_weight = -1
        while cells:
            lsb = cells & -cells
            idx = lsb.bit_length() - 1
            weight = self.center_weights_flat[idx]
            if weight > best_weight:
                best_weight = weight
                best_idx = idx
            cells ^= lsb
        return best_idx

    def _candidate_indices(self, occupied: int) -> List[int]:
        """Các ô trống lân cận (bán kính 1) quanh mọi quân đã đánh."""
        candidate = 0
        bits = occupied
        while bits:
            lsb = bits & -bits
            candidate |= self.radius1_masks[lsb.bit_length() - 1]
            bits ^= lsb

        available = candidate & ~occupied & self.full_mask
        if not available:
            available = self.full_mask & ~occupied

        result: List[int] = []
        while available:
            lsb = available & -available
            result.append(lsb.bit_length() - 1)
            available ^= lsb
        return result

    def _bitmask_to_indices(self, mask: int) -> List[int]:
        result: List[int] = []
        while mask:
            lsb = mask & -mask
            result.append(lsb.bit_length() - 1)
            mask ^= lsb
        return result

    # ------------------------------------------------------------------
    # Rollout (simulation)
    # ------------------------------------------------------------------
    def _rollout_policy(
        self,
        ai_bits: int,
        human_bits: int,
        player: str,
        candidates: List[int],
    ) -> int:
        """
        Chính sách rollout có định hướng:
            1. Thắng ngay nếu có.
            2. Chặn đối thủ nếu đối thủ sắp thắng.
            3. Ngược lại chọn ngẫu nhiên có trọng số ưu tiên trung tâm.
        """
        if player == AI:
            own_bits, opp_bits = ai_bits, human_bits
        else:
            own_bits, opp_bits = human_bits, ai_bits

        for idx in candidates:
            if self._would_win(own_bits, idx):
                return idx
        for idx in candidates:
            if self._would_win(opp_bits, idx):
                return idx

        weights = [self.center_weights_flat[idx] + 1 for idx in candidates]
        return self.rng.choices(candidates, weights=weights, k=1)[0]

    def _heuristic_reward(self, ai_bits: int, human_bits: int) -> str:
        """Đánh giá nhanh thế cờ khi rollout bị cắt ngang."""
        score = 0
        for mask in self.win_masks:
            ai_count = (ai_bits & mask).bit_count()
            human_count = (human_bits & mask).bit_count()
            if ai_count and not human_count:
                score += (10, 120, 1800, 25000, 500000)[min(ai_count, 5) - 1]
            elif human_count and not ai_count:
                score -= (10, 120, 1800, 25000, 500000)[min(human_count, 5) - 1]

        if score > 1500:
            return AI
        if score < -1500:
            return HUMAN
        return "DRAW"

    def _rollout(
        self,
        ai_bits: int,
        human_bits: int,
        player: str,
        last_idx: Optional[int],
    ) -> str:
        """Chơi ngẫu nhiên có định hướng từ trạng thái lá; trả về kết quả."""
        for _ in range(self.rollout_depth):
            winner = self._winner_bits(ai_bits, human_bits, last_idx)
            if winner is not None:
                return winner

            candidates = self._candidate_indices(ai_bits | human_bits)
            if not candidates:
                return "DRAW"

            move = self._rollout_policy(ai_bits, human_bits, player, candidates)
            bit = self.cell_bits[move]
            if player == AI:
                ai_bits |= bit
                player = HUMAN
            else:
                human_bits |= bit
                player = AI
            last_idx = move

        winner = self._winner_bits(ai_bits, human_bits, last_idx)
        if winner is not None:
            return winner
        return self._heuristic_reward(ai_bits, human_bits)

    # ------------------------------------------------------------------
    # Cây UCT
    # ------------------------------------------------------------------
    def _create_node(
        self,
        ai_bits: int,
        human_bits: int,
        player: str,
        last_idx: Optional[int],
        parent: Optional[_Node] = None,
        move: Optional[int] = None,
        depth: int = 0,
    ) -> _Node:
        node = _Node(ai_bits, human_bits, player, last_idx, parent, move, depth)
        winner = self._winner_bits(ai_bits, human_bits, last_idx)
        if winner is not None:
            node.terminal = True
            node.winner = winner
        else:
            occupied = ai_bits | human_bits
            moves = self._candidate_indices(occupied)
            if len(moves) > self.max_branch:
                # Sắp xếp tăng dần để ``pop()`` lấy ô trung tâm nhất trước.
                moves.sort(key=lambda i: self.center_weights_flat[i])
                moves = moves[-self.max_branch:]
            node.untried = moves

        self.nodes_created += 1
        if depth > self.max_tree_depth:
            self.max_tree_depth = depth
        return node

    def _select_child(self, node: _Node) -> _Node:
        """Chọn con theo công thức UCB1 (cân bằng khai thác / khám phá)."""
        log_visits = math.log(node.visits) if node.visits > 0 else 0.0
        best_child = node.children[0]
        best_value = -math.inf

        for child in node.children:
            if child.visits == 0:
                return child
            exploit = child.wins / child.visits
            if node.player == HUMAN:
                exploit = 1.0 - exploit  # HUMAN muốn giảm phần thưởng của AI
            explore = self.exploration * math.sqrt(log_visits / child.visits)
            value = exploit + explore
            if value > best_value:
                best_value = value
                best_child = child

        return best_child

    @staticmethod
    def _reward_of(winner: str) -> float:
        if winner == AI:
            return REWARD_WIN
        if winner == HUMAN:
            return REWARD_LOSE
        return REWARD_DRAW

    def _backpropagate(self, node: Optional[_Node], reward: float) -> None:
        while node is not None:
            node.visits += 1
            node.wins += reward
            node = node.parent

    def _root_moves(self, ai_bits: int, human_bits: int) -> List[int]:
        """Sinh danh sách nước đi gốc, ưu tiên thắng/chặn ngay lập tức."""
        occupied = ai_bits | human_bits
        empty = self.full_mask & ~occupied

        ai_wins = self._winning_cells(ai_bits, occupied) & empty
        if ai_wins:
            return [self._best_cell_by_center(ai_wins)]

        human_wins = self._winning_cells(human_bits, occupied) & empty
        if human_wins:
            return self._bitmask_to_indices(human_wins)

        moves = self._candidate_indices(occupied)
        if len(moves) > self.max_branch:
            moves.sort(key=lambda i: self.center_weights_flat[i])
            moves = moves[-self.max_branch:]
        return moves

    def find_best_move(
        self,
        board: List[List[str]],
        use_alpha_beta: bool = True,  # giữ tham số để tương thích Minimax
    ) -> Tuple[Optional[Tuple[int, int]], Dict]:
        """
        Tìm nước đi tốt nhất cho AI bằng UCT và trả về (nước đi, thống kê).

        Giữ nguyên định dạng ``stats`` của ``Minimax_Cattia.py`` để có thể
        thay thế trực tiếp.
        """
        start_time = time.perf_counter()
        deadline = start_time + self.time_limit
        self.iterations = 0
        self.nodes_created = 0
        self.max_tree_depth = 0
        self.timed_out = False

        ai_bits, human_bits = self._board_to_bits(board)
        occupied = ai_bits | human_bits

        if occupied == self.full_mask:
            return None, self._empty_stats(start_time)

        # Nước mở màn tối ưu trên bàn trống: đánh vào chính giữa.
        if occupied == 0:
            center_idx = (self.size // 2) * self.size + self.size // 2
            best_move = self._index_to_coord(center_idx)
            return best_move, {
                "best_move": best_move,
                "best_score": 100,
                "nodes_visited": 0,
                "pruned_branches": 0,
                "time_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "depth": 1,
                "move_evaluations": {best_move: 100},
                "iterations": 0,
                "win_rate": 1.0,
            }

        root_moves = self._root_moves(ai_bits, human_bits)
        if not root_moves:
            return None, self._empty_stats(start_time)

        # Thắng ngay: không cần tìm kiếm.
        ai_wins = self._winning_cells(ai_bits, occupied) & (self.full_mask & ~occupied)
        if ai_wins:
            best_idx = self._best_cell_by_center(ai_wins)
            best_move = self._index_to_coord(best_idx)
            return best_move, {
                "best_move": best_move,
                "best_score": 100,
                "nodes_visited": 0,
                "pruned_branches": 0,
                "time_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "depth": 1,
                "move_evaluations": {best_move: 100},
                "iterations": 0,
                "win_rate": 1.0,
            }

        root = _Node(ai_bits, human_bits, AI, None, None, None, 0)
        root.untried = sorted(
            root_moves, key=lambda i: self.center_weights_flat[i]
        )
        self.nodes_created = 1

        while self.iterations < self.max_iterations:
            if (self.iterations & 63) == 0 and time.perf_counter() > deadline:
                self.timed_out = True
                break

            node = root

            # 1 + 2. Selection & Expansion
            while True:
                if node.terminal:
                    break
                if node.untried:
                    move = node.untried.pop()
                    bit = self.cell_bits[move]
                    if node.player == AI:
                        child = self._create_node(
                            node.ai_bits | bit,
                            node.human_bits,
                            HUMAN,
                            move,
                            node,
                            move,
                            node.depth + 1,
                        )
                    else:
                        child = self._create_node(
                            node.ai_bits,
                            node.human_bits | bit,
                            AI,
                            move,
                            node,
                            move,
                            node.depth + 1,
                        )
                    node.children.append(child)
                    node = child
                    break
                if not node.children:
                    break
                node = self._select_child(node)

            # 3. Simulation
            if node.terminal:
                winner = node.winner
            else:
                winner = self._rollout(
                    node.ai_bits, node.human_bits, node.player, node.last_idx
                )

            # 4. Backpropagation
            self._backpropagate(node, self._reward_of(winner))
            self.iterations += 1

        # Chọn nước đi theo "robust child": nhiều lượt thăm nhất.
        best_child: Optional[_Node] = None
        for child in root.children:
            if best_child is None:
                best_child = child
                continue
            child_rate = child.wins / child.visits if child.visits else 0.0
            best_rate = best_child.wins / best_child.visits if best_child.visits else 0.0
            if (child.visits, child_rate) > (best_child.visits, best_rate):
                best_child = child

        if best_child is None:
            # Hết thời gian trước khi mở rộng được nút nào: chọn theo trung tâm.
            best_idx = max(
                root_moves, key=lambda i: self.center_weights_flat[i]
            )
        else:
            best_idx = best_child.move

        best_move = self._index_to_coord(best_idx)

        move_evaluations: Dict[Tuple[int, int], float] = {}
        for child in root.children:
            if child.visits:
                rate = child.wins / child.visits
                move_evaluations[self._index_to_coord(child.move)] = round(
                    rate * 100, 2
                )

        best_rate = (
            best_child.wins / best_child.visits
            if best_child is not None and best_child.visits
            else 0.0
        )

        stats = {
            "best_move": best_move,
            "best_score": int(round(best_rate * 100)),
            "nodes_visited": self.iterations,
            "pruned_branches": 0,
            "time_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "depth": self.max_tree_depth,
            "move_evaluations": move_evaluations,
            "iterations": self.iterations,
            "win_rate": round(best_rate, 4),
        }
        return best_move, stats

    def _empty_stats(self, start_time: float) -> Dict:
        return {
            "best_move": None,
            "best_score": 0,
            "nodes_visited": 0,
            "pruned_branches": 0,
            "time_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "depth": 0,
            "move_evaluations": {},
            "iterations": 0,
            "win_rate": 0.0,
        }

    def get_ordered_moves(
        self, board: List[List[str]], current_player: str
    ) -> List[Tuple[int, int]]:
        """Trả về danh sách nước đi tiềm năng đã sắp xếp (dùng cho gợi ý UI)."""
        ai_bits, human_bits = self._board_to_bits(board)
        occupied = ai_bits | human_bits
        moves = self._candidate_indices(occupied)
        moves.sort(key=lambda i: self.center_weights_flat[i], reverse=True)
        return [self._index_to_coord(idx) for idx in moves]


# Alias để có thể thay thế trực tiếp lớp Minimax mà không phải sửa chỗ import.
TicTacToe9x9AI = TicTacToe9x9UCT


# ==========================================
# CHƯƠNG TRÌNH CHẠY THỬ TRÊN CONSOLE
# ==========================================
def print_board(board: List[List[str]]):
    size = len(board)
    print("\n    " + "   ".join(str(c) for c in range(size)))
    separator = "  +" + "---+" * size
    print(separator)
    for r, row in enumerate(board):
        print(f"{r} | " + " | ".join(row) + " |")
        print(separator)


if __name__ == "__main__":
    ai_engine = TicTacToe9x9UCT(board_size=9, win_length=5)
    board = [[EMPTY for _ in range(9)] for _ in range(9)]

    print("=== TIC-TAC-TOE 9x9 (UCT / MONTE CARLO TREE SEARCH) ===")
    print("Bạn là 'X', AI là 'O'. Nhập tọa độ dạng: hàng cột (VD: 2 2)")

    while True:
        print_board(board)
        winner = ai_engine.check_winner(board)
        if winner:
            print(
                f"\n>>> KẾT THÚC: "
                f"{'HÒA!' if winner == 'DRAW' else f'{winner} CHIẾN THẮNG!'} <<<"
            )
            break

        # Lượt người chơi (X)
        try:
            user_input = input("\nLượt của bạn (hàng cột): ").strip().split()
            if len(user_input) != 2:
                print("Vui lòng nhập đúng 2 số: hàng và cột (từ 0 đến 8).")
                continue
            r, c = map(int, user_input)
            if not (0 <= r < 9 and 0 <= c < 9) or board[r][c] != EMPTY:
                print("Ô không hợp lệ hoặc đã có quân cờ!")
                continue
        except ValueError:
            print("Đầu vào không hợp lệ!")
            continue

        board[r][c] = HUMAN
        if ai_engine.check_winner(board, (r, c)):
            continue

        # Lượt AI (O)
        print("\nAI đang tính toán...")
        best_move, stats = ai_engine.find_best_move(board)
        if best_move:
            ai_r, ai_c = best_move
            board[ai_r][ai_c] = AI
            print(
                f"-> AI đánh ô ({ai_r}, {ai_c}) | Tỉ lệ thắng ước tính: "
                f"{stats['best_score']}% | Số vòng lặp: {stats['iterations']} | "
                f"Độ sâu cây: {stats['depth']} | "
                f"Thời gian: {stats['time_ms']} ms"
            )
