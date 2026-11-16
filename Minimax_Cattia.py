import math
import random
import time
from typing import List, Tuple, Optional, Dict

# Ký hiệu trên bàn cờ
EMPTY = "."
HUMAN = "X"  # Người chơi (Minimizing player)
AI = "O"     # Máy (Maximizing player)

# Bảng trọng số vị trí ưu tiên khu vực trung tâm bàn cờ 9x9
CENTER_WEIGHTS = [
    [1, 2, 3, 2, 1],
    [2, 4, 6, 4, 2],
    [3, 6, 9, 6, 3],
    [2, 4, 6, 4, 2],
    [1, 2, 3, 2, 1],
]


class TicTacToe9x9AI:
    def __init__(
        self,
        board_size: int = 9,
        win_length: int = 5,
        time_limit: float = 1.5,
        max_depth: int = 6,
        max_branch: int = 12,
    ):
        self.deadline = math.inf
        self.size = board_size
        self.win_length = win_length
        # Ngân sách thời gian mỗi nước (giây) và độ sâu tối đa của Iterative Deepening
        self.time_limit = time_limit
        self.max_depth = max_depth
        self.max_branch = max_branch
        self.timed_out = False
        self.nodes_visited = 0
        self.pruned_branches = 0
        self.cell_count = board_size * board_size
        self.full_mask = (1 << self.cell_count) - 1

        self.center_weights = [
            [12 - abs(r - board_size // 2) - abs(c - board_size // 2) for c in range(board_size)]
            for r in range(board_size)
        ]
        self.center_weights_flat = [
            self.center_weights[r][c]
            for r in range(board_size)
            for c in range(board_size)
        ]

        self.cell_bits = [1 << idx for idx in range(self.cell_count)]

        self.windows = self._generate_windows(win_length)
        self.lines_5 = self._generate_windows(5) if board_size == 5 else []

        self.win_masks: List[int] = []
        self.win_masks_by_cell: List[List[int]] = [[] for _ in range(self.cell_count)]
        for window in self.windows:
            mask = 0
            for r, c in window:
                mask |= self._bit(r, c)
            self.win_masks.append(mask)
            for r, c in window:
                self.win_masks_by_cell[r * board_size + c].append(mask)

        # (mask, bit đầu, bit cuối, mask 3 ô giữa) cho các đường 5 ô
        self.open_line_data: List[Tuple[int, int, int, int]] = []
        self.open_line_masks_by_cell: List[List[int]] = [[] for _ in range(self.cell_count)]
        for line in self.lines_5:
            mask = 0
            for r, c in line:
                mask |= self._bit(r, c)
            end0 = self._bit(*line[0])
            end4 = self._bit(*line[4])
            middle = 0
            for r, c in line[1:4]:
                middle |= self._bit(r, c)
            self.open_line_data.append((mask, end0, end4, middle))
            for r, c in line:
                self.open_line_masks_by_cell[r * board_size + c].append(mask)

        self.radius1_masks: List[int] = []
        self.radius2_masks: List[int] = []
        for r in range(board_size):
            for c in range(board_size):
                near1 = 0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < board_size and 0 <= nc < board_size:
                            near1 |= self._bit(nr, nc)
                near2 = 0
                for nr in range(max(0, r - 2), min(board_size, r + 3)):
                    for nc in range(max(0, c - 2), min(board_size, c + 3)):
                        if nr != r or nc != c:
                            near2 |= self._bit(nr, nc)
                self.radius1_masks.append(near1)
                self.radius2_masks.append(near2)

        rng = random.Random(0)
        # zobrist[0] cho HUMAN, zobrist[1] cho AI
        self.zobrist = [
            [rng.getrandbits(64) for _ in range(self.cell_count)]
            for _ in range(2)
        ]
        self.side_to_move_hash = rng.getrandbits(64)
        # hash -> (searched depth, score, node type: Exact/Alpha/Beta)
        self.transposition_table: Dict[int, Tuple[int, int, str]] = {}

    def _bit(self, r: int, c: int) -> int:
        return 1 << (r * self.size + c)

    def _index_to_coord(self, idx: int) -> Tuple[int, int]:
        return divmod(idx, self.size)

    def _board_to_bits(self, board: List[List[str]]) -> Tuple[int, int]:
        """Chuyển bàn cờ 2 chiều sang 2 bitboard: (bitboard của AI, bitboard của HUMAN)."""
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

    def _hash_bits(self, ai_bits: int, human_bits: int, is_maximizing: bool) -> int:
        board_hash = self.side_to_move_hash if is_maximizing else 0
        bits = ai_bits
        zobrist_ai = self.zobrist[1]
        while bits:
            lsb = bits & -bits
            board_hash ^= zobrist_ai[lsb.bit_length() - 1]
            bits ^= lsb
        bits = human_bits
        zobrist_human = self.zobrist[0]
        while bits:
            lsb = bits & -bits
            board_hash ^= zobrist_human[lsb.bit_length() - 1]
            bits ^= lsb
        return board_hash

    def _generate_windows(self, length: int) -> List[List[Tuple[int, int]]]:
        """Tạo danh sách tất cả các cửa sổ (ngang, dọc, chéo) có độ dài `length`."""
        windows = []
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for r in range(self.size):
            for c in range(self.size):
                for dr, dc in directions:
                    end_r = r + (length - 1) * dr
                    end_c = c + (length - 1) * dc
                    if 0 <= end_r < self.size and 0 <= end_c < self.size:
                        window = [(r + i * dr, c + i * dc) for i in range(length)]
                        windows.append(window)
        return windows

    def _winner_bits(
        self,
        ai_bits: int,
        human_bits: int,
        last_idx: Optional[int] = None,
    ) -> Optional[str]:
        """Kiểm tra thắng bằng bitboard.

        Nếu có `last_idx`, chỉ kiểm tra các mask đi qua ô vừa đánh:
        ``(bits & mask) == mask``.
        """
        if last_idx is not None:
            bit = self.cell_bits[last_idx]
            if ai_bits & bit:
                masks = self.win_masks_by_cell[last_idx]
                if any((ai_bits & mask) == mask for mask in masks):
                    return AI
            elif human_bits & bit:
                masks = self.win_masks_by_cell[last_idx]
                if any((human_bits & mask) == mask for mask in masks):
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
        """Kiểm tra người thắng; nếu có ``last_move`` thì chỉ quét các đường qua ô đó."""
        ai_bits, human_bits = self._board_to_bits(board)
        last_idx = None
        if last_move is not None:
            r, c = last_move
            last_idx = r * self.size + c
            if not ((ai_bits | human_bits) & self.cell_bits[last_idx]):
                return None
        return self._winner_bits(ai_bits, human_bits, last_idx)

    def _window_score_bits(self, ai_bits: int, human_bits: int, mask: int) -> int:
        weights = {0: 0, 1: 10, 2: 120, 3: 1800, 4: 25000, 5: 500000}
        ai_count = (ai_bits & mask).bit_count()
        human_count = (human_bits & mask).bit_count()
        if ai_count > 0 and human_count == 0:
            return weights.get(ai_count, 0)
        if human_count > 0 and ai_count == 0:
            return -int(weights.get(human_count, 0) * 1.15)
        return 0

    def _open_line_score_bits(
        self,
        ai_bits: int,
        human_bits: int,
        line_mask: int,
    ) -> int:
        if not self.open_line_data:
            return 0
        for mask, end0, end4, middle in self.open_line_data:
            if mask != line_mask:
                continue
            if (ai_bits | human_bits) & (end0 | end4):
                return 0
            ai_middle = (ai_bits & middle).bit_count()
            human_middle = (human_bits & middle).bit_count()
            empty_middle = 3 - ai_middle - human_middle
            if ai_middle == 3:
                return 50000
            if human_middle == 3:
                return -60000
            if ai_middle == 2 and empty_middle == 1:
                return 800
            if human_middle == 2 and empty_middle == 1:
                return -950
            return 0
        return 0

    def _heuristic_score_bits(self, ai_bits: int, human_bits: int) -> int:
        score = sum(
            self._window_score_bits(ai_bits, human_bits, mask)
            for mask in self.win_masks
        )
        if self.win_length == 4:
            score += sum(
                self._open_line_score_bits(ai_bits, human_bits, data[0])
                for data in self.open_line_data
            )
        bits = ai_bits
        while bits:
            lsb = bits & -bits
            score += self.center_weights_flat[lsb.bit_length() - 1]
            bits ^= lsb
        bits = human_bits
        while bits:
            lsb = bits & -bits
            score -= self.center_weights_flat[lsb.bit_length() - 1]
            bits ^= lsb
        return score

    def _heuristic_score(self, board: List[List[str]]) -> int:
        ai_bits, human_bits = self._board_to_bits(board)
        return self._heuristic_score_bits(ai_bits, human_bits)

    def _move_score_delta_bits(
        self,
        ai_bits: int,
        human_bits: int,
        idx: int,
        player: str,
    ) -> int:
        masks = self.win_masks_by_cell[idx]
        bit = self.cell_bits[idx]

        if player == AI:
            after_ai = ai_bits | bit
            delta = sum(
                self._window_score_bits(after_ai, human_bits, mask)
                - self._window_score_bits(ai_bits, human_bits, mask)
                for mask in masks
            )
        else:
            after_human = human_bits | bit
            delta = sum(
                self._window_score_bits(ai_bits, after_human, mask)
                - self._window_score_bits(ai_bits, human_bits, mask)
                for mask in masks
            )

        if self.win_length == 4:
            line_masks = self.open_line_masks_by_cell[idx]
            for mask in line_masks:
                before = self._open_line_score_bits(ai_bits, human_bits, mask)
                if player == AI:
                    after = self._open_line_score_bits(ai_bits | bit, human_bits, mask)
                else:
                    after = self._open_line_score_bits(ai_bits, human_bits | bit, mask)
                delta += after - before

        delta += self.center_weights_flat[idx] * (1 if player == AI else -1)
        return delta

    def _move_score_delta(self, board: List[List[str]], r: int, c: int, player: str) -> int:
        ai_bits, human_bits = self._board_to_bits(board)
        return self._move_score_delta_bits(ai_bits, human_bits, r * self.size + c, player)

    def _terminal_score(self, winner: Optional[str], depth: int) -> int:
        if winner == AI:
            return 1_000_000 + depth * 1000
        if winner == HUMAN:
            return -1_000_000 - depth * 1000
        return 0

    def evaluate_board(self, board: List[List[str]], depth: int = 0) -> int:
        """Tính lại điểm heuristics đầy đủ (dùng để khởi tạo điểm bàn cờ)."""
        ai_bits, human_bits = self._board_to_bits(board)
        winner = self._winner_bits(ai_bits, human_bits)
        if winner is not None:
            return self._terminal_score(winner, depth)
        return self._heuristic_score_bits(ai_bits, human_bits)

    def _would_win(self, bits: int, idx: int) -> bool:
        """Kiểm tra nhanh xem đánh vào ``idx`` có tạo thành đường thắng không."""
        bits |= self.cell_bits[idx]
        return any(
            (bits & mask) == mask
            for mask in self.win_masks_by_cell[idx]
        )

    def _creates_immediate_win(
        self, board: List[List[str]], r: int, c: int, player: str
    ) -> bool:
        ai_bits, human_bits = self._board_to_bits(board)
        bits = ai_bits if player == AI else human_bits
        return self._would_win(bits, r * self.size + c)

    def _winning_cells(self, bits: int, occupied: int) -> int:
        """Batch: quét một lượt toàn bộ cửa sổ thắng và trả về bitboard các ô
        trống mà nếu điền vào sẽ hoàn thành đường thắng ngay lập tức."""
        empty = self.full_mask & ~occupied
        winning = 0
        for mask in self.win_masks:
            missing = mask & ~bits
            if missing & (missing - 1):
                continue  # cửa sổ còn từ 2 ô trống trở lên
            if missing & empty:
                winning |= missing
        return winning

    def _candidate_mask(self, occupied: int) -> int:
        """Bitboard các ô tiềm năng: bán kính 2 quanh mọi quân đã đánh."""
        candidate = 0
        bits = occupied
        while bits:
            lsb = bits & -bits
            candidate |= self.radius2_masks[lsb.bit_length() - 1]
            bits ^= lsb
        return candidate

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

    def _ordered_moves_bits(
        self,
        ai_bits: int,
        human_bits: int,
        current_player: str,
        candidate_mask: Optional[int] = None,
    ) -> List[int]:
        """
        Sinh & sắp xếp nước đi trên candidate mask (bitboard) để tối đa hóa
        hiệu quả cắt tỉa Alpha-Beta:
        1. Có nước thắng ngay -> trả về luôn (short-circuit).
        2. Đối thủ sắp thắng -> chỉ xét các ô chặn.
        3. Còn lại: ưu tiên ô gần quân đã đánh và gần trung tâm bàn cờ.
        """
        if current_player == AI:
            own_bits, opponent_bits = ai_bits, human_bits
        else:
            own_bits, opponent_bits = human_bits, ai_bits

        occupied = ai_bits | human_bits
        empty = self.full_mask & ~occupied
        if not empty:
            return []

        # Short-circuit: thắng ngay lập tức.
        wins = self._winning_cells(own_bits, occupied)
        if wins:
            return [self._best_cell_by_center(wins)]

        # Short-circuit: buộc phải chặn đối thủ.
        blocks = self._winning_cells(opponent_bits, occupied)
        if blocks:
            block_indices: List[int] = []
            bits = blocks
            while bits:
                lsb = bits & -bits
                block_indices.append(lsb.bit_length() - 1)
                bits ^= lsb
            block_indices.sort(
                key=lambda i: self.center_weights_flat[i], reverse=True
            )
            return block_indices

        if candidate_mask is None:
            candidate_mask = self._candidate_mask(occupied)
        available = candidate_mask & empty
        if not available:
            available = empty

        move_candidates: List[Tuple[int, int]] = []
        bits = available
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            priority = self.center_weights_flat[idx]
            priority += (occupied & self.radius1_masks[idx]).bit_count() * 40
            move_candidates.append((priority, idx))
            bits ^= lsb

        move_candidates.sort(key=lambda item: item[0], reverse=True)
        return [idx for _, idx in move_candidates[: self.max_branch]]

    def get_ordered_moves(
        self, board: List[List[str]], current_player: str
    ) -> List[Tuple[int, int]]:
        ai_bits, human_bits = self._board_to_bits(board)
        return [
            self._index_to_coord(idx)
            for idx in self._ordered_moves_bits(ai_bits, human_bits, current_player)
        ]

    def minimax(
        self,
        ai_bits: int,
        human_bits: int,
        depth: int,
        alpha: float,
        beta: float,
        is_maximizing: bool,
        current_score: int,
        last_idx: Optional[int],
        board_hash: int,
        use_alpha_beta: bool = True,
        candidate_mask: Optional[int] = None,
    ) -> int:
        """Thuật toán Minimax kết hợp Cắt tỉa Alpha-Beta trên bitboard."""
        self.nodes_visited += 1
        # Kiểm tra deadline theo lô để giảm chi phí gọi time.perf_counter()
        if (self.nodes_visited & 1023) == 0 and time.perf_counter() > self.deadline:
            self.timed_out = True
            return current_score

        alpha_original = alpha
        beta_original = beta
        cached = self.transposition_table.get(board_hash)
        if cached is not None:
            cached_depth, cached_score, node_type = cached
            if cached_depth >= depth:
                if node_type == "Exact":
                    return cached_score
                if use_alpha_beta:
                    if node_type == "Alpha":
                        alpha = max(alpha, cached_score)
                    elif node_type == "Beta":
                        beta = min(beta, cached_score)
                    if alpha >= beta:
                        return cached_score

        # Điều kiện dừng: có người thắng/hòa hoặc chạm độ sâu giới hạn
        winner = self._winner_bits(ai_bits, human_bits, last_idx)
        if winner is not None:
            score = self._terminal_score(winner, depth)
            self.transposition_table[board_hash] = (depth, score, "Exact")
            return score
        if depth == 0:
            self.transposition_table[board_hash] = (depth, current_score, "Exact")
            return current_score

        current_player = AI if is_maximizing else HUMAN
        if candidate_mask is None:
            candidate_mask = self._candidate_mask(ai_bits | human_bits)
        moves = self._ordered_moves_bits(
            ai_bits, human_bits, current_player, candidate_mask
        )

        if is_maximizing:
            max_eval = -math.inf
            zobrist_ai = self.zobrist[1]
            for idx in moves:
                next_score = current_score + self._move_score_delta_bits(
                    ai_bits, human_bits, idx, AI
                )
                child_hash = board_hash ^ zobrist_ai[idx] ^ self.side_to_move_hash
                child_candidate = candidate_mask | self.radius2_masks[idx]
                eval_score = self.minimax(
                    ai_bits | self.cell_bits[idx],
                    human_bits,
                    depth - 1,
                    alpha,
                    beta,
                    False,
                    next_score,
                    idx,
                    child_hash,
                    use_alpha_beta,
                    child_candidate,
                )

                max_eval = max(max_eval, eval_score)
                alpha = max(alpha, eval_score)

                if self.timed_out:
                    break
                if use_alpha_beta and beta <= alpha:
                    self.pruned_branches += 1
                    break  # Cắt tỉa nhánh Beta
            score = int(max_eval)
        else:
            min_eval = math.inf
            zobrist_human = self.zobrist[0]
            for idx in moves:
                next_score = current_score + self._move_score_delta_bits(
                    ai_bits, human_bits, idx, HUMAN
                )
                child_hash = board_hash ^ zobrist_human[idx] ^ self.side_to_move_hash
                child_candidate = candidate_mask | self.radius2_masks[idx]
                eval_score = self.minimax(
                    ai_bits,
                    human_bits | self.cell_bits[idx],
                    depth - 1,
                    alpha,
                    beta,
                    True,
                    next_score,
                    idx,
                    child_hash,
                    use_alpha_beta,
                    child_candidate,
                )

                min_eval = min(min_eval, eval_score)
                beta = min(beta, eval_score)

                if self.timed_out:
                    break
                if use_alpha_beta and beta <= alpha:
                    self.pruned_branches += 1
                    break  # Cắt tỉa nhánh Alpha
            score = int(min_eval)

        # Không lưu/không dùng kết quả dở dang khi đã hết thời gian.
        if self.timed_out:
            return current_score

        if score <= alpha_original:
            node_type = "Beta"  # Upper bound
        elif score >= beta_original:
            node_type = "Alpha"  # Lower bound
        else:
            node_type = "Exact"

        previous = self.transposition_table.get(board_hash)
        if previous is None or depth >= previous[0]:
            self.transposition_table[board_hash] = (depth, score, node_type)
        return score

    def find_best_move(
        self,
        board: List[List[str]],
        use_alpha_beta: bool = True,
    ) -> Tuple[Optional[Tuple[int, int]], Dict]:
        """Tìm nước đi tối ưu nhất cho AI kèm thống kê thuật toán."""
        self.nodes_visited = 0
        self.pruned_branches = 0
        self.timed_out = False
        start_time = time.perf_counter()
        self.deadline = start_time + self.time_limit

        if len(self.transposition_table) > 1_000_000:
            self.transposition_table.clear()

        ai_bits, human_bits = self._board_to_bits(board)
        occupied = ai_bits | human_bits
        empty = self.full_mask & ~occupied

        if not empty:
            return None, {
                "best_move": None,
                "best_score": 0,
                "nodes_visited": 0,
                "pruned_branches": 0,
                "time_ms": 0.0,
                "depth": 0,
                "move_evaluations": {},
            }

        # Short-circuit: nếu có nước thắng ngay thì khỏi cần tìm kiếm.
        winning = self._winning_cells(ai_bits, occupied) & empty
        if winning:
            best_idx = self._best_cell_by_center(winning)
            win_score = self._terminal_score(AI, 0)
            best_move = self._index_to_coord(best_idx)
            return best_move, {
                "best_move": best_move,
                "best_score": win_score,
                "nodes_visited": 0,
                "pruned_branches": 0,
                "time_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "depth": 1,
                "move_evaluations": {best_move: win_score},
            }

        root_candidate = self._candidate_mask(occupied)
        moves = self._ordered_moves_bits(
            ai_bits, human_bits, AI, root_candidate
        )
        if not moves:
            return None, {
                "best_move": None,
                "best_score": 0,
                "nodes_visited": 0,
                "pruned_branches": 0,
                "time_ms": 0.0,
                "depth": 0,
                "move_evaluations": {},
            }

        current_score = self._heuristic_score_bits(ai_bits, human_bits)
        root_hash = self._hash_bits(ai_bits, human_bits, True)

        best_idx = moves[0]
        best_score = -math.inf
        completed_depth = 0
        move_evaluations: Dict[Tuple[int, int], int] = {}
        zobrist_ai = self.zobrist[1]

        for d in range(1, self.max_depth + 1):
            iteration_best_idx = best_idx
            iteration_best_score = -math.inf
            iteration_evaluations: Dict[int, int] = {}
            alpha = -math.inf
            beta = math.inf

            for idx in moves:
                if time.perf_counter() > self.deadline:
                    self.timed_out = True
                    break

                next_score = current_score + self._move_score_delta_bits(
                    ai_bits, human_bits, idx, AI
                )
                child_hash = root_hash ^ zobrist_ai[idx] ^ self.side_to_move_hash
                child_candidate = root_candidate | self.radius2_masks[idx]
                score = self.minimax(
                    ai_bits | self.cell_bits[idx],
                    human_bits,
                    d - 1,
                    alpha,
                    beta,
                    False,
                    next_score,
                    idx,
                    child_hash,
                    use_alpha_beta,
                    child_candidate,
                )

                if self.timed_out:
                    break

                iteration_evaluations[idx] = score
                if score > iteration_best_score:
                    iteration_best_score = score
                    iteration_best_idx = idx

                alpha = max(alpha, iteration_best_score)

            # Chỉ chốt kết quả khi đã đánh giá hết các nước đi và không timeout.
            if not self.timed_out and len(iteration_evaluations) == len(moves):
                best_idx = iteration_best_idx
                best_score = iteration_best_score
                completed_depth = d
                move_evaluations = {
                    self._index_to_coord(idx): score
                    for idx, score in iteration_evaluations.items()
                }
            else:
                break

        if completed_depth == 0:
            # Timeout ngay ở vòng đầu: dùng đánh giá tức thời cho nước dự phòng.
            best_score = current_score + self._move_score_delta_bits(
                ai_bits, human_bits, best_idx, AI
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        best_move = self._index_to_coord(best_idx) if best_idx is not None else None
        stats = {
            "best_move": best_move,
            "best_score": best_score,
            "nodes_visited": self.nodes_visited,
            "pruned_branches": self.pruned_branches,
            "time_ms": round(elapsed_ms, 2),
            "depth": completed_depth,
            "move_evaluations": move_evaluations,
        }
        return best_move, stats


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
    # Khởi tạo AI cho bàn cờ 9x9, điều kiện 5 ô liên tiếp thắng
    ai_engine = TicTacToe9x9AI(board_size=9, win_length=5)
    board = [[EMPTY for _ in range(9)] for _ in range(9)]

    print("=== TIC-TAC-TOE 9x9 (MINIMAX + ALPHA-BETA PRUNING + BITBOARD) ===")
    print("Bạn là 'X', AI là 'O'. Nhập tọa độ dạng: hàng cột (VD: 2 2)")

    while True:
        print_board(board)
        winner = ai_engine.check_winner(board)
        if winner:
            print(f"\n>>> KẾT THÚC: {'HÒA!' if winner == 'DRAW' else f'{winner} CHIẾN THẮNG!'} <<<")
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
        if ai_engine.check_winner(board):
            continue

        # Lượt AI (O)
        print("\nAI đang tính toán...")
        best_move, stats = ai_engine.find_best_move(board, use_alpha_beta=True)
        if best_move:
            ai_r, ai_c = best_move
            board[ai_r][ai_c] = AI
            print(
                f"-> AI đánh ô ({ai_r}, {ai_c}) | Điểm: {stats['best_score']} | "
                f"Số nút duyệt: {stats['nodes_visited']} | "
                f"Nhánh cắt tỉa: {stats['pruned_branches']} | "
                f"Thời gian: {stats['time_ms']} ms"
            )
