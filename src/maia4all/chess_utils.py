"""Chess board encoding, rating bins, and the 1,880-move Maia2 vocabulary."""

from __future__ import annotations

from typing import Mapping

import chess
import torch


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """Encode a board as the Maia2 18 x 8 x 8 float tensor."""

    piece_types = [
        chess.PAWN,
        chess.KNIGHT,
        chess.BISHOP,
        chess.ROOK,
        chess.QUEEN,
        chess.KING,
    ]
    tensor = torch.zeros((18, 8, 8), dtype=torch.float32)
    piece_indices = {piece: i for i, piece in enumerate(piece_types)}

    for piece_type in piece_types:
        for color in [chess.WHITE, chess.BLACK]:
            channel = piece_indices[piece_type] + (0 if color else 6)
            for square in board.pieces(piece_type, color):
                row, column = divmod(square, 8)
                tensor[channel, row, column] = 1.0

    if board.turn == chess.WHITE:
        tensor[12, :, :] = 1.0

    castling_rights = [
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    ]
    for index, has_right in enumerate(castling_rights):
        if has_right:
            tensor[13 + index, :, :] = 1.0

    if board.ep_square is not None:
        row, column = divmod(board.ep_square, 8)
        tensor[17, row, column] = 1.0

    return tensor


def create_elo_dict() -> dict[str, int]:
    labels = ["<1100"]
    labels.extend(f"{start}-{start + 99}" for start in range(1100, 2000, 100))
    labels.append(">=2000")
    return {label: index for index, label in enumerate(labels)}


def map_to_category(elo: int, elo_dict: dict[str, int] | None = None) -> int:
    if elo_dict is None:
        elo_dict = create_elo_dict()
    if elo < 1100:
        return elo_dict["<1100"]
    if elo >= 2000:
        return elo_dict[">=2000"]
    lower = (elo // 100) * 100
    return elo_dict[f"{lower}-{lower + 99}"]


def generate_pawn_promotions() -> list[str]:
    promotions: list[str] = []
    for file_name in "abcdefgh":
        for piece in "qrbn":
            promotions.append(f"{file_name}7{file_name}8{piece}")
        if file_name != "a":
            left_file = chr(ord(file_name) - 1)
            for piece in "qrbn":
                promotions.append(f"{file_name}7{left_file}8{piece}")
        if file_name != "h":
            right_file = chr(ord(file_name) + 1)
            for piece in "qrbn":
                promotions.append(f"{file_name}7{right_file}8{piece}")
    return promotions


def get_all_possible_moves() -> list[str]:
    """Return the exact 1,880-move vocabulary used by the Maia2 model."""

    moves: list[str] = []
    for rank in range(8):
        for file_index in range(8):
            square = chess.square(file_index, rank)
            for piece_type in (chess.QUEEN, chess.KNIGHT):
                board = chess.Board(None)
                board.set_piece_at(square, chess.Piece(piece_type, chess.WHITE))
                moves.extend(move.uci() for move in board.legal_moves)
    moves.extend(generate_pawn_promotions())
    return moves


def legal_move_mask(
    board: chess.Board, move_to_index: Mapping[str, int]
) -> torch.Tensor:
    mask = torch.zeros(len(move_to_index), dtype=torch.bool)
    indices = [move_to_index[move.uci()] for move in board.legal_moves]
    if not indices:
        raise ValueError(f"Position has no legal moves: {board.fen()}")
    mask[torch.tensor(indices, dtype=torch.long)] = True
    return mask
