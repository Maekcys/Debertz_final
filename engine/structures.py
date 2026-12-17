from dataclasses import dataclass

from engine.enums import Rank, Suit


@dataclass(frozen=True, slots=True)
class Card:
    rank: Rank
    suit: Suit

    def __str__(self) -> str:
        return f"{self.rank} of {self.suit}"


@dataclass(frozen=True, slots=True)
class CombinationsResult:
    total_combo_points: int
    sequence_points: int
    bela_points: int
    has_bela: int
    num_terts: int
    num_poltina: int
    max_seq_len: int
    max_seq_top_rank: int


@dataclass(frozen=True, slots=True)
class HandFeatures:
    # Контекст торгов
    seat_pos: int
    bid_round: int
    is_dealer: int
    open_card_is_trump: int
    open_card_points: int

    # Козыри
    trump_count: int
    has_trump_J: int
    has_trump_9: int
    has_trump_A: int
    has_trump_10: int
    has_J_and_9: int
    trump_points: int
    trump_rank_sum: int

    # Побочные масти
    non_trump_points: int
    total_hand_points: int
    side_aces_count: int
    side_tens_count: int
    void_suits_count: int
    singleton_suits_count: int
    max_side_suit_len: int

    # Комбинации
    has_bela: int
    combo_points: int

    def to_dict(self) -> dict[str, int]:
        return {
            'seat_pos': self.seat_pos,
            'bid_round': self.bid_round,
            'is_dealer': self.is_dealer,
            'open_card_is_trump': self.open_card_is_trump,
            'open_card_points': self.open_card_points,
            'trump_count': self.trump_count,
            'has_trump_J': self.has_trump_J,
            'has_trump_9': self.has_trump_9,
            'has_trump_A': self.has_trump_A,
            'has_trump_10': self.has_trump_10,
            'has_J_and_9': self.has_J_and_9,
            'trump_points': self.trump_points,
            'trump_rank_sum': self.trump_rank_sum,
            'non_trump_points': self.non_trump_points,
            'total_hand_points': self.total_hand_points,
            'side_aces_count': self.side_aces_count,
            'side_tens_count': self.side_tens_count,
            'void_suits_count': self.void_suits_count,
            'singleton_suits_count': self.singleton_suits_count,
            'max_side_suit_len': self.max_side_suit_len,
            'has_bela': self.has_bela,
            'combo_points': self.combo_points,
        }


@dataclass(frozen=True, slots=True)
class RoundResult:
    trick_points: tuple[int, int]
    combo_points: tuple[int, int]
    total_scores: tuple[int, int]

