from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

# SUITS = ('♠', '♥', '♦', '♣')
SUITS = ('Spade', 'Hearts', 'Diamond', 'Club')
RANKS = ('7', '8', '9', '10', 'J', 'Q', 'K', 'A')

# Очки карт
TRUMP_POINTS: Dict[str, int] = {
    'J': 20, '9': 14, 'A': 11, '10': 10,
    'K': 4, 'Q': 3, '8': 0, '7': 0
}

NON_TRUMP_POINTS: Dict[str, int] = {
    'A': 11, '10': 10, 'K': 4, 'Q': 3,
    'J': 2, '9': 0, '8': 0, '7': 0
}

# Порядок старшинства во взятке (чем больше индекс, тем старше карта)
TRUMP_RANK: Dict[str, int] = {
    '7': 0, '8': 1, 'Q': 2, 'K': 3,
    '10': 4, 'A': 5, '9': 6, 'J': 7
}

NON_TRUMP_RANK: Dict[str, int] = {
    '7': 0, '8': 1, '9': 2, 'J': 3,
    'Q': 4, 'K': 5, '10': 6, 'A': 7
}

# Порядок карт для поиска комбинаций (Терц, Полтина)
SEQUENCE_INDEX: Dict[str, int] = {r: i for i, r in enumerate(RANKS)}


@dataclass(frozen=True)
class Card:
    rank: str
    suit: str

    def __str__(self) -> str:
        return f"{self.rank}{self.suit}"


def create_deck() -> List[Card]:
    """Создает стандартную колоду из 32 карт."""
    return [Card(rank, suit) for suit in SUITS for rank in RANKS]


def get_card_points(card: Card, trump: str) -> int:
    """Возвращает количество очков, которое дает карта при заданном козыре."""
    if card.suit == trump:
        return TRUMP_POINTS[card.rank]
    return NON_TRUMP_POINTS[card.rank]


def compare_cards(card1: Card, card2: Card, lead_suit: str, trump: str) -> Card:
    """
    Определяет, какая из двух карт побеждает в сравнении.
    card1 — текущая старшая карта на столе, card2 — новая сыгранная карта.
    """
    if card1.suit == card2.suit:
        rank_table = TRUMP_RANK if card1.suit == trump else NON_TRUMP_RANK
        return card1 if rank_table[card1.rank] > rank_table[card2.rank] else card2

    # Разные масти: козырь бьет некозырь
    if card1.suit == trump:
        return card1
    if card2.suit == trump:
        return card2

    # Ни одна не козырь: побеждает карта в масть захода
    if card1.suit == lead_suit:
        return card1
    if card2.suit == lead_suit:
        return card2

    return card1


def find_combinations(hand: List[Card], trump: str) -> Dict[str, object]:
    """
    Ищет комбинации на руке:
    - Терц (3 подряд одной масти): +20
    - Полтина / Берц (4 подряд одной масти): +50
    - Бела (K + Q козырной масти): +20
    """
    sequences = []  # (points, length, top_rank_idx, suit)
    by_suit: Dict[str, List[Card]] = {s: [] for s in SUITS}
    for card in hand:
        by_suit[card.suit].append(card)

    for suit, cards in by_suit.items():
        if len(cards) < 3:
            continue
        indices = sorted(SEQUENCE_INDEX[c.rank] for c in cards)
        
        # Поиск непрерывных цепочек
        run = [indices[0]]
        for idx in indices[1:]:
            if idx == run[-1] + 1:
                run.append(idx)
            else:
                if len(run) >= 3:
                    pts = 50 if len(run) >= 4 else 20
                    sequences.append((pts, len(run), run[-1], suit))
                run = [idx]
        if len(run) >= 3:
            pts = 50 if len(run) >= 4 else 20
            sequences.append((pts, len(run), run[-1], suit))

    # Проверка Белы (козырные K и Q)
    trump_ranks = {c.rank for c in by_suit[trump]}
    has_bela = int('K' in trump_ranks and 'Q' in trump_ranks)
    bela_points = 20 if has_bela else 0

    seq_points = sum(item[0] for item in sequences)
    max_seq_len = max((item[1] for item in sequences), default=0)
    max_seq_top = max((item[2] for item in sequences), default=-1)

    return {
        'total_combo_points': seq_points + bela_points,
        'sequence_points': seq_points,
        'bela_points': bela_points,
        'has_bela': has_bela,
        'num_terts': sum(1 for item in sequences if item[1] == 3),
        'num_poltina': sum(1 for item in sequences if item[1] >= 4),
        'max_seq_len': max_seq_len,
        'max_seq_top_rank': max_seq_top,
    }


def extract_hand_features(
    hand_6: List[Card],
    open_card: Optional[Card],
    trump: str,
    seat_pos: int,
    bid_round: int
) -> Dict[str, float]:
    """
    Извлекает ~20 числовых признаков из 6 карт на руке для обучения модели торгов.
    """
    trumps = [c for c in hand_6 if c.suit == trump]
    non_trumps = [c for c in hand_6 if c.suit != trump]
    trump_ranks = {c.rank for c in trumps}

    # Подсчет мастей
    suit_counts = {s: sum(1 for c in hand_6 if c.suit == s) for s in SUITS}
    non_trump_counts = [cnt for s, cnt in suit_counts.items() if s != trump]

    # Комбинации на первых 6 картах
    combos = find_combinations(hand_6, trump)

    # Учет открытой карты в 1-м раунде торгов (если игрок заберет ее себе)
    open_is_trump = int(open_card is not None and open_card.suit == trump)
    open_points = get_card_points(open_card, trump) if open_card else 0

    total_points = sum(get_card_points(c, trump) for c in hand_6)
    trump_points = sum(get_card_points(c, trump) for c in trumps)
    non_trump_points = total_points - trump_points

    return {
        # Контекст торгов
        'seat_pos': seat_pos,
        'bid_round': bid_round,
        'is_dealer': int(seat_pos == 3),
        'open_card_is_trump': open_is_trump,
        'open_card_points': open_points,

        # Козыри
        'trump_count': len(trumps),
        'has_trump_J': int('J' in trump_ranks),
        'has_trump_9': int('9' in trump_ranks),
        'has_trump_A': int('A' in trump_ranks),
        'has_trump_10': int('10' in trump_ranks),
        'has_J_and_9': int('J' in trump_ranks and '9' in trump_ranks),
        'trump_points': trump_points,
        'trump_rank_sum': sum(TRUMP_RANK[c.rank] for c in trumps),

        # Побочные масти (некозыри)
        'non_trump_points': non_trump_points,
        'total_hand_points': total_points,
        'side_aces_count': sum(1 for c in non_trumps if c.rank == 'A'),
        'side_tens_count': sum(1 for c in non_trumps if c.rank == '10'),
        'void_suits_count': sum(1 for cnt in non_trump_counts if cnt == 0),
        'singleton_suits_count': sum(1 for cnt in non_trump_counts if cnt == 1),
        'max_side_suit_len': max(non_trump_counts) if non_trump_counts else 0,

        # Комбинации
        'has_bela': combos['has_bela'],
        'combo_points': combos['total_combo_points'],
    }


if __name__ == '__main__':
    deck = create_deck()
    assert len(deck) == 32, "В колоде должно быть 32 карты"

    # Проверка 1: сумма очков всей колоды при любом козыре равна 152
    for trump_suit in SUITS:
        total = sum(get_card_points(card, trump_suit) for card in deck)
        assert total == 152, f"Ошибка суммы очков для козыря {trump_suit}: {total} != 152"

        # Проверка 2: козырный J всегда бьет козырную 9 и A
        jack = Card('J', trump_suit)
        nine = Card('9', trump_suit)
        ace = Card('A', trump_suit)

        assert compare_cards(jack, nine, trump_suit, trump_suit) == jack
        assert compare_cards(nine, jack, trump_suit, trump_suit) == jack
        assert compare_cards(jack, ace, trump_suit, trump_suit) == jack
        assert compare_cards(ace, jack, trump_suit, trump_suit) == jack

    # Проверка поиска комбинаций
    sample_hand = [
        Card('7', '♠'), Card('8', '♠'), Card('9', '♠'), Card('10', '♠'),  # Полтина (+50)
        Card('K', '♥'), Card('Q', '♥'),  # Бела (+20 при козыре ♥)
    ]
    res = find_combinations(sample_hand, trump='♥')
    assert res['total_combo_points'] == 70
    assert res['num_poltina'] == 1
    assert res['has_bela'] == 1

    print("Все assert-тесты успешно пройдены!")