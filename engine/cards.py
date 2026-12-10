SUITS = ['Spades', 'Hearts', 'Diamonds', 'Clubs']
RANKS = ['7', '8', '9', '10', 'J', 'Q', 'K', 'A']

TRUMP_POINTS = {
    'J': 20, '9': 14, 'A': 11, '10': 10,
    'K': 4, 'Q': 3, '8': 0, '7': 0
}

NON_TRUMP_POINTS = {
    'A': 11, '10': 10, 'K': 4, 'Q': 3,
    'J': 2, '9': 0, '8': 0, '7': 0
}

TRUMP_POWER = {
    '7': 0, '8': 1, 'Q': 2, 'K': 3,
    '10': 4, 'A': 5, '9': 6, 'J': 7
}

NON_TRUMP_POWER = {
    '7': 0, '8': 1, '9': 2, 'J': 3,
    'Q': 4, 'K': 5, '10': 6, 'A': 7
}


class Card:
    def __init__(self, rank, suit):
        self.rank = rank
        self.suit = suit

    def __str__(self):
        return f"{self.rank} of {self.suit}"

    def __repr__(self):
        return f"Card('{self.rank}', '{self.suit}')"

    def __eq__(self, other):
        if not isinstance(other, Card):
            return False
        return self.rank == other.rank and self.suit == other.suit


def create_deck():
    deck = []
    for suit in SUITS:
        for rank in RANKS:
            deck.append(Card(rank, suit))
    return deck


def get_card_points(card, trump):
    points_table = TRUMP_POINTS if card.suit == trump else NON_TRUMP_POINTS
    return points_table[card.rank]


def compare_cards(card1, card2, lead_suit, trump):
    # Случай 1: карты одной масти — побеждает старшая по таблице силы
    if card1.suit == card2.suit:
        power_table = TRUMP_POWER if card1.suit == trump else NON_TRUMP_POWER
        winner = card1 if power_table[card1.rank] > power_table[card2.rank] else card2
        return winner

    # Случай 2: одна из карт козырная — она забирает взятку
    if card1.suit == trump or card2.suit == trump:
        return card1 if card1.suit == trump else card2

    # Случай 3: козырей нет — побеждает карта в масть захода (или первая, если обе мимо)
    if card2.suit == lead_suit:
        return card2

    return card1


def find_combinations(hand, trump):
    cards_by_suit = {suit: [] for suit in SUITS}
    for card in hand:
        cards_by_suit[card.suit].append(card)

    found_sequences = []

    for suit, cards in cards_by_suit.items():
        if len(cards) < 3:
            continue

        indices = sorted([RANKS.index(card.rank) for card in cards])
        current_run = [indices[0]]

        for idx in indices[1:]:
            if idx == current_run[-1] + 1:
                current_run.append(idx)
            else:
                if len(current_run) >= 3:
                    found_sequences.append(current_run)
                current_run = [idx]

        if len(current_run) >= 3:
            found_sequences.append(current_run)

    # Подсчитываем статистику по найденным последовательностям
    sequence_points = 0
    num_terts = 0
    num_poltina = 0
    max_seq_len = 0
    max_seq_top_rank = -1

    for seq in found_sequences:
        length = len(seq)
        top_rank = seq[-1]

        if length == 3:
            sequence_points += 20
            num_terts += 1
        elif length >= 4:
            sequence_points += 50
            num_poltina += 1

        max_seq_len = max(max_seq_len, length)
        max_seq_top_rank = max(max_seq_top_rank, top_rank)

    # Проверка Белы (Король + Дама козырей)
    trump_ranks = {card.rank for card in cards_by_suit[trump]}
    has_bela = 1 if ('K' in trump_ranks and 'Q' in trump_ranks) else 0
    bela_points = 20 if has_bela else 0

    result = {
        'total_combo_points': sequence_points + bela_points,
        'sequence_points': sequence_points,
        'bela_points': bela_points,
        'has_bela': has_bela,
        'num_terts': num_terts,
        'num_poltina': num_poltina,
        'max_seq_len': max_seq_len,
        'max_seq_top_rank': max_seq_top_rank,
    }
    return result


def extract_hand_features(hand_6, open_card, trump, seat_pos, bid_round):
    trumps = []
    non_trumps = []
    trump_ranks = set()
    suit_counts = {suit: 0 for suit in SUITS}

    total_points = 0
    trump_points = 0
    trump_power_sum = 0

    for card in hand_6:
        pts = get_card_points(card, trump)
        total_points += pts
        suit_counts[card.suit] += 1

        if card.suit == trump:
            trumps.append(card)
            trump_ranks.add(card.rank)
            trump_points += pts
            trump_power_sum += TRUMP_POWER[card.rank]
        else:
            non_trumps.append(card)

    # Считаем показатели побочных мастей
    side_aces_count = sum(1 for card in non_trumps if card.rank == 'A')
    side_tens_count = sum(1 for card in non_trumps if card.rank == '10')

    side_lengths = [count for suit, count in suit_counts.items() if suit != trump]
    void_suits_count = side_lengths.count(0)
    singleton_suits_count = side_lengths.count(1)
    max_side_suit_len = max(side_lengths) if side_lengths else 0

    # Данные об открытой карте
    open_is_trump = 1 if (open_card and open_card.suit == trump) else 0
    open_points = get_card_points(open_card, trump) if open_card else 0

    combos = find_combinations(hand_6, trump)

    features = {
        # Контекст торгов
        'seat_pos': seat_pos,
        'bid_round': bid_round,
        'is_dealer': 1 if seat_pos == 3 else 0,
        'open_card_is_trump': open_is_trump,
        'open_card_points': open_points,

        # Козыри
        'trump_count': len(trumps),
        'has_trump_J': 1 if 'J' in trump_ranks else 0,
        'has_trump_9': 1 if '9' in trump_ranks else 0,
        'has_trump_A': 1 if 'A' in trump_ranks else 0,
        'has_trump_10': 1 if '10' in trump_ranks else 0,
        'has_J_and_9': 1 if ('J' in trump_ranks and '9' in trump_ranks) else 0,
        'trump_points': trump_points,
        'trump_rank_sum': trump_power_sum,

        # Побочные масти
        'non_trump_points': total_points - trump_points,
        'total_hand_points': total_points,
        'side_aces_count': side_aces_count,
        'side_tens_count': side_tens_count,
        'void_suits_count': void_suits_count,
        'singleton_suits_count': singleton_suits_count,
        'max_side_suit_len': max_side_suit_len,

        # Комбинации
        'has_bela': combos['has_bela'],
        'combo_points': combos['total_combo_points'],
    }
    return features

if __name__ == '__main__':
    deck = create_deck()
    assert len(deck) == 32, "В колоде должно быть 32 карты"

    # Проверка 1: сумма очков всей колоды при любом козыре равна 152
    for trump_suit in SUITS:
        total = 0
        for card in deck:
            total += get_card_points(card, trump_suit)
        assert total == 152, f"Ошибка суммы очков для козыря {trump_suit}: {total} != 152"

        # Проверка 2: козырный валет (J) всегда бьет козырную 9 и туза (A)
        jack = Card('J', trump_suit)
        nine = Card('9', trump_suit)
        ace = Card('A', trump_suit)

        assert compare_cards(jack, nine, trump_suit, trump_suit) == jack
        assert compare_cards(nine, jack, trump_suit, trump_suit) == jack
        assert compare_cards(jack, ace, trump_suit, trump_suit) == jack
        assert compare_cards(ace, jack, trump_suit, trump_suit) == jack

    # Проверка поиска комбинаций
    sample_hand = [
        Card('7', 'Spades'), Card('8', 'Spades'), Card('9', 'Spades'), Card('10', 'Spades'),  # Полтина (+50)
        Card('K', 'Hearts'), Card('Q', 'Hearts'),  # Бела (+20 при козыре Hearts)
    ]
    res = find_combinations(sample_hand, trump='Hearts')
    assert res['total_combo_points'] == 70
    assert res['num_poltina'] == 1
    assert res['has_bela'] == 1

    print("Все тесты успешно пройдены!")
# from dataclasses import dataclass
# from typing import List, Dict, Optional, Tuple

# SUITS = ('♠', '♥', '♦', '♣')
# # SUITS = ('Spade', 'Hearts', 'Diamond', 'Club')
# RANKS = ('7', '8', '9', '10', 'J', 'Q', 'K', 'A')


# TRUMP_POINTS: Dict[str, int] = {
#     'J': 20, '9': 14, 'A': 11, '10': 10,
#     'K': 4, 'Q': 3, '8': 0, '7': 0
# }

# NON_TRUMP_POINTS: Dict[str, int] = {
#     'A': 11, '10': 10, 'K': 4, 'Q': 3,
#     'J': 2, '9': 0, '8': 0, '7': 0
# }


# TRUMP_RANK: Dict[str, int] = {
#     '7': 0, '8': 1, 'Q': 2, 'K': 3,
#     '10': 4, 'A': 5, '9': 6, 'J': 7
# }

# NON_TRUMP_RANK: Dict[str, int] = {
#     '7': 0, '8': 1, '9': 2, 'J': 3,
#     'Q': 4, 'K': 5, '10': 6, 'A': 7
# }


# SEQUENCE_INDEX: Dict[str, int] = {r: i for i, r in enumerate(RANKS)}


# @dataclass(frozen=True)
# class Card:
#     rank: str
#     suit: str

#     def __str__(self) -> str:
#         return f"{self.rank}{self.suit}"


# def create_deck() -> List[Card]:
#     return [Card(rank, suit) for suit in SUITS for rank in RANKS]


# def get_card_points(card: Card, trump: str) -> int:
#     if card.suit == trump:
#         return TRUMP_POINTS[card.rank]
#     return NON_TRUMP_POINTS[card.rank]


# def compare_cards(card1: Card, card2: Card, lead_suit: str, trump: str) -> Card:

#     if card1.suit == card2.suit:
#         rank_table = TRUMP_RANK if card1.suit == trump else NON_TRUMP_RANK
#         return card1 if rank_table[card1.rank] > rank_table[card2.rank] else card2

#     # Разные масти: козырь бьет некозырь
#     if card1.suit == trump:
#         return card1
#     if card2.suit == trump:
#         return card2

#     # Ни одна не козырь: побеждает карта в масть захода
#     if card1.suit == lead_suit:
#         return card1
#     if card2.suit == lead_suit:
#         return card2

#     return card1


# def find_combinations(hand: List[Card], trump: str) -> Dict[str, object]:
#     sequences = []  # (points, length, top_rank_idx, suit)
#     by_suit: Dict[str, List[Card]] = {s: [] for s in SUITS}
#     for card in hand:
#         by_suit[card.suit].append(card)

#     for suit, cards in by_suit.items():
#         if len(cards) < 3:
#             continue
#         indices = sorted(SEQUENCE_INDEX[c.rank] for c in cards)
        
#         # Поиск непрерывных цепочек
#         run = [indices[0]]
#         for idx in indices[1:]:
#             if idx == run[-1] + 1:
#                 run.append(idx)
#             else:
#                 if len(run) >= 3:
#                     pts = 50 if len(run) >= 4 else 20
#                     sequences.append((pts, len(run), run[-1], suit))
#                 run = [idx]
#         if len(run) >= 3:
#             pts = 50 if len(run) >= 4 else 20
#             sequences.append((pts, len(run), run[-1], suit))


#     trump_ranks = {c.rank for c in by_suit[trump]}
#     has_bela = int('K' in trump_ranks and 'Q' in trump_ranks)
#     bela_points = 20 if has_bela else 0

#     seq_points = sum(item[0] for item in sequences)
#     max_seq_len = max((item[1] for item in sequences), default=0)
#     max_seq_top = max((item[2] for item in sequences), default=-1)

#     return {
#         'total_combo_points': seq_points + bela_points,
#         'sequence_points': seq_points,
#         'bela_points': bela_points,
#         'has_bela': has_bela,
#         'num_terts': sum(1 for item in sequences if item[1] == 3),
#         'num_poltina': sum(1 for item in sequences if item[1] >= 4),
#         'max_seq_len': max_seq_len,
#         'max_seq_top_rank': max_seq_top,
#     }


# def extract_hand_features(
#     hand_6: List[Card],
#     open_card: Optional[Card],
#     trump: str,
#     seat_pos: int,
#     bid_round: int
# ) -> Dict[str, float]:
#     trumps = [c for c in hand_6 if c.suit == trump]
#     non_trumps = [c for c in hand_6 if c.suit != trump]
#     trump_ranks = {c.rank for c in trumps}

#     suit_counts = {s: sum(1 for c in hand_6 if c.suit == s) for s in SUITS}
#     non_trump_counts = [cnt for s, cnt in suit_counts.items() if s != trump]

#     combos = find_combinations(hand_6, trump)

#     open_is_trump = int(open_card is not None and open_card.suit == trump)
#     open_points = get_card_points(open_card, trump) if open_card else 0

#     total_points = sum(get_card_points(c, trump) for c in hand_6)
#     trump_points = sum(get_card_points(c, trump) for c in trumps)
#     non_trump_points = total_points - trump_points

#     return {
#         # Контекст торгов
#         'seat_pos': seat_pos,
#         'bid_round': bid_round,
#         'is_dealer': int(seat_pos == 3),
#         'open_card_is_trump': open_is_trump,
#         'open_card_points': open_points,

#         # Козыри
#         'trump_count': len(trumps),
#         'has_trump_J': int('J' in trump_ranks),
#         'has_trump_9': int('9' in trump_ranks),
#         'has_trump_A': int('A' in trump_ranks),
#         'has_trump_10': int('10' in trump_ranks),
#         'has_J_and_9': int('J' in trump_ranks and '9' in trump_ranks),
#         'trump_points': trump_points,
#         'trump_rank_sum': sum(TRUMP_RANK[c.rank] for c in trumps),

#         # Побочные масти (некозыри)
#         'non_trump_points': non_trump_points,
#         'total_hand_points': total_points,
#         'side_aces_count': sum(1 for c in non_trumps if c.rank == 'A'),
#         'side_tens_count': sum(1 for c in non_trumps if c.rank == '10'),
#         'void_suits_count': sum(1 for cnt in non_trump_counts if cnt == 0),
#         'singleton_suits_count': sum(1 for cnt in non_trump_counts if cnt == 1),
#         'max_side_suit_len': max(non_trump_counts) if non_trump_counts else 0,

#         # Комбинации
#         'has_bela': combos['has_bela'],
#         'combo_points': combos['total_combo_points'],
#     }


# if __name__ == '__main__':
#     deck = create_deck()
#     assert len(deck) == 32, "В колоде должно быть 32 карты"

#     # Проверка 1: сумма очков всей колоды при любом козыре равна 152
#     for trump_suit in SUITS:
#         total = sum(get_card_points(card, trump_suit) for card in deck)
#         assert total == 152, f"Ошибка суммы очков для козыря {trump_suit}: {total} != 152"

#         # Проверка 2: козырный J всегда бьет козырную 9 и A
#         jack = Card('J', trump_suit)
#         nine = Card('9', trump_suit)
#         ace = Card('A', trump_suit)

#         assert compare_cards(jack, nine, trump_suit, trump_suit) == jack
#         assert compare_cards(nine, jack, trump_suit, trump_suit) == jack
#         assert compare_cards(jack, ace, trump_suit, trump_suit) == jack
#         assert compare_cards(ace, jack, trump_suit, trump_suit) == jack

#     # Проверка поиска комбинаций
#     sample_hand = [
#         Card('7', '♠'), Card('8', '♠'), Card('9', '♠'), Card('10', '♠'),  # Полтина (+50)
#         Card('K', '♥'), Card('Q', '♥'),  # Бела (+20 при козыре ♥)
#     ]
#     res = find_combinations(sample_hand, trump='♥')
#     assert res['total_combo_points'] == 70
#     assert res['num_poltina'] == 1
#     assert res['has_bela'] == 1

#     print("Все assert-тесты успешно пройдены!")