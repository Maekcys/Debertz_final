from dataclasses import dataclass
from typing import Literal

Suit = Literal['Spades', 'Hearts', 'Diamonds', 'Clubs']
Rank = Literal['7', '8', '9', '10', 'J', 'Q', 'K', 'A']

SUITS: tuple[Suit, ...] = ('Spades', 'Hearts', 'Diamonds', 'Clubs')
RANKS: tuple[Rank, ...] = ('7', '8', '9', '10', 'J', 'Q', 'K', 'A')

TRUMP_POINTS: dict[Rank, int] = {
    'J': 20, '9': 14, 'A': 11, '10': 10,
    'K': 4, 'Q': 3, '8': 0, '7': 0
}

NON_TRUMP_POINTS: dict[Rank, int] = {
    'A': 11, '10': 10, 'K': 4, 'Q': 3,
    'J': 2, '9': 0, '8': 0, '7': 0
}

TRUMP_POWER: dict[Rank, int] = {
    '7': 0, '8': 1, 'Q': 2, 'K': 3,
    '10': 4, 'A': 5, '9': 6, 'J': 7
}

NON_TRUMP_POWER: dict[Rank, int] = {
    '7': 0, '8': 1, '9': 2, 'J': 3,
    'Q': 4, 'K': 5, '10': 6, 'A': 7
}


@dataclass(frozen=True)
class Card:
    rank: Rank
    suit: Suit

    def __str__(self) -> str:
        return f"{self.rank} of {self.suit}"


def create_deck() -> list[Card]:
    deck: list[Card] = []
    for suit in SUITS:
        for rank in RANKS:
            deck.append(Card(rank, suit))
    return deck


def get_card_points(card: Card, trump: Suit) -> int:
    points_table = TRUMP_POINTS if card.suit == trump else NON_TRUMP_POINTS
    return points_table[card.rank]


def compare_cards(card1: Card, card2: Card, lead_suit: Suit, trump: Suit) -> Card:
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


def find_combinations(hand: list[Card], trump: Suit) -> dict[str, int]:
    cards_by_suit: dict[Suit, list[Card]] = {suit: [] for suit in SUITS}
    for card in hand:
        cards_by_suit[card.suit].append(card)

    found_sequences: list[list[int]] = []

    for suit, cards in cards_by_suit.items():
        if len(cards) < 3:
            continue

        indices: list[int] = sorted([RANKS.index(card.rank) for card in cards])
        current_run: list[int] = [indices[0]]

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
    sequence_points: int = 0
    num_terts: int = 0
    num_poltina: int = 0
    max_seq_len: int = 0
    max_seq_top_rank: int = -1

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
    trump_cards: set[Card] = set(cards_by_suit[trump])
    has_bela = int({Card('K', trump), Card('Q', trump)} <= trump_cards)
    bela_points = 20 if has_bela else 0

    result: dict[str, int] = {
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


def extract_hand_features(
    hand_6: list[Card],
    open_card: Card | None,
    trump: Suit,
    seat_pos: int,
    bid_round: int,
) -> dict[str, int]:
    trumps: list[Card] = []
    non_trumps: list[Card] = []
    suit_counts: dict[Suit, int] = {suit: 0 for suit in SUITS}

    total_points: int = 0
    trump_points: int = 0
    trump_power_sum: int = 0

    for card in hand_6:
        pts = get_card_points(card, trump)
        total_points += pts
        suit_counts[card.suit] += 1

        if card.suit == trump:
            trumps.append(card)
            trump_points += pts
            trump_power_sum += TRUMP_POWER[card.rank]
        else:
            non_trumps.append(card)

    trump_cards: set[Card] = set(trumps)

    # Считаем показатели побочных мастей
    side_aces_count = sum(1 for card in non_trumps if card.rank == 'A')
    side_tens_count = sum(1 for card in non_trumps if card.rank == '10')

    side_lengths: list[int] = [count for suit, count in suit_counts.items() if suit != trump]
    void_suits_count = side_lengths.count(0)
    singleton_suits_count = side_lengths.count(1)
    max_side_suit_len = max(side_lengths) if side_lengths else 0

    # Данные об открытой карте
    open_is_trump = int(open_card is not None and open_card.suit == trump)
    open_points = get_card_points(open_card, trump) if open_card is not None else 0

    combos = find_combinations(hand_6, trump)

    features: dict[str, int] = {
        # Контекст торгов
        'seat_pos': seat_pos,
        'bid_round': bid_round,
        'is_dealer': int(seat_pos == 3),
        'open_card_is_trump': open_is_trump,
        'open_card_points': open_points,

        # Козыри
        'trump_count': len(trumps),
        'has_trump_J': int(Card('J', trump) in trump_cards),
        'has_trump_9': int(Card('9', trump) in trump_cards),
        'has_trump_A': int(Card('A', trump) in trump_cards),
        'has_trump_10': int(Card('10', trump) in trump_cards),
        'has_J_and_9': int({Card('J', trump), Card('9', trump)} <= trump_cards),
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
        Card('7', 'Spades'), Card('8', 'Spades'), Card('9', 'Spades'), Card('10', 'Spades'),
        Card('K', 'Hearts'), Card('Q', 'Hearts'),
    ]
    res = find_combinations(sample_hand, trump='Hearts')
    assert res['total_combo_points'] == 70
    assert res['num_poltina'] == 1
    assert res['has_bela'] == 1

    print("Все тесты успешно пройдены!")