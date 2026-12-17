from engine.enums import Rank, Suit
from engine.structures import Card, CombinationsResult, HandFeatures

SUITS: tuple[Suit, ...] = tuple(Suit)
RANKS: tuple[Rank, ...] = tuple(Rank)

RANK_ORDER: dict[Rank, int] = {rank: idx for idx, rank in enumerate(Rank)}

TRUMP_POINTS: dict[Rank, int] = {
    Rank.JACK: 20, Rank.NINE: 14, Rank.ACE: 11, Rank.TEN: 10,
    Rank.KING: 4, Rank.QUEEN: 3, Rank.EIGHT: 0, Rank.SEVEN: 0,
}

NON_TRUMP_POINTS: dict[Rank, int] = {
    Rank.ACE: 11, Rank.TEN: 10, Rank.KING: 4, Rank.QUEEN: 3,
    Rank.JACK: 2, Rank.NINE: 0, Rank.EIGHT: 0, Rank.SEVEN: 0,
}

TRUMP_POWER: dict[Rank, int] = {
    Rank.SEVEN: 0, Rank.EIGHT: 1, Rank.QUEEN: 2, Rank.KING: 3,
    Rank.TEN: 4, Rank.ACE: 5, Rank.NINE: 6, Rank.JACK: 7,
}

NON_TRUMP_POWER: dict[Rank, int] = {
    Rank.SEVEN: 0, Rank.EIGHT: 1, Rank.NINE: 2, Rank.JACK: 3,
    Rank.QUEEN: 4, Rank.KING: 5, Rank.TEN: 6, Rank.ACE: 7,
}

_FULL_DECK: tuple[Card, ...] = tuple(
    Card(rank=rank, suit=suit)
    for suit in Suit
    for rank in Rank
)


def create_deck() -> list[Card]:
    return list(_FULL_DECK)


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


def find_combinations(hand: list[Card], trump: Suit) -> CombinationsResult:
    cards_by_suit: dict[Suit, list[Card]] = {suit: [] for suit in Suit}
    for card in hand:
        cards_by_suit[card.suit].append(card)

    found_sequences: list[list[int]] = []

    for cards in cards_by_suit.values():
        if len(cards) < 3:
            continue

        indices: list[int] = sorted(RANK_ORDER[card.rank] for card in cards)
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
    trump_ranks: set[Rank] = {card.rank for card in cards_by_suit[trump]}
    has_bela = int(Rank.KING in trump_ranks and Rank.QUEEN in trump_ranks)
    bela_points = 20 if has_bela else 0

    return CombinationsResult(
        total_combo_points=sequence_points + bela_points,
        sequence_points=sequence_points,
        bela_points=bela_points,
        has_bela=has_bela,
        num_terts=num_terts,
        num_poltina=num_poltina,
        max_seq_len=max_seq_len,
        max_seq_top_rank=max_seq_top_rank,
    )


def extract_hand_features(
    hand_6: list[Card],
    open_card: Card | None,
    trump: Suit,
    seat_pos: int,
    bid_round: int,
) -> HandFeatures:
    trumps: list[Card] = []
    non_trumps: list[Card] = []
    suit_counts: dict[Suit, int] = {suit: 0 for suit in Suit}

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

    trump_ranks: set[Rank] = {card.rank for card in trumps}

    # Считаем показатели побочных мастей
    side_aces_count = sum(1 for card in non_trumps if card.rank == Rank.ACE)
    side_tens_count = sum(1 for card in non_trumps if card.rank == Rank.TEN)

    side_lengths: list[int] = [count for suit, count in suit_counts.items() if suit != trump]
    void_suits_count = side_lengths.count(0)
    singleton_suits_count = side_lengths.count(1)
    max_side_suit_len = max(side_lengths) if side_lengths else 0

    # Данные об открытой карте
    open_is_trump = int(open_card is not None and open_card.suit == trump)
    open_points = get_card_points(open_card, trump) if open_card is not None else 0

    combos = find_combinations(hand_6, trump)

    return HandFeatures(
        # Контекст торгов
        seat_pos=seat_pos,
        bid_round=bid_round,
        is_dealer=int(seat_pos == 3),
        open_card_is_trump=open_is_trump,
        open_card_points=open_points,

        # Козыри
        trump_count=len(trumps),
        has_trump_J=int(Rank.JACK in trump_ranks),
        has_trump_9=int(Rank.NINE in trump_ranks),
        has_trump_A=int(Rank.ACE in trump_ranks),
        has_trump_10=int(Rank.TEN in trump_ranks),
        has_J_and_9=int(Rank.JACK in trump_ranks and Rank.NINE in trump_ranks),
        trump_points=trump_points,
        trump_rank_sum=trump_power_sum,

        # Побочные масти
        non_trump_points=total_points - trump_points,
        total_hand_points=total_points,
        side_aces_count=side_aces_count,
        side_tens_count=side_tens_count,
        void_suits_count=void_suits_count,
        singleton_suits_count=singleton_suits_count,
        max_side_suit_len=max_side_suit_len,

        # Комбинации
        has_bela=combos.has_bela,
        combo_points=combos.total_combo_points,
    )


if __name__ == '__main__':
    deck = create_deck()
    assert len(deck) == 32, "В колоде должно быть 32 карты"

    # Проверка 1: сумма очков всей колоды при любом козыре равна 152
    for trump_suit in Suit:
        total = 0
        for card in deck:
            total += get_card_points(card, trump_suit)
        assert total == 152, f"Ошибка суммы очков для козыря {trump_suit}: {total} != 152"

        # Проверка 2: козырный валет (J) всегда бьет козырную 9 и туза (A)
        jack = Card(Rank.JACK, trump_suit)
        nine = Card(Rank.NINE, trump_suit)
        ace = Card(Rank.ACE, trump_suit)

        assert compare_cards(jack, nine, trump_suit, trump_suit) == jack
        assert compare_cards(nine, jack, trump_suit, trump_suit) == jack
        assert compare_cards(jack, ace, trump_suit, trump_suit) == jack
        assert compare_cards(ace, jack, trump_suit, trump_suit) == jack

    # Проверка поиска комбинаций
    sample_hand = [
        Card(Rank.SEVEN, Suit.SPADES), Card(Rank.EIGHT, Suit.SPADES),
        Card(Rank.NINE, Suit.SPADES), Card(Rank.TEN, Suit.SPADES),
        Card(Rank.KING, Suit.HEARTS), Card(Rank.QUEEN, Suit.HEARTS),
    ]
    res = find_combinations(sample_hand, trump=Suit.HEARTS)
    assert res.total_combo_points == 70
    assert res.num_poltina == 1
    assert res.has_bela == 1

    print("Все тесты успешно пройдены!")
