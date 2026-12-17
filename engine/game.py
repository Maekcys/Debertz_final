import random
from typing import Any, Callable
from engine.cards import (
    TRUMP_POWER,
    create_deck, get_card_points, compare_cards, find_combinations,
)
from engine.enums import Suit
from engine.structures import Card, CombinationsResult, RoundResult


def winner_in_this_move(
    table_cards: list[tuple[int, Card]],
    trump: Suit,
) -> tuple[int, Card]:
    lead_suit: Suit = table_cards[0][1].suit
    best_player: int = table_cards[0][0]
    best_card: Card = table_cards[0][1]

    for i in range(1, len(table_cards)):
        player: int = table_cards[i][0]
        card: Card = table_cards[i][1]
        winner_card: Card = compare_cards(best_card, card, lead_suit, trump)
        if winner_card == card:
            best_player = player
            best_card = card

    return best_player, best_card


def get_legal_moves(
    hand: list[Card],
    table_cards: list[tuple[int, Card]],
    trump: Suit,
    partner_is_winning: bool,
) -> list[Card]:
    if len(table_cards) == 0:
        return list(hand)

    lead_suit: Suit = table_cards[0][1].suit
    winner_info: tuple[int, Card] = winner_in_this_move(table_cards, trump)
    current_best_card: Card = winner_info[1]

    same_suit_cards: list[Card] = []
    trump_cards: list[Card] = []
    for card in hand:
        if card.suit == lead_suit:
            same_suit_cards.append(card)
        if card.suit == trump:
            trump_cards.append(card)

    if len(same_suit_cards) > 0:
        if lead_suit == trump and not partner_is_winning:
            higher_trumps: list[Card] = []
            for card in same_suit_cards:
                if TRUMP_POWER[card.rank] > TRUMP_POWER[current_best_card.rank]:
                    higher_trumps.append(card)
            if len(higher_trumps) > 0:
                return higher_trumps
        return same_suit_cards

    if len(trump_cards) > 0:
        if current_best_card.suit == trump and not partner_is_winning:
            higher_trumps = []
            for card in trump_cards:
                if TRUMP_POWER[card.rank] > TRUMP_POWER[current_best_card.rank]:
                    higher_trumps.append(card)
            if len(higher_trumps) > 0:
                return higher_trumps
        return trump_cards

    return list(hand)


def play_single_round(
    bots: list[Any],
    trump_chooser_strategy: Callable[[list[list[Card]], Card, int], tuple[Suit, int]],
    dealer_idx: int = 0,
    verbose: bool = False,
) -> RoundResult:
    deck: list[Card] = create_deck()
    random.shuffle(deck)

    hands: list[list[Card]] = [[], [], [], []]
    for i in range(4):
        hands[i] = deck[i * 6:(i + 1) * 6]

    open_card: Card = deck[24]
    remaining_cards: list[Card] = deck[25:]

    trump, bidder_idx = trump_chooser_strategy(hands, open_card, dealer_idx)
    bidding_team: int = bidder_idx % 2

    if verbose:
        print("Открытая карта:", open_card, "| Козырь:", trump, "(заказала Команда", bidding_team, ")")

    draw_idx: int = 0
    for i in range(4):
        player: int = (dealer_idx + 1 + i) % 4
        if player == bidder_idx:
            hands[player].append(open_card)
            hands[player].append(remaining_cards[draw_idx])
            draw_idx += 1
        else:
            hands[player].append(remaining_cards[draw_idx])
            hands[player].append(remaining_cards[draw_idx + 1])
            draw_idx += 2

    combo_points: list[int] = [0, 0]
    for player in range(4):
        combos: CombinationsResult = find_combinations(hands[player], trump)
        team: int = player % 2
        combo_points[team] += combos.total_combo_points

    trick_points: list[int] = [0, 0]
    lead_player: int = (dealer_idx + 1) % 4

    for trick_num in range(1, 9):
        table_cards: list[tuple[int, Card]] = []

        for step in range(4):
            current_player: int = (lead_player + step) % 4
            partner_idx: int = (current_player + 2) % 4

            partner_is_winning: bool = False
            if len(table_cards) > 0:
                winner_idx, best_card = winner_in_this_move(table_cards, trump)
                if winner_idx == partner_idx:
                    partner_is_winning = True

            legal_moves: list[Card] = get_legal_moves(
                hands[current_player], table_cards, trump, partner_is_winning
            )
            chosen_card: Card = bots[current_player].choose_card(
                hands[current_player], legal_moves, table_cards, trump, partner_is_winning
            )

            hands[current_player].remove(chosen_card)
            table_cards.append((current_player, chosen_card))

        trick_winner, winning_card = winner_in_this_move(table_cards, trump)
        winner_team: int = trick_winner % 2

        points: int = 0
        for item in table_cards:
            card: Card = item[1]
            points += get_card_points(card, trump)

        if trick_num == 8:
            points += 10

        trick_points[winner_team] += points
        lead_player = trick_winner

        if verbose:
            moves_list: list[str] = []
            for p, c in table_cards:
                moves_list.append(f"P{p}: {c}")
            moves_str: str = ", ".join(moves_list)
            print(f"Взятка {trick_num}: [{moves_str}] -> Забрал P{trick_winner} (+{points} очк.)")

    total_scores: list[int] = [
        trick_points[0] + combo_points[0],
        trick_points[1] + combo_points[1]
    ]

    defender_team: int = 1 - bidding_team
    if total_scores[bidding_team] <= total_scores[defender_team]:
        if verbose:
            print(f"БАЙТ! Команда {bidding_team} не добрала очки.")
        total_scores[defender_team] += total_scores[bidding_team]
        total_scores[bidding_team] = 0

    return RoundResult(
        trick_points=(trick_points[0], trick_points[1]),
        combo_points=(combo_points[0], combo_points[1]),
        total_scores=(total_scores[0], total_scores[1]),
    )