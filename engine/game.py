import random
from engine.cards import (
    SUITS, TRUMP_POWER, NON_TRUMP_POWER,
    create_deck, get_card_points, compare_cards, find_combinations
)


def winner_in_this_move(table_cards, trump):
    lead_suit = table_cards[0][1].suit
    best_player = table_cards[0][0]
    best_card = table_cards[0][1]

    for i in range(1, len(table_cards)):
        player = table_cards[i][0]
        card = table_cards[i][1]
        winner_card = compare_cards(best_card, card, lead_suit, trump)
        if winner_card == card:
            best_player = player
            best_card = card

    return best_player, best_card


def get_legal_moves(hand, table_cards, trump, partner_is_winning):
    if len(table_cards) == 0:
        return list(hand)

    lead_suit = table_cards[0][1].suit
    winner_info = winner_in_this_move(table_cards, trump)
    current_best_card = winner_info[1]

    same_suit_cards = []
    trump_cards = []
    for card in hand:
        if card.suit == lead_suit:
            same_suit_cards.append(card)
        if card.suit == trump:
            trump_cards.append(card)

    if len(same_suit_cards) > 0:
        if lead_suit == trump and not partner_is_winning:
            higher_trumps = []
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


def play_single_round(bots, trump_chooser_strategy, dealer_idx=0, verbose=False):
    deck = create_deck()
    random.shuffle(deck)

    hands = [[], [], [], []]
    for i in range(4):
        hands[i] = deck[i * 6:(i + 1) * 6]

    open_card = deck[24]
    remaining_cards = deck[25:]

    trump, bidder_idx = trump_chooser_strategy(hands, open_card, dealer_idx)
    bidding_team = bidder_idx % 2

    if verbose:
        print("Открытая карта:", open_card, "| Козырь:", trump, "(заказала Команда", bidding_team, ")")

    draw_idx = 0
    for i in range(4):
        player = (dealer_idx + 1 + i) % 4
        if player == bidder_idx:
            hands[player].append(open_card)
            hands[player].append(remaining_cards[draw_idx])
            draw_idx += 1
        else:
            hands[player].append(remaining_cards[draw_idx])
            hands[player].append(remaining_cards[draw_idx + 1])
            draw_idx += 2

    combo_points = [0, 0]
    for player in range(4):
        combos = find_combinations(hands[player], trump)
        team = player % 2
        combo_points[team] += combos['total_combo_points']

    trick_points = [0, 0]
    lead_player = (dealer_idx + 1) % 4

    for trick_num in range(1, 9):
        table_cards = []

        for step in range(4):
            current_player = (lead_player + step) % 4
            partner_idx = (current_player + 2) % 4

            partner_is_winning = False
            if len(table_cards) > 0:
                winner_idx, best_card = winner_in_this_move(table_cards, trump)
                if winner_idx == partner_idx:
                    partner_is_winning = True

            legal_moves = get_legal_moves(
                hands[current_player], table_cards, trump, partner_is_winning
            )
            chosen_card = bots[current_player].choose_card(
                hands[current_player], legal_moves, table_cards, trump, partner_is_winning
            )

            hands[current_player].remove(chosen_card)
            table_cards.append((current_player, chosen_card))

        trick_winner, winning_card = winner_in_this_move(table_cards, trump)
        winner_team = trick_winner % 2

        points = 0
        for item in table_cards:
            card = item[1]
            points += get_card_points(card, trump)

        if trick_num == 8:
            points += 10

        trick_points[winner_team] += points
        lead_player = trick_winner

        if verbose:
            moves_list = []
            for p, c in table_cards:
                moves_list.append(f"P{p}: {c}")
            moves_str = ", ".join(moves_list)
            print(f"Взятка {trick_num}: [{moves_str}] -> Забрал P{trick_winner} (+{points} очк.)")

    total_scores = [
        trick_points[0] + combo_points[0],
        trick_points[1] + combo_points[1]
    ]

    defender_team = 1 - bidding_team
    if total_scores[bidding_team] <= total_scores[defender_team]:
        if verbose:
            print(f"БАЙТ! Команда {bidding_team} не добрала очки.")
        total_scores[defender_team] += total_scores[bidding_team]
        total_scores[bidding_team] = 0

    result = {
        'trick_points': trick_points,
        'combo_points': combo_points,
        'total_scores': total_scores,
    }
    return result