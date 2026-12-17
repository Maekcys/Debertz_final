from engine.cards import TRUMP_POWER, NON_TRUMP_POWER, get_card_points
from engine.enums import Rank, Suit
from engine.game import winner_in_this_move, play_single_round
from engine.structures import Card


class HeuristicBot:
    def get_card_power(self, card: Card, trump: Suit) -> int:
        if card.suit == trump:
            return TRUMP_POWER[card.rank]
        else:
            return NON_TRUMP_POWER[card.rank]

    def get_strongest_card(self, cards: list[Card], trump: Suit) -> Card:
        best_card: Card = cards[0]
        best_power: int = self.get_card_power(best_card, trump)
        for card in cards[1:]:
            power = self.get_card_power(card, trump)
            if power > best_power:
                best_power = power
                best_card = card
        return best_card

    def get_weakest_card(self, cards: list[Card], trump: Suit) -> Card:
        worst_card: Card = cards[0]
        worst_power: int = self.get_card_power(worst_card, trump)
        for card in cards[1:]:
            power = self.get_card_power(card, trump)
            if power < worst_power:
                worst_power = power
                worst_card = card
        return worst_card

    def get_cheapest_card(self, cards: list[Card], trump: Suit) -> Card:
        cheapest_card: Card = cards[0]
        min_points: int = get_card_points(cheapest_card, trump)
        min_power: int = self.get_card_power(cheapest_card, trump)

        for card in cards[1:]:
            pts = get_card_points(card, trump)
            power = self.get_card_power(card, trump)
            if pts < min_points or (pts == min_points and power < min_power):
                min_points = pts
                min_power = power
                cheapest_card = card
        return cheapest_card

    def choose_card(
        self,
        hand: list[Card],
        legal_moves: list[Card],
        table_cards: list[tuple[int, Card]],
        trump: Suit,
        partner_is_winning: bool,
    ) -> Card:
        if len(legal_moves) == 1:
            return legal_moves[0]

        if len(table_cards) == 0:
            trumps: list[Card] = []
            non_trump_aces: list[Card] = []
            for card in legal_moves:
                if card.suit == trump:
                    trumps.append(card)
                elif card.rank == Rank.ACE:
                    non_trump_aces.append(card)

            strong_trumps: list[Card] = []
            for card in trumps:
                if card.rank == Rank.JACK or card.rank == Rank.NINE:
                    strong_trumps.append(card)

            if len(strong_trumps) > 0:
                return self.get_strongest_card(strong_trumps, trump)

            if len(non_trump_aces) > 0:
                return non_trump_aces[0]

            return self.get_weakest_card(legal_moves, trump)

        if partner_is_winning:
            winner_idx, current_best = winner_in_this_move(table_cards, trump)

            is_last_to_act: bool = (len(table_cards) == 3)
            has_strong_trump: bool = (
                current_best.suit == trump and (current_best.rank == Rank.JACK or current_best.rank == Rank.NINE)
            )
            has_side_ace: bool = (current_best.suit != trump and current_best.rank == Rank.ACE)

            partner_is_safe: bool = is_last_to_act or has_strong_trump or has_side_ace

            fat_cards: list[Card] = []
            for card in legal_moves:
                if card.suit != trump and (card.rank == Rank.TEN or card.rank == Rank.ACE):
                    fat_cards.append(card)

            if partner_is_safe and len(fat_cards) > 0:
                best_fat: Card = fat_cards[0]
                for card in fat_cards[1:]:
                    if get_card_points(card, trump) > get_card_points(best_fat, trump):
                        best_fat = card
                return best_fat

            return self.get_cheapest_card(legal_moves, trump)

        winner_idx, best_opp_card = winner_in_this_move(table_cards, trump)

        winning_moves: list[Card] = []
        for card in legal_moves:
            if card.suit == best_opp_card.suit:
                if self.get_card_power(card, trump) > self.get_card_power(best_opp_card, trump):
                    winning_moves.append(card)
            elif card.suit == trump and best_opp_card.suit != trump:
                winning_moves.append(card)

        if len(winning_moves) > 0:
            return self.get_weakest_card(winning_moves, trump)

        return self.get_cheapest_card(legal_moves, trump)


def simple_trump_strategy(
    hands: list[list[Card]],
    open_card: Card,
    dealer_idx: int,
) -> tuple[Suit, int]:
    bidder = (dealer_idx + 1) % 4
    return open_card.suit, bidder


if __name__ == '__main__':
    bots: list[HeuristicBot] = []
    for i in range(4):
        bots.append(HeuristicBot())

    print("=== ЛОГ ПЕРВОЙ ИГРЫ ===")
    first_game = play_single_round(bots, simple_trump_strategy, dealer_idx=0, verbose=True)
    print("Итог 1-й игры:", first_game)
    print("=========================")

    for round_num in range(100):
        res = play_single_round(bots, simple_trump_strategy, dealer_idx=round_num % 4, verbose=False)
        pts_sum = res.trick_points[0] + res.trick_points[1]
        assert pts_sum == 162, f"Ошибка в раздаче {round_num}: сумма очков {pts_sum} != 162"

    print("Все 100 раздач успешно сыграны! Сумма очков за взятки всегда равна 162.")
