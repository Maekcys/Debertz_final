import os
import random

import matplotlib.pyplot as plt
import seaborn as sns

from engine.bots import HeuristicBot
from engine.cards import SUITS
from engine.enums import Rank, Suit
from engine.game import play_single_round
from engine.structures import Card


class WeakBot:
    def choose_card(
        self,
        hand: list[Card],
        legal_moves: list[Card],
        table_cards: list[tuple[int, Card]],
        trump: Suit,
        partner_is_winning: bool,
    ) -> Card:
        return random.choice(legal_moves)


def simple_rule_should_bid_suits(
    hand_6: list[Card],
    candidate_suits: list[Suit],
) -> Suit | None:
    best_trump: Suit | None = None
    best_count = 0

    for trump in candidate_suits:
        trump_count = 0
        has_jack = False

        for card in hand_6:
            if card.suit == trump:
                trump_count += 1
                if card.rank == Rank.JACK:
                    has_jack = True

        if (trump_count >= 3 or has_jack) and trump_count > best_count:
            best_count = trump_count
            best_trump = trump

    return best_trump


def battle_trump_strategy(
    hands: list[list[Card]],
    open_card: Card,
    dealer_idx: int,
    state_holder: dict[str, int | bool],
) -> tuple[Suit, int]:
    round1_suits = [open_card.suit]
    for step in range(4):
        player = (dealer_idx + 1 + step) % 4
        chosen = simple_rule_should_bid_suits(hands[player], round1_suits)

        if chosen is not None:
            state_holder['bidder_team'] = player % 2
            state_holder['is_forced'] = False
            return chosen, player

    round2_suits = [s for s in SUITS if s != open_card.suit]
    for step in range(4):
        player = (dealer_idx + 1 + step) % 4
        chosen = simple_rule_should_bid_suits(hands[player], round2_suits)

        if chosen is not None:
            state_holder['bidder_team'] = player % 2
            state_holder['is_forced'] = False
            return chosen, player

    fallback_player = (dealer_idx + 1) % 4
    state_holder['bidder_team'] = fallback_player % 2
    state_holder['is_forced'] = True
    return open_card.suit, fallback_player


def run_battle(
    num_rounds: int = 5000,
    plots_dir: str = 'reports/plots',
) -> None:
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style='whitegrid')

    bots = [
        WeakBot(),
        HeuristicBot(),
        WeakBot(),
        HeuristicBot(),
    ]

    total_points = [0, 0]
    bids_made = [0, 0]
    bids_won = [0, 0]
    bayts = [0, 0]
    skipped_rounds = 0

    print(f"Запускаем битву: Слабые против Сильных (оба без ML, раздач: {num_rounds})...")

    for round_idx in range(num_rounds):
        dealer_idx = round_idx % 4
        state: dict[str, int | bool] = {}

        def strategy_wrapper(
            hands: list[list[Card]],
            open_card: Card,
            d_idx: int,
        ) -> tuple[Suit, int]:
            return battle_trump_strategy(hands, open_card, d_idx, state)

        res = play_single_round(bots, strategy_wrapper, dealer_idx=dealer_idx, verbose=False)

        if state.get('is_forced'):
            skipped_rounds += 1
            continue

        scores = res.total_scores
        total_points[0] += scores[0]
        total_points[1] += scores[1]

        b_team = int(state['bidder_team'])
        d_team = 1 - b_team
        bids_made[b_team] += 1

        if scores[b_team] > scores[d_team]:
            bids_won[b_team] += 1
        else:
            bayts[b_team] += 1

        if (round_idx + 1) % 1000 == 0:
            print(f"Сыграно {round_idx + 1} / {num_rounds} раздач...")

    winrate_a = (bids_won[0] / bids_made[0]) * 100 if bids_made[0] > 0 else 0.0
    winrate_b = (bids_won[1] / bids_made[1]) * 100 if bids_made[1] > 0 else 0.0
    played_rounds = num_rounds - skipped_rounds

    print("\n==================================================")
    print(f"ИТОГИ ТУРНИРА (сыграно: {played_rounds}, пересдач при 4 пасах: {skipped_rounds})")
    print("==================================================")
    print(
        f"Команда A (Weak без ML):      {total_points[0]:,} очк. | "
        f"заказов: {bids_made[0]} | побед: {round(winrate_a, 1)}% | байтов: {bayts[0]}"
    )
    print(
        f"Команда B (Heuristic без ML): {total_points[1]:,} очк. | "
        f"заказов: {bids_made[1]} | побед: {round(winrate_b, 1)}% | байтов: {bayts[1]}"
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    teams = ['Команда A\n(Weak без ML)', 'Команда B\n(Heuristic без ML)']
    colors = ['#e74c3c', '#3498db']

    axes[0].bar(teams, total_points, color=colors)
    axes[0].set_title('Общий счёт (очки)')

    axes[1].bar(teams, [winrate_a, winrate_b], color=colors)
    axes[1].set_title('Винрейт заказанных игр (%)')
    axes[1].set_ylim(0, 100)

    axes[2].bar(teams, bayts, color=colors)
    axes[2].set_title('Количество байтов')

    plt.tight_layout()
    plot_path = os.path.join(plots_dir, '13_weak_vs_strong_no_ml.png')
    plt.savefig(plot_path)
    plt.close()

    print(f"\nГрафик сохранён в: {plot_path}")


if __name__ == '__main__':
    run_battle(num_rounds=5000)