import os
import csv
import random
from typing import Any
from engine.cards import extract_hand_features
from engine.enums import Suit
from engine.game import play_single_round
from engine.bots import HeuristicBot
from engine.structures import Card


def exploratory_trump_strategy(
    hands: list[list[Card]],
    open_card: Card,
    dealer_idx: int,
    state_holder: dict[str, Any],
) -> tuple[Suit, int]:
    bidder_idx = random.randint(0, 3)
    seat_pos = (bidder_idx - (dealer_idx + 1)) % 4

    if random.random() < 0.5:
        bid_round = 1
        chosen_trump = open_card.suit
    else:
        bid_round = 2
        other_suits = [s for s in Suit if s != open_card.suit]
        chosen_trump = random.choice(other_suits)

    state_holder['initial_hand_6'] = list(hands[bidder_idx])
    state_holder['open_card'] = open_card
    state_holder['trump'] = chosen_trump
    state_holder['seat_pos'] = seat_pos
    state_holder['bid_round'] = bid_round
    state_holder['bidder_idx'] = bidder_idx

    return chosen_trump, bidder_idx


def generate_dataset(num_rounds=60000, output_path='data/debertz_2x2.csv'):
    folder = os.path.dirname(output_path)
    if folder != '':
        os.makedirs(folder, exist_ok=True)

    bots = []
    for i in range(4):
        bots.append(HeuristicBot())

    dataset_rows = []

    print(f"Начинаем генерацию {num_rounds} раздач...")

    for round_idx in range(num_rounds):
        dealer_idx = round_idx % 4
        round_state = {}

        def strategy_wrapper(hands, open_card, d_idx):
            return exploratory_trump_strategy(hands, open_card, d_idx, round_state)

        game_result = play_single_round(
            bots,
            strategy_wrapper,
            dealer_idx=dealer_idx,
            verbose=False
        )

        features = extract_hand_features(
            round_state['initial_hand_6'],
            round_state['open_card'],
            round_state['trump'],
            round_state['seat_pos'],
            round_state['bid_round']
        )

        bidding_team = round_state['bidder_idx'] % 2
        defender_team = 1 - bidding_team

        team_points = game_result.total_scores[bidding_team]
        opp_points = game_result.total_scores[defender_team]

        team_won = 1 if team_points > opp_points else 0
        is_bayt = 1 if team_points == 0 else 0

        row = features.to_dict()
        row['is_bayt'] = is_bayt
        row['team_points'] = team_points
        row['opp_points'] = opp_points
        row['team_won'] = team_won

        dataset_rows.append(row)

        if (round_idx + 1) % 10000 == 0:
            print(f"Сыграно {round_idx + 1} / {num_rounds} раздач...")

    fieldnames = list(dataset_rows[0].keys())
    with open(output_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dataset_rows)

    print(f"Готово! Датасет сохранен в {output_path} ({len(dataset_rows)} строк, {len(fieldnames)} колонок).")


if __name__ == '__main__':
    generate_dataset(num_rounds=60000, output_path='data/debertz_2x2.csv')