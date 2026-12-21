import joblib
import pandas as pd

from engine.cards import SUITS, extract_hand_features
from engine.enums import Rank, Suit
from engine.structures import Card

SUIT_ALIASES: dict[str, Suit] = {
    'S': Suit.SPADES, 'SPADE': Suit.SPADES, 'SPADES': Suit.SPADES,
    'H': Suit.HEARTS, 'HEART': Suit.HEARTS, 'HEARTS': Suit.HEARTS,
    'D': Suit.DIAMONDS, 'DIAMOND': Suit.DIAMONDS, 'DIAMONDS': Suit.DIAMONDS,
    'C': Suit.CLUBS, 'CLUB': Suit.CLUBS, 'CLUBS': Suit.CLUBS,
}


def parse_card(text: str) -> Card:
    parts = text.strip().split()
    if len(parts) != 2:
        raise ValueError(f"Неверный формат карты: '{text}'. Пример: J Spades или J S")

    rank_raw = parts[0].upper()
    suit_raw = parts[1].upper()

    try:
        rank = Rank(rank_raw)
    except ValueError:
        raise ValueError(f"Неизвестный ранг: '{parts[0]}'") from None

    if suit_raw not in SUIT_ALIASES:
        raise ValueError(f"Неизвестная масть: '{parts[1]}'")

    return Card(rank, SUIT_ALIASES[suit_raw])


def analyze_hand(
    hand_6: list[Card],
    open_card: Card,
    seat_pos: int,
    bid_model,
    points_model,
    threshold: float = 0.58,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for trump in SUITS:
        if trump == open_card.suit:
            bid_round = 1
            round_label = 'открытый козырь'
        else:
            bid_round = 2
            round_label = '2-й круг'

        features = extract_hand_features(hand_6, open_card, trump, seat_pos, bid_round)
        df_row = pd.DataFrame([features.to_dict()])

        win_proba = float(bid_model.predict_proba(df_row)[0][1])
        expected_points = float(points_model.predict(df_row)[0])

        recommendation = 'ИГРАТЬ!' if win_proba >= threshold else 'ПАС'

        rows.append({
            'trump': trump.value,
            'round_label': round_label,
            'win_pct': round(win_proba * 100, 1),
            'expected_points': round(expected_points),
            'recommendation': recommendation,
        })

    return rows


def run_advisor() -> None:
    bid_model = joblib.load('models/rf_bid_model.pkl')
    points_model = joblib.load('models/rf_points_model.pkl')

    print("=== ИНТЕРАКТИВНЫЙ ML-СОВЕТНИК ПО ДЕБЕРЦУ 2x2 ===")
    print("Формат ввода карт через запятую (пример: J S, 9 S, 8 S, A H, 10 D, 7 C)")
    hand_raw = input("Введите ваши 6 карт: ")
    hand_6 = [parse_card(item) for item in hand_raw.split(',')]

    if len(hand_6) != 6:
        print(f"Ошибка: нужно ровно 6 карт, введено {len(hand_6)}.")
        return

    open_raw = input("Введите открытую карту на столе (пример: Q S): ")
    open_card = parse_card(open_raw)

    seat_pos = int(input("Введите вашу позицию за столом (0-3, где 3 — сдающий): "))

    results = analyze_hand(hand_6, open_card, seat_pos, bid_model, points_model)

    print("\n--- РЕКОМЕНДАЦИИ МОДЕЛИ ---")
    for r in results:
        print(
            f"{str(r['trump']):8s} ({str(r['round_label']):15s}): "
            f"шанс победы {r['win_pct']:5.1f}% | "
            f"прогноз: {r['expected_points']:3d} очк. -> {r['recommendation']}"
        )


if __name__ == '__main__':
    run_advisor()