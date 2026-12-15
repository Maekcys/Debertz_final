import pandas as pd


def check_dataset(csv_path='data/debertz_2x2.csv'):
    print(f"Загружаем датасет: {csv_path}...")
    df = pd.read_csv(csv_path)

    print("\n" + "=" * 50)
    print("1. ОБЩАЯ ИНФОРМАЦИЯ")
    print("=" * 50)
    print(f"Размер таблицы: {df.shape[0]} строк, {df.shape[1]} колонок")
    print(f"Всего пропусков (NaN): {df.isnull().sum().sum()}")
    print(f"Полных дубликатов строк: {df.duplicated().sum()}")

    print("\n" + "=" * 50)
    print("2. БАЛАНС ЦЕЛЕВОЙ ПЕРЕМЕННОЙ (team_won)")
    print("=" * 50)
    win_counts = df['team_won'].value_counts()
    win_shares = df['team_won'].value_counts(normalize=True) * 100
    print(f"Победы (1): {win_counts.get(1, 0)} ({win_shares.get(1, 0):.1f}%)")
    print(f"Байты/Поражения (0): {win_counts.get(0, 0)} ({win_shares.get(0, 0):.1f}%)")

    print("\n" + "=" * 50)
    print("3. ПЕРВЫЕ 5 СТРОК ТАБЛИЦЫ")
    print("=" * 50)
    # Настраиваем pandas, чтобы в консоли не обрезались колонки
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    print(df.head())

    print("\n" + "=" * 50)
    print("4. СТАТИСТИКА ПО ПРИЗНАКАМ (min / mean / max)")
    print("=" * 50)
    stats = df.describe().T[['min', 'mean', 'max', 'std']].round(2)
    print(stats)

    # Автоматическая проверка здравого смысла (assert-тесты)
    print("\n" + "=" * 50)
    print("5. АВТОМАТИЧЕСКАЯ ПРОВЕРКА ДИАПАЗОНОВ")
    print("=" * 50)
    assert df.shape[0] >= 50000, "Ошибка: в датасете меньше 50 000 строк!"
    assert df.shape[1] >= 25, "Ошибка: в датасете меньше 25 колонок!"
    assert df.isnull().sum().sum() == 0, "Ошибка: в данных есть пропуски!"
    assert df['trump_count'].min() >= 0 and df['trump_count'].max() <= 6, "Некорректный trump_count!"
    assert df['team_points'].min() >= 0 and df['team_points'].max() <= 300, "Некорректный team_points!"

    print("Все проверки успешно пройдены! Данные готовы для обучения модели.")


if __name__ == '__main__':
    check_dataset('data/debertz_2x2.csv')