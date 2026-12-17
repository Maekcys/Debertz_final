import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def make_trump_group(row):
    has_j = row['has_trump_J']
    has_9 = row['has_trump_9']

    if has_j == 1 and has_9 == 1:
        return 'J + 9'
    elif has_j == 1 and has_9 == 0:
        return 'Только J'
    elif has_j == 0 and has_9 == 1:
        return 'Только 9'
    else:
        return 'Нет J и 9'


def run_eda(csv_path='data/debertz_2x2.csv', plots_dir='reports/plots'):
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style='whitegrid')

    df = pd.read_csv(csv_path)

    win_counts = df['team_won'].value_counts()
    win_pct = (win_counts.get(1, 0) / len(df)) * 100
    loss_pct = (win_counts.get(0, 0) / len(df)) * 100

    plt.figure(figsize=(6, 4))
    labels = ['Победы (1)', 'Байты / поражения (0)']
    values = [win_pct, loss_pct]
    colors = ['#2ecc71', '#e74c3c']
    bars = plt.bar(labels, values, color=colors)
    plt.title('1. Баланс побед и байтов при заказе козыря')
    plt.ylabel('Доля, %')
    plt.ylim(0, 100)
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 1.5, f'{round(height, 1)}%', ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '1_class_balance.png'))
    plt.close()

    winrate_by_trumps = df.groupby('trump_count')['team_won'].mean() * 100

    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(winrate_by_trumps.index.astype(str), winrate_by_trumps.values, color='#3498db')
    plt.axhline(50, color='red', linestyle='--', label='Порог 50%')
    plt.title('2. Зависимость винрейта от количества козырей (trump_count)')
    plt.xlabel('Количество козырей на первых 6 картах')
    plt.ylabel('Винрейт, %')
    plt.ylim(0, 105)
    plt.legend()
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 1.5, f'{round(height, 1)}%', ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '2_winrate_by_trump_count.png'))
    plt.close()

    groups = []
    for i in range(len(df)):
        row = df.iloc[i]
        groups.append(make_trump_group(row))
    df['senior_trump_group'] = groups

    group_order = ['J + 9', 'Только J', 'Только 9', 'Нет J и 9']
    winrate_by_group = df.groupby('senior_trump_group')['team_won'].mean() * 100
    ordered_values = []
    for g in group_order:
        ordered_values.append(winrate_by_group.get(g, 0))

    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(group_order, ordered_values, color=['#9b59b6', '#3498db', '#1abc9c', '#95a5a6'])
    plt.axhline(50, color='red', linestyle='--', label='Порог 50%')
    plt.title('3. Влияние старших козырей (J и 9) на винрейт')
    plt.xlabel('Группа козырей на руке')
    plt.ylabel('Винрейт, %')
    plt.ylim(0, 105)
    plt.legend()
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 1.5, f'{round(height, 1)}%', ha='center')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '3_senior_trumps_effect.png'))
    plt.close()

    numeric_df = df.drop(columns=['senior_trump_group'])
    corr_matrix = numeric_df.corr()

    plt.figure(figsize=(14, 11))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, annot_kws={'size': 7})
    plt.title('4. Тепловая карта корреляций признаков')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '4_correlation_heatmap.png'))
    plt.close()

    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=df, x='seat_pos', y='team_points', palette='viridis')
    plt.title('5. Средние очки команды в зависимости от позиции за столом (seat_pos)')
    plt.xlabel('Позиция игрока (0 — первый после сдающего, 3 — сдающий)')
    plt.ylabel('Средние очки команды (team_points)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '5_points_by_seat_pos.png'))
    plt.close()

    plt.figure(figsize=(8, 4.5))
    sns.boxplot(data=df, x='side_aces_count', y='team_points', palette='Set2')
    plt.title('6. Распределение очков команды по числу некозырных тузов')
    plt.xlabel('Количество некозырных тузов (side_aces_count)')
    plt.ylabel('Очки команды (team_points)')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '6_points_by_side_aces.png'))
    plt.close()

    print('==================================================')
    print('КЛЮЧЕВЫЕ ЧИСЛА И ИНСАЙТЫ (для отчета / сайта)')
    print('==================================================')
    print(f'1. Баланс классов: побед {round(win_pct, 1)}%, байтов/поражений {round(loss_pct, 1)}%.')

    break_point = None
    for count in winrate_by_trumps.index:
        if winrate_by_trumps[count] > 50:
            break_point = count
            break
    print(f'2. Точка перелома (>50% побед) по козырям: {break_point} козыря(ей) на руке.')

    print('3. Винрейт по старшим козырям:')
    for g in group_order:
        print(f'   - {g}: {round(winrate_by_group.get(g, 0), 1)}%')

    corr_won = corr_matrix['team_won'].drop(['team_won', 'team_points', 'opp_points', 'is_bayt'])
    top_won = corr_won.abs().sort_values(ascending=False).head(5)
    print('4. Топ-5 признаков по корреляции с победой (team_won):')
    for col in top_won.index:
        print(f'   - {col}: {round(corr_won[col], 3)}')

    pts_by_seat = df.groupby('seat_pos')['team_points'].mean().round(1)
    print('5. Средние очки по позиции за столом (seat_pos):')
    for pos in pts_by_seat.index:
        print(f'   - Позиция {pos}: {pts_by_seat[pos]} очк.')

    pts_by_aces = df.groupby('side_aces_count')['team_points'].mean().round(1)
    print('6. Средние очки по количеству некозырных тузов (side_aces_count):')
    for aces in pts_by_aces.index:
        print(f'   - {aces} туз(а/ов): {pts_by_aces[aces]} очк.')

    print(f'\nВсе 6 графиков сохранены в папку: {plots_dir}')


if __name__ == '__main__':
    run_eda('data/debertz_2x2.csv', 'reports/plots')