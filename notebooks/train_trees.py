import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def run_decision_tree(csv_path='data/debertz_2x2.csv', plots_dir='reports/plots'):
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style='whitegrid')

    df = pd.read_csv(csv_path)

    target_cols = ['team_won', 'team_points', 'opp_points', 'is_bayt']
    X = df.drop(columns=target_cols)
    y = df['team_won']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print('==================================================')
    print('1. ПРОВЕРКА ПЕРЕОБУЧЕНИЯ (max_depth=None)')
    print('==================================================')
    full_tree = DecisionTreeClassifier(max_depth=None, random_state=42)
    full_tree.fit(X_train, y_train)

    full_train_acc = accuracy_score(y_train, full_tree.predict(X_train))
    full_test_acc = accuracy_score(y_test, full_tree.predict(X_test))

    print(f'Train Accuracy: {round(full_train_acc * 100, 2)}%')
    print(f'Test Accuracy:  {round(full_test_acc * 100, 2)}%')
    print(f'Разница:        {round((full_train_acc - full_test_acc) * 100, 2)}%')

    print('\n==================================================')
    print('2. ПОДБОР ОПТИМАЛЬНОЙ ГЛУБИНЫ (max_depth от 2 до 15)')
    print('==================================================')
    depths = list(range(2, 16))
    train_scores = []
    test_scores = []

    best_depth = 2
    best_test_acc = 0

    for d in depths:
        model = DecisionTreeClassifier(max_depth=d, random_state=42)
        model.fit(X_train, y_train)

        tr_acc = accuracy_score(y_train, model.predict(X_train))
        te_acc = accuracy_score(y_test, model.predict(X_test))

        train_scores.append(tr_acc * 100)
        test_scores.append(te_acc * 100)

        print(f'depth={d:2d} -> train: {round(tr_acc * 100, 2)}%, test: {round(te_acc * 100, 2)}%')

        if te_acc > best_test_acc:
            best_test_acc = te_acc
            best_depth = d

    print(f'\nОптимальная глубина: max_depth={best_depth} (Test Accuracy: {round(best_test_acc * 100, 2)}%)')

    plt.figure(figsize=(9, 5))
    plt.plot(depths, train_scores, marker='o', label='Train Accuracy')
    plt.plot(depths, test_scores, marker='o', label='Test Accuracy')
    plt.axvline(best_depth, color='red', linestyle='--', label=f'Лучшая глубина ({best_depth})')
    plt.title('Train Accuracy vs Test Accuracy по глубине дерева')
    plt.xlabel('max_depth')
    plt.ylabel('Accuracy, %')
    plt.xticks(depths)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '7_tree_depth_overfitting.png'))
    plt.close()

    print('\n==================================================')
    print('3. ИНТЕРПРЕТИРУЕМОЕ ДЕРЕВО (max_depth=3)')
    print('==================================================')
    small_tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    small_tree.fit(X_train, y_train)

    rules = export_text(small_tree, feature_names=list(X.columns))
    print(rules)

    plt.figure(figsize=(20, 10))
    plot_tree(
        small_tree,
        feature_names=list(X.columns),
        class_names=['Пас (0)', 'Играть (1)'],
        filled=True,
        rounded=True,
        fontsize=10
    )
    plt.title('Дерево решений (max_depth=3) — правила заказа козыря')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '8_decision_tree_depth3.png'))
    plt.close()

    print('\n==================================================')
    print(f'4. МЕТРИКИ ЛУЧШЕГО ДЕРЕВА (max_depth={best_depth})')
    print('==================================================')
    best_model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
    best_model.fit(X_train, y_train)

    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=['Байт/Пас (0)', 'Победа/Играть (1)']))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print('Матрица ошибок (Confusion Matrix):')
    print(f'True Negative  (сказали Пас, был бы Байт):     {tn}')
    print(f'False Positive (сказали Играть, получили Байт): {fp}')
    print(f'False Negative (сказали Пас, могли Выиграть):   {fn}')
    print(f'True Positive  (сказали Играть, Выиграли):      {tp}')

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Предсказан Пас (0)', 'Предсказана Игра (1)'],
        yticklabels=['Реально Байт (0)', 'Реально Победа (1)']
    )
    plt.title(f'Матрица ошибок (max_depth={best_depth})')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '9_confusion_matrix.png'))
    plt.close()

    print(f'\nВсе графики сохранены в папку: {plots_dir}')


if __name__ == '__main__':
    run_decision_tree('data/debertz_2x2.csv', 'reports/plots')