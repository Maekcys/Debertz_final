import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    brier_score_loss,
    mean_absolute_error,
)


def run_ensembles(csv_path='data/debertz_2x2.csv', plots_dir='reports/plots', models_dir='models'):
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    sns.set_theme(style='whitegrid')

    df = pd.read_csv(csv_path)

    target_cols = ['team_won', 'team_points', 'opp_points', 'is_bayt']
    X = df.drop(columns=target_cols)
    y_class = df['team_won']
    y_points = df['team_points']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_class, test_size=0.2, random_state=42, stratify=y_class
    )

    dt_model = DecisionTreeClassifier(max_depth=7, random_state=42)
    rf_model = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    gb_model = GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
    )
    gb_calibrated = CalibratedClassifierCV(
        estimator=GradientBoostingClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        ),
        method='sigmoid',
        cv=5,
    )

    models_list = [
        ('DecisionTree', dt_model),
        ('RandomForest (300)', rf_model),
        ('GradientBoosting (400)', gb_model),
        ('GB + Calibration', gb_calibrated),
    ]

    print('==================================================')
    print('1. СРАВНЕНИЕ КЛАССИФИКАТОРОВ (Accuracy, ROC-AUC, Precision, Brier)')
    print('==================================================')

    results_rows = []

    for name, model in models_list:
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        prec = precision_score(y_test, y_pred)
        brier = brier_score_loss(y_test, y_proba)

        results_rows.append({
            'Model': name,
            'Accuracy': round(acc, 4),
            'ROC-AUC': round(auc, 4),
            'Precision (Играть)': round(prec, 4),
            'Brier (ниже=лучше)': round(brier, 4),
        })

    results_df = pd.DataFrame(results_rows)
    print(results_df.to_string(index=False))

    print('\n==================================================')
    print('2. НАСТРОЙКА ПОРОГА УВЕРЕННОСТИ (GB + Calibration)')
    print('==================================================')

    best_proba = gb_calibrated.predict_proba(X_test)[:, 1]
    thresholds = [0.50, 0.60, 0.65, 0.70, 0.75]

    for thr in thresholds:
        custom_pred = [1 if p >= thr else 0 for p in best_proba]

        played_count = 0
        bayt_count = 0
        for i in range(len(custom_pred)):
            if custom_pred[i] == 1:
                played_count += 1
                if y_test.iloc[i] == 0:
                    bayt_count += 1

        bayt_rate = (bayt_count / played_count) * 100 if played_count > 0 else 0
        play_share = (played_count / len(custom_pred)) * 100
        print(
            f'Порог >= {thr:.2f}: играем {round(play_share, 1)}% рук ({played_count}), '
            f'доля байтов = {round(bayt_rate, 1)}% ({bayt_count})'
        )

    print('\n==================================================')
    print('3. ТОП-10 ВАЖНЕЙШИХ ПРИЗНАКОВ (GradientBoosting)')
    print('==================================================')

    feature_names = list(X.columns)
    importances = gb_model.feature_importances_

    imp_rows = [
        {'feature': feature_names[i], 'importance': importances[i]}
        for i in range(len(feature_names))
    ]
    imp_df = pd.DataFrame(imp_rows).sort_values(by='importance', ascending=False)
    top_10 = imp_df.head(10)

    print(top_10.to_string(index=False))

    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_10, x='importance', y='feature', palette='viridis')
    plt.title('Топ-10 важнейших признаков для победы в Деберце 2x2 (GB)')
    plt.xlabel('Важность признака')
    plt.ylabel('Признак')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, '10_feature_importances.png'))
    plt.close()

    print('\n==================================================')
    print('4. РЕГРЕССОР ОЧКОВ (GradientBoostingRegressor)')
    print('==================================================')

    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X, y_points, test_size=0.2, random_state=42
    )

    points_model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        random_state=42,
    )
    points_model.fit(X_train_reg, y_train_reg)

    points_pred = points_model.predict(X_test_reg)
    mae = mean_absolute_error(y_test_reg, points_pred)
    print(f'Средняя абсолютная ошибка (MAE): ±{round(mae, 2)} очков')

    print('\n==================================================')
    print('5. СОХРАНЕНИЕ МОДЕЛЕЙ')
    print('==================================================')

    bid_model_path = os.path.join(models_dir, 'rf_bid_model.pkl')
    points_model_path = os.path.join(models_dir, 'rf_points_model.pkl')

    joblib.dump(gb_calibrated, bid_model_path)
    joblib.dump(points_model, points_model_path)

    print('Сохранена откалиброванная модель заказа козыря (GB):', bid_model_path)
    print('Сохранена модель прогноза очков (GB):', points_model_path)
    print('График важности признаков сохранен в:', os.path.join(plots_dir, '10_feature_importances.png'))


if __name__ == '__main__':
    run_ensembles('data/debertz_2x2.csv', 'reports/plots', 'models')