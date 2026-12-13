import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import shap
from pytorch_tabnet.tab_model import TabNetClassifier
import warnings
import json
import os
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import random
import torch
from pandas import ExcelWriter

# ========== 通用工具函数区 ==========
# 设置全局随机种子，保证实验可复现（像给每个人都发一张身份证，保证每次实验都一样）
def set_seed(seed=42):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 数据预处理相关函数 ==========
def load_and_preprocess_data(path):
    data = pd.read_csv(path)
    label_col = data.columns[0]
    feature_cols = data.columns[1:]
    # 标签映射（二分类）
    label_map = {
        'Engaging': 'good', 'Efficient': 'good', 'User-Friendly': 'good',
        'Well-structured': 'good', 'Intuitive': 'good', 'Clear and concise': 'good',
        'Adequate': 'good', 'Inconsistent Navigation': 'bad',
        'Confusing': 'bad', 'Limited Menu Options': 'bad'
    }
    data[label_col] = data[label_col].map(label_map)
    print('\n二分类标签分布:', data[label_col].value_counts())
    # 特征自动编码
    for col in feature_cols:
        if data[col].dtype == 'object' or str(data[col].dtype).startswith('string'):
            data[col] = LabelEncoder().fit_transform(data[col].astype(str))
    # 缺失值填充
    imputer = SimpleImputer(strategy='mean')
    data[feature_cols] = imputer.fit_transform(data[feature_cols])
    # 特征缩放
    scaler = StandardScaler()
    data[feature_cols] = scaler.fit_transform(data[feature_cols])
    # 标签编码
    y = data[label_col]
    y_encoded = LabelEncoder().fit_transform(y)
    X = data[feature_cols]
    return X, y_encoded, feature_cols

# 类别不平衡处理
def balance_data(X, y):
    print("\n类别分布（平衡前）：\n", pd.Series(y).value_counts())
    if len(set(y)) > 1 and min(pd.Series(y).value_counts()) < 0.8*max(pd.Series(y).value_counts()):
        sm = SMOTE(random_state=42)
        X, y = sm.fit_resample(X, y)
        print("类别不平衡，已用SMOTE自动平衡！")
    print("类别分布（平衡后）：\n", pd.Series(y).value_counts())
    return X, y

# 特征筛选
def select_features(X, y, feature_cols, k=10):
    selector = SelectKBest(score_func=f_classif, k=k)
    X_selected = selector.fit_transform(X, y)
    selected_feature_indices = selector.get_support(indices=True)
    selected_feature_names = feature_cols[selected_feature_indices]
    print("最终保留的特征:", list(selected_feature_names))
    return X_selected, selected_feature_names

# 特征相关性分析
def feature_correlation_analysis(X, y, feature_cols):
    print("\n【特征与标签相关性分析】")
    correlations = mutual_info_classif(X, y, discrete_features='auto')
    for name, score in zip(feature_cols, correlations):
        print(f"特征: {name:25s}  相关性: {score:.4f}")

# ========== 训练与评估通用函数 ==========
def train_and_evaluate(model, X_train, y_train, X_test, y_test, name=None, save_matrix=False, matrix_dir='matrices'):
    """训练并评估模型，输出准确率、分类报告和混淆矩阵，并可保存混淆矩阵图片"""
    if name:
        print(f"\n【{name}】模型训练与评估：")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred)
    print(f"准确率: {acc:.4f}")
    print("分类报告:\n", classification_report(y_test, y_pred, digits=4))
    print("混淆矩阵:\n", matrix)
    # 保存混淆矩阵图片
    if save_matrix:
        if not os.path.exists(matrix_dir):
            os.makedirs(matrix_dir)
        plt.figure(figsize=(5,4))
        sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.title(f'{name} 混淆矩阵')
        plt.tight_layout()
        plt.savefig(os.path.join(matrix_dir, f'{name}_confusion_matrix.png'))
        plt.close()
    return acc, y_pred, report, matrix

# ========== 超参数搜索与参数保存 ==========
def search_best_params(model, param_grid, X_train, y_train, search_type='grid', cv=3):
    """自动搜索最优参数，支持GridSearchCV和RandomizedSearchCV"""
    if search_type == 'grid':
        searcher = GridSearchCV(model, param_grid, cv=cv, n_jobs=-1, scoring='accuracy')
    else:
        searcher = RandomizedSearchCV(model, param_grid, cv=cv, n_jobs=-1, scoring='accuracy', random_state=42)
    searcher.fit(X_train, y_train)
    print(f"最优参数: {searcher.best_params_}")
    print(f"最优分数: {searcher.best_score_:.4f}")
    return searcher.best_estimator_, searcher.best_params_

def save_params(params, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

def load_params(path):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

# ========== 主流程 ==========
if __name__ == '__main__':
    # 1. 数据加载与预处理
    X, y, feature_cols = load_and_preprocess_data('data.csv')
    X, y = balance_data(X, y)
    X_selected, selected_feature_names = select_features(X, y, feature_cols, k=10)
    feature_correlation_analysis(X, y, feature_cols)
    X_train, X_test, y_train, y_test = train_test_split(X_selected, y, test_size=0.2, random_state=42)

    # 2. 多模型训练与评估
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(random_state=42, probability=True),
        'Random Forest': RandomForestClassifier(random_state=42),
        'AdaBoost': AdaBoostClassifier(random_state=42),
        'XGBoost': xgb.XGBClassifier(eval_metric='mlogloss', random_state=42),
        'TabNet': TabNetClassifier(verbose=0, seed=42, n_d=16, n_a=16, n_steps=5, gamma=1.5, lambda_sparse=1e-4, momentum=0.03)
    }
    best_models = {}
    best_scores = {}
    all_reports = {}
    all_predictions = {}
    for name, model in models.items():
        acc, y_pred, report, matrix = train_and_evaluate(model, X_train, y_train, X_test, y_test, name, save_matrix=True)
        best_models[name] = model
        best_scores[name] = acc
        all_reports[name] = report
        all_predictions[name] = {'预测': y_pred, '真实': y_test}

    # 保存所有输出与指标到Excel
    with ExcelWriter('model_outputs_and_metrics.xlsx') as writer:
        # 保存每个模型的预测与真实标签
        for name, pred_dict in all_predictions.items():
            df_pred = pd.DataFrame({'预测': pred_dict['预测'], '真实': pred_dict['真实']})
            df_pred.to_excel(writer, sheet_name=f'{name}_预测', index=False)
        # 保存每个模型的评价指标
        metrics_rows = []
        for name, report in all_reports.items():
            row = {'模型': name}
            for label, metrics in report.items():
                if isinstance(metrics, dict):
                    for m, v in metrics.items():
                        row[f'{label}_{m}'] = v
            metrics_rows.append(row)
        df_metrics = pd.DataFrame(metrics_rows)
        df_metrics.to_excel(writer, sheet_name='模型评价指标', index=False)
        # 保存训练集和测试集
        X_train_df = pd.DataFrame(X_train, columns=selected_feature_names)
        X_train_df['标签'] = y_train
        X_train_df.to_excel(writer, sheet_name='训练集', index=False)
        X_test_df = pd.DataFrame(X_test, columns=selected_feature_names)
        X_test_df['标签'] = y_test
        X_test_df.to_excel(writer, sheet_name='测试集', index=False)
    print('\n所有模型输出、评价指标、训练集和测试集已保存到 model_outputs_and_metrics.xlsx！')

    # 3. 超参数搜索与保存
    model_param_grid = {
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {'n_estimators': [100, 200], 'max_depth': [None, 5, 10], 'min_samples_split': [2, 5]}
        },
        'XGBoost': {
            'model': xgb.XGBClassifier(eval_metric='mlogloss', random_state=42),
            'params': {'n_estimators': [100, 200], 'max_depth': [3, 5, 8], 'learning_rate': [0.01, 0.1, 0.2]}
        },
        'SVM': {
            'model': SVC(probability=True, random_state=42),
            'params': {'C': [0.1, 1, 10], 'kernel': ['rbf', 'linear']}
        },
        'Logistic Regression': {
            'model': LogisticRegression(max_iter=1000, random_state=42),
            'params': {'C': [0.1, 1, 10], 'solver': ['lbfgs', 'liblinear']}
        },
        'AdaBoost': {
            'model': AdaBoostClassifier(random_state=42),
            'params': {'n_estimators': [50, 100, 200, 300], 'learning_rate': [0.01, 0.05, 0.1, 0.2, 1.0]}
        }
    }
    param_save_path = 'best_model_params.json'
    best_model_params = load_params(param_save_path)
    for name, conf in model_param_grid.items():
        print(f"\n{name} 参数搜索中...")
        _, best_params = search_best_params(conf['model'], conf['params'], X_train, y_train, search_type='grid')
        best_model_params[name] = best_params
    save_params(best_model_params, param_save_path)
    print("\n所有模型最优参数已保存！")

    # 4. 集成模型（Voting）示例
    # 这里用优化后的模型参数初始化模型（如果需要）
    rf = RandomForestClassifier(random_state=42, **best_model_params.get('Random Forest', {}))
    xgbc = xgb.XGBClassifier(eval_metric='mlogloss', random_state=42, **best_model_params.get('XGBoost', {}))
    svm = SVC(probability=True, random_state=42, **best_model_params.get('SVM', {}))
    logreg = LogisticRegression(max_iter=1000, random_state=42, **best_model_params.get('Logistic Regression', {}))
    adaboost = AdaBoostClassifier(random_state=42, **best_model_params.get('AdaBoost', {}))
    voting = VotingClassifier(estimators=[
        ('rf', rf),
        ('xgb', xgbc),
        ('svm', svm),
        ('logreg', logreg),
        ('adaboost', adaboost)
    ], voting='soft')
    print("\n【Voting集成模型评估】")
    train_and_evaluate(voting, X_train, y_train, X_test, y_test, name='Voting集成')

    # 5. 你可以根据需要继续扩展，比如增加模型解释、可视化等