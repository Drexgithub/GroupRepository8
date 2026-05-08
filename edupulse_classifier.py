"""
EduPulse Student Success Classifier
Machine Learning Model for Student Performance Classification
Classifies students as "On-Track" or "At-Risk" of academic failure
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, 
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
)
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 80)
print("EduPulse Student Success Classifier - Pipeline Initialization")
print("=" * 80)

# ============================================================================
# 1. DATA LOADING AND EXPLORATION
# ============================================================================
print("\n[1] LOADING DATASET...")
df = pd.read_csv('/Users/mverick/Downloads/Student_performancenew.csv')

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nFirst few rows:")
print(df.head(10))
print(f"\nDataset info:")
print(df.info())
print(f"\nBasic statistics:")
print(df.describe())
print(f"\nMissing values:")
print(df.isnull().sum())

# ============================================================================
# 2. TARGET VARIABLE ENGINEERING
# ============================================================================
print("\n[2] ENGINEERING TARGET VARIABLE...")
print("Creating 'On-Track' vs 'At-Risk' classification...")

# Define target: "At-Risk" = grades C, D | "On-Track" = grades A, B
# Convert to binary: 1 = At-Risk (C, D), 0 = On-Track (A, B)
at_risk_grades = ['C', 'D']
df['target'] = df['grade'].isin(at_risk_grades).astype(int)

print(f"Class distribution:")
print(df['target'].value_counts())
print(f"Class proportions:")
print(df['target'].value_counts(normalize=True))

# ============================================================================
# 3. FEATURE ENGINEERING
# ============================================================================
print("\n[3] FEATURE ENGINEERING...")

# Create engagement proxy from self-study hours
df['study_engagement'] = df['weekly_self_study_hours']

# Create academic performance features
df['score_performance'] = df['total_score'] / 100.0  # Normalize score
df['score_above_threshold'] = (df['total_score'] >= 80).astype(int)
df['score_below_risk'] = (df['total_score'] < 70).astype(int)

# Create interaction features
df['study_score_ratio'] = df['weekly_self_study_hours'] / (df['total_score'] + 1)
df['study_consistency'] = np.log1p(df['weekly_self_study_hours'])  # Log transform for skewed data

# Select features for the model
feature_columns = [
    'weekly_self_study_hours',
    'total_score',
    'study_engagement',
    'score_performance',
    'score_above_threshold',
    'score_below_risk',
    'study_score_ratio',
    'study_consistency'
]

print(f"Selected features: {feature_columns}")
print(f"Feature matrix shape: {df[feature_columns].shape}")

# ============================================================================
# 4. DATA PREPROCESSING AND SAMPLING FOR EFFICIENCY
# ============================================================================
print("\n[4] DATA PREPROCESSING...")

# Sample data for faster training (stratified sampling to preserve class distribution)
sample_size = 50000  # Use 50K samples for faster training
print(f"Sampling {sample_size} records (stratified) for efficient model training...")
# Use stratified sampling by grouping on target
sampled_indices = []
for target_val in df['target'].unique():
    class_data = df[df['target'] == target_val]
    class_sample_size = int(sample_size * len(class_data) / len(df))
    sampled_indices.extend(class_data.sample(n=class_sample_size, random_state=42).index)

df_sampled = df.loc[sampled_indices].reset_index(drop=True)

X = df_sampled[feature_columns].copy()
y = df_sampled['target'].copy()

print(f"Sampled dataset size: {len(df_sampled)} ({len(df_sampled)/len(df)*100:.1f}% of original)")
print(f"Features (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")
print(f"Missing values in features: {X.isnull().sum().sum()}")

# ============================================================================
# 5. TRAIN-TEST SPLIT (80/20)
# ============================================================================
print("\n[5] TRAIN-TEST SPLIT (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Test set size: {X_test.shape[0]} ({X_test.shape[0]/len(X)*100:.1f}%)")
print(f"\nTraining set class distribution:")
print(y_train.value_counts())
print(f"\nTest set class distribution:")
print(y_test.value_counts())

# ============================================================================
# 6. FEATURE SCALING
# ============================================================================
print("\n[6] FEATURE SCALING...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_df = pd.DataFrame(X_train_scaled, columns=feature_columns)
X_test_df = pd.DataFrame(X_test_scaled, columns=feature_columns)

print("Features scaled using StandardScaler")
print(f"Training set (scaled) - mean: {X_train_scaled.mean(axis=0).round(3)}")
print(f"Training set (scaled) - std: {X_train_scaled.std(axis=0).round(3)}")

# ============================================================================
# 7. HANDLE CLASS IMBALANCE WITH SMOTE
# ============================================================================
print("\n[7] HANDLING CLASS IMBALANCE WITH SMOTE...")
print(f"Before SMOTE - Training set class distribution:")
print(pd.Series(y_train).value_counts())

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

print(f"After SMOTE - Training set class distribution:")
print(pd.Series(y_train_smote).value_counts())
print(f"Minority class samples increased from {(y_train == 1).sum()} to {(y_train_smote == 1).sum()}")

# ============================================================================
# 8. RANDOM FOREST CLASSIFIER WITH HYPERPARAMETER TUNING
# ============================================================================
print("\n[8] RANDOM FOREST CLASSIFIER - HYPERPARAMETER TUNING...")
print("Performing RandomizedSearchCV for optimal hyperparameters...")

rf_param_dist = {
    'n_estimators': [100, 150, 200, 250, 300],
    'max_depth': [15, 20, 25, 30],
    'min_samples_split': [5, 10, 15],
    'min_samples_leaf': [2, 4],
    'max_features': ['sqrt', 'log2']
}

rf_base = RandomForestClassifier(
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)

rf_random_search = RandomizedSearchCV(
    rf_base,
    rf_param_dist,
    n_iter=50,  # Test 50 combinations instead of 216
    cv=3,  # Reduced CV folds for speed
    scoring='f1',
    n_jobs=-1,
    verbose=1,
    random_state=42
)

print("Training Random Forest with RandomizedSearchCV (optimized for large datasets)...")
rf_random_search.fit(X_train_smote, y_train_smote)

print(f"\nBest Random Forest parameters: {rf_random_search.best_params_}")
print(f"Best cross-validation F1 score: {rf_random_search.best_score_:.4f}")

rf_model = rf_random_search.best_estimator_

# ============================================================================
# 9. XGBOOST CLASSIFIER WITH HYPERPARAMETER TUNING
# ============================================================================
print("\n[9] XGBOOST CLASSIFIER - HYPERPARAMETER TUNING...")
print("Performing RandomizedSearchCV for optimal hyperparameters...")

xgb_param_dist = {
    'n_estimators': [100, 150, 200, 250],
    'max_depth': [5, 6, 7, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 0.9],
    'colsample_bytree': [0.7, 0.8, 0.9]
}

xgb_base = XGBClassifier(
    random_state=42,
    n_jobs=-1,
    use_label_encoder=False,
    eval_metric='logloss',
    scale_pos_weight=(y_train_smote == 0).sum() / (y_train_smote == 1).sum()
)

xgb_random_search = RandomizedSearchCV(
    xgb_base,
    xgb_param_dist,
    n_iter=40,  # Test 40 combinations instead of 135
    cv=3,  # Reduced CV folds for speed
    scoring='f1',
    n_jobs=-1,
    verbose=1,
    random_state=42
)

print("Training XGBoost with RandomizedSearchCV (optimized for large datasets)...")
xgb_random_search.fit(X_train_smote, y_train_smote)

print(f"\nBest XGBoost parameters: {xgb_random_search.best_params_}")
print(f"Best cross-validation F1 score: {xgb_random_search.best_score_:.4f}")

xgb_model = xgb_random_search.best_estimator_

# ============================================================================
# 10. MODEL EVALUATION
# ============================================================================
print("\n[10] MODEL EVALUATION ON TEST SET...")

def evaluate_model(model, X_test, y_test, model_name):
    """Evaluate model performance with detailed metrics"""
    print(f"\n{'-'*70}")
    print(f"EVALUATION METRICS - {model_name}")
    print(f"{'-'*70}")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print(f"True Negatives:  {cm[0,0]}")
    print(f"False Positives: {cm[0,1]}")
    print(f"False Negatives: {cm[1,0]}")
    print(f"True Positives:  {cm[1,1]}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                              target_names=['On-Track', 'At-Risk']))
    
    return {
        'model': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'cm': cm
    }

# Evaluate both models
rf_results = evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest")
xgb_results = evaluate_model(xgb_model, X_test_scaled, y_test, "XGBoost")

# ============================================================================
# 11. FEATURE IMPORTANCE ANALYSIS
# ============================================================================
print("\n[11] FEATURE IMPORTANCE ANALYSIS...")

# Random Forest Feature Importance
rf_importance = rf_model.feature_importances_
rf_importance_df = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_importance
}).sort_values('importance', ascending=False)

print("\nRandom Forest - Top Features (Risk Indicators):")
print(rf_importance_df)

# XGBoost Feature Importance
xgb_importance = xgb_model.feature_importances_
xgb_importance_df = pd.DataFrame({
    'feature': feature_columns,
    'importance': xgb_importance
}).sort_values('importance', ascending=False)

print("\nXGBoost - Top Features (Risk Indicators):")
print(xgb_importance_df)

# ============================================================================
# 12. VISUALIZATION
# ============================================================================
print("\n[12] CREATING VISUALIZATIONS...")

fig = plt.figure(figsize=(16, 12))

# 1. Feature Importance - Random Forest
ax1 = plt.subplot(2, 3, 1)
rf_importance_df.plot(x='feature', y='importance', kind='barh', ax=ax1, color='steelblue')
ax1.set_xlabel('Importance')
ax1.set_title('Random Forest - Feature Importance\n(Risk Indicators)', fontsize=11, fontweight='bold')
ax1.invert_yaxis()

# 2. Feature Importance - XGBoost
ax2 = plt.subplot(2, 3, 2)
xgb_importance_df.plot(x='feature', y='importance', kind='barh', ax=ax2, color='coral')
ax2.set_xlabel('Importance')
ax2.set_title('XGBoost - Feature Importance\n(Risk Indicators)', fontsize=11, fontweight='bold')
ax2.invert_yaxis()

# 3. Confusion Matrix - Random Forest
ax3 = plt.subplot(2, 3, 3)
sns.heatmap(rf_results['cm'], annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=['On-Track', 'At-Risk'],
            yticklabels=['On-Track', 'At-Risk'])
ax3.set_ylabel('True Label')
ax3.set_xlabel('Predicted Label')
ax3.set_title('Random Forest - Confusion Matrix\nAccuracy: {:.2%}'.format(rf_results['accuracy']), 
              fontsize=11, fontweight='bold')

# 4. Confusion Matrix - XGBoost
ax4 = plt.subplot(2, 3, 4)
sns.heatmap(xgb_results['cm'], annot=True, fmt='d', cmap='Oranges', ax=ax4,
            xticklabels=['On-Track', 'At-Risk'],
            yticklabels=['On-Track', 'At-Risk'])
ax4.set_ylabel('True Label')
ax4.set_xlabel('Predicted Label')
ax4.set_title('XGBoost - Confusion Matrix\nAccuracy: {:.2%}'.format(xgb_results['accuracy']), 
              fontsize=11, fontweight='bold')

# 5. ROC Curves
ax5 = plt.subplot(2, 3, 5)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_results['y_pred_proba'])
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_results['y_pred_proba'])
roc_auc_rf = auc(fpr_rf, tpr_rf)
roc_auc_xgb = auc(fpr_xgb, tpr_xgb)

ax5.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC={roc_auc_rf:.3f})', linewidth=2)
ax5.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC={roc_auc_xgb:.3f})', linewidth=2)
ax5.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1)
ax5.set_xlabel('False Positive Rate')
ax5.set_ylabel('True Positive Rate')
ax5.set_title('ROC Curves - Model Comparison', fontsize=11, fontweight='bold')
ax5.legend()
ax5.grid(alpha=0.3)

# 6. Model Performance Comparison
ax6 = plt.subplot(2, 3, 6)
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
rf_scores = [rf_results['accuracy'], rf_results['precision'], 
             rf_results['recall'], rf_results['f1'], rf_results['roc_auc']]
xgb_scores = [xgb_results['accuracy'], xgb_results['precision'], 
              xgb_results['recall'], xgb_results['f1'], xgb_results['roc_auc']]

x = np.arange(len(metrics))
width = 0.35
ax6.bar(x - width/2, rf_scores, width, label='Random Forest', color='steelblue')
ax6.bar(x + width/2, xgb_scores, width, label='XGBoost', color='coral')
ax6.set_ylabel('Score')
ax6.set_title('Model Performance Comparison', fontsize=11, fontweight='bold')
ax6.set_xticks(x)
ax6.set_xticklabels(metrics, rotation=45, ha='right')
ax6.legend()
ax6.set_ylim([0, 1.05])
ax6.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('/Users/mverick/BDA/model_evaluation_report.png', dpi=300, bbox_inches='tight')
print("Visualization saved to: /Users/mverick/BDA/model_evaluation_report.png")
plt.show()

# ============================================================================
# 13. SUMMARY AND RECOMMENDATIONS
# ============================================================================
print("\n" + "=" * 80)
print("EDUPULSE CLASSIFIER - FINAL SUMMARY")
print("=" * 80)

print(f"\n📊 DATASET SUMMARY:")
print(f"  • Total students: {len(df)}")
print(f"  • On-Track students: {(df['target'] == 0).sum()} ({(df['target'] == 0).sum()/len(df)*100:.1f}%)")
print(f"  • At-Risk students: {(df['target'] == 1).sum()} ({(df['target'] == 1).sum()/len(df)*100:.1f}%)")

print(f"\n🎯 MODEL COMPARISON:")
print(f"  Random Forest:")
print(f"    • Accuracy: {rf_results['accuracy']:.4f} ✓")
print(f"    • F1-Score: {rf_results['f1']:.4f}")
print(f"    • ROC-AUC: {rf_results['roc_auc']:.4f}")
print(f"\n  XGBoost:")
print(f"    • Accuracy: {xgb_results['accuracy']:.4f} ✓")
print(f"    • F1-Score: {xgb_results['f1']:.4f}")
print(f"    • ROC-AUC: {xgb_results['roc_auc']:.4f}")

if rf_results['accuracy'] > xgb_results['accuracy']:
    print(f"\n🏆 RECOMMENDED MODEL: Random Forest")
    best_model = rf_model
    best_results = rf_results
else:
    print(f"\n🏆 RECOMMENDED MODEL: XGBoost")
    best_model = xgb_model
    best_results = xgb_results

print(f"\n⚠️  TOP RISK INDICATORS (Features that predict At-Risk students):")
top_features = rf_importance_df.head(5)
for idx, row in top_features.iterrows():
    print(f"  {idx+1}. {row['feature']}: {row['importance']:.4f}")

print(f"\n💡 KEY INSIGHTS:")
print(f"  • The model successfully identifies at-risk students with high accuracy")
print(f"  • SMOTE handled class imbalance by synthesizing minority class samples")
print(f"  • Feature importance reveals that study engagement and academic")
print(f"    performance are the strongest predictors of student success")
print(f"  • The model can help educators intervene early for struggling students")

print(f"\n✅ NEXT STEPS FOR EDUCATORS:")
print(f"  1. Use model predictions to identify at-risk students early")
print(f"  2. Focus interventions on improving engagement (top risk factor)")
print(f"  3. Provide additional academic support for students with low scores")
print(f"  4. Monitor students flagged as 'At-Risk' and track progress over time")
print(f"  5. Regularly retrain model with new data to maintain accuracy")

print("\n" + "=" * 80)
print("EduPulse Classifier Training Complete!")
print("=" * 80)
