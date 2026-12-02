import os
import time
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# إنشاء مجلد لحفظ الرسومات البيانية
os.makedirs("outputs", exist_ok=True)

# 1. إنشاء قاعدة بيانات قياسات المحول الخافض (DC-DC Buck Converter)
data = {
    'Vout': [
        11.9, 12.1, 12.0, 11.8, 12.2, 11.7, 12.1, 11.9, 12.0, 12.2,
        11.8, 11.9, 12.1, 11.7, 12.0,
        10.2, 10.5, 10.1, 10.7, 10.3, 10.4, 10.2, 10.6, 10.1, 10.5,
        12.0, 11.9, 12.1, 12.2, 11.8, 12.1, 11.7, 12.0, 11.9, 12.2,
        12.0, 11.8, 12.1, 11.9, 12.2
    ],
    'Iout': [
        1.2, 1.3, 1.1, 1.4, 1.2, 1.3, 1.1, 1.4, 1.2, 1.3,
        1.1, 1.2, 1.4, 1.3, 1.2,
        1.2, 1.3, 1.1, 1.2, 1.3, 1.1, 1.2, 1.3, 1.1, 1.2,
        3.8, 4.1, 3.9, 4.2, 3.7, 3.9, 4.1, 3.8, 4.0, 4.2,
        1.2, 1.3, 1.1, 1.2, 1.3
    ],
    'Ripple': [
        0.12, 0.14, 0.11, 0.13, 0.12, 0.15, 0.11, 0.13, 0.12, 0.14,
        0.11, 0.12, 0.13, 0.14, 0.12,
        0.13, 0.12, 0.14, 0.13, 0.12, 0.14, 0.13, 0.12, 0.15, 0.13,
        0.12, 0.13, 0.11, 0.14, 0.12, 0.13, 0.12, 0.14, 0.13, 0.11,
        0.12, 0.13, 0.14, 0.12, 0.13
    ],
    'Temperature': [
        35, 36, 34, 37, 35, 34, 36, 34, 35, 37,
        35, 34, 36, 35, 37,
        36, 35, 37, 34, 36, 35, 37, 36, 34, 35,
        36, 35, 37, 34, 36, 35, 37, 36, 34, 35,
        85, 88, 82, 90, 86
    ],
    'Condition': (
        ['Normal'] * 15 +
        ['Under-voltage'] * 10 +
        ['Overload'] * 10 +
        ['Overheating'] * 5
    )
}

df = pd.DataFrame(data)
df.to_csv("outputs/buck_converter_data.csv", index=False)

print("=== 1. فحص البيانات ===")
print(f"الأبعاد: {df.shape} | القيم المفقودة: {df.isnull().sum().sum()}")
print(df['Condition'].value_counts())

# الرسم 1: توزيع الحالات والعلاقة بين الجهد والتيار
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.countplot(data=df, x='Condition', hue='Condition', legend=False, ax=axes[0])
axes[0].set_title('Distribution of Operating Conditions')
axes[0].tick_params(axis='x', rotation=15)
axes[0].grid(axis='y')

sns.scatterplot(data=df, x='Vout', y='Iout', hue='Condition', style='Condition', s=100, ax=axes[1])
axes[1].set_title('Output Voltage vs Output Current')
axes[1].set_xlabel('Output Voltage Vout (V)')
axes[1].set_ylabel('Output Current Iout (A)')
axes[1].grid()
plt.tight_layout()
plt.savefig("outputs/1_data_exploration.png", dpi=150)
plt.close()

# 2. تقسيم البيانات وتقييسها (تجنب تسرب البيانات Data Leakage)
X = df[['Vout', 'Iout', 'Ripple', 'Temperature']]
y = df['Condition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. تدريب وتقييم خوارزمية KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)

t0 = time.perf_counter()
y_pred_knn = knn.predict(X_test_scaled)
time_knn_us = ((time.perf_counter() - t0) / len(X_test)) * 1e6

# 4. تدريب وتقييم شجرة القرار Decision Tree
tree_model = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_model.fit(X_train, y_train)

t0 = time.perf_counter()
y_pred_tree = tree_model.predict(X_test)
time_tree_us = ((time.perf_counter() - t0) / len(X_test)) * 1e6

# حساب حجم كل نموذج في الذاكرة (للأنظمة المدمجة)
size_knn_kb = len(pickle.dumps(knn)) / 1024
size_tree_kb = len(pickle.dumps(tree_model)) / 1024

# الرسم 2: مصفوفة الارتباك (Confusion Matrices)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, (name, y_pred, classes) in zip(axes, [('KNN (k=3)', y_pred_knn, knn.classes_), ('Decision Tree', y_pred_tree, tree_model.classes_)]):
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(f'Confusion Matrix - {name}')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig("outputs/2_confusion_matrices.png", dpi=150)
plt.close()

# الرسم 3: رسم شجرة القرار لتوضيح قواعد اتخاذ القرار
plt.figure(figsize=(14, 7))
plot_tree(tree_model, feature_names=X.columns, class_names=tree_model.classes_, filled=True, rounded=True)
plt.title('Decision Tree Rules for Buck Converter Fault Detection')
plt.savefig("outputs/3_decision_tree_rules.png", dpi=150)
plt.close()

# 5. عرض جدول المقارنة النهائي
results = pd.DataFrame({
    'Algorithm': ['KNN (k=3)', 'Decision Tree (depth=3)'],
    'Accuracy': [accuracy_score(y_test, y_pred_knn), accuracy_score(y_test, y_pred_tree)],
    'Balanced Acc': [balanced_accuracy_score(y_test, y_pred_knn), balanced_accuracy_score(y_test, y_pred_tree)],
    'Macro F1': [f1_score(y_test, y_pred_knn, average='macro'), f1_score(y_test, y_pred_tree, average='macro')],
    'Size (KB)': [round(size_knn_kb, 2), round(size_tree_kb, 2)],
    'Latency (us/sample)': [round(time_knn_us, 1), round(time_tree_us, 1)]
})

print("\n=== 2. مقارنة الأداء والذاكرة للأنظمة المدمجة ===")
print(results.to_string(index=False))

# 6. اختبار قياس جديد في الزمن الحقيقي (محاكاة حساس)
new_sample = pd.DataFrame([[10.3, 1.2, 0.13, 36]], columns=['Vout', 'Iout', 'Ripple', 'Temperature'])
pred_knn = knn.predict(scaler.transform(new_sample))[0]
pred_tree = tree_model.predict(new_sample)[0]
print(f"\n=== 3. اختبار قياس جديد: Vout=10.3V, Iout=1.2A, Ripple=0.13V, T=36°C ===")
print(f"توقع KNN: {pred_knn} | توقع Decision Tree: {pred_tree}")