# Student Classification Project

يحتوي هذا المشروع على كود تصنيف نتائج الطلاب (**Pass / Fail**) باستخدام خوارزميتي **Logistic Regression** و **Naive Bayes (GaussianNB)**، مع تقسيم المهام إلى 10 ملفات `.ipynb` منفصلة بالإضافة إلى الكود الكامل المجمع أدناه.

---

## هيكلة الملفات (Notebooks)

1. `01_Import_Libraries.ipynb` — استيراد المكتبات المطلوبة.
2. `02_Load_Dataset.ipynb` — تحميل البيانات (أو توليد بيانات محاكاة في حال عدم وجود الملف).
3. `03_Inspect_Dataset.ipynb` — فحص شكل البيانات وأنواع الأعمدة والقيم المفقودة.
4. `04_Summary_Statistics.ipynb` — عرض الإحصاءات الوصفية للأعمدة الرقمية.
5. `05_Visualize_Target.ipynb` — رسم توزيع النتيجة النهائية (`Final_Result`).
6. `06_Data_Preprocessing.ipynb` — ترميز الأعمدة الفئوية وفصل الخصائص عن الهدف.
7. `07_Train_Test_Split.ipynb` — تقسيم البيانات بنسبة 70% للتدريب و30% للاختبار.
8. `08_Logistic_Regression.ipynb` — تدريب وتقييم نموذج Logistic Regression.
9. `09_Naive_Bayes.ipynb` — تدريب وتقييم نموذج Naive Bayes (GaussianNB).
10. `10_Confusion_Matrices.ipynb` — رسم مصفوفة الارتباك للنموذجين جنباً إلى جنب.

---

## الكود الكامل (Full Code)

```python
# 1. Import required libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Set plot style
sns.set_theme(style="whitegrid")

# 2. Load the Excel dataset (or generate a mock dataset if missing)
file_path = 'Student_Classification_Dataset_500.csv.xlsx'

# Fallback check for alternative common names in case of extension issues
if not os.path.exists(file_path):
    if os.path.exists('Student_Classification_Dataset_500.xlsx'):
        file_path = 'Student_Classification_Dataset_500.xlsx'
    elif os.path.exists('Student_Classification_Dataset_500.csv'):
        file_path = 'Student_Classification_Dataset_500.csv'

try:
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)
    print(f"Successfully loaded dataset: {file_path}")
except FileNotFoundError:
    print(f"Warning: '{file_path}' not found! Generating a simulated dataset so the notebook can run.")

    # Generate a dummy dataset with the expected schema
    np.random.seed(42)
    n_rows = 500

    student_ids = [f"STU{1000 + i}" for i in range(n_rows)]
    study_hours = np.round(np.random.uniform(1, 20, n_rows), 1)
    attendance = np.round(np.random.uniform(50, 100, n_rows), 1)
    assignments = np.random.randint(0, 11, n_rows)
    participation = np.round(np.random.uniform(40, 100, n_rows), 1)
    sleep_hours = np.round(np.random.uniform(4, 10, n_rows), 1)
    has_tutor = np.random.choice(['No', 'Yes'], size=n_rows, p=[0.6, 0.4])

    # Generate a realistic final result based on features
    score = (study_hours * 2) + (attendance * 0.5) + (assignments * 3) + (participation * 0.2) + (has_tutor == 'Yes') * 5
    final_result = np.where(score > 75, 'Pass', 'Fail')

    df = pd.DataFrame({
        'Student_ID': student_ids,
        'Study_Hours': study_hours,
        'Attendance_Percentage': attendance,
        'Assignments_Completed': assignments,
        'Class_Participation_Score': participation,
        'Sleep_Hours': sleep_hours,
        'Has_Tutor': has_tutor,
        'Final_Result': final_result
    })

print("Dataset Preview:")
print(df.head())

# 3. Inspect dataset shape, column types, and missing values
print("Dataset Shape:", df.shape)
print("\nData Types and Non-Null Counts:")
print(df.info())
print("\nMissing Values per Column:")
print(df.isnull().sum())

# 4. Summary statistics for numerical columns
print(df.describe())

# 5. Visualize the target distribution (Pass vs Fail)
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Final_Result', palette='Set2')
plt.title('Distribution of Final Results')
plt.xlabel('Final Result')
plt.ylabel('Count')
plt.show()

# 6. Data Preprocessing
data = df.copy()

le_tutor = LabelEncoder()
data['Has_Tutor'] = le_tutor.fit_transform(data['Has_Tutor'])  # No=0, Yes=1

le_result = LabelEncoder()
data['Final_Result'] = le_result.fit_transform(data['Final_Result'])  # Fail=0, Pass=1

X = data.drop(columns=['Student_ID', 'Final_Result'])
y = data['Final_Result']

print("Features (X) shape:", X.shape)
print("Target (y) shape:", y.shape)

# 7. Split the data into 70% training and 30% testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("Training set size:", X_train.shape[0])
print("Testing set size:", X_test.shape[0])

# 8. Train Logistic Regression Classification Model
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

lr_acc = accuracy_score(y_test, lr_pred)
print(f"\n[Logistic Regression] Accuracy: {lr_acc:.4f} ({lr_acc * 100:.2f}%)")
print(classification_report(y_test, lr_pred, target_names=le_result.classes_))

# 9. Train Naive Bayes Classification Model (GaussianNB)
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

nb_acc = accuracy_score(y_test, nb_pred)
print(f"\n[Naive Bayes - GaussianNB] Accuracy: {nb_acc:.4f} ({nb_acc * 100:.2f}%)")
print(classification_report(y_test, nb_pred, target_names=le_result.classes_))

# 10. Plot Confusion Matrices side by side
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

cm_lr = confusion_matrix(y_test, lr_pred)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues',
            xticklabels=le_result.classes_, yticklabels=le_result.classes_, ax=axes[0])
axes[0].set_title('Logistic Regression')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

cm_nb = confusion_matrix(y_test, nb_pred)
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Greens',
            xticklabels=le_result.classes_, yticklabels=le_result.classes_, ax=axes[1])
axes[1].set_title('Naive Bayes (GaussianNB)')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.show()
```