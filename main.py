# ---------------------------------------------
# مشروع عملي مبسط: Data Mining لطلاب مدرسة
# يحتوي على Regression, Association, Similarity
# ---------------------------------------------

import pandas as pd
import random
from sklearn.linear_model import LinearRegression
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# 1️⃣ إنشاء البيانات (5 طلاب فقط)
# -----------------------------

students = pd.DataFrame({
    'student_id': range(1, 6),  # 5 طلاب
    'age': [random.randint(12, 18) for _ in range(5)],
    'study_hours': [random.randint(1, 10) for _ in range(5)],
    'grade': [random.randint(50, 100) for _ in range(5)]
})

print("===== جدول الطلاب =====")
print(students)

# الأنشطة
activities_list = ['Football', 'Music', 'Chess', 'Art']
activities_data = []
for student_id in students['student_id']:
    activities = random.sample(activities_list, random.randint(1, 2))  # نشاط أو نشاطين
    activities_data.append({'student_id': student_id, 'activities': activities})

activities_df = pd.DataFrame(activities_data)
print("\n===== جدول الأنشطة =====")
print(activities_df)

# المواد والدرجات
subjects = ['Math', 'Science']
grades_data = []
for student_id in students['student_id']:
    for subject in subjects:
        grades_data.append({
            'student_id': student_id,
            'subject': subject,
            'score': random.randint(50, 100)
        })

grades_df = pd.DataFrame(grades_data)
print("\n===== جدول الدرجات =====")
print(grades_df)

# -----------------------------
# 2️⃣ Regression: التنبؤ بدرجة Math
# -----------------------------

X = students[['age', 'study_hours']]
y = students['grade']

model = LinearRegression()
model.fit(X, y)

students['predicted_grade'] = model.predict(X)
print("\n===== التنبؤ بدرجات الطلاب =====")
print(students[['student_id', 'grade', 'predicted_grade']])

# -----------------------------
# 3️⃣ Association: قواعد الارتباط
# -----------------------------

te = TransactionEncoder()
te_ary = te.fit(activities_df['activities']).transform(activities_df['activities'])
activities_encoded = pd.DataFrame(te_ary, columns=te.columns_)

frequent_itemsets = apriori(activities_encoded, min_support=0.2, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5)

print("\n===== قواعد الارتباط بين الأنشطة =====")
print(rules[['antecedents', 'consequents', 'support', 'confidence']])

# -----------------------------
# 4️⃣ Similarity: التشابه بين الطلاب
# -----------------------------

grades_pivot = grades_df.pivot(index='student_id', columns='subject', values='score')
similarity_matrix = cosine_similarity(grades_pivot)

similarity_df = pd.DataFrame(similarity_matrix, index=grades_pivot.index, columns=grades_pivot.index)
print("\n===== مصفوفة التشابه بين الطلاب =====")
print(similarity_df)

# عرض أعلى طالب مشابه لكل طالب
print("\n===== أقرب طالب لكل طالب =====")
for student in similarity_df.index:
    sim_scores = similarity_df.loc[student].drop(student)
    closest = sim_scores.idxmax()
    print(f"👨‍🎓 الطالب {student} أقرب له الطالب {closest} (تشابه = {sim_scores.max():.2f})")
