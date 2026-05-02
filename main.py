import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import joblib

# ============================================
# STEP 1 - LOAD DATA
# ============================================

df = pd.read_csv('heart.csv')

print("=== RAW DATA ===")
print(df.head())
print("Shape:", df.shape)

# ============================================
# STEP 2 - CLEAN DATA
# ============================================

# Remove useless columns
df = df.drop(columns=['id', 'dataset'], errors='ignore')

# Convert target: 0 = No Disease, 1 = Disease
df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
df = df.drop(columns=['num'])

# ✅ Convert SEX: Male=1, Female=0
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})

# ✅ Convert CP (Chest Pain)
df['cp'] = df['cp'].map({
    'typical angina': 0,
    'atypical angina': 1,
    'non-anginal': 2,
    'asymptomatic': 3
})

# ✅ Convert RESTECG
df['restecg'] = df['restecg'].map({
    'normal': 0,
    'st-t abnormality': 1,
    'lv hypertrophy': 2
})

# ✅ Convert SLOPE
df['slope'] = df['slope'].map({
    'upsloping': 0,
    'flat': 1,
    'downsloping': 2
})

# ✅ Convert THAL
df['thal'] = df['thal'].map({
    'normal': 1,
    'fixed defect': 2,
    'reversable defect': 3
})

# ✅ Convert FBS and EXANG (True/False to 1/0)
df['fbs'] = df['fbs'].map({True: 1, False: 0})
df['exang'] = df['exang'].map({True: 1, False: 0})

# ✅ Rename thalch to thalach
df = df.rename(columns={'thalch': 'thalach'})

# Exactly 13 features matching app.py
FEATURES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
            'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

# Drop rows with missing values
df = df.dropna(subset=FEATURES + ['target'])

X = df[FEATURES]
y = df['target']

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n=== AFTER CLEANING ===")
print("Total patients:", X_scaled.shape[0])
print("Total features:", X_scaled.shape[1])  # Must be 13
print("With heart disease:", y.sum())
print("Without heart disease:", (y == 0).sum())
print("✅ Data Cleaned!")

# ============================================
# STEP 3 - SPLIT DATA
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# ============================================
# STEP 4 - TRAIN MODELS
# ============================================

print("\n=== TRAINING MODELS ===")

# Model 1 - Logistic Regression
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr.predict(X_test))
print(f"Logistic Regression Accuracy: {lr_acc * 100:.2f}%")

# Model 2 - Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))
print(f"Random Forest Accuracy: {rf_acc * 100:.2f}%")

# Model 3 - KNN
accuracies_knn = []
k_values = range(1, 20)

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    accuracies_knn.append(accuracy_score(y_test, knn.predict(X_test)))

best_k = list(k_values)[accuracies_knn.index(max(accuracies_knn))]
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train, y_train)
knn_acc = accuracy_score(y_test, knn_best.predict(X_test))
print(f"KNN Best K={best_k}, Accuracy: {knn_acc * 100:.2f}%")

print("✅ All Models Trained!")

# ============================================
# STEP 5 - CHARTS
# ============================================

print("\n=== GENERATING CHARTS ===")

# Chart 1 - Accuracy Comparison
plt.figure(figsize=(6, 4))
models_list = ['Logistic Regression', 'Random Forest', 'KNN']
accuracies = [lr_acc, rf_acc, knn_acc]
plt.bar(models_list, accuracies, color=['steelblue', 'seagreen', 'purple'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.ylim(0.7, 1.0)
plt.tight_layout()
plt.savefig('accuracy_comparison.png')
plt.close()
print("Chart 1 saved!")

# Chart 2 - Confusion Matrix Logistic Regression
cm_lr = confusion_matrix(y_test, lr.predict(X_test))
ConfusionMatrixDisplay(cm_lr, display_labels=['No Disease', 'Disease']).plot()
plt.title("Logistic Regression - Confusion Matrix")
plt.savefig('confusion_matrix_lr.png')
plt.close()
print("Chart 2 saved!")

# Chart 3 - Confusion Matrix Random Forest
cm_rf = confusion_matrix(y_test, rf.predict(X_test))
ConfusionMatrixDisplay(cm_rf, display_labels=['No Disease', 'Disease']).plot()
plt.title("Random Forest - Confusion Matrix")
plt.savefig('confusion_matrix_rf.png')
plt.close()
print("Chart 3 saved!")

# Chart 4 - KNN K Value vs Accuracy
plt.figure(figsize=(8, 4))
plt.plot(k_values, accuracies_knn, marker='o', color='purple')
plt.title('KNN - Finding Best K Value')
plt.xlabel('K Value')
plt.ylabel('Accuracy')
plt.tight_layout()
plt.savefig('knn_k_values.png')
plt.close()
print("Chart 4 saved!")

# Chart 5 - Feature Importance
importances = pd.Series(rf.feature_importances_, index=FEATURES)
importances.sort_values().plot(kind='barh', color='coral', figsize=(8, 6))
plt.title('Which Factors Matter Most?')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.close()
print("Chart 5 saved!")

# ============================================
# STEP 6 - SAVE MODEL
# ============================================

print("\n=== FINAL RESULTS ===")
print(f"Logistic Regression : {lr_acc * 100:.2f}%")
print(f"Random Forest       : {rf_acc * 100:.2f}%")
print(f"KNN (K={best_k})         : {knn_acc * 100:.2f}%")

joblib.dump(rf, 'heart_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\n✅ heart_model.pkl saved!")
print("✅ scaler.pkl saved!")
print(f"✅ Scaler features: {scaler.n_features_in_}  <-- Must be 13")
print("✅ Project Complete! Ready for UI!")