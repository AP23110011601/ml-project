# =====================================
# 📦 Install Dependencies
# =====================================
!pip install -q pandas scikit-learn rapidfuzz matplotlib
import pandas as pd
import numpy as np
from rapidfuzz import process, fuzz
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score, accuracy_score


# =====================================
# 📁 FILE UPLOAD
# =====================================
from google.colab import files
print("⬆ Upload your nutition file(food, serving_size_g, calories, protein_g, fat_g, carbs_g)")
uploaded = files.upload()

nutrition_file = list(uploaded.keys())[0]
print(f"📄 Loaded: {nutrition_file}")


# =====================================
# ⚙ CONFIGURATION
# =====================================
ACTIVITY_FACTORS = {
    'sedentary': 1.2, 'lightly active': 1.375, 'moderately active': 1.55,
    'very active': 1.725, 'extra active': 1.9
}
MATCH_THRESHOLD = 60


# =====================================
# 📚 LOAD DATA
# =====================================
df = pd.read_csv(nutrition_file)
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
df = df[['food','serving_size_g','calories','protein_g','fat_g','carbs_g']].dropna()

df['food'] = df['food'].str.lower()
numeric_cols = ['serving_size_g','calories','protein_g','fat_g','carbs_g']
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

df = df.dropna().reset_index(drop=True)
nutrition_df = df.copy()

display(Markdown(f"### 🥗 Loaded **{len(nutrition_df)} foods**"))


# =====================================
# 🔥 Compute per 100g
# =====================================
nutrition_df['calories_per_100g'] = nutrition_df['calories'] / (nutrition_df['serving_size_g']/100)
nutrition_df['protein_per_100g'] = nutrition_df['protein_g'] / (nutrition_df['serving_size_g']/100)
nutrition_df['fat_per_100g'] = nutrition_df['fat_g'] / (nutrition_df['serving_size_g']/100)
nutrition_df['carbs_per_100g'] = nutrition_df['carbs_g'] / (nutrition_df['serving_size_g']/100)


# =====================================
# 🤖 ML MODELS
# =====================================
X = nutrition_df[['protein_per_100g','fat_per_100g','carbs_per_100g']]
y = nutrition_df['calories_per_100g']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scores = {}
models = {
    "DecisionTree": DecisionTreeRegressor(random_state=42),
    "SVR": SVR(),
    "KNN": KNeighborsRegressor(n_neighbors=5)
}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores[name] = r2_score(y_test, pred)

best_model = models[max(scores, key=scores.get)]


# Logistic Regression (classification)
nutrition_df['calorie_class'] = pd.cut(
    nutrition_df['calories_per_100g'], bins=[-1,150,300,10000], labels=[0,1,2]
).astype(int)

log_model = LogisticRegression(max_iter=500)
log_model.fit(X, nutrition_df['calorie_class'])
log_accuracy = accuracy_score(nutrition_df['calorie_class'], log_model.predict(X))


# =====================================
# 🔍 IMPROVED FUZZY SEARCH (Fix wrong matches like dosa → salad)
# =====================================
def find_best_food(name):
    name = name.lower().strip()

    # 1️⃣ Exact match priority
    exact_match = nutrition_df[nutrition_df['food'] == name]
    if not exact_match.empty:
        return exact_match.iloc[0].to_dict(), 100

    # 2️⃣ Partial match (meaningful text match)
    contains = nutrition_df[nutrition_df['food'].str.contains(name, case=False, regex=False)]
    if len(contains) == 1:
        return contains.iloc[0].to_dict(), 95

    # 3️⃣ Fuzzy fallback only if above fails
    result = process.extractOne(name, nutrition_df['food'], scorer=fuzz.WRatio)
    if not result:
        return None, 0

    food_name, score, index = result

    # Enforce threshold — Reject random matches
    if score < MATCH_THRESHOLD:
        return None, score

    return nutrition_df.iloc[index].to_dict(), score



# =====================================
# 🍎 FOOD LOOKUP
# =====================================
def lookup_food_nutrients(name, grams):
    food, score = find_best_food(name)
    if not food: return None, score
    factor = grams / food['serving_size_g']
    return {
        "food": food['food'], "grams": grams,
        "calories": food['calories'] * factor,
        "protein_g": food['protein_g'] * factor,
        "fat_g": food['fat_g'] * factor,
        "carbs_g": food['carbs_g'] * factor
    }, score


# =====================================
# 🏃 Exercise Suggestion Logic
# =====================================
def exercise_suggestion(excess):
    return {
        "walking": round(excess / 4),
        "running": round(excess / 10),
        "cycling": round(excess / 8)
    }


# =====================================
# 📊 TRACKER CLASS
# =====================================
class CalorieTracker:
    def __init__(self, recommended):
        self.recommended = recommended
        self.log = []

    def add_lookup(self, name, grams):
        payload, score = lookup_food_nutrients(name, grams)
        if payload: self.log.append(payload)
        return payload, score

    def totals(self):
        if not self.log: return {"calories":0}
        return pd.DataFrame(self.log).sum().to_dict()

    def status(self):
        t = self.totals()
        consumed = t['calories']
        return {
            "recommended": self.recommended,
            "consumed": consumed,
            "remaining": self.recommended - consumed,
            "excess": max(0, consumed - self.recommended),
            **t
        }


# =====================================
# ⭐ Recommendation System (No Repeats)
# =====================================
def recommend_foods_ml(remaining_kcal, excess_mode=False, exclude=None):
    df = nutrition_df.copy()

    if exclude:
        df = df[~df['food'].isin(exclude)]

    if df.empty:
        return pd.DataFrame()

    X_remain = df[['protein_per_100g','fat_per_100g','carbs_per_100g']]
    df['predicted'] = best_model.predict(X_remain)

    if excess_mode:
        return df.sort_values("predicted").head(3)

    df['diff'] = abs(df['predicted'] - (remaining_kcal/3))
    return df.sort_values("diff").head(3)


# =====================================
# ❤️ USER INPUT
# =====================================
def calculate_bmr(a,g,w,h):
    return 88.36 + 13.4*w + 4.8*h - 5.7*a if g.lower()=="m" else 447.6 + 9.25*w + 3.1*h - 4.33*a

print("\n=== PERSONALIZED CALORIE TRACKER ===\n")

age = int(input("Age: "))
gender = input("Gender M/F: ")
weight = float(input("Weight (kg): "))
height = float(input("Height (cm): "))
activity = input("Activity Level: ")

recommended = calculate_bmr(age,gender,weight,height) * ACTIVITY_FACTORS.get(activity.lower(),1.375)
tracker = CalorieTracker(recommended)


# =====================================
# 🍽 MEAL LOOP (exercise + updates kept)
# =====================================
for meal in ["Morning","Afternoon","Evening","Night"]:

    print(f"\n🍽 === {meal} Meal ===")

    status = tracker.status()
    print(f"Remaining: {status['remaining']:.0f} kcal | Excess: {status['excess']:.0f} kcal")

    if status['excess'] > 0:
        sug = exercise_suggestion(status['excess'])
        print(f"🚨 CALORIE EXCESS! — Run {sug['running']} min | Walk {sug['walking']} min | Cycle {sug['cycling']} min")

    eaten = [entry['food'] for entry in tracker.log]
    recs = recommend_foods_ml(status['remaining'], status['excess']>0, eaten)
    display(recs)

    while True:
        food = input("Enter food (or DONE): ")
        if food.lower() == "done": break

        grams = float(input("Grams: "))
        payload,score = tracker.add_lookup(food, grams)

        if payload:
            print(f"✔ Added: {payload['food']} ({payload['calories']:.0f} kcal)")
        else:
            manual = float(input("Food not found. Enter calories: "))
            tracker.log.append({"food":food,"grams":0,"calories":manual})

        updated = tracker.status()
        print(f"➡ Consumed: {updated['consumed']:.0f} | Remaining: {updated['remaining']:.0f} | Excess: {updated['excess']:.0f}")


# =====================================
# 🧾 FINAL SUMMARY + ML SCORES + EXERCISE
# =====================================
status = tracker.status()

display(Markdown(f"""
# 🧾 FINAL DAILY SUMMARY

🔥 Recommended: **{status['recommended']:.0f} kcal**
🍽 Total Consumed: **{status['consumed']:.0f} kcal**
⚠ Extra Calories: **{status['excess']:.0f} kcal**
"""))

if status['excess'] > 0:
    sug = exercise_suggestion(status['excess'])
    print(f"🚨 To fix extra calories:\n🏃 Run {sug['running']} min | 🚶 Walk {sug['walking']} min | 🚴 Cycle {sug['cycling']} min")
else:
    print("💪 Perfect — No exercise needed!")


print("\n📌 MODEL PERFORMANCE:")
print(f"KNN R² Score: {scores['KNN']:.3f}")
print(f"Logistic Regression Accuracy: {log_accuracy:.3f}")


# =====================================
# 📊 VISUAL RESULTS
# =====================================
fig, ax = plt.subplots(figsize=(5,3))
ax.bar(["Consumed","Remaining"], [status['consumed'], max(0,status['remaining'])])
ax.set_title("Calorie Summary")
plt.show()
# =======================
# 📊 MODEL PERFORMANCE SUMMARY
# =======================

print("\n\n===== MACHINE LEARNING MODEL EVALUATION =====")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    print(f"⭐ {name} R² Score: {r2:.3f}")

print(f"⭐ Logistic Regression Accuracy: {log_accuracy:.3f}")

# Plot R² comparison graph
model_names = list(models.keys()) + ["Logistic Accuracy"]
model_values = [scores[m] for m in models.keys()] + [log_accuracy]

plt.figure(figsize=(6,4))
plt.bar(model_names, model_values)
plt.title("📈 ML Model Performance Comparison")
plt.xticks(rotation=20)
plt.show()

