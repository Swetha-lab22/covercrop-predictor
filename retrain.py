import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib

print("🌱 CoverCrop Model Retraining Script - All India Crops")
print("="*50)

# STEP 1: Generate realistic training data
np.random.seed(42)
n_samples = 2000  # Generate more samples for variety

main_crops = [
    'Rice','Wheat','Maize','Millet','Sorghum','Barley','Groundnut',
    'Soybean','Sugarcane','Cotton','Pulses','Tea','Coffee','Mustard',
    'Sunflower','Vegetables','Fruits'
]

# Define cover crops for each main crop
cover_crop_options = {
    'Rice': ['Legume', 'Mustard', 'Sorghum'],
    'Wheat': ['Rye', 'Mustard', 'Buckwheat'],
    'Maize': ['Legume', 'Sorghum', 'Millet'],
    'Millet': ['Legume', 'Sorghum', 'Millet'],
    'Sorghum': ['Legume', 'Millet'],
    'Barley': ['Mustard', 'Peas'],
    'Groundnut': ['Sunflower', 'Legume'],
    'Soybean': ['Cowpea', 'Green Gram'],
    'Sugarcane': ['Cowpea', 'Sesame'],
    'Cotton': ['Green Gram', 'Black Gram'],
    'Pulses': ['Millet', 'Sesame'],
    'Tea': ['Legumes'],
    'Coffee': ['Legumes'],
    'Mustard': ['Barley', 'Wheat'],
    'Sunflower': ['Cowpea', 'Soybean'],
    'Vegetables': ['Legumes'],
    'Fruits': ['Legumes']
}

data = []

for _ in range(n_samples):
    main_crop = np.random.choice(main_crops)
    
    # Generate realistic environmental features
    soil_ph = np.random.uniform(4.5, 8.5)
    rainfall = np.random.uniform(200, 2000)  # mm/year
    temperature = np.random.uniform(10, 35)  # Celsius
    area = np.random.uniform(0.5, 10.0)  # hectares

    # Select cover crop based on main crop
    options = cover_crop_options.get(main_crop, ['Legume'])
    cover_crop = np.random.choice(options)

    data.append([soil_ph, rainfall, temperature, area, main_crop, cover_crop])

# Create DataFrame
df = pd.DataFrame(data, columns=['soil_ph','rainfall','temperature','area','main_crop','cover_crop'])

# Round for realism
df['soil_ph'] = df['soil_ph'].round(1)
df['rainfall'] = df['rainfall'].round(0)
df['temperature'] = df['temperature'].round(1)
df['area'] = df['area'].round(2)

print(f"✅ Generated {len(df)} training examples")
print(f"\nCover crop distribution:\n{df['cover_crop'].value_counts()}")
print(f"\nMain crop distribution:\n{df['main_crop'].value_counts()}")

# STEP 2: Encode main crops
main_crop_encoder = LabelEncoder()
df['main_crop_enc'] = main_crop_encoder.fit_transform(df['main_crop'])

# Features and target
X = df[['soil_ph','rainfall','temperature','area','main_crop_enc']]
y = df['cover_crop']

# STEP 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📈 Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

# STEP 4: Train Random Forest
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    class_weight='balanced'
)

model.fit(X_train, y_train)

# STEP 5: Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n📊 Model Accuracy: {accuracy:.3f}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

# STEP 6: Feature importance
feature_names = ['soil_ph','rainfall','temperature','area','main_crop_enc']
importances = model.feature_importances_
fi_df = pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values('importance', ascending=False)
print(f"\n🔍 Feature Importance:\n{fi_df}")

# STEP 7: Save model and encoder
joblib.dump(model, 'covercrop_model.pkl')
joblib.dump(main_crop_encoder, 'main_crop_encoder.pkl')
print("\n💾 Model and encoder saved successfully!")
print("🎉 All India CoverCrop model retraining complete!")
