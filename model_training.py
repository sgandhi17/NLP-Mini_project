# Step1: Importing Libraries.
import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# Step2: Loading Dataset.
df = pd.read_csv("dataset_toxic.csv")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Step3: Data-Preprocessing
def clean_text(text):
    t = str(text).lower()
    t = re.sub(r'http\S+|www\S+|https\S+', '', t)
    t = re.sub(r'<.*?>', '', t)
    t = re.sub(r'@\w+|#', '', t)
    t = re.sub(r'[^a-zA-Z\s]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip()
    return ' '.join([lemmatizer.lemmatize(w) for w in t.split() if w not in stop_words])

df['clean_text'] = df['comment_text'].apply(clean_text)

# Step4: Training-Testing Split
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['toxic'], test_size=0.2, random_state=42, stratify=df['toxic']
)

# Step5: TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), stop_words='english', sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train).toarray()
X_test_vec = vectorizer.transform(X_test).toarray()

# Step6: Building ANN Model
model = Sequential([
    Dense(64, input_shape=(X_train_vec.shape[1],), activation='relu'),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Step7: Model Training
model.fit(X_train_vec, y_train, 
            validation_split=0.1,
            epochs=10, 
            batch_size=32,
            callbacks=[
            EarlyStopping(monitor='val_loss', 
                        patience=3, 
                        restore_best_weights=True)],
            verbose=1)

# Step8: Model Evaluatation
y_pred = (model.predict(X_test_vec).flatten() >= 0.5).astype(int)
print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Step9: User Input & Prediction
while True:
    user_input = input("\nEnter a comment to check (or type 'exit' to quit): ").strip()
    if user_input.lower() == 'exit':
        print("Exiting program.........\nThanks for using this model......")
        break
    if not user_input:
        print("Empty input! Please type a comment.")
        continue
    cleaned_input = clean_text(user_input)
    input_vec = vectorizer.transform([cleaned_input]).toarray()
    pred_prob = model.predict(input_vec)[0][0]
    pred = "Toxic Comment" if pred_prob >= 0.5 else "Non-Toxic Comment"
    print(f"Prediction: {pred}.")