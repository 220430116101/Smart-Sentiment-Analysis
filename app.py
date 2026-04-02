from flask import Flask, render_template, request
import joblib
import re
import os
import nltk

# ✅ Create Flask app FIRST
app = Flask(__name__)

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///sentiment.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

from models import db, SentimentAnalysis

db.init_app(app)

with app.app_context():
    db.create_all()

# ✅ Tell NLTK where local data is
nltk.data.path.append(os.path.join(os.path.dirname(__file__), "nltk_data"))

from nltk.corpus import stopwords
from models import db, SentimentAnalysis
from flask import redirect

# ===============================
# LOAD MODEL & VECTORIZER
# ===============================

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# ===============================
# STOPWORDS SETUP
# ===============================

stop_words = set(stopwords.words("english"))
stop_words.discard("not")  # keep negation

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join(word for word in text.split() if word not in stop_words)
    return text

# ===============================
# ROUTE
# ===============================

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    confidence = None
    error = None
    review = ""


    if request.method == "POST":
        try:
            review = request.form.get("review")

            if not review or review.strip() == "":
                error = "Please enter a review before predicting."
            elif len(review.split()) < 3:
                error = "Please enter at least 3 meaningful words."

            elif not re.search(r"[a-zA-Z]", review):
                error = "Invalid input. Please enter proper text."
      
              
            else:
                cleaned = clean_text(review)
                vector = vectorizer.transform([cleaned])

                result = model.predict(vector)[0]
                probabilities = model.predict_proba(vector)[0]

                confidence = round(max(probabilities) * 100, 2)

                

                if confidence < 60:
                    prediction = "Uncertain 🤔"
                else:
                    prediction = "Positive 😊" if result == 1 else "Negative 😡"

                # THEN save to DB
                entry = SentimentAnalysis(
                    review_text=review,
                    sentiment=prediction,
                    confidence=confidence
                )
                db.session.add(entry)
                db.session.commit()

        except Exception:
            error = "Something went wrong. Please try again."

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        error=error,
        review=review

    )

@app.route("/dashboard")
def dashboard():
    data = SentimentAnalysis.query.all()

    positive = sum(1 for d in data if "Positive" in d.sentiment)
    negative = sum(1 for d in data if "Negative" in d.sentiment)
    uncertain = sum(1 for d in data if "Uncertain" in d.sentiment)

    return render_template(
        "dashboard.html",
        positive=positive,
        negative=negative,
        uncertain=uncertain
    )

@app.route("/history")
def history():
    data = SentimentAnalysis.query.order_by(SentimentAnalysis.id.asc()).all()
    return render_template("history.html", data=data)

# 🔴 Delete single record
@app.route("/delete/<int:id>")
def delete(id):
    record = SentimentAnalysis.query.get(id)
    
    if record:
        db.session.delete(record)
        db.session.commit()
    
    return redirect("/history")


# 🧹 Delete all records
@app.route("/delete_all")
def delete_all():
    SentimentAnalysis.query.delete()
    db.session.commit()
    
    return redirect("/history")


# ===============================
# RUN APP
# ===============================

if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000, debug=True)

