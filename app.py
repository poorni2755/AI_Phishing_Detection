from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

# load models
email_model = joblib.load("model/email_model.pkl")
email_vectorizer = joblib.load("model/email_vectorizer.pkl")


# -------- URL RULE BASED DETECTION --------
def detect_phishing_url(url):

    url = url.lower()

    suspicious_keywords = [
        "login","verify","update","secure","account",
        "bank","confirm","password","signin","free","gift"
    ]

    # rule 1 : IP address
    if re.search(r'\d+\.\d+\.\d+\.\d+', url):
        return True,90

    # rule 2 : long url
    if len(url) > 75:
        return True,80

    # rule 3 : suspicious keywords
    for word in suspicious_keywords:
        if word in url:
            return True,75

    # rule 4 : suspicious domain
    if ".ru" in url or ".xyz" in url or ".tk" in url:
        return True,85

    return False,10


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    url = request.form.get("url")
    email = request.form.get("email")

    result = ""
    url_risk = None
    email_risk = None

    # ---------- URL CHECK ----------
    if url and url.strip() != "":

        is_phishing, risk = detect_phishing_url(url)

        url_risk = risk

        if is_phishing:
            result = "⚠️ Phishing URL Detected"
        else:
            result = "✅ Legitimate URL"


    # ---------- EMAIL CHECK ----------
    if email and email.strip() != "":

        try:

            email_lower = email.lower()

            # phishing keywords rule
            phishing_words = [
                "verify",
                "account suspended",
                "login",
                "password",
                "bank",
                "urgent",
                "update account",
                "click here",
                "confirm account"
            ]

            keyword_flag = False

            for word in phishing_words:
                if word in email_lower:
                    keyword_flag = True
                    break


            # ML prediction
            email_vec = email_vectorizer.transform([email])
            email_prob = email_model.predict_proba(email_vec)[0][1]

            email_risk = round(email_prob * 100,2)


            # final decision
            if email_prob > 0.35 or keyword_flag:
                result = "⚠️ Phishing Email Detected"
            else:
                result = "✅ Legitimate Email"

        except:
            result = "Email Prediction Error"


    return render_template(
        "index.html",
        result=result,
        url_risk=url_risk,
        email_risk=email_risk
    )


if __name__ == "__main__":
    app.run(debug=True)