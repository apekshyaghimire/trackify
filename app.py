# from pyexpat import model
from unittest import result


from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    make_response,
)
from flask_sqlalchemy import SQLAlchemy
from datetime import date, datetime, timedelta
from bs_data import bs_month_data
from dateutil import parser
import io, csv
import os
from dotenv import load_dotenv
import pytesseract
from PIL import Image
import pillow_heif

load_dotenv()

pillow_heif.register_heif_opener()
import re

# from datetime import timedelta
# from bs_data import bs_month_data
from authlib.integrations.flask_client import OAuth
from werkzeug.utils import secure_filename
from flask import session
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from flask_mail import Mail, Message
import random
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sqlalchemy import func
from difflib import SequenceMatcher
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

app = Flask(__name__)


oauth = OAuth(app)

app.config["GOOGLE_CLIENT_ID"] = os.getenv("GOOGLE_CLIENT_ID")
app.config["GOOGLE_CLIENT_SECRET"] = os.getenv("GOOGLE_CLIENT_SECRET")

app.config["MAIL_SERVER"] = "smtp.gmail.com"
app.config["MAIL_PORT"] = 587
app.config["MAIL_USE_TLS"] = True
app.config["MAIL_USERNAME"] = os.getenv("MAIL_USERNAME")
app.config["MAIL_PASSWORD"] = os.getenv("MAIL_PASSWORD")
app.config["MAIL_DEFAULT_SENDER"] = os.getenv("MAIL_USERNAME")

mail = Mail(app)


google = oauth.register(
    name="google",
    client_id=app.config["GOOGLE_CLIENT_ID"],
    client_secret=app.config["GOOGLE_CLIENT_SECRET"],
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)


app.secret_key = os.getenv("SECRET_KEY")
UPLOAD_FOLDER = os.path.join(os.getcwd(), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# -----------------------
# Allowed File Types
# -----------------------
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "heic", "webp", "bmp", "tiff"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///expenses.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# class Expenses(db.Model):
#     id = db.Column(db.Integer, primary_key=True)
#     description = db.Column(db.String(120), nullable=False)
#     amount = db.Column(db.Float, nullable=False)
#     category = db.Column(db.String(50), nullable=False)
#     date = db.Column(db.Date, nullable=False, default=date.today)


#     user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
class Expenses(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    # OCR detected values
    description = db.Column(db.String(120), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    category = db.Column(db.String(50), nullable=False)
    date = db.Column(db.Date, nullable=False)

    # Ground truth (manually verified correct values)
    actual_description = db.Column(db.String(120), nullable=True)
    actual_amount = db.Column(db.Float, nullable=True)
    actual_category = db.Column(db.String(50), nullable=True)
    actual_date = db.Column(db.Date, nullable=True)

    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)


class OCRTest(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    image_filename = db.Column(db.String(200), nullable=False)

    true_description = db.Column(db.String(200))
    true_amount = db.Column(db.Float)
    true_category = db.Column(db.String(50))
    true_date = db.Column(db.Date)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

    monthly_budget = db.Column(db.Float, default=5000)
    last_alert_month = db.Column(db.String(7), nullable=True)


with app.app_context():
    db.create_all()


def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)

    return decorated_function


BUDGET_ALERT_THRESHOLD = 0.80


def get_current_month_total(user_id):
    current_month = datetime.now().strftime("%Y-%m")

    total = (
        db.session.query(func.sum(Expenses.amount))
        .filter_by(user_id=user_id)
        .filter(func.strftime("%Y-%m", Expenses.date) == current_month)
        .scalar()
    )

    return round(total or 0, 2)


def check_budget_alert(user_id):

    user = User.query.get(user_id)

    if not user:
        return False, 0, 0

    current_month = datetime.now().strftime("%Y-%m")
    spent = get_current_month_total(user_id)

    usage_ratio = spent / user.monthly_budget
    usage_percent = round(usage_ratio * 100, 1)

    if usage_ratio >= BUDGET_ALERT_THRESHOLD and user.last_alert_month != current_month:
        user.last_alert_month = current_month
        db.session.commit()
        return True, spent, usage_percent

    return False, spent, usage_percent


def send_budget_alert_email(user, spent, usage_percent):

    msg = Message(subject="⚠ Budget Alert - 80% Limit Reached", recipients=[user.email])

    msg.body = f"""
Hello,

⚠ You have used {usage_percent}% of your monthly budget.

Monthly Budget: Rs.{user.monthly_budget}
Spent So Far: Rs.{spent}
Remaining: Rs.{user.monthly_budget - spent}

Please review your spending.

Trackify Expense Tracker
"""

    mail.send(msg)


def predict_next_month_expenses(user_id):
    # Fetch monthly totals
    rows = (
        db.session.query(
            func.strftime("%Y-%m", Expenses.date), func.sum(Expenses.amount)
        )
        .filter_by(user_id=user_id)
        .group_by(func.strftime("%Y-%m", Expenses.date))
        .order_by(func.strftime("%Y-%m", Expenses.date))
        .all()
    )

    if len(rows) < 2:
        return None

    months = []
    totals = []

    for i, row in enumerate(rows):
        months.append(i + 1)  # Month index
        totals.append(float(row[1]))

    X = np.array(months).reshape(-1, 1)
    y = np.array(totals)
    # Outlier Detection

    Q1 = np.percentile(y, 25)
    Q3 = np.percentile(y, 75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    filtered_X = []
    filtered_y = []

    for i in range(len(y)):
        if lower <= y[i] <= upper:
            filtered_X.append(X[i])
            filtered_y.append(y[i])

    filtered_X = np.array(filtered_X)
    filtered_y = np.array(filtered_y)

    # If too few points remain, use original data
    if len(filtered_y) < 2:
        filtered_X = X
        filtered_y = y

    # Train Linear Regression

    model = LinearRegression()
    model.fit(filtered_X, filtered_y)
    # Evaluate Model
    predicted_values = model.predict(filtered_X)
    r2 = r2_score(filtered_y, predicted_values)

    accuracy_percent = round(r2 * 100, 2)

    print("Prediction Model Accuracy:", accuracy_percent, "%")

    # Predict Next Month
    next_month = np.array([[len(months) + 1]])
    prediction = model.predict(next_month)[0]

    # Statistical Validation

    avg_expense = np.mean(filtered_y)

    # Limit unrealistic spikes
    if prediction > avg_expense * 2:
        prediction = avg_expense * 1.5

        # Prevent negative values
        prediction = max(prediction, 0)

    return round(prediction, 2)


def evaluate_prediction_model(user_id):

    rows = (
        db.session.query(
            func.strftime("%Y-%m", Expenses.date), func.sum(Expenses.amount)
        )
        .filter_by(user_id=user_id)
        .group_by(func.strftime("%Y-%m", Expenses.date))
        .order_by(func.strftime("%Y-%m", Expenses.date))
        .all()
    )

    if len(rows) < 2:
        return None

    months = []
    totals = []

    for i, row in enumerate(rows):
        months.append(i + 1)
        totals.append(float(row[1]))

    X = np.array(months).reshape(-1, 1)
    y = np.array(totals)

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    r2 = r2_score(y, predictions)

    return round(r2, 3)


def get_categories():
    # default categories to always include
    defaults = ["Food", "Rent", "Transport", "Utilities", "Health", "Others"]
    cats = db.session.query(Expenses.category).distinct().all()
    db_cats = [c[0] for c in cats if c[0]]
    # keep defaults in defined order, append other categories sorted
    extras = sorted(set(db_cats) - set(defaults))
    return defaults + extras


def calculate_ocr_accuracy(user_id, tolerance=0.5):

    expenses = Expenses.query.filter(
        Expenses.user_id == user_id, Expenses.actual_amount.isnot(None)
    ).all()

    if not expenses:
        return None

    total_records = len(expenses)

    amount_correct = 0
    date_correct = 0
    category_correct = 0
    description_correct = 0

    for e in expenses:

        # Amount check (numeric tolerance)
        if e.actual_amount is not None:
            if abs(e.amount - e.actual_amount) <= tolerance:
                amount_correct += 1

        # Date check (exact match)
        if e.actual_date is not None:
            if e.date == e.actual_date:
                date_correct += 1

        # Category check (exact match)
        if e.actual_category is not None:
            if e.category == e.actual_category:
                category_correct += 1

        # Description check (similarity ≥ 80%)
        if e.actual_description:
            similarity = SequenceMatcher(
                None, e.description.lower(), e.actual_description.lower()
            ).ratio()

            if similarity >= 0.8:
                description_correct += 1

    return {
        "amount_accuracy": round((amount_correct / total_records) * 100, 2),
        "date_accuracy": round((date_correct / total_records) * 100, 2),
        "category_accuracy": round((category_correct / total_records) * 100, 2),
        "description_accuracy": round((description_correct / total_records) * 100, 2),
        "overall_accuracy": round(
            (amount_correct + date_correct + category_correct + description_correct)
            / (total_records * 4)
            * 100,
            2,
        ),
    }


def generate_category_confusion_matrix(user_id):

    expenses = Expenses.query.filter(
        Expenses.user_id == user_id, Expenses.actual_category.isnot(None)
    ).all()

    if not expenses:
        return None

    y_true = []
    y_pred = []

    for e in expenses:
        y_true.append(e.actual_category.title())
        y_pred.append(e.category)

    labels = sorted(list(set(y_true + y_pred)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels
    )

    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.title("Expense Category Detection Confusion Matrix")

    output_path = os.path.join("static", "confusion_matrix.png")

    plt.savefig(output_path)

    plt.close()

    return output_path


@app.route("/generate_confusion_matrix")
@login_required
def generate_confusion_matrix():

    path = generate_category_confusion_matrix(session["user_id"])

    return f"Confusion matrix saved at: {path}"


@app.route("/", methods=["GET"])
@login_required
def index():
    start_str = request.args.get("start")
    end_str = request.args.get("end")
    selected_category = request.args.get("category", "")
    month_total = get_current_month_total(session["user_id"])
    # Check if user wants to see accuracy
    show_accuracy = request.args.get("show_accuracy")

    ocr_stats = None

    if show_accuracy:
        ocr_stats = calculate_ocr_accuracy(session["user_id"])

    q = Expenses.query.filter_by(user_id=session["user_id"])
    if start_str:
        try:
            start_date = datetime.fromisoformat(start_str).date()
            q = q.filter(Expenses.date >= start_date)
        except Exception:
            pass
    if end_str:
        try:
            end_date = datetime.fromisoformat(end_str).date()
            q = q.filter(Expenses.date <= end_date)
        except Exception:
            pass
    if selected_category:
        q = q.filter(Expenses.category == selected_category)

    expenses = q.order_by(Expenses.date.desc()).all()

    total = sum(e.amount for e in expenses)
    categories = get_categories()

    # category chart data
    cat_map = {}
    for e in expenses:
        cat_map[e.category] = cat_map.get(e.category, 0) + e.amount
    cat_labels = list(cat_map.keys())
    cat_values = [round(cat_map[k], 2) for k in cat_labels]

    # day chart data
    day_map = {}
    for e in sorted(expenses, key=lambda x: x.date):
        label = e.date.strftime("%Y-%m-%d") if e.date else ""
        day_map[label] = day_map.get(label, 0) + e.amount
    day_labels = list(day_map.keys())
    day_values = [round(day_map[k], 2) for k in day_labels]

    today = date.today().isoformat()

    user = User.query.get(session["user_id"])

    month_total = get_current_month_total(session["user_id"])

    usage_percent = 0
    if user and user.monthly_budget:
        usage_percent = round((month_total / user.monthly_budget) * 100, 1)

    prediction = predict_next_month_expenses(session["user_id"])

    # prediction, r2 = predict_next_month_expenses(session['user_id'])
    # return render_template('index.html', expenses=expenses, categories=categories,
    #                        total=total, cat_labels=cat_labels, cat_values=cat_values,
    #                        day_labels=day_labels, day_values=day_values,
    #                        start_str=start_str, end_str=end_str, selected_category=selected_category,
    #                        today=today,prediction=predict_next_month_expenses(session['user_id']), month_total=month_total,
    #                        ocr_stats=ocr_stats,show_accuracy=show_accuracy
    #                        )
    return render_template(
        "index.html",
        expenses=expenses,
        categories=categories,
        total=total,
        cat_labels=cat_labels,
        cat_values=cat_values,
        day_labels=day_labels,
        day_values=day_values,
        start_str=start_str,
        end_str=end_str,
        selected_category=selected_category,
        today=today,
        prediction=prediction,
        month_total=month_total,
        user=user,
        usage_percent=usage_percent,
        ocr_stats=ocr_stats,
        show_accuracy=show_accuracy,
    )


@app.route("/prediction")
@login_required
def prediction():
    prediction_value = predict_next_month_expenses(session["user_id"])

    return render_template("prediction.html", prediction=prediction_value)


@app.route("/upload_receipt", methods=["POST"])
def upload_receipt():
    file = request.files.get("receipt")

    if not file or file.filename == "":
        flash("No file uploaded", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Unsupported file type", "error")
        return redirect(url_for("index"))
    # Save image
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # OCR
    text = extract_text_from_image(filepath)
    # clean ocr text
    text = clean_ocr_text(text)

    if not text.strip():
        flash("Could not extract text from image", "error")
        return redirect(url_for("index"))

    # Parse extracted text
    description, amount, extracted_date = parse_receipt_text(text)
    detected_category = detect_category(text) or "Others"

    # Load existing data
    # expenses = Expenses.query.order_by(Expenses.date.desc()).all()
    expenses = (
        Expenses.query.filter_by(user_id=session["user_id"])
        .order_by(Expenses.date.desc())
        .all()
    )

    categories = get_categories()

    total = sum(e.amount for e in expenses)
    # print("----------- OCR TEXT -----------")
    # print(text)
    # print("--------------------------------")

    print("DETECTED CATEGORY:", detected_category)
    user = User.query.get(session["user_id"])
    month_total = get_current_month_total(session["user_id"])

    usage_percent = 0
    if user and user.monthly_budget:
        usage_percent = round((month_total / user.monthly_budget) * 100, 1)

    return render_template(
        "index.html",
        expenses=expenses,
        categories=categories,
        total=total,
        description=description,
        extracted_amount=amount,
        extracted_date=extracted_date,
        detected_category=detected_category,
        selected_category="",
        today=date.today().strftime("%Y-%m-%d"),
        user=user,
        month_total=month_total,
        usage_percent=usage_percent,
    )


@app.route("/add", methods=["POST"])
def add():
    description = request.form.get("description", "").strip()
    amount = request.form.get("amount")
    date_str = request.form.get("date")
    category = request.form.get("category", "Misc")

    if not description or not amount:
        flash("Please provide description and amount", "error")
        return redirect(url_for("index"))

    try:
        amount = float(amount)
    except Exception:
        flash("Invalid amount", "error")
        return redirect(url_for("index"))

    try:
        dt = datetime.fromisoformat(date_str).date() if date_str else date.today()
    except Exception:
        dt = date.today()

    # exp = Expenses(description=description, amount=amount, category=category, date=dt)
    exp = Expenses(
        description=description,
        amount=amount,
        category=category,
        date=dt,
        user_id=session["user_id"],
    )
    # db.session.add(exp)
    # db.session.commit()
    # flash('Expenses added', 'success')
    # return redirect(url_for('index'))
    db.session.add(exp)
    db.session.commit()

    # Budget Threshold Check

    alert, month_total, usage_percent = check_budget_alert(session["user_id"])
    user = User.query.get(session["user_id"])

    if alert:
        send_budget_alert_email(user, month_total, usage_percent)

        flash("Expenses added", "success")
    return redirect(url_for("index"))


@app.route("/edit/<int:expenses_id>", methods=["GET"])
@login_required
def edit(expenses_id):
    expenses = Expenses.query.get_or_404(expenses_id)
    categories = get_categories()
    today = date.today().isoformat()
    return render_template(
        "edit.html", expenses=expenses, categories=categories, today=today
    )


@app.route("/edit/<int:expenses_id>", methods=["POST"])
@login_required
def edit_post(expenses_id):
    expenses = Expenses.query.get_or_404(expenses_id)
    expenses.description = request.form.get("description", "").strip()
    try:
        expenses.amount = float(request.form.get("amount"))
    except Exception:
        pass
    date_str = request.form.get("date")
    try:
        expenses.date = datetime.fromisoformat(date_str).date()
    except Exception:
        pass
    expenses.category = request.form.get("category", expenses.category)

    # Save verified values
    if request.form.get("actual_description"):
        expenses.actual_description = request.form.get("actual_description")

    if request.form.get("actual_amount"):
        try:
            expenses.actual_amount = float(request.form.get("actual_amount"))
        except:
            pass

    if request.form.get("actual_category"):
        expenses.actual_category = request.form.get("actual_category")

    if request.form.get("actual_date"):
        try:
            expenses.actual_date = datetime.fromisoformat(
                request.form.get("actual_date")
            ).date()
        except:
            pass

    db.session.commit()
    flash("Expenses updated", "success")
    return redirect(url_for("index"))


@app.route("/set_budget", methods=["GET", "POST"])
@login_required
def set_budget():

    user = User.query.get(session["user_id"])

    if request.method == "POST":
        budget = float(request.form["budget"])

        user.monthly_budget = budget
        db.session.commit()

        flash("Budget updated successfully", "success")
        return redirect(url_for("index"))

    return render_template("set_budget.html", user=user)


@app.route("/delete/<int:expenses_id>", methods=["POST"])
@login_required
def delete(expenses_id):
    expenses = Expenses.query.get_or_404(expenses_id)
    db.session.delete(expenses)
    db.session.commit()
    flash("Expenses deleted", "success")
    return redirect(url_for("index"))


@app.route("/export_pdf", methods=["GET"])
@login_required
def export_pdf():

    start_str = request.args.get("start")
    end_str = request.args.get("end")
    selected_category = request.args.get("category", "")

    q = Expenses.query.filter_by(user_id=session["user_id"])

    if start_str:
        try:
            start_date = datetime.fromisoformat(start_str).date()
            q = q.filter(Expenses.date >= start_date)
        except:
            pass

    if end_str:
        try:
            end_date = datetime.fromisoformat(end_str).date()
            q = q.filter(Expenses.date <= end_date)
        except:
            pass

    if selected_category:
        q = q.filter(Expenses.category == selected_category)

    expenses = q.order_by(Expenses.date.desc()).all()

    buffer = io.BytesIO()

    p = canvas.Canvas(buffer, pagesize=letter)
    y = 750

    p.setFont("Helvetica-Bold", 16)
    p.drawString(200, 780, "Expense Report")

    p.setFont("Helvetica", 10)
    y -= 40

    p.drawString(50, y, "Date")
    p.drawString(150, y, "Description")
    p.drawString(350, y, "Category")
    p.drawString(450, y, "Amount")

    y -= 20

    for e in expenses:
        if y < 50:
            p.showPage()
            y = 750

        p.drawString(50, y, e.date.strftime("%Y-%m-%d") if e.date else "")
        p.drawString(150, y, e.description)
        p.drawString(350, y, e.category)
        p.drawString(450, y, f"Rs.{e.amount:.2f}")

        y -= 20

    p.save()

    buffer.seek(0)

    return make_response(
        buffer.getvalue(),
        200,
        {
            "Content-Type": "application/pdf",
            "Content-Disposition": "attachment; filename=expenses.pdf",
        },
    )


def extract_text_from_image(image_path):
    try:
        import cv2

        print("\n==============================")
        print("STEP 1: Reading Image")
        print("==============================")

        image = Image.open(image_path).convert("RGB")
        rgb_array = np.array(image)
        print("\n--- MATRIX EXPLANATION ---")
        print("Image is converted into a 3D Numerical Matrix")
        print("Matrix Dimensions (Height, Width, Channels):", rgb_array.shape)

        print("\nPixel at (0,0):", rgb_array[0][0])
        print("Meaning → [Red, Green, Blue] intensity values (0–255)")

        print("Image Mode:", image.mode)
        print("Image Size:", image.size)
        print("RGB Shape:", rgb_array.shape)
        print("RGB Sample (2x2):")
        print(rgb_array[:2, :2])

        print("\n==============================")
        print("STEP 2: Converting to Grayscale")
        print("==============================")

        gray = image.convert("L")
        gray_array = np.array(gray)

        print("Grayscale Shape:", gray_array.shape)
        print("Data Type:", gray_array.dtype)
        print("Grayscale Sample (2x2):")
        print(gray_array[:2, :2])

        r, g, b = rgb_array[0][0]
        manual_gray = int(0.299 * r + 0.587 * g + 0.114 * b)

        print("\n--- MANUAL GRAYSCALE CALCULATION ---")
        print(f"Using formula: 0.299*R + 0.587*G + 0.114*B")
        print("Calculated Gray Value:", manual_gray)
        print("Actual Gray Value from PIL:", gray_array[0][0])

        print("\n==============================")
        print("STEP 3: Binary Thresholding")
        print("==============================")

        _, binary = cv2.threshold(gray_array, 150, 255, cv2.THRESH_BINARY_INV)

        print("Binary Shape:", binary.shape)
        print("Binary Sample (2x2):")
        print(binary[:2, :2])

        sample_gray = gray_array[0][0]

        print("\n--- THRESHOLD LOGIC ---")
        print("Threshold value = 150")
        print("If Gray > 150 → White (255)")
        print("If Gray ≤ 150 → Black (0)")
        print("Sample Gray:", sample_gray)
        print("Resulting Binary:", binary[0][0])

        print("\n==============================")
        print("STEP 4: Connected Component Detection")
        print("==============================")

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        print("Total Connected Components (Contours):", len(contours))

        print("\n==============================")
        print("STEP 5: Vectorization")
        print("==============================")

        vector = gray_array.flatten()
        print("Height × Width:", gray_array.shape[0] * gray_array.shape[1])
        print("Vector Length:", len(vector))
        print("First 20 Vector Values:", vector[:20])

        print("\n--- VECTOR EXPLANATION ---")
        print("Each pixel intensity becomes a feature value.")
        print("This 1D vector is what machine learning models consume.")

        # 🔥 OCR Configuration (DPI FIX + Better Accuracy)
        custom_config = r"--oem 3 --psm 6 --dpi 300"

        print("\n==============================")
        print("STEP 6: Word-Level Detection (Tesseract)")
        print("==============================")

        data = pytesseract.image_to_data(
            gray, config=custom_config, output_type=pytesseract.Output.DICT
        )

        for i in range(len(data["text"])):
            word = data["text"][i]
            conf = data["conf"][i]

            if word.strip() != "" and int(conf) > 0:
                print(
                    f"Word: {word} | Confidence: {conf} | "
                    f"Box: ({data['left'][i]}, {data['top'][i]}, "
                    f"{data['width'][i]}, {data['height'][i]})"
                )

        print("\n==============================")
        print("STEP 7: Character-Level Detection")
        print("==============================")

        char_boxes = pytesseract.image_to_boxes(gray, config=custom_config)
        print(char_boxes)

        print("\n==============================")
        print("STEP 8: Orientation & Script Detection")
        print("==============================")

        try:
            osd = pytesseract.image_to_osd(image, config="--dpi 300")
            print(osd)
        except Exception as e:
            print("OSD skipped:", e)

        print("\n==============================")
        print("STEP 9: Final OCR Text")
        print("==============================")

        custom_config = r"--oem 3 --psm 6 --dpi 300"
        text = pytesseract.image_to_string(image, config=custom_config)
        print(text)

        return text

    except Exception as e:
        print("OCR ERROR:", e)
        return ""


# -----------------------
# Helper Functions
# -----------------------


def clean_ocr_text(text):
    text = text.replace("Na", "No")
    text = text.replace("Wa", "No")
    text = text.replace("!", "/")
    text = text.replace("(", "")
    text = text.replace(")", "")
    # text = text.replace(",", ".")
    text = re.sub(r"(\d)\.\s+(\d{4})", r"\1, \2", text)

    return text


def normalize_ocr_text(text):
    replacements = {
        "Tolal": "Total",
        "Totat": "Total",
        "Tolat": "Total",
        "Tota": "Total",
        "Totl": "Total",
        "Subtotat": "Subtotal",
        "TolalAmount": "Total Amount",
        "PAYMENTRECEIPT": "Payment Receipt",
        "Awount": "Amount",
        "Amauat": "Amount",
    }

    for wrong, correct in replacements.items():
        text = text.replace(wrong, correct)

    return text


def bs_to_ad(year, month, day):

    BASE_BS_YEAR = 2000
    BASE_AD_DATE = date(1943, 4, 12)

    # Validate year
    if year < 2000 or year > 2090:
        raise ValueError("BS year out of range")

    # Validate month
    if month < 1 or month > 12:
        raise ValueError("Invalid BS month")

    # Validate day
    if day < 1 or day > bs_month_data[year][month - 1]:
        raise ValueError("Invalid BS day")

    total_days = 0

    # Count days for full years
    for y in range(BASE_BS_YEAR, year):
        total_days += sum(bs_month_data[y])

    # Count days for full months
    for m in range(month - 1):
        total_days += bs_month_data[year][m]

    # Add remaining days
    total_days += day - 1

    return BASE_AD_DATE + timedelta(days=total_days)


# print("2082 month data:", bs_month_data[2082])
# print("Sum of 2082 days:", sum(bs_month_data[2082]))


# import re


def extract_items_from_receipt(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    items = []

    for line in lines:
        # Detect lines that start with a number (item rows)
        if re.match(r"^\d+\s+", line):

            # Remove leading number
            line = re.sub(r"^\d+\s+", "", line)

            # Remove numbers at the end (qty, rate, amount)
            line = re.sub(r"\d+(\.\d+)?\s*$", "", line)

            items.append(line.lower().strip())

    return items


def detect_category(text):
    text = text.lower()
    category_keywords = {
        "Food": [
            "restaurant",
            "pizza",
            "burger",
            "cafe",
            "food",
            "kitchen",
            "dining",
            "rice",
            "oil",
            "noodle",
            "milk",
            "bread",
            "vegetable",
            "fruit",
            "dal",
            "sugar",
            "salt",
            "tea",
            "coffee",
            "chocolate",
            "snack",
            "biscuit",
        ],
        "Health": [
            "clinic",
            "hospital",
            "medical",
            "pharmacy",
            "health",
            "doctor",
            "medicine",
            "tablet",
            "syrup",
            "vitamin",
            "bandage",
        ],
        "Transport": ["uber", "taxi", "flight", "bus", "transport", "airlines"],
        "Utilities": [
            "electric",
            "electricity",
            "water",
            "internet",
            "utility",
            "wifi",
            "broadband",
            "detergent",
            "soap",
            "shampoo",
            "toothpaste",
            "cleaner",
        ],
        "Transport": ["uber", "taxi", "flight", "ticket", "fuel", "petrol", "diesel"],
        "Rent": ["rent", "lease", "landlord"],
        "Subscriptions": ["subscription", "netflix", "spotify", "prime", "membership"],
    }

    # Search for matching keyword
    for category, keywords in category_keywords.items():
        for word in keywords:
            pattern = r"\b" + re.escape(word) + r"\b"
            if re.search(pattern, text):
                return category

    # If nothing matched
    return "Others"


def normalize_line(line):
    l = line.lower()

    replacements = {
        "totat": "total",
        "tota": "total",
        "totl": "total",
        "t0tal": "total",
        "awount": "amount",
        "amauat": "amount",
        "subtotat": "subtotal",
    }

    for wrong, correct in replacements.items():
        l = l.replace(wrong, correct)

    return l


def find_strong_total(lines):
    strong_keywords = [
        "grand total",
        "total amount paid",
        "total amount",
        "amount payable",
        "total payable",
        "net payable",
        "amount due",
        "final amount",
        "total paid",
    ]

    for line in lines:
        lower = line.lower()
        if any(k in lower for k in strong_keywords):
            numbers = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", line)
            if numbers:
                clean = numbers[-1].replace(",", "")
                value = float(clean)

                # decimal correction
                # if "." not in clean and 10000 < value < 100000:
                #     value = value / 100
                # Fix missing decimal (105000 → 1050.00)
                if "." not in clean and 10000 <= value <= 200000:
                    value = float(clean[:-2] + "." + clean[-2:])

                return value

    return None


def parse_receipt_text(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    description = ""
    amount = ""
    extracted_date = ""

    # 1️⃣ First clean OCR formatting
    text = clean_ocr_text(text)

    # 2️⃣ THEN normalize common OCR mistakes
    text = normalize_ocr_text(text)

    # 3️⃣ THEN split into lines
    lines = text.splitlines()

    # -----------------------
    # DESCRIPTION
    # -----------------------
    # for line in lines:
    #     if len(line) > 3:
    #         description = line
    #         break

    ignore_words = [
        "tax invoice",
        "invoice",
        "pan",
        "vat",
        "bill no",
        "transaction",
        "date",
        "customer",
        "payment",
        "subtotal",
        "total",
        "amount",
        "qty",
        "rate",
        "account",
        "receipt",
    ]

    for line in lines:
        clean = line.strip()
        lower = clean.lower()

        if not clean:
            continue

        if any(word in lower for word in ignore_words):
            continue

        # avoid numeric heavy lines
        digit_count = sum(c.isdigit() for c in clean)
        if digit_count > len(clean) * 0.4:
            continue

        if any(c.isalpha() for c in clean):
            description = clean.upper()
            break

    # # -------------------------
    # # GLOBAL AMOUNT DETECTION
    # # -------------------------
    # primary_keywords = [
    #     "grand total",
    #     "total amount",
    #     "total due",
    #     "amount due",
    #     "amount payable",
    #     "balance due",
    #     "net amount",
    #     "net payable",
    #     "final amount",
    #     "final total",
    #     "invoice total",
    #     "total payable",
    #     "total to pay",
    #     "payment due",
    #     "total bill",
    #     "total charges",
    #     "amount paid",
    #     "total paid",
    # ]

    # secondary_keywords = [

    # "net total",
    # "net payable",
    # "balance due",
    # "amount due",
    # "total payable",

    # ]

    # ignore_keywords = [
    #     "subtotal",
    #     "sub total",
    #     "tax",
    #     "vat",
    #     "gst",
    #     "service tax",
    #     "discount",
    #     "change",
    #     "tender",
    #     "tip",
    #     "cash",
    #     "qty",
    #     "quantity",
    #     "rate",
    #     "unit price",
    #     "price",
    #     "points",
    #     "earned",
    #     "totat",
    # ]

    # def extract_amount_from_line(line):
    #     numbers = re.findall(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?", line)
    #     if numbers:
    #         clean = numbers[-1].replace(",", "")
    #         try:
    #             value = float(clean)
    #             # Fix missing decimal (e.g., 105000 → 1050.00)
    #             if "." not in clean and value > 10000:
    #              value = value / 100
    #             if value > 0:
    #                 return value
    #         except:
    #             return None
    #     return None

    # # 1) Primary keywords
    # for line in lines:
    #     lower_line = line.lower()
    #     if any(kw in lower_line for kw in primary_keywords):
    #         if not any(bad in lower_line for bad in ignore_keywords):
    #             value = extract_amount_from_line(line)
    #             if value:
    #                 amount = str(value)
    #                 break

    # # 2) Secondary keywords
    # if not amount:
    #     for line in lines:
    #         lower_line = line.lower()
    #         if any(kw in lower_line for kw in secondary_keywords):
    #             if not any(bad in lower_line for bad in ignore_keywords):
    #                 value = extract_amount_from_line(line)
    #                 if value:
    #                     amount = str(value)
    #                     break

    # # 3) Fallback — largest reasonable number
    # if not amount:
    #     all_numbers = re.findall(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?", text)
    #     valid_numbers = []
    #     for num in all_numbers:
    #         clean = num.replace(",", "")
    #         try:
    #             value = float(clean)
    #             if 20 < value < 1000000:
    #                 valid_numbers.append(value)
    #         except:
    #             continue
    #     if valid_numbers:
    #         largest = max(valid_numbers)

    # # Apply missing decimal correction
    #         if largest > 10000 and "." not in str(largest):
    #          largest = largest / 100

    #         amount = str(largest)

    # -----------------------
    # UNIVERSAL SMART AMOUNT DETECTION
    # -----------------------
    strong_total = find_strong_total(lines)
    candidates = []
    if strong_total:
        amount = str(strong_total)

    else:
        amount = ""

        for i, raw_line in enumerate(lines):

            line = normalize_line(raw_line)

            if "qty" in line or "quantity" in line:
                continue

            if any(
                word in line
                for word in [
                    "invoice",
                    "bill",
                    "pan",
                    "ref",
                    "counter",
                    "terminal",
                    "tel",
                    "phone",
                    "cashier",
                    "card no",
                    "transaction id",
                    "approval",
                    "change",
                    "tender",
                    "cash",
                    "payment",
                    "card",
                ]
            ):
                continue

            numbers = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", raw_line)
            if not numbers:
                continue

            clean = numbers[-1].replace(",", "")

            try:
                value = float(clean)

                if "." not in clean and 10000 <= value <= 200000:
                    value = float(clean[:-2] + "." + clean[-2:])

                if value < 50 or value > 200000:
                    continue

            except:
                continue

            score = 0

            if "grand total" in line:
                score += 15
            elif "amount payable" in line:
                score += 14
            elif "net amount" in line:
                score += 13
            elif "balance due" in line:
                score += 13
            elif "total" in line:
                score += 10

            if "subtotal" in line:
                score -= 8
            if "vat" in line or "tax" in line:
                score -= 5
            if "discount" in line:
                score -= 6
            if "change" in line or "tender" in line:
                score -= 10
            if "points" in line:
                score -= 15

            if i > len(lines) * 0.7:
                score += 5

            if score > 0:
                candidates.append((score, value))

    # if candidates:
    #     candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    #     amount = str(candidates[0][1])
    if not strong_total and candidates:
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        amount = str(candidates[0][1])

    # -----------------------
    # FINANCIAL VALIDATION CHECK
    # -----------------------

    subtotal = 0
    vat = 0
    discount = 0

    for line in lines:
        lower = line.lower()
        numbers = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", line)

        if not numbers:
            continue

        value = float(numbers[-1].replace(",", ""))

        if "subtotal" in lower:
            subtotal = value
        elif re.search(r"\bvat\b", lower) or (
            re.search(r"\btax\b", lower) and "invoice" not in lower
        ):

            # Check if percentage is mentioned (e.g., VAT 13%)
            percent_match = re.search(r"(\d+)\s*%", lower)

            if percent_match and subtotal > 0:
                percent = float(percent_match.group(1))
                vat = round(subtotal * percent / 100, 2)
            else:
                # Only trust value if it looks like a real VAT amount
                if value < subtotal and value < 10000:
                    vat = value

        elif "discount" in lower:
            discount = value

    if subtotal > 0 and amount:
        print("SUBTOTAL:", subtotal)
        print("VAT:", vat)
        print("DISCOUNT:", discount)
        print("DETECTED TOTAL:", amount)

        detected_total = float(amount)
        expected_total = round(subtotal + vat - discount, 2)

        if abs(detected_total - expected_total) > 0.5:
            amount = str(expected_total)

    # -----------------------
    # STRONG DATE DETECTION
    # -----------------------

    date_candidates = []

    numeric_pattern = r"\b\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}\b"

    text_pattern = (
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|"
        r"January|February|March|April|May|June|July|August|September|October|November|December)"
        r"[a-z]*[\s,.]+\d{1,2}[,\s]+\d{2,4}\b"
    )

    for line in lines:
        for match in re.findall(numeric_pattern, line):
            date_candidates.append(match)

        for match in re.findall(text_pattern, line, flags=re.IGNORECASE):
            date_candidates.append(match)

    valid_dates = []

    for cand in date_candidates:
        try:
            parsed = parser.parse(cand)
            year = parsed.year
            month = parsed.month
            day = parsed.day

            if year >= 2050 and year in bs_month_data:

                ad_date = bs_to_ad(year, month, day)
                valid_dates.append(ad_date)

            elif 1990 <= year <= 2035:
                valid_dates.append(parsed.date())

        except:
            continue

    if valid_dates:
        valid_dates.sort(reverse=True)
        extracted_date = valid_dates[0].strftime("%Y-%m-%d")

    return description, amount, extracted_date


print("Test 2079-01-01 BS → AD:", bs_to_ad(2079, 1, 1))

# import re

# @app.route("/login", methods=["GET", "POST"])
# def login():
#     if request.method == "POST":
#         email = request.form.get("email", "").strip()
#         password = request.form.get("password", "").strip()
#         import re

#    email_pattern = r'^[a-zA-Z]*\d+[a-zA-Z0-9]*@gmail\.com$'
#  if not re.match(email_pattern, email):
# flash("Email must contain a number before @ and end with @gmail.com", "error")
#  return redirect(url_for("login"))

#  password_pattern = r'^(?=.*[A-Z])(?=.*\d)(?=.*[!@#$%^&*]).{8,}$'
# if not re.match(password_pattern, password):
#    flash("Password must have 1 uppercase, 1 number, 1 special character and be 8+ characters.", "error")
# return redirect(url_for("login"))

# # -----------------------
# # Email Validation
# # -----------------------
# email_pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
# if not re.match(email_pattern, email):
#     flash("Invalid email format.", "error")
#     return redirect(url_for("login"))

# # -----------------------
# # Password Validation
# # -----------------------
# if len(password) < 8:
#     flash("Password must be at least 8 characters long.", "error")
#     return redirect(url_for("login"))

# if not re.search(r"[A-Z]", password):
#     flash("Password must contain at least one uppercase letter.", "error")
#     return redirect(url_for("login"))

# if not re.search(r"[a-z]", password):
#     flash("Password must contain at least one lowercase letter.", "error")
#     return redirect(url_for("login"))

# if not re.search(r"[0-9]", password):
#     flash("Password must contain at least one number.", "error")
#     return redirect(url_for("login"))

# if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", password):
#     flash("Password must contain at least one special character.", "error")
#     return redirect(url_for("login"))

# -----------------------
# Check User
# -----------------------
# user = User.query.filter_by(email=email).first()

# if not user or not check_password_hash(user.password, password):
#     flash("Invalid email or password.", "error")
#     return redirect(url_for("login"))

# session["user_id"] = user.id
# flash("Logged in successfully!", "success")
# return redirect(url_for("index"))

# return render_template("login.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email").strip().lower()
        password = request.form.get("password")

        user = User.query.filter_by(email=email).first()

        if not user:
            flash("Account not found. Please sign up first.", "error")
            return redirect(url_for("login"))

        if not check_password_hash(user.password, password):
            flash("Incorrect password", "error")
            return redirect(url_for("login"))

        session["user_id"] = user.id
        flash("Login successful!", "success")
        return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        import re

        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        confirm = request.form.get("confirm_password", "").strip()

        # Email validation
        email_pattern = r"^[a-zA-Z]*\d+[a-zA-Z0-9]*@gmail\.com$"
        if not re.match(email_pattern, email):
            flash(
                "Email must contain a number before @ and end with @gmail.com", "error"
            )
            return redirect(url_for("register"))

        # Password validation
        password_pattern = r"^(?=.*[A-Z])(?=.*\d)(?=.*[!@#$%^&*]).{8,}$"
        if not re.match(password_pattern, password):
            flash(
                "Password must contain 1 uppercase, 1 number, 1 special character and be 8+ characters.",
                "error",
            )
            return redirect(url_for("register"))

        # Confirm password
        if password != confirm:
            flash("Passwords do not match.", "error")
            return redirect(url_for("register"))

        # Check duplicate email
        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "error")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        new_user = User(email=email, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()

        flash("Account created successfully! Please login.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


# @app.route("/register", methods=["GET", "POST"])
# def register():
#     if request.method == "POST":
#         email = request.form.get("email").strip().lower()
#         password = request.form.get("password")
#         confirm = request.form.get("confirm_password")

#         if not email or not password or not confirm:
#             flash("All fields required", "error")
#             return redirect(url_for("register"))

#         if password != confirm:
#             flash("Passwords do not match", "error")
#             return redirect(url_for("register"))

#         if User.query.filter_by(email=email).first():
#             flash("Email already registered", "error")
#             return redirect(url_for("register"))

#         hashed = generate_password_hash(password)
#         new_user = User(email=email, password=hashed)
#         db.session.add(new_user)
#         db.session.commit()

#         flash("Account created. Please login.", "success")
#         return redirect(url_for("login"))

#     return render_template("register.html")


# @app.route("/google-signup")
# def google_signup():
#     #flash("Google signup not implemented yet", "success")
#     return redirect(url_for("login"))


@app.route("/google-signup")
def google_signup():

    session["google_action"] = "signup"

    redirect_uri = url_for("google_callback", _external=True)
    return google.authorize_redirect(redirect_uri, prompt="select_account")


@app.route("/google-login")
def google_login():

    session["google_action"] = "login"

    redirect_uri = url_for("google_callback", _external=True)
    return google.authorize_redirect(redirect_uri, prompt="select_account")


# @app.route("/google-login")
# def google_login():
#     redirect_uri = url_for("google_callback", _external=True)
#     print("Redirect URI being sent to Google:", redirect_uri)
#     return google.authorize_redirect(redirect_uri)


@app.route("/google/callback")
def google_callback():

    token = google.authorize_access_token()

    resp = google.get("https://www.googleapis.com/oauth2/v3/userinfo")
    user_info = resp.json()

    email = user_info["email"]

    user = User.query.filter_by(email=email).first()

    action = session.get("google_action")

    # ---------------- LOGIN ----------------
    if action == "login":

        if not user:
            flash("Account not found. Please sign up first.", "error")
            return redirect(url_for("register"))

        session["user_id"] = user.id
        flash("Logged in successfully!", "success")
        return redirect(url_for("index"))

    # ---------------- SIGNUP ----------------
    elif action == "signup":

        if user:
            flash("Account already exists. Please login instead.", "error")
            return redirect(url_for("login"))

        new_user = User(
            email=email, password=generate_password_hash(os.urandom(16).hex())
        )

        db.session.add(new_user)
        db.session.commit()

        session["user_id"] = new_user.id

        flash("Account created successfully!", "success")
        return redirect(url_for("index"))

    return redirect(url_for("login"))
    # @app.route("/google/callback")
    # def google_callback():
    token = google.authorize_access_token()

    # Correct Google user info endpoint
    resp = google.get("https://www.googleapis.com/oauth2/v3/userinfo")
    user_info = resp.json()

    email = user_info["email"]

    user = User.query.filter_by(email=email).first()

    if not user:
        new_user = User(
            email=email, password=generate_password_hash(os.urandom(16).hex())
        )
        db.session.add(new_user)
        db.session.commit()
        user = new_user

    session["user_id"] = user.id
    flash("Logged in with Google!", "success")
    return redirect(url_for("index"))


# @app.route("/forgot_password")
# def forgot_password():
#     flash("Forgot password system not implemented yet.", "success")
#     return redirect(url_for("login"))


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = request.form.get("email")

        user = User.query.filter_by(email=email).first()
        if not user:
            flash("Email not found", "error")
            return redirect(url_for("forgot_password"))

        otp = str(random.randint(100000, 999999))
        expiry_time = datetime.now() + timedelta(minutes=5)

        session["reset_otp"] = otp
        session["reset_email"] = email
        session["otp_expiry"] = expiry_time.isoformat()

        msg = Message("Password Reset Code", recipients=[email])
        msg.body = f"Your password reset code is: {otp}"
        mail.send(msg)

        flash("OTP sent to your email", "success")
        return redirect(url_for("verify_otp"))

    return render_template("forgot_password.html")


@app.route("/verify-otp", methods=["GET", "POST"])
def verify_otp():
    if request.method == "POST":
        entered_otp = request.form.get("otp")

        stored_otp = session.get("reset_otp")
        expiry_str = session.get("otp_expiry")

        if not stored_otp or not expiry_str:
            flash("Session expired. Please request a new OTP.", "error")
            return redirect(url_for("forgot_password"))

        expiry_time = datetime.fromisoformat(expiry_str)

        # Check expiry
        if datetime.now() > expiry_time:
            session.pop("reset_otp", None)
            session.pop("reset_email", None)
            session.pop("otp_expiry", None)

            flash("OTP expired. Please request a new one.", "error")
            return redirect(url_for("forgot_password"))

        # Check OTP match
        if entered_otp != stored_otp:
            flash("Invalid OTP", "error")
            return redirect(url_for("verify_otp"))

        return redirect(url_for("reset_password"))

    return render_template("verify_otp.html")


@app.route("/reset-password", methods=["GET", "POST"])
def reset_password():
    if request.method == "POST":
        new_password = request.form.get("password")
        confirm_password = request.form.get("confirm")

        if new_password != confirm_password:
            flash("Passwords do not match", "error")
            return redirect(url_for("reset_password"))

        email = session.get("reset_email")
        user = User.query.filter_by(email=email).first()

        user.password = generate_password_hash(new_password)
        db.session.commit()

        session.pop("reset_otp", None)
        session.pop("reset_email", None)

        flash("Password reset successful!", "success")
        return redirect(url_for("login"))

    return render_template("reset_password.html")


@app.route("/logout")
def logout():
    session.clear()  # removes user_id and all session data
    flash("Logged out successfully.", "success")
    return redirect(url_for("login"))


def run_ocr_evaluation():

    tests = OCRTest.query.all()

    if not tests:
        return None

    total_fields = 0
    correct_fields = 0

    amount_correct = 0
    category_correct = 0
    date_correct = 0
    description_correct = 0

    for test in tests:

        image_path = os.path.join("evaluation_receipts", test.image_filename)

        text = extract_text_from_image(image_path)
        text = clean_ocr_text(text)

        desc, amount, dt = parse_receipt_text(text)
        category = detect_category(text)

        # DESCRIPTION (similarity ≥ 80%)
        if desc and test.true_description:
            total_fields += 1
            similarity = SequenceMatcher(
                None, desc.lower(), test.true_description.lower()
            ).ratio()
            if similarity >= 0.8:
                correct_fields += 1
                description_correct += 1

        # AMOUNT (tolerance ±0.5)
        if amount and test.true_amount:
            total_fields += 1
            if abs(float(amount) - test.true_amount) <= 0.5:
                correct_fields += 1
                amount_correct += 1

        # CATEGORY (exact match)
        if category and test.true_category:
            total_fields += 1
            if category == test.true_category:
                correct_fields += 1
                category_correct += 1

        # DATE (exact match)
        if dt and test.true_date:
            total_fields += 1
            if datetime.fromisoformat(dt).date() == test.true_date:
                correct_fields += 1
                date_correct += 1

    if total_fields == 0:
        return None

    overall_accuracy = round((correct_fields / total_fields) * 100, 2)

    return {
        "overall_accuracy": overall_accuracy,
        "total_receipts": len(tests),
        "total_fields": total_fields,
        "amount_correct": amount_correct,
        "category_correct": category_correct,
        "date_correct": date_correct,
        "description_correct": description_correct,
    }


@app.route("/evaluation")
@login_required
def evaluation():

    results = run_ocr_evaluation()

    return render_template("evaluation.html", results=results)


@app.route("/load_real_evaluation_data")
def load_real_evaluation_data():

    db.session.query(OCRTest).delete()

    test1 = OCRTest(
        image_filename="Green_Mart_Receipt.png",
        true_description="GREEN MART FRESH & DAILY",
        true_amount=1017.00,
        true_category="Food",
        true_date=date(2023, 11, 18),
    )

    test2 = OCRTest(
        image_filename="Electronics_Mixed_Date.png",
        true_description="TECH WORLD ELECTRONICS",
        true_amount=3503.00,
        true_category="Others",
        true_date=date(2024, 12, 1),
    )

    test3 = OCRTest(
        image_filename="bhat.jpg",
        true_description="BHAT-BHATENI SUPER MARKET(KOTESHWOR)",
        true_amount=620.00,
        true_category="Others",
        true_date=date(2026, 2, 9),
    )
    test4 = OCRTest(
        image_filename="Sample_Medical_Receipt.png",
        true_description="SAMPLE MEDICAL RECEIPT",
        true_amount=412.00,
        true_category="Health",
        true_date=date(2026, 1, 15),
    )

    db.session.add_all([test1, test2, test3, test4])
    db.session.commit()

    return "Real evaluation dataset loaded!"


if __name__ == "__main__":
    # app.run(debug=True, port=5000)
    app.run(debug=True, use_reloader=False, port=5000)
