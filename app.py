import io
import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from flask import Flask, abort, flash, redirect, render_template, request, send_file, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_sqlalchemy import SQLAlchemy
from flask_wtf import CSRFProtect, FlaskForm
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy import select
from werkzeug.security import check_password_hash, generate_password_hash
from wtforms import EmailField, FloatField, PasswordField, StringField, SubmitField
from wtforms.validators import DataRequired, Email, EqualTo, Length, NumberRange

from config import Config
from crop_profiles import get_crop_profile

db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()
login_manager.login_view = "login"
login_manager.login_message_category = "info"

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
LABELS = {
    "N": "Nitrogen (N)", "P": "Phosphorus (P)", "K": "Potassium (K)",
    "temperature": "Temperature (°C)", "humidity": "Humidity (%)",
    "ph": "Soil pH", "rainfall": "Rainfall (mm)",
}


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    predictions = db.relationship("Prediction", backref="user", lazy=True, cascade="all, delete-orphan")


class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False, index=True)
    nitrogen = db.Column(db.Float, nullable=False)
    phosphorus = db.Column(db.Float, nullable=False)
    potassium = db.Column(db.Float, nullable=False)
    temperature = db.Column(db.Float, nullable=False)
    humidity = db.Column(db.Float, nullable=False)
    ph = db.Column(db.Float, nullable=False)
    rainfall = db.Column(db.Float, nullable=False)
    crop = db.Column(db.String(80), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    alternatives_json = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), index=True)

    @property
    def alternatives(self):
        return json.loads(self.alternatives_json)


class RegisterForm(FlaskForm):
    name = StringField("Full name", validators=[DataRequired(), Length(min=2, max=100)])
    email = EmailField("Email", validators=[DataRequired(), Email(), Length(max=255)])
    password = PasswordField("Password", validators=[DataRequired(), Length(min=8, max=128)])
    confirm_password = PasswordField("Confirm password", validators=[DataRequired(), EqualTo("password")])
    submit = SubmitField("Create account")


class LoginForm(FlaskForm):
    email = EmailField("Email", validators=[DataRequired(), Email()])
    password = PasswordField("Password", validators=[DataRequired()])
    submit = SubmitField("Sign in")


class PredictionForm(FlaskForm):
    N = FloatField("Nitrogen (N)", validators=[DataRequired()])
    P = FloatField("Phosphorus (P)", validators=[DataRequired()])
    K = FloatField("Potassium (K)", validators=[DataRequired()])
    temperature = FloatField("Temperature (°C)", validators=[DataRequired()])
    humidity = FloatField("Humidity (%)", validators=[DataRequired(), NumberRange(min=0, max=100)])
    ph = FloatField("Soil pH", validators=[DataRequired(), NumberRange(min=0, max=14)])
    rainfall = FloatField("Rainfall (mm)", validators=[DataRequired(), NumberRange(min=0)])
    submit = SubmitField("Analyse conditions")


def load_artifacts(app):
    app.extensions["crop_model"] = None
    app.extensions["model_metrics"] = {}
    if app.config["MODEL_PATH"].exists():
        app.extensions["crop_model"] = joblib.load(app.config["MODEL_PATH"])
    if app.config["METRICS_PATH"].exists():
        app.extensions["model_metrics"] = json.loads(
            app.config["METRICS_PATH"].read_text(encoding="utf-8")
        )


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
    with app.app_context():
        db.create_all()
        load_artifacts(app)

    @app.route("/")
    def home():
        return render_template("home.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("predict"))
        form = RegisterForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            if db.session.scalar(select(User).where(User.email == email)):
                flash("An account already exists for that email.", "warning")
            else:
                user = User(name=form.name.data.strip(), email=email,
                            password_hash=generate_password_hash(form.password.data))
                db.session.add(user)
                db.session.commit()
                login_user(user)
                flash("Your account has been created.", "success")
                return redirect(url_for("predict"))
        return render_template("auth/register.html", form=form)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("predict"))
        form = LoginForm()
        if form.validate_on_submit():
            email = form.email.data.strip().lower()
            user = db.session.scalar(select(User).where(User.email == email))
            if user and check_password_hash(user.password_hash, form.password.data):
                login_user(user)
                return redirect(url_for("predict"))
            flash("Incorrect email or password.", "danger")
        return render_template("auth/login.html", form=form)

    @app.post("/logout")
    @login_required
    def logout():
        logout_user()
        flash("You have signed out.", "info")
        return redirect(url_for("home"))

    @app.route("/predict", methods=["GET", "POST"])
    @login_required
    def predict():
        form = PredictionForm()
        model = app.extensions["crop_model"]
        metrics = app.extensions["model_metrics"]
        if form.validate_on_submit():
            if model is None:
                flash("The model is not trained yet. Follow the README training steps.", "warning")
                return render_template("predict.html", form=form, model_ready=False)
            values = {feature: float(getattr(form, feature).data) for feature in FEATURES}
            for feature, bounds in metrics.get("feature_ranges", {}).items():
                if not bounds["min"] <= values[feature] <= bounds["max"]:
                    form[feature].errors.append(
                        f"Enter a value between {bounds['min']:.2f} and {bounds['max']:.2f}."
                    )
            if any(form[field].errors for field in FEATURES):
                return render_template("predict.html", form=form, model_ready=True)
            frame = pd.DataFrame([values], columns=FEATURES)
            probabilities = model.predict_proba(frame)[0]
            ranked = sorted(zip(model.classes_, probabilities), key=lambda item: item[1], reverse=True)[:3]
            alternatives = [{"crop": str(crop).title(), "confidence": round(float(score) * 100, 2)} for crop, score in ranked]
            prediction = Prediction(
                user_id=current_user.id, nitrogen=values["N"], phosphorus=values["P"],
                potassium=values["K"], temperature=values["temperature"], humidity=values["humidity"],
                ph=values["ph"], rainfall=values["rainfall"], crop=alternatives[0]["crop"],
                confidence=alternatives[0]["confidence"], alternatives_json=json.dumps(alternatives),
            )
            db.session.add(prediction)
            db.session.commit()
            return redirect(url_for("result", prediction_id=prediction.id))
        return render_template("predict.html", form=form, model_ready=model is not None)

    @app.get("/result/<int:prediction_id>")
    @login_required
    def result(prediction_id):
        prediction = db.session.get(Prediction, prediction_id)
        if prediction is None or prediction.user_id != current_user.id:
            abort(404)
        return render_template("result.html", prediction=prediction,
                               profile=get_crop_profile(prediction.crop))

    @app.get("/history")
    @login_required
    def history():
        predictions = db.session.scalars(
            select(Prediction).where(Prediction.user_id == current_user.id)
            .order_by(Prediction.created_at.desc())
        ).all()
        return render_template("history.html", predictions=predictions)

    @app.post("/history/<int:prediction_id>/delete")
    @login_required
    def delete_prediction(prediction_id):
        prediction = db.session.get(Prediction, prediction_id)
        if prediction is None or prediction.user_id != current_user.id:
            abort(404)
        db.session.delete(prediction)
        db.session.commit()
        flash("Prediction removed from your history.", "success")
        return redirect(url_for("history"))

    @app.get("/dashboard")
    @login_required
    def dashboard():
        metrics = app.extensions["model_metrics"]
        importance = []
        path = app.config["FEATURE_IMPORTANCE_PATH"]
        if path.exists():
            importance = pd.read_csv(path).to_dict("records")
        total = db.session.scalar(
            select(db.func.count(Prediction.id)).where(Prediction.user_id == current_user.id)
        )
        return render_template("dashboard.html", metrics=metrics, importance=importance, total=total)

    @app.get("/report/<int:prediction_id>.pdf")
    @login_required
    def report(prediction_id):
        prediction = db.session.get(Prediction, prediction_id)
        if prediction is None or prediction.user_id != current_user.id:
            abort(404)
        profile = get_crop_profile(prediction.crop)
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, title="SoilCrop AI Recommendation")
        styles = getSampleStyleSheet()
        story = [Paragraph("SoilCrop AI Recommendation Report", styles["Title"]), Spacer(1, 12),
                 Paragraph(f"Recommended crop: <b>{prediction.crop}</b>", styles["Heading2"]),
                 Paragraph(f"Model confidence: {prediction.confidence:.2f}%", styles["BodyText"]), Spacer(1, 12)]
        rows = [["Measurement", "Value"], ["Nitrogen", prediction.nitrogen], ["Phosphorus", prediction.phosphorus],
                ["Potassium", prediction.potassium], ["Temperature", prediction.temperature],
                ["Humidity", prediction.humidity], ["Soil pH", prediction.ph], ["Rainfall", prediction.rainfall]]
        table = Table(rows, colWidths=[220, 140])
        table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f6b45")),
                                   ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                   ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                                   ("PADDING", (0, 0), (-1, -1), 7)]))
        story += [table, Spacer(1, 16), Paragraph(profile["description"], styles["BodyText"]),
                  Paragraph(f"Suitable conditions: {profile['soil']}", styles["BodyText"]),
                  Paragraph(f"Guidance: {profile['advice']}", styles["BodyText"]), Spacer(1, 16),
                  Paragraph("Important: This academic model is decision support, not a substitute for field testing or professional agronomic advice.", styles["Italic"])]
        doc.build(story)
        buffer.seek(0)
        return send_file(buffer, mimetype="application/pdf", as_attachment=True,
                         download_name=f"soilcrop-{prediction.id}.pdf")

    @app.errorhandler(404)
    def not_found(_error):
        return render_template("errors/404.html"), 404

    return app


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
