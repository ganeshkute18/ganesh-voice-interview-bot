import re

from flask import Blueprint, request, session
from flask_login import current_user, login_user, logout_user, login_required
from flask_wtf.csrf import generate_csrf
from sqlalchemy import func

from extensions import db, limiter
from models import User
from routes.common import error, success

bp = Blueprint("auth", __name__, url_prefix="/api/auth")


@bp.get("/csrf")
def csrf_token():
    return success({"csrf_token": generate_csrf()})


@bp.post("/register")
@limiter.limit("5 per hour")
def register():
    data = request.get_json(silent=True) or {}
    name, email, password = data.get("name"), data.get("email"), data.get("password")
    if not all(isinstance(v, str) and v.strip() for v in (name, email, password)):
        return error("name, email, and password are required.", 400)
    email = email.strip().lower()
    if len(name.strip()) > 120 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        return error("Provide a valid name and email address.", 400)
    if len(password) < 12 or len(password) > 256:
        return error("Password must be between 12 and 256 characters.", 400)
    if User.query.filter(func.lower(User.email) == email).first():
        return error("An account with this email already exists.", 409)
    user = User(name=name.strip(), email=email, role="recruiter")
    user.set_password(password)
    db.session.add(user)
    db.session.commit()
    login_user(user, remember=False, fresh=True)
    session.permanent = True
    return success({"id": user.id, "name": user.name, "email": user.email, "role": user.role}, 201)


@bp.post("/login")
@limiter.limit("10 per minute")
def login():
    data = request.get_json(silent=True) or {}
    email, password = data.get("email"), data.get("password")
    if not isinstance(email, str) or not isinstance(password, str):
        return error("email and password are required.", 400)
    user = User.query.filter(func.lower(User.email) == email.strip().lower()).first()
    if user is None or user.role != "recruiter" or not user.check_password(password):
        return error("Invalid email or password.", 401)
    login_user(user, remember=False, fresh=True)
    session.permanent = True
    return success({"id": user.id, "name": user.name, "email": user.email, "role": user.role})


@bp.post("/logout")
@login_required
def logout():
    logout_user()
    session.clear()
    return success({"message": "Logged out."})


@bp.get("/me")
@login_required
def me():
    return success({"id": current_user.id, "name": current_user.name,
                    "email": current_user.email, "role": current_user.role})
