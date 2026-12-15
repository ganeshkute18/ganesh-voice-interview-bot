from flask import Blueprint
from flask_login import login_required

from extensions import limiter
from routes.common import success
from services.llm_client import provider_status

bp = Blueprint("ai_status", __name__, url_prefix="/api/ai")


@bp.get("/status")
@login_required
@limiter.limit("10 per minute")
def ai_status():
    """Expose provider availability without generating text or sending candidate data."""
    status = provider_status()
    return success(status)
