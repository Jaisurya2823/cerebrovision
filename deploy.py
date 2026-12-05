import base64
import logging
import os

from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from redis import Redis
from redis.exceptions import RedisError
from waitress import serve
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

from inference import InvalidImageError, ModelUnavailableError, check_model_ready, predict_image


MAX_UPLOAD_BYTES = 8 * 1024 * 1024

app = Flask(__name__, template_folder="template")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 64 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = os.environ.get("APP_ENV", "").lower() != "production"
trusted_proxy_hops = max(0, int(os.environ.get("TRUSTED_PROXY_HOPS", "0")))
if trusted_proxy_hops:
    app.wsgi_app = ProxyFix(
        app.wsgi_app,
        x_for=trusted_proxy_hops,
        x_proto=trusted_proxy_hops,
    )
rate_limit_storage = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
if os.environ.get("APP_ENV", "").lower() == "production" and not rate_limit_storage.startswith(
    ("redis://", "rediss://")
):
    raise RuntimeError("Set RATELIMIT_STORAGE_URI to a Redis URL in production.")

limiter = Limiter(
    get_remote_address,
    app=app,
    storage_uri=rate_limit_storage,
    default_limits=[],
)


def render_home(error_message=None, status=200):
    return render_template("index.html", error_message=error_message), status


def check_rate_limit_store():
    if rate_limit_storage == "memory://":
        return
    client = Redis.from_url(rate_limit_storage)
    try:
        client.ping()
    finally:
        client.close()


@app.get("/healthz")
def health():
    return jsonify({"status": "ok"})


@app.get("/readyz")
def ready():
    try:
        check_model_ready()
        check_rate_limit_store()
    except (ModelUnavailableError, RedisError):
        app.logger.exception("Web app dependencies are not ready.")
        return jsonify({"status": "not_ready"}), 503
    return jsonify({"status": "ready"})


@app.get("/")
def index():
    return render_home()


@app.post("/")
@limiter.limit("5 per minute")
def submit_image():
    uploaded_file = request.files.get("bt_image")
    if uploaded_file is None or not uploaded_file.filename:
        return render_home("Choose a PNG or JPEG brain MRI image.", 400)

    image_bytes = uploaded_file.stream.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        return render_home("The image must be 8 MB or smaller.", 413)

    try:
        prediction = predict_image(image_bytes)
    except InvalidImageError as exc:
        return render_home(str(exc), 400)
    except ModelUnavailableError:
        app.logger.exception("Prediction unavailable because the classifier failed.")
        return render_home("The classifier is temporarily unavailable. Please try again later.", 503)

    image_data = base64.b64encode(image_bytes).decode("ascii")
    return render_template(
        "pred.html",
        pred=prediction.label,
        image_data=image_data,
        mime_type=prediction.mime_type,
    )


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(_error):
    return render_home("The image must be 8 MB or smaller.", 413)


@app.errorhandler(429)
def handle_rate_limit(_error):
    return render_home("Too many uploads. Please wait a minute before trying again.", 429)


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.jsdelivr.net; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "script-src 'self' https://cdn.jsdelivr.net; "
        "connect-src 'self' https://cdn.jsdelivr.net; "
        "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'",
    )
    return response


if __name__ == "__main__":
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "3000"))
    check_model_ready()
    check_rate_limit_store()
    serve(app, host=host, port=port, threads=max(1, int(os.environ.get("WAITRESS_THREADS", "4"))))
