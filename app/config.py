import os


GOOGLE_OAUTH_CLIENT_ID = os.environ.get(
    "GOOGLE_OAUTH_CLIENT_ID",
    "98122943401-d4tcep67r5f4t3hrgf43o19aaugh0ai0.apps.googleusercontent.com",
).strip()

GOOGLE_OAUTH_CLIENT_SECRET = (
    os.environ.get("GOOGLE_OAUTH_CLIENT_SECRET", "").strip() or None
)