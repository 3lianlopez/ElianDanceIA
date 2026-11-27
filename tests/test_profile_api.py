import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import HTTPException, Request

from app import profile_store
from app.api.auth import (
    GoogleCodeExchangeRequest,
    GoogleLoginRequest,
    exchange_google_code,
    LocalLoginRequest,
    login_with_local_access_code,
    login_with_google,
)
from app.api.profiles import ProfileRequest, ProfileSettings, create_profile, read_profiles
from app.security import require_user, token_hash


class ProfileApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "profiles.sqlite3"
        self.path_patch = patch.object(
            profile_store,
            "DATABASE_PATH",
            self.database_path,
        )
        self.path_patch.start()
        profile_store.initialize_database()

    def tearDown(self):
        self.path_patch.stop()
        self.temporary_directory.cleanup()

    def test_google_login_creates_a_local_account_and_default_profile(self):
        claims = {
            "sub": "google-user-test",
            "email": "dancer@example.com",
            "email_verified": True,
            "name": "Dancer",
            "nonce": "n" * 32,
        }
        with patch("app.api.auth.verify_oauth2_token", return_value=claims):
            login = login_with_google(
                GoogleLoginRequest(id_token="x" * 120, nonce="n" * 32)
            )

        user = require_user(f"Bearer {login['access_token']}")
        profiles = read_profiles(user)

        self.assertEqual(user.email, "dancer@example.com")
        self.assertEqual(
            profiles["profiles"][0]["name"],
            "Seguimiento de rostro suave",
        )

    def test_google_login_rejects_a_mismatched_nonce(self):
        claims = {
            "sub": "google-user-test",
            "email": "dancer@example.com",
            "email_verified": True,
            "nonce": "a" * 32,
        }
        with patch("app.api.auth.verify_oauth2_token", return_value=claims):
            with self.assertRaises(HTTPException) as error:
                login_with_google(
                    GoogleLoginRequest(id_token="x" * 120, nonce="b" * 32)
                )

        self.assertEqual(error.exception.status_code, 401)

    def test_local_access_code_creates_a_session_only_from_private_network(self):
        http_request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/auth/local",
                "headers": [],
                "client": ("192.168.1.23", 52314),
                "server": ("192.168.1.4", 8000),
                "scheme": "http",
                "query_string": b"",
            }
        )
        with patch.dict(
            "os.environ",
            {"ELIANDANCE_LOCAL_ACCESS_CODE": "local-access-code-123456"},
        ):
            login = login_with_local_access_code(
                LocalLoginRequest(access_code="local-access-code-123456"),
                http_request,
            )

        user = require_user(f"Bearer {login['access_token']}")
        self.assertEqual(user.google_sub, "eliandance-local-workstation")
        self.assertEqual(user.email, "local@eliandance.invalid")

        public_request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/auth/local",
                "headers": [],
                "client": ("8.8.8.8", 52314),
                "server": ("192.168.1.4", 8000),
                "scheme": "http",
                "query_string": b"",
            }
        )
        with patch.dict(
            "os.environ",
            {"ELIANDANCE_LOCAL_ACCESS_CODE": "local-access-code-123456"},
        ):
            with self.assertRaises(HTTPException) as error:
                login_with_local_access_code(
                    LocalLoginRequest(access_code="local-access-code-123456"),
                    public_request,
                )
        self.assertEqual(error.exception.status_code, 403)

    def test_google_code_exchange_uses_server_configured_client_secret(self):
        claims = {
            "sub": "google-user-test",
            "email": "dancer@example.com",
            "email_verified": True,
            "nonce": "n" * 32,
        }
        token_response = Mock(status_code=200)
        token_response.json.return_value = {"id_token": "x" * 120}
        request = GoogleCodeExchangeRequest(
            code="authorization-code",
            code_verifier="v" * 64,
            redirect_uri="http://127.0.0.1:49152",
            nonce="n" * 32,
        )
        with (
            patch("app.api.auth.GOOGLE_OAUTH_CLIENT_SECRET", "server-only-secret"),
            patch("app.api.auth.requests.post", return_value=token_response) as post,
            patch("app.api.auth.verify_oauth2_token", return_value=claims),
        ):
            login = exchange_google_code(request)

        self.assertIn("access_token", login)
        self.assertEqual(
            post.call_args.kwargs["data"]["client_secret"],
            "server-only-secret",
        )

    def test_profile_settings_are_saved_for_the_authenticated_account(self):
        profile_store.save_google_user(
            "google-user-test",
            "dancer@example.com",
            "Dancer",
            None,
        )
        profile_store.ensure_default_profile("google-user-test")
        profile_store.create_session(
            token_hash("session-token"),
            "google-user-test",
            "9999-01-01T00:00:00+00:00",
        )
        user = require_user("Bearer session-token")
        request = ProfileRequest(
            name="Rostro con encuadre libre",
            description="Perfil personalizado",
            settings=ProfileSettings(
                face_tracking=True,
                preserve_full_body=False,
                smoothing_window_seconds=0.6,
                smoothing_sigma_seconds=0.3,
            ),
        )

        created = create_profile(request, user)
        profiles = read_profiles(user)

        self.assertEqual(created["name"], request.name)
        self.assertFalse(created["settings"]["preserve_full_body"])
        self.assertEqual(len(profiles["profiles"]), 2)


if __name__ == "__main__":
    unittest.main()
