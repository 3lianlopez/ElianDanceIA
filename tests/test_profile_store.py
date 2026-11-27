import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import profile_store


class ProfileStoreTests(unittest.TestCase):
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
        profile_store.save_google_user(
            "google-user-a",
            "a@example.com",
            "User A",
            None,
        )
        profile_store.save_google_user(
            "google-user-b",
            "b@example.com",
            "User B",
            None,
        )

    def tearDown(self):
        self.path_patch.stop()
        self.temporary_directory.cleanup()

    def test_profiles_are_isolated_by_google_account(self):
        profile_store.ensure_default_profile("google-user-a")
        profile_store.ensure_default_profile("google-user-b")
        created = profile_store.create_profile(
            "google-user-a",
            "Cortes suaves",
            "",
            profile_store.DEFAULT_PROFILE_SETTINGS,
        )

        user_a_profiles = profile_store.list_profiles("google-user-a")
        user_b_profiles = profile_store.list_profiles("google-user-b")

        self.assertEqual(len(user_a_profiles["profiles"]), 2)
        self.assertEqual(len(user_b_profiles["profiles"]), 1)
        self.assertNotEqual(
            created["id"],
            user_b_profiles["profiles"][0]["id"],
        )

    def test_cannot_delete_the_only_profile(self):
        profile_store.ensure_default_profile("google-user-a")
        profile = profile_store.get_active_profile("google-user-a")

        with self.assertRaises(profile_store.LastProfileError):
            profile_store.delete_profile("google-user-a", profile["id"])


if __name__ == "__main__":
    unittest.main()
