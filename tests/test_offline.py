import unittest
from services.analytics_service.phishing_detector import inspect_message


class TestEmail(unittest.TestCase):
    def test_plain(self):
        result = inspect_message(b'From: a@example.org\n\nMeeting at noon')
        self.assertFalse(result['review'])

    def test_html(self):
        result = inspect_message(b'From: a@example.org\nReply-To: b@example.net\nContent-Type: text/html\n\n<a href="https://192.0.2.1">https://example.org</a>')
        self.assertTrue(result['review'])
        self.assertEqual(len(result['indicators']), 3)
        self.assertNotIn('example.org', str(result))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            inspect_message(b'')
