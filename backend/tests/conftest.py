"""Shared test environment.

Sessions are sent as Secure cookies because the public deployment is HTTPS. The FastAPI test
client speaks plain HTTP, and a cookie jar rightly refuses to store a Secure cookie over HTTP, so
the suite runs with SESSION_COOKIE_SECURE=false. Production behaviour is covered separately by
tests that construct a Config with the flag explicitly enabled.
"""
import os


def pytest_configure():
    os.environ.setdefault('SESSION_COOKIE_SECURE', 'false')
