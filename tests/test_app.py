import pytest

from app import create_app, db


@pytest.fixture()
def client(tmp_path):
    app = create_app({
        "TESTING": True,
        "WTF_CSRF_ENABLED": False,
        "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path / 'test.db'}",
    })
    with app.app_context():
        db.create_all()
    return app.test_client()


def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"SoilCrop AI" in response.data


def test_protected_page_redirects(client):
    response = client.get("/predict")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_register_and_logout(client):
    response = client.post("/register", data={
        "name": "Test User",
        "email": "test@example.com",
        "password": "securepass123",
        "confirm_password": "securepass123",
    }, follow_redirects=True)
    assert response.status_code == 200
    assert b"Analyse conditions" in response.data

    response = client.post("/logout", follow_redirects=True)
    assert response.status_code == 200
    assert b"Turn soil conditions" in response.data

