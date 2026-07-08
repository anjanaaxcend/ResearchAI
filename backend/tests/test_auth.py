import pytest
import time
from auth import create_jwt_token, decode_jwt_token, get_current_user
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

def test_jwt_create_and_decode():
    payload = {"sub": "test_user_alice", "role": "admin"}
    token = create_jwt_token(payload, expires_in=10)
    
    decoded = decode_jwt_token(token)
    assert decoded is not None
    assert decoded["sub"] == "test_user_alice"
    assert decoded["role"] == "admin"
    assert "exp" in decoded

def test_jwt_expired():
    payload = {"sub": "expired_user"}
    # Token that expired 5 seconds ago
    token = create_jwt_token(payload, expires_in=-5)
    
    decoded = decode_jwt_token(token)
    assert decoded is None

def test_jwt_invalid_signature():
    payload = {"sub": "user"}
    token = create_jwt_token(payload)
    
    # Tamper with the token signature
    parts = token.split(".")
    tampered_token = f"{parts[0]}.{parts[1]}.invalid_sig"
    
    decoded = decode_jwt_token(tampered_token)
    assert decoded is None

def test_get_current_user_valid():
    token = create_jwt_token({"sub": "valid_user"})
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)
    
    user = get_current_user(credentials)
    assert user == "valid_user"

def test_get_current_user_invalid():
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials="invalid_jwt_token")
    with pytest.raises(HTTPException) as excinfo:
        get_current_user(credentials)
    assert excinfo.value.status_code == 401
