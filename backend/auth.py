import sqlite3
import hashlib
from datetime import datetime, timedelta
from typing import Optional
from fastapi import APIRouter, HTTPException, Depends, status
from pydantic import BaseModel
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from jose import JWTError, jwt
import os

# Configuration
SECRET_KEY = "your-secret-key-keep-it-secret"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 3000 # Long session for demo

# Database Setup
DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'users.db')

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            roll_no TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            name TEXT NOT NULL,
            dob TEXT,
            year_joining TEXT,
            branch TEXT,
            dept TEXT,
            year TEXT
        )
    ''')
    conn.commit()
    conn.close()

# Initialize DB on import
print("Initializing DB...")
try:
    init_db()
    print("DB Initialized.")
except Exception as e:
    print(f"DB Init failed: {e}")

router = APIRouter()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

# Models
class UserRegister(BaseModel):
    name: str
    dob: str
    year_joining: str
    branch: str
    dept: Optional[str] = None
    roll_no: str
    password: str
    current_year: str # e.g. "1st Year", "2024"

class UserLogin(BaseModel):
    roll_no: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str
    user_name: str
    roll_no: str

# Helpers
def hash_password(password: str):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(plain_password, hashed_password):
    return hash_password(plain_password) == hashed_password

def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        roll_no: str = payload.get("sub")
        if roll_no is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    
    conn = get_db_connection()
    user = conn.execute('SELECT * FROM users WHERE roll_no = ?', (roll_no,)).fetchone()
    conn.close()
    
    if user is None:
        raise credentials_exception
    return user

# Endpoints
@router.post("/register", response_model=Token)
def register(user: UserRegister):
    conn = get_db_connection()
    try:
        # Check if exists
        existing = conn.execute('SELECT roll_no FROM users WHERE roll_no = ?', (user.roll_no,)).fetchone()
        if existing:
            raise HTTPException(status_code=400, detail="Roll Number already registered")
        
        pwd_hash = hash_password(user.password)
        conn.execute(
            'INSERT INTO users (roll_no, password_hash, name, dob, year_joining, branch, dept, year) VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (user.roll_no, pwd_hash, user.name, user.dob, user.year_joining, user.branch, user.dept, user.current_year)
        )
        conn.commit()
        
        access_token = create_access_token(data={"sub": user.roll_no})
        return {"access_token": access_token, "token_type": "bearer", "user_name": user.name, "roll_no": user.roll_no}
        
    finally:
        conn.close()

@router.post("/login", response_model=Token)
def login(user: UserLogin):
    conn = get_db_connection()
    try:
        record = conn.execute('SELECT * FROM users WHERE roll_no = ?', (user.roll_no,)).fetchone()
        if not record or not verify_password(user.password, record['password_hash']):
            raise HTTPException(status_code=401, detail="Invalid credentials")
        
        access_token = create_access_token(data={"sub": user.roll_no})
        return {"access_token": access_token, "token_type": "bearer", "user_name": record['name'], "roll_no": record['roll_no']}
    finally:
        conn.close()

@router.get("/me")
def read_users_me(current_user = Depends(get_current_user)):
    return {
        "roll_no": current_user['roll_no'],
        "name": current_user['name'],
        "branch": current_user['branch'],
        "dept": current_user['dept']
    }
