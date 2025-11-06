from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from app.db.connection import connection
from bson import ObjectId

app = FastAPI(title="The Mute Guy")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # for dev; restrict in prod if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Class for signup
class User(BaseModel):
    firstname: str
    lastname: str
    phoneno: str
    email: str
    password: str

# Class for signin
class Login(BaseModel):
    email: str
    password: str

@app.get("/")
def home():
    return {"message": "CORS enabled!"}

# Helper to serialize MongoDB _id
def serialize_doc(doc):
    doc["_id"] = str(doc["_id"])
    return doc

@app.post("/user")
def create_user(user: User):
    db = connection()
    collection = db["Users"]
    result = collection.insert_one(user.dict())
    return {"id": str(result.inserted_id), "message": "User added successfully!"}

@app.post("/login")
def login_user(login: Login):
    db = connection()
    collection = db["Users"]
    user = collection.find_one({"email": login.email})

    if not user:
        return {"message": "Email id not found"}

    user_id = str(user["_id"])
    if user.get("password") != login.password:
        return {"message": "Your password is incorrect"}

    return {"message": "Login successful", "user_id": user_id}
