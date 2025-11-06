# app/db/connection.py
import os, pymongo, certifi
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

USER = os.getenv("mongoUsername")
PASS = os.getenv("mongoPassword")
uri = f"mongodb+srv://{USER}:{PASS}@cluster0.lorq9yu.mongodb.net/?retryWrites=true&w=majority"

_client = None
def connection():
    client = pymongo.MongoClient(uri, tls=True, tlsCAFile=certifi.where())
    return client["MuteGuy"]

