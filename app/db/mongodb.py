from app.db.connection import connection

try:
    db = connection()
    collection = db['Users']
    collection.insert_one({'Name':'Aakash', 'age' : 19})
except Exception as e:
    print("❌ Connection failed:")
    print(repr(e))
    raise
