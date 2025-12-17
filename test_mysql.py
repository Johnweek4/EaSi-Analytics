import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database.mysql_db import get_engine

engine = get_engine()
conn = engine.connect()
print("✅ MySQL connected successfully")
conn.close()
