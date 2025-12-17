from sqlalchemy import create_engine

def get_engine():
    engine = create_engine(
        "mysql+mysqlconnector://root:Ss%24%244930%23%23@localhost:3306/analytics_db"
    )
    return engine
