from database.connection import load_tabular_db_config
from project_paths import PROJECT_ROOT

# Compatibilidad minima para obtener la URL de conexion tabular.
# La configuracion real se carga desde variables MYSQL_*.

def get_database_url() -> str:
    return load_tabular_db_config().url


DATABASE_URL = "mysql+pymysql://<configured-via-env>"
