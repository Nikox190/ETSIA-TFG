from __future__ import annotations

# Wrapper historico para acceder a la CLI administrativa de tablas.
# Se mantiene por compatibilidad con comandos antiguos.

from database.mysql_admin import main


if __name__ == "__main__":
    main()
