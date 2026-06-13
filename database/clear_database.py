from __future__ import annotations

# Comando auxiliar para vaciar la base tabular MySQL desde consola.
# Delega en database.mysql_admin para mantener una sola implementacion.

from database.mysql_admin import clear_database


def main() -> None:
    clear_database()


if __name__ == "__main__":
    main()
