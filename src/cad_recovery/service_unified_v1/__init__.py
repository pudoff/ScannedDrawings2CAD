"""V36 shares one database and artifact storage with the editor and trainer."""
from .queue import Queue


class MigrationQueue(Queue):
    """Only startup DDL receives a longer, still bounded statement deadline.

    The ordinary runtime Queue and its two-second publication limit are not
    changed. No failed statement or uncertain COMMIT is replayed here.
    """

    def connect(self):
        connection = super().connect()
        try:
            connection.execute("SET statement_timeout = '60s'")
            connection.execute("SET idle_in_transaction_session_timeout = '120s'")
            connection.commit()
        except BaseException:
            connection.close()
            raise
        return connection


def initialize(settings):
    from cad_recovery.cad_editor_service_geometry_v1 import install
    install()
    from cad_recovery.web_v1.reviews import Reviews
    from cad_recovery.web_correction_store_v2 import CorrectionStore
    from cad_recovery.web_tables_store_v2 import TableStore
    from cad_recovery.cad_editor_store_v1 import EditorStore
    queue = MigrationQueue(settings)
    queue.initialize()
    queue.bind_storage()
    Reviews(settings).initialize()
    CorrectionStore(queue).initialize()
    TableStore(queue).initialize()
    EditorStore(queue).initialize()
    # Do not let DDL settings escape into HTTP requests, the trainer or workers.
    return Queue(settings)
