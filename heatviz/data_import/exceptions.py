
class DataImportError(Exception):
    """Base exception for ClusterChirp data-import failures."""

    def __init__(self, message, code="DATA_IMPORT_ERROR", details=None):
        super().__init__(message)

        self.message = message
        self.code = code
        self.details = details or {}

    def to_dict(self):
        return {
            "error": self.message,
            "error_code": self.code,
            "details": self.details
        }
