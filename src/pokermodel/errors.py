class EvaluationError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        status: int = 422,
        path: str | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.path = path
        self.retryable = retryable

    def response(self, request_id: str | None = None) -> dict:
        return {
            "schemaVersion": "1.0",
            "requestId": request_id,
            "status": "ERROR",
            "error": {
                "code": self.code,
                "path": self.path,
                "message": self.message,
                "retryable": self.retryable,
            },
        }
