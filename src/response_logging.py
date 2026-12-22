"""Log the serialized JSON body that is sent to the API client."""

import logging

from src.logger import is_health_path, logger


class JSONResponseLoggingMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        is_health = is_health_path(scope["path"])
        level = logging.INFO
        is_json = False
        body_parts = []

        async def log_response(message):
            nonlocal is_json, level
            if message["type"] == "http.response.start":
                headers = dict(message.get("headers", []))
                content_type = headers.get(b"content-type", b"").split(b";", 1)[0].lower()
                is_json = content_type == b"application/json" or content_type.endswith(b"+json")
                if is_health:
                    # Successful probes are noise; failed probes must stay visible.
                    if message["status"] < 400:
                        is_json = False
                    else:
                        level = logging.WARNING
            elif message["type"] == "http.response.body" and is_json:
                body_parts.append(message.get("body", b""))
                if not message.get("more_body", False):
                    logger.log(
                        level,
                        "%s", b"".join(body_parts).decode("utf-8"),
                        extra={"id": scope.get("state", {}).get("log_request_id", "")},
                    )
            await send(message)

        await self.app(scope, receive, log_response)
