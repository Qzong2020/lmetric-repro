"""Uniform Weka HTTP transport: fresh completion connections, no POST retries."""
import json
import os
import time

class CloseCompletionConnections:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] != '/v1/completions':
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        rid = headers.get(b'x-request-id', b'').decode()
        def emit(phase, **kw):
            print('VALIDATION_HTTP ' + json.dumps(dict(
                phase=phase, external_id=rid, pid=os.getpid(),
                monotonic_ns=time.monotonic_ns(), peer=scope.get('client'), **kw)), flush=True)
        emit('accepted')
        async def observed_send(message):
            if message['type'] == 'http.response.start':
                message = dict(message)
                message['headers'] = [(k, v) for k, v in message.get('headers', [])
                                      if k.lower() != b'connection'] + [(b'connection', b'close')]
                emit('response', status=message['status'], connection='close')
            await send(message)
        try:
            await self.app(scope, receive, observed_send)
            emit('completed')
        except BaseException as exc:
            emit('exception', error=repr(exc))
            raise
