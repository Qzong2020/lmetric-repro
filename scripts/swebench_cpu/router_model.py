"""Text-only mini-swe-agent model adapter for the LMetric chat endpoint."""
import json
import os
import time
from pathlib import Path

import requests
from jinja2.sandbox import ImmutableSandboxedEnvironment
from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_text import format_observation_messages, parse_regex_actions
from tokenizers import Tokenizer


class RouterModel:
    def __init__(
        self, *, model_name, endpoint, trace_path, tokenizer_dir=None, max_tokens=2048, timeout=180,
        max_attempts=3, observation_template="{{output.output}}",
        format_error_template="{{error}}", action_regex=r"```mswea_bash_command\s*\n(.*?)\n```",
    ):
        if max_tokens < 1 or timeout <= 0 or not 1 <= max_attempts <= 5:
            raise ValueError("Invalid token, timeout, or attempt budget")
        self.config = {
            "model_name": model_name, "endpoint": endpoint, "max_tokens": max_tokens,
            "timeout": timeout, "max_attempts": max_attempts, "action_regex": action_regex,
            "observation_template": observation_template, "format_error_template": format_error_template,
            "tokenizer_dir": str(tokenizer_dir) if tokenizer_dir else None,
        }
        self.tokenizer = None
        self.chat_template = None
        if tokenizer_dir:
            directory = Path(tokenizer_dir)
            self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
            tokenizer_config = json.loads((directory / "tokenizer_config.json").read_text())
            self.chat_template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
                tokenizer_config["chat_template"])
        self.trace_path = Path(trace_path)
        # Each adapter owns one trajectory. Refuse to write into an existing log.
        self.trace_path.open("x").close()
        self.session = requests.Session()
        self.session.trust_env = False
        self.call = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.session.close()

    def record(self, event, **fields):
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": event, "call": self.call, **fields}, ensure_ascii=False) + "\n")

    def query(self, messages):
        self.call += 1
        history = [{"role": m["role"], "content": m["content"]} for m in messages]
        wire_messages = history
        input_tokens = None
        if self.chat_template is not None:
            prompt = self.chat_template.render(messages=history, add_generation_prompt=True, tools=None)
            # The deployed Router with chat-template-mode=none reads the first message.
            wire_messages = [{"role": "user", "content": prompt}]
            input_tokens = len(self.tokenizer.encode(prompt, add_special_tokens=False).ids)
        payload = {
            "model": self.config["model_name"],
            "messages": wire_messages,
            # This Router rejects zero temperature and uses backend sampling settings.
            "max_tokens": self.config["max_tokens"], "stream": False,
        }
        self.record("request", payload=payload, history=history, input_tokens=input_tokens,
                    parents=[] if self.call == 1 else [self.call - 1])
        token = os.environ.get("LMETRIC_ROUTER_API_KEY")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        for attempt in range(1, self.config["max_attempts"] + 1):
            sent = time.monotonic_ns()
            try:
                response = self.session.post(
                    self.config["endpoint"], json=payload, headers=headers,
                    timeout=self.config["timeout"], allow_redirects=False,
                )
            except requests.RequestException as exc:
                # A read timeout could leave a live backend request. Do not duplicate it.
                retry = isinstance(exc, requests.ConnectTimeout) and attempt < self.config["max_attempts"]
                self.record("attempt", attempt=attempt, sent_ns=sent, end_ns=time.monotonic_ns(),
                            error=type(exc).__name__, retry=retry)
                if not retry:
                    raise
            else:
                retry = response.status_code in (429, 503) and attempt < self.config["max_attempts"]
                self.record("attempt", attempt=attempt, sent_ns=sent, end_ns=time.monotonic_ns(),
                            status=response.status_code, router_request_id=response.headers.get("x-request-id"),
                            retry=retry)
                if not retry:
                    if not 200 <= response.status_code < 300:
                        raise requests.HTTPError(f"Router returned HTTP {response.status_code}", response=response)
                    body = response.json()
                    self.record("response", response=body)
                    break
            time.sleep(0.05 * 2 ** (attempt - 1))
        choice = body["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Router response must contain textual assistant content")
        try:
            actions = parse_regex_actions(
                content, action_regex=self.config["action_regex"],
                format_error_template=self.config["format_error_template"],
                template_kwargs={"finish_reason": choice.get("finish_reason")},
            )
        except FormatError:
            self.record("format_error")
            raise
        self.record("actions", actions=actions)
        return {"role": "assistant", "content": content,
                "extra": {"actions": actions, "cost": 0.0, "response": body}}

    def format_message(self, **kwargs):
        return kwargs

    def format_observation_messages(self, message, outputs, template_vars=None):
        self.record("observations", outputs=outputs, observed_ns=time.monotonic_ns())
        return format_observation_messages(
            outputs, observation_template=self.config["observation_template"], template_vars=template_vars,
        )

    def get_template_vars(self, **kwargs):
        return self.config.copy()

    def serialize(self):
        return {"info": {"config": {"model": self.config, "model_type": "router_model.RouterModel"}}}


class RecordedEnvironment:
    def __init__(self, environment, model):
        self.environment, self.model = environment, model

    def execute(self, action):
        started_ns = time.monotonic_ns()
        try:
            output = self.environment.execute(action)
        except Exception as exc:
            self.model.record("tool", action=action, started_ns=started_ns, end_ns=time.monotonic_ns(),
                              outcome=type(exc).__name__, exit_messages=getattr(exc, "messages", None))
            raise
        self.model.record("tool", action=action, started_ns=started_ns, end_ns=time.monotonic_ns(),
                          outcome="returned", output=output)
        return output

    def get_template_vars(self):
        return self.environment.get_template_vars()

    def serialize(self):
        return self.environment.serialize()
