import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import litellm
from pydantic import BaseModel

from minisweagent.exceptions import FormatError
from minisweagent.models import GLOBAL_MODEL_STATS
from minisweagent.models.utils.actions_toolcall import (
    BASH_TOOL,
    build_bash_tool_call,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from minisweagent.models.utils.anthropic_utils import _reorder_anthropic_thinking_blocks
from minisweagent.models.utils.cache_control import set_cache_control
from minisweagent.models.utils.openai_multimodal import expand_multimodal_content
from minisweagent.models.utils.retry import retry

logger = logging.getLogger("litellm_model")


class LitellmModelConfig(BaseModel):
    model_name: str
    """Model name. Highly recommended to include the provider in the model name, e.g., `anthropic/claude-sonnet-4-5-20250929`."""
    model_kwargs: dict[str, Any] = {}
    """Additional arguments passed to the API."""
    litellm_model_registry: Path | str | None = os.getenv("LITELLM_MODEL_REGISTRY_PATH")
    """Model registry for cost tracking and model metadata. See the local model guide (https://mini-swe-agent.com/latest/models/local_models/) for more details."""
    set_cache_control: Literal["default_end"] | None = None
    """Set explicit cache control markers, for example for Anthropic models"""
    cost_tracking: Literal["default", "ignore_errors"] = os.getenv("MSWEA_COST_TRACKING", "default")
    """Cost tracking mode for this model. Can be "default" or "ignore_errors" (ignore errors/missing cost info)"""
    format_error_template: str = "{{ error }}"
    """Template used when the LM's output is not in the expected format."""
    observation_template: str = (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>"
    )
    """Template used to render the observation after executing an action."""
    multimodal_regex: str = ""
    """Regex to extract multimodal content. Empty string disables multimodal processing."""


class LitellmModel:
    abort_exceptions: list[type[Exception]] = [
        litellm.exceptions.BadRequestError,
        litellm.exceptions.UnsupportedParamsError,
        litellm.exceptions.NotFoundError,
        litellm.exceptions.PermissionDeniedError,
        litellm.exceptions.ContextWindowExceededError,
        litellm.exceptions.AuthenticationError,
        KeyboardInterrupt,
    ]

    def __init__(self, *, config_class: Callable = LitellmModelConfig, **kwargs):
        self.config = config_class(**kwargs)
        if self.config.litellm_model_registry and Path(self.config.litellm_model_registry).is_file():
            litellm.utils.register_model(json.loads(Path(self.config.litellm_model_registry).read_text()))

    def _query(self, messages: list[dict[str, str]], **kwargs):
        try:
            return litellm.completion(
                model=self.config.model_name,
                messages=messages,
                tools=[BASH_TOOL],
                **(self.config.model_kwargs | kwargs),
            )
        except litellm.exceptions.AuthenticationError as e:
            e.message += " You can permanently set your API key with `mini-extra config set KEY VALUE`."
            raise e

    def _prepare_messages_for_api(self, messages: list[dict]) -> list[dict]:
        prepared = [{k: v for k, v in msg.items() if k != "extra"} for msg in messages]
        prepared = _reorder_anthropic_thinking_blocks(prepared)
        return set_cache_control(prepared, mode=self.config.set_cache_control)

    def query(self, messages: list[dict[str, str]], **kwargs) -> dict:
        request_kwargs = self._build_request_kwargs(messages, kwargs)
        prepared_messages = self._prepare_messages_for_api(messages)
        for attempt in retry(logger=logger, abort_exceptions=self.abort_exceptions):
            with attempt:
                response = self._query(prepared_messages, **request_kwargs)
        cost_output = self._calculate_cost(response)
        GLOBAL_MODEL_STATS.add(cost_output["cost"])
        message = response.choices[0].message.model_dump()
        try:
            actions = self._parse_actions(response)
        except FormatError as e:
            raise FormatError(*self._build_parse_error_retry_messages(message, e))
        message["extra"] = {
            "actions": actions,
            "response": response.model_dump(),
            **cost_output,
            "timestamp": time.time(),
        }
        return message

    def _calculate_cost(self, response) -> dict[str, float]:
        try:
            cost = litellm.cost_calculator.completion_cost(response, model=self.config.model_name)
            if cost <= 0.0:
                raise ValueError(f"Cost must be > 0.0, got {cost}")
        except Exception as e:
            cost = 0.0
            if self.config.cost_tracking != "ignore_errors":
                msg = (
                    f"Error calculating cost for model {self.config.model_name}: {e}, perhaps it's not registered? "
                    "You can ignore this issue from your config file with cost_tracking: 'ignore_errors' or "
                    "globally with export MSWEA_COST_TRACKING='ignore_errors'. "
                    "Alternatively check the 'Cost tracking' section in the documentation at "
                    "https://klieret.short.gy/mini-local-models. "
                    " Still stuck? Please open a github issue at https://github.com/SWE-agent/mini-swe-agent/issues/new/choose!"
                )
                logger.critical(msg)
                raise RuntimeError(msg) from e
        return {"cost": cost}

    def _parse_actions(self, response) -> list[dict]:
        """Parse tool calls from the response. Raises FormatError if unknown tool."""
        tool_calls = response.choices[0].message.tool_calls or []
        return parse_toolcall_actions(tool_calls, format_error_template=self.config.format_error_template)

    def format_message(self, **kwargs) -> dict:
        return expand_multimodal_content(kwargs, pattern=self.config.multimodal_regex)

    def format_observation_messages(
        self, message: dict, outputs: list[dict], template_vars: dict | None = None
    ) -> list[dict]:
        """Format execution outputs into tool result messages."""
        actions = message.get("extra", {}).get("actions", [])
        return format_toolcall_observation_messages(
            actions=actions,
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
            multimodal_regex=self.config.multimodal_regex,
        )

    def format_action_message(self, command: str, *, thought: str = "") -> dict:
        """Build an assistant message with a native ``bash`` tool call; ``thought`` becomes its content."""
        tool_call, action = build_bash_tool_call(command)
        return self.format_message(
            role="assistant",
            content=thought.strip(),
            tool_calls=[tool_call],
            extra={"actions": [action]},
        )

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return self.config.model_dump()

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "model": self.config.model_dump(mode="json"),
                    "model_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
            }
        }

    def _build_request_kwargs(self, messages: list[dict], kwargs: dict[str, Any]) -> dict[str, Any]:
        request_kwargs = dict(self.config.model_kwargs | kwargs)
        if self._should_require_tool_choice(messages):
            request_kwargs.setdefault("tool_choice", "required")
        return request_kwargs

    def _should_require_tool_choice(self, messages: list[dict]) -> bool:
        if not messages:
            return False
        extra = messages[-1].get("extra", {})
        return isinstance(extra, dict) and (
            extra.get("force_tool_choice") == "required" or extra.get("interrupt_type") == "FormatError"
        )

    def _build_parse_error_retry_messages(self, message: dict, error: FormatError) -> list[dict]:
        feedback = self._extract_format_error_feedback(error)
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            retry_messages = [self._mark_tool_choice_retry(self._sanitize_message_for_retry(message))]
            for tool_call in tool_calls:
                tool_call_id = tool_call.get("id") if isinstance(tool_call, dict) else getattr(tool_call, "id", None)
                if not tool_call_id:
                    continue
                retry_messages.append(
                    self._mark_tool_choice_retry(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "content": (
                                "The previous tool call was invalid.\n"
                                f"{feedback}\n"
                                "Return a corrected tool call."
                            ),
                        }
                    )
                )
            return self._ensure_retry_messages_end_with_prompt(retry_messages, feedback)
        retry_messages = [self._mark_tool_choice_retry(message), *[self._mark_tool_choice_retry(dict(msg)) for msg in error.messages]]
        return self._ensure_retry_messages_end_with_prompt(retry_messages, feedback)

    def _mark_tool_choice_retry(self, message: dict) -> dict:
        marked_message = dict(message)
        extra = dict(marked_message.get("extra", {}))
        extra["force_tool_choice"] = "required"
        marked_message["extra"] = extra
        return marked_message

    def _sanitize_message_for_retry(self, message: dict) -> dict:
        sanitized_message = dict(message)
        tool_calls = sanitized_message.get("tool_calls") or []
        if not tool_calls:
            return sanitized_message

        sanitized_message["tool_calls"] = [self._sanitize_tool_call_for_retry(tool_call) for tool_call in tool_calls]
        return sanitized_message

    def _sanitize_tool_call_for_retry(self, tool_call: dict) -> dict:
        sanitized_tool_call = dict(tool_call) if isinstance(tool_call, dict) else {}
        function_payload = sanitized_tool_call.get("function")
        if not isinstance(function_payload, dict):
            return sanitized_tool_call

        sanitized_function = dict(function_payload)
        arguments = sanitized_function.get("arguments")
        if isinstance(arguments, str):
            try:
                sanitized_function["arguments"] = json.dumps(json.loads(arguments))
            except Exception:
                sanitized_function["arguments"] = "{}"
        sanitized_tool_call["function"] = sanitized_function
        return sanitized_tool_call

    def _extract_format_error_feedback(self, error: FormatError) -> str:
        if not error.messages:
            return "Tool call formatting failed."
        first_message = error.messages[0]
        if isinstance(first_message, dict):
            content = first_message.get("content", "")
            if isinstance(content, str):
                return content
        return str(error)

    def _ensure_retry_messages_end_with_prompt(self, messages: list[dict], feedback: str) -> list[dict]:
        if messages and messages[-1].get("role") != "assistant":
            return messages
        return [
            *messages,
            self._mark_tool_choice_retry(
                {
                    "role": "user",
                    "content": (
                        "The previous tool call was invalid.\n"
                        f"{feedback}\n"
                        "Return a corrected tool call."
                    ),
                }
            ),
        ]
