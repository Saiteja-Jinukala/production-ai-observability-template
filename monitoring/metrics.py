import time
from typing import Dict, Any, List
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

class ObservabilityMetricsHandler(BaseCallbackHandler):
    """
    Custom LangChain callback handler to monitor request latency and token usage.
    This demonstrates how to capture telemetry at the application layer before
    sending it to dashboards or log aggregators.
    """
    def __init__(self):
        super().__init__()
        self.start_time = None
        self.end_time = None
        self.latency = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def on_llm_start(
        self, serialized: Dict[str, Any], prompts: List[str], **kwargs: Any
    ) -> None:
        self.start_time = time.time()
        print(f"\n[Telemetry] Starting LLM execution. Model: {serialized.get('name', 'Unknown')}")

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        self.end_time = time.time()
        self.latency = self.end_time - self.start_time
        
        # Try to extract token usage from different metadata structures
        if response.llm_output and "token_usage" in response.llm_output:
            usage = response.llm_output["token_usage"]
            if isinstance(usage, dict):
                self.prompt_tokens = usage.get("prompt_tokens", 0)
                self.completion_tokens = usage.get("completion_tokens", 0)
                self.total_tokens = usage.get("total_tokens", 0)
        
        for generation_list in response.generations:
            for gen in generation_list:
                info = gen.generation_info or {}
                if "token_usage" in info:
                    usage = info["token_usage"]
                    self.prompt_tokens = usage.get("prompt_tokens", 0)
                    self.completion_tokens = usage.get("completion_tokens", 0)
                    self.total_tokens = usage.get("total_tokens", 0)
                elif "usage_metadata" in info:
                    usage = info["usage_metadata"]
                    self.prompt_tokens = usage.get("input_tokens", 0) or usage.get("prompt_tokens", 0)
                    self.completion_tokens = usage.get("output_tokens", 0) or usage.get("completion_tokens", 0)
                    self.total_tokens = usage.get("total_tokens", 0)
        
        print(f"[Telemetry] LLM call finished in {self.latency:.4f} seconds.")
        print(f"[Telemetry] Token Usage -> Prompt: {self.prompt_tokens} | Completion: {self.completion_tokens} | Total: {self.total_tokens}")

    def get_metrics(self) -> Dict[str, Any]:
        """Returns collected telemetry metrics."""
        return {
            "latency_seconds": round(self.latency, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens
        }
