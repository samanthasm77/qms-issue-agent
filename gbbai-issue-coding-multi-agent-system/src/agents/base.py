from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from azure.ai.agents.aio import AgentsClient

class Tool(Protocol):
    """Protocol defining the interface for agent tools."""
    name: str
    description: str
    


@dataclass
class Message:
    """Represents a message in the conversation history."""
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentConfig:
    """Configuration for an agent instance."""
    name: str
    model: str
    instruction_key: str
    max_tokens: int = 2048
    temperature: float = 0.2
    tools: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


class Agent(ABC):
    """Abstract base class defining the core agent contract."""
    
    def __init__(self, config: AgentConfig, ai_client: AgentsClient,
                 instruction_text: str, tools: Dict[str, Tool]):
        self.config = config
        self.ai_client = ai_client
        self.instruction_text = instruction_text
        self.tools = tools


class InstructionRepository:
    """
    Loads static instruction files (Markdown / txt) by key.
    Supports environment-specific overrides via naming convention:
      <key>.system.md
      <key>.<env>.system.md  (e.g., researcher.prod.system.md)
    """
    def __init__(self, base_path: str, environment: str = None, cache: bool = True):
        self.base_path = base_path
        self.environment = environment
        self.cache_enabled = cache
        self._cache: Dict[str, str] = {}

    def load(self, key: str) -> str:
        if self.cache_enabled and key in self._cache:
            return self._cache[key]

        candidates = []
        if self.environment:
            candidates.append(f"{key}.{self.environment}.system.md")
        candidates.append(f"{key}.system.md")
        for filename in candidates:
            full = os.path.join(self.base_path, filename)
            if os.path.exists(full):
                with open(full, "r", encoding="utf-8") as f:
                    text = f.read()
                if self.cache_enabled:
                    self._cache[key] = text
                return text
        raise FileNotFoundError(f"No instruction file found for key '{key}' in {self.base_path}")