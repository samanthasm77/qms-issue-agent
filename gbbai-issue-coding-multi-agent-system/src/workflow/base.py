from abc import ABC, abstractmethod
from typing import Dict, Any
from agents.base import Agent, Message

class Workflow(ABC):
    """
    Abstract workflow: implement run() method returning artifacts/results.
    """
    @abstractmethod
    def run(self, **kwargs) -> Dict[str, Any]:
        ...

class MultiStepWorkflow(Workflow):
    """
    Provides helper to maintain shared conversation histories per agent.
    """
    def __init__(self):
        self.histories = {}  # agent_name -> list[Message]

    def record(self, agent: Agent, message: Message):
        self.histories.setdefault(agent.config.name, []).append(message)

    def history(self, agent: Agent):
        return self.histories.get(agent.config.name, [])