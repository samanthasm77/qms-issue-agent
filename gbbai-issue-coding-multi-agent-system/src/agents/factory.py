import yaml
import logging
from typing import Dict

from azure.ai.agents.aio import AgentsClient

from .base import AgentConfig, Tool, InstructionRepository
from .implementation import AzureAiFoundryAgent

logger = logging.getLogger(__name__)

# Since all agents use the same class, we can simplify to just use AzureAiFoundryAgent
# The differentiation comes from the configuration (instructions and tools)

class AgentFactory:
    """Concrete implementation of Agent using Azure AI Foundry."""
    
    def __init__(
        self,
        config_path: str,
        instruction_repo: InstructionRepository,
        ai_client: AgentsClient,
        tools: Dict[str, Tool] = None
    ):
        self._config_path = config_path
        self._instruction_repo = instruction_repo
        self._ai_client = ai_client
        self._tool_registry = tools
        self._raw_configs = self._load_configs()
      
    def _load_configs(self):
        with open(self._config_path, "r", encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        return {c["name"]: c for c in doc["agents"]}

    def create(self, name) -> AzureAiFoundryAgent:
        """Create an Azure AI Foundry agent."""
        if name not in self._raw_configs:
            raise KeyError(f"No agent config named '{name}'")
        cfg_dict = self._raw_configs[name]
        
        # All agents use the same AzureAiFoundryAgent class
        # The differentiation comes from the configuration (instructions and tools)
        
        agent_config= AgentConfig(
            max_tokens=cfg_dict["max_tokens"],
            temperature=cfg_dict["temperature"],
            max_prompt_tokens=cfg_dict["max_prompt_tokens"],
            top_p=cfg_dict["top_p"],
            instruction_key=cfg_dict["instruction_key"],
            tools=cfg_dict.get("tools", [])
        )

        instruction_text = self._instruction_repo.load(agent_config.instruction_key)
        tools = {t: self._tool_registry[t] for t in agent_config.tools if t in self._tool_registry}
        
        return AzureAiFoundryAgent(agent_config, self._ai_client, instruction_text, tools)










