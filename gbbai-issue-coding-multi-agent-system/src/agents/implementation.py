import logging
from typing import Any, Dict, List, Optional

from azure.ai.agents.aio import AgentsClient
from azure.ai.agents.models import (
    Agent as AzureAgent,
    AgentThread,
    AsyncFunctionTool,
    AsyncToolSet,
    AsyncAgentEventHandler,
    MessageDeltaChunk,
    ThreadMessage,
    ThreadRun,
    RunStep
)

from .base import Agent, AgentConfig, Message, Tool

logger = logging.getLogger(__name__)


class StreamEventHandler(AsyncAgentEventHandler[str]):
    """Event handler for streaming responses from Azure AI Foundry agents."""

    async def on_message_delta(self, delta: "MessageDeltaChunk") -> Optional[str]:
        return f"Text delta received: {delta.text}"

    async def on_thread_message(self, message: "ThreadMessage") -> Optional[str]:
        return f"ThreadMessage created. ID: {message.id}, Status: {message.status}"

    async def on_thread_run(self, run: "ThreadRun") -> Optional[str]:
        return f"ThreadRun status: {run.status}"

    async def on_run_step(self, step: "RunStep") -> Optional[str]:
        return f"RunStep type: {step.type}, Status: {step.status}"

    async def on_error(self, data: str) -> Optional[str]:
        return f"An error occurred. Data: {data}"

    async def on_done(self) -> Optional[str]:
        return "Stream completed."

    async def on_unhandled_event(self, event_type: str, event_data: Any) -> Optional[str]:
        return f"Unhandled Event Type: {event_type}, Data: {event_data}"


class AzureAiFoundryAgent(Agent):
    """Concrete implementation of Agent using Azure AI Foundry."""
    
    def __init__(
        self,
        config: AgentConfig,
        ai_client: AgentsClient,
        instruction_text: str,
        tools: Dict[str, Tool]
    ):
        super().__init__(config, ai_client, instruction_text, tools)
        self._azure_agent: Optional[AzureAgent] = None
        self._initialized = False

    @property
    def azure_agent(self) -> Optional[AzureAgent]:
        """Get the underlying Azure agent."""
        return self._azure_agent

    @property
    def is_initialized(self) -> bool:
        """Check if the agent is initialized."""
        return self._initialized

    async def initialize(self) -> bool:
        """Initialize the Azure AI Foundry agent."""
        try:
            # Create toolset if tools are configured
            toolset = None
            if self.config.tools and self.tools:
                async_tools = []
                for tool_name in self.config.tools:
                    if tool_name in self.tools:
                        tool = self.tools[tool_name]
                        async_tool = AsyncFunctionTool(
                            name=tool.name,
                            description=tool.description,
                            function=tool.invoke
                        )
                        async_tools.append(async_tool)
                
                if async_tools:
                    toolset = AsyncToolSet(async_tools)

            # Create the Azure agent using agents_client.create_agent
            logger.info(f"Creating Azure agent: {self.config.name}")
            self._azure_agent = await self.ai_client.create_agent(
                model=self.config.model,
                name=self.config.name,
                instructions=self.instruction_text,
                toolset=toolset,
                temperature=self.config.temperature,
            )
            
            # Enable auto function calls if configured and toolset exists
            if toolset:
                self.ai_client.enable_auto_function_calls(tools=toolset)
                logger.info("Enabled auto function calls")

            self._initialized = True
            logger.info(f"Agent {self.config.name} initialized successfully")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize agent {self.config.name}: {e}")
            return False

    async def create_thread(self) -> AgentThread:
        """Create a new conversation thread."""
        if not self.is_initialized:
            raise RuntimeError(f"Agent {self.config.name} is not initialized")
        
        thread = await self.ai_client.threads.create()
        logger.info(f"Created thread {thread.id} for agent {self.config.name}")
        return thread

    async def act(self, input_data: Dict[str, Any], thread: Optional[AgentThread] = None) -> Message:
        """Execute the agent's main action using Azure AI Foundry."""
        if not self.is_initialized:
            return Message(
                role="assistant",
                content="Error: Agent not initialized",
                meta={"error": True}
            )

        # Create a new thread if none provided
        if thread is None:
            thread = await self.create_thread()

        try:
            # Extract the main query from input data
            query = input_data.get("query", input_data.get("message", str(input_data)))
            
            # Create user message
            await self.ai_client.messages.create(
                thread_id=thread.id,
                role="user",
                content=str(query),
            )

            # Stream the response with event handler
            response_content = ""
            event_handler = StreamEventHandler()
            
            async with await self.ai_client.runs.stream(
                thread_id=thread.id,
                agent_id=self._azure_agent.id,
                event_handler=event_handler,
                max_completion_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                instructions=self._azure_agent.instructions,
            ) as stream:
                async for event in stream:
                    if hasattr(event, 'data') and hasattr(event.data, 'content'):
                        response_content += str(event.data.content)

            return Message(
                role="assistant",
                content=response_content,
                meta={
                    "agent_id": self._azure_agent.id,
                    "thread_id": thread.id,
                    "success": True
                }
            )

        except Exception as e:
            logger.error(f"Error in agent {self.config.name}: {e}")
            return Message(
                role="assistant",
                content=f"Error: {str(e)}",
                meta={"error": True, "exception": str(e)}
            )

    async def cleanup(self) -> None:
        """Cleanup agent resources."""
        try:
            if self._azure_agent:
                await self.ai_client.delete_agent(self._azure_agent.id)
                logger.info(f"Deleted agent {self.config.name}")
                
            self._initialized = False
                
        except Exception as e:
            logger.error(f"Error cleaning up agent {self.config.name}: {e}")

    async def delete_thread(self, thread: AgentThread) -> None:
        """Delete a specific thread."""
        try:
            await self.ai_client.threads.delete(thread.id)
            logger.info(f"Deleted thread {thread.id}")
        except Exception as e:
            logger.error(f"Error deleting thread {thread.id}: {e}")

