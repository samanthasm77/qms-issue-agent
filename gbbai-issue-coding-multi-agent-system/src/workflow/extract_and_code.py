from typing import Dict, Any
from agents.base import Agent
from .base import MultiStepWorkflow

class ExtractAndCodeWorkflow(MultiStepWorkflow):
    """
    Orchestrates:
      1. Extract Agent -> extract relevant information
      2. Coder Agent -> code into categories
    """
    def __init__(self, extractor: Agent, coder: Agent):
        super().__init__()
        self.extractor = extractor
        self.coder = coder
    
    def run(self, query: str, spec_overrides: Dict[str, Any] = None) -> Dict[str, Any]:
        # Step 1: Extract
        extract_msg = self.extractor.act({"query": query}, self.history(self.extractor))
        self.record(self.extractor, extract_msg)

        # Step 2: Code 
        spec = (spec_overrides or {})
        spec["spec"] = f"Based on extract:\n{extract_msg.content}\n\n Classify."
        code_msg = self.coder.act(spec, self.history(self.coder))
        self.record(self.coder, code_msg)

        return {
            "extract": extract_msg.content,
            "code": code_msg.content
        }