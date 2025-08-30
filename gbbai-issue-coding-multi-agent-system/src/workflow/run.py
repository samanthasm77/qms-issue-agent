from typing import Callable, Dict, Any
from .base import Workflow

class WorkflowRunner:
    """
    Generic runner enabling hooks / instrumentation (logging, tracing, metrics).
    """
    def __init__(self, pre_hook: Callable[[Workflow, Dict[str, Any]], None] = None,
                 post_hook: Callable[[Workflow, Dict[str, Any], Dict[str, Any]], None] = None):
        self.pre_hook = pre_hook
        self.post_hook = post_hook

    def run(self, workflow: Workflow, **kwargs) -> Dict[str, Any]:
        if self.pre_hook:
            self.pre_hook(workflow, kwargs)
        result = workflow.run(**kwargs)
        if self.post_hook:
            self.post_hook(workflow, kwargs, result)
        return result