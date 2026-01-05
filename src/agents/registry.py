"""
Agent registry for managing and discovering agents.

Provides a centralized registry for agent classes with config-driven
enable/disable functionality.
"""

from typing import Any, Callable, Type

from loguru import logger

from src.agents.base import Agent


class AgentRegistry:
    """
    Registry for agent classes.
    
    Manages registration, discovery, and instantiation of agents
    based on configuration.
    
    Attributes:
        _agents: Mapping of agent name to agent class.
        _enabled: Set of enabled agent names.
    """
    
    _instance: "AgentRegistry | None" = None
    _agents: dict[str, Type[Agent]] = {}
    _enabled: set[str] = set()
    _configs: dict[str, dict[str, Any]] = {}
    
    def __new__(cls) -> "AgentRegistry":
        """Singleton pattern for global registry."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def register(
        cls,
        agent_class: Type[Agent],
        name: str | None = None,
        enabled_by_default: bool = True,
    ) -> Type[Agent]:
        """
        Register an agent class.
        
        Args:
            agent_class: The agent class to register.
            name: Override name (defaults to agent's name property).
            enabled_by_default: Whether agent is enabled by default.
            
        Returns:
            The registered agent class (for decorator use).
        """
        # Get name from class instance or override
        try:
            instance = agent_class.__new__(agent_class)
            agent_name = name or instance.name
        except Exception:
            agent_name = name or agent_class.__name__
        
        cls._agents[agent_name] = agent_class
        
        if enabled_by_default:
            cls._enabled.add(agent_name)
        
        logger.debug(f"Registered agent: {agent_name} (enabled={enabled_by_default})")
        return agent_class
    
    @classmethod
    def get(cls, name: str) -> Type[Agent] | None:
        """Get an agent class by name."""
        return cls._agents.get(name)
    
    @classmethod
    def get_instance(cls, name: str, **kwargs: Any) -> Agent | None:
        """Get an instantiated agent by name."""
        agent_class = cls.get(name)
        if agent_class is None:
            return None
        
        # Merge with stored config
        config = cls._configs.get(name, {}).copy()
        config.update(kwargs)
        
        try:
            return agent_class(**config)
        except TypeError:
            # Agent doesn't accept kwargs
            return agent_class()
    
    @classmethod
    def list_all(cls) -> list[str]:
        """List all registered agent names."""
        return list(cls._agents.keys())
    
    @classmethod
    def list_enabled(cls) -> list[str]:
        """List enabled agent names."""
        return [name for name in cls._agents.keys() if name in cls._enabled]
    
    @classmethod
    def is_enabled(cls, name: str) -> bool:
        """Check if an agent is enabled."""
        return name in cls._enabled
    
    @classmethod
    def enable(cls, name: str) -> bool:
        """Enable an agent by name."""
        if name in cls._agents:
            cls._enabled.add(name)
            return True
        return False
    
    @classmethod
    def disable(cls, name: str) -> bool:
        """Disable an agent by name."""
        if name in cls._enabled:
            cls._enabled.discard(name)
            return True
        return False
    
    @classmethod
    def configure(cls, name: str, config: dict[str, Any]) -> None:
        """Set configuration for an agent."""
        cls._configs[name] = config
    
    @classmethod
    def configure_from_settings(cls, agents_config: dict[str, Any]) -> None:
        """
        Configure registry from settings dict.
        
        Expected format:
        {
            "enabled": ["regime", "constraint_advisor", "model_weighting"],
            "regime": {"lookback_weeks": 26},
            "constraint_advisor": {"...": "..."},
        }
        """
        # Handle enabled list
        if "enabled" in agents_config:
            enabled_list = agents_config["enabled"]
            if enabled_list is not None:
                # Disable all first
                cls._enabled.clear()
                # Enable only those in list
                for name in enabled_list:
                    if name in cls._agents:
                        cls._enabled.add(name)
        
        # Configure individual agents
        for name, config in agents_config.items():
            if name != "enabled" and isinstance(config, dict):
                cls.configure(name, config)
    
    @classmethod
    def get_enabled_instances(cls) -> list[Agent]:
        """Get instances of all enabled agents in registration order."""
        instances = []
        for name in cls._agents.keys():
            if name in cls._enabled:
                instance = cls.get_instance(name)
                if instance is not None:
                    instances.append(instance)
        return instances
    
    @classmethod
    def reset(cls) -> None:
        """Reset registry (mainly for testing)."""
        cls._agents.clear()
        cls._enabled.clear()
        cls._configs.clear()


def register_agent(
    name: str | None = None,
    enabled_by_default: bool = True,
) -> Callable[[Type[Agent]], Type[Agent]]:
    """
    Decorator to register an agent class.
    
    Usage:
        @register_agent(name="my_agent", enabled_by_default=True)
        class MyAgent(Agent):
            ...
    """
    def decorator(agent_class: Type[Agent]) -> Type[Agent]:
        return AgentRegistry.register(
            agent_class,
            name=name,
            enabled_by_default=enabled_by_default,
        )
    return decorator


def get_agent(name: str) -> Agent | None:
    """Get an agent instance by name."""
    return AgentRegistry.get_instance(name)


def list_agents(enabled_only: bool = False) -> list[str]:
    """List registered agents."""
    if enabled_only:
        return AgentRegistry.list_enabled()
    return AgentRegistry.list_all()
