#!/usr/bin/env python3
"""
Test script for the new semantic routing system.

This script demonstrates the improvements over keyword-based routing by testing
various query types and showing routing decisions with confidence scores.
"""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

# Mock the necessary classes for testing without full BayBot dependencies
class MockChatMessage:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content


class MockAgent:
    def __init__(self, name: str, capabilities: list[str]):
        self.name = name
        self._capabilities = capabilities
    
    def capabilities(self) -> list[str]:
        return self._capabilities
    
    def __repr__(self):
        return f"MockAgent({self.name})"


class MockAgentRegistry:
    def __init__(self):
        self._agents = {}
    
    def register(self, agent):
        self._agents[agent.name] = agent
    
    def get(self, name):
        return self._agents.get(name)
    
    def all(self):
        return list(self._agents.values())


class MockOllamaClient:
    """Mock LLM client that generates fake embeddings for testing."""
    
    def __init__(self):
        import random
        self.random = random.Random(42)  # Deterministic for testing
    
    def is_available(self):
        return True
    
    def embed(self, text: str, model: str = "nomic-embed-text"):
        # Generate fake but consistent embeddings based on text content
        # This simulates real embeddings where similar text has similar vectors
        import hashlib
        
        # Create a hash-based seed for consistency
        seed = int(hashlib.md5(text.lower().encode()).hexdigest()[:8], 16)
        rng = self.random.__class__(seed)
        
        # Generate 384-dimensional embedding (typical for nomic-embed-text)
        embedding = [rng.gauss(0, 1) for _ in range(384)]
        
        # Add some semantic similarity by boosting dimensions based on keywords
        keywords_map = {
            'email': [10, 11, 12, 13, 14],
            'gmail': [10, 11, 12, 13, 14], 
            'calendar': [20, 21, 22, 23, 24],
            'meeting': [20, 21, 22, 23, 24],
            'drive': [30, 31, 32, 33, 34],
            'file': [30, 31, 32, 33, 34],
            'memory': [40, 41, 42, 43, 44],
            'remember': [40, 41, 42, 43, 44],
            'expense': [50, 51, 52, 53, 54],
            'spend': [50, 51, 52, 53, 54],
            'screenshot': [60, 61, 62, 63, 64],
            'vision': [60, 61, 62, 63, 64]
        }
        
        text_lower = text.lower()
        for keyword, dimensions in keywords_map.items():
            if keyword in text_lower:
                for dim in dimensions:
                    embedding[dim] += 2.0  # Boost relevant dimensions
        
        # Normalize
        norm = sum(x*x for x in embedding) ** 0.5
        if norm > 0:
            embedding = [x/norm for x in embedding]
            
        return embedding
    
    def chat(self, messages):
        # Simple mock for LLM fallback routing
        last_message = messages[-1].content.lower()
        
        if 'email' in last_message or 'gmail' in last_message:
            return 'EMAIL_AGENT'
        elif 'calendar' in last_message or 'meeting' in last_message:
            return 'CALENDAR_AGENT'
        elif 'file' in last_message or 'drive' in last_message:
            return 'DRIVE_AGENT'
        elif 'remember' in last_message or 'memory' in last_message:
            return 'MEMORY_AGENT'
        else:
            return 'NONE'


def setup_test_system():
    """Set up a mock BayBot system for testing semantic routing."""
    # Create mock agents with their current capabilities
    agents_data = [
        ("MEMORY_AGENT", [
            "remember", "recall", "memory", "memories", "clear all memories",
            "what did i", "forget", "forget that", "preference", "prefer",
            "spent", "spending", "expense", "finance", "budget",
            "list memories", "export memories", "import memories",
            "how much", "total spent",
            "add contact", "save contact", "list contacts", "show contacts",
            "who is", "update contact", "delete contact", "remove contact",
            "contact",
        ]),
        ("EMAIL_AGENT", [
            "email", "gmail", "inbox", "draft", "reply", "send",
            "compose", "mail", "unread", "write email",
        ]),
        ("CALENDAR_AGENT", [
            "calendar", "meeting", "appointment", "schedule", "event",
            "availability", "busy", "free time"
        ]),
        ("DRIVE_AGENT", [
            "drive", "google drive", "upload", "upload file", "upload to drive",
            "download from drive", "search drive", "list drive", "drive files",
            "create folder in drive", "move file in drive", "rename in drive",
            "delete from drive", "my drive", "shared drive", "summarize drive file", "read drive file",
            "summarise", "summarize", "summarise pdf", "summarize pdf", "read pdf", "read document",
        ]),
        ("VISION_AGENT", [
            "screenshot", "screen", "capture", "image", "visual", "see", "look"
        ]),
        ("CODING_AGENT", [
            "code", "programming", "script", "python", "javascript", "debug", "function"
        ]),
        ("RESEARCH_AGENT", [
            "research", "search", "web", "internet", "find information", "lookup"
        ])
    ]
    
    registry = MockAgentRegistry()
    for name, capabilities in agents_data:
        agent = MockAgent(name, capabilities)
        registry.register(agent)
    
    llm = MockOllamaClient()
    
    return registry, llm


def test_routing_scenarios():
    """Test various routing scenarios to demonstrate improvements."""
    
    # Patch the imports for testing
    import sys
    from unittest.mock import MagicMock
    
    # Create mock modules
    mock_baybot = MagicMock()
    mock_baybot.agents = MagicMock()
    mock_baybot.agents.base = MagicMock()
    mock_baybot.llm = MagicMock()
    
    # Set up the mock classes
    mock_baybot.agents.base.BaseAgent = MockAgent
    mock_baybot.agents.base.AgentRegistry = MockAgentRegistry  
    mock_baybot.llm.OllamaClient = MockOllamaClient
    mock_baybot.llm.ChatMessage = MockChatMessage
    
    # Patch sys.modules
    sys.modules['baybot'] = mock_baybot
    sys.modules['baybot.agents'] = mock_baybot.agents
    sys.modules['baybot.agents.base'] = mock_baybot.agents.base
    sys.modules['baybot.llm'] = mock_baybot.llm
    
    # Now import and test
    from baybot.routing import SemanticRouter
    
    registry, llm = setup_test_system()
    
    with TemporaryDirectory() as temp_dir:
        cache_path = Path(temp_dir)
        
        router = SemanticRouter(
            registry=registry,
            llm=llm,
            cache_path=cache_path,
            similarity_threshold=0.75,
            margin_threshold=0.08,
            top_k_candidates=3
        )
        
        # Test scenarios that would fail with keyword matching
        test_queries = [
            # These should work well with embedding routing
            "what did I buy last week",  # Memory - no exact keyword match
            "send mom a birthday message",  # Email - no exact keyword match  
            "book a meeting with john tomorrow",  # Calendar - clear intent
            "upload my presentation to cloud storage",  # Drive - no exact keyword match
            "take a picture of my screen",  # Vision - no exact keyword match
            "help me write a function",  # Coding - clear intent
            "find information about python libraries",  # Research - clear intent
            
            # Edge cases
            "I need to remember something important",  # Memory
            "draft an email",  # Email - exact keyword match
            "what's my schedule like",  # Calendar - no exact keyword match
            "can you see what's on my monitor",  # Vision - no exact keyword match
            
            # Ambiguous cases
            "help me with work",  # Should need LLM fallback
            "do something",  # Very vague
        ]
        
        print("=== SEMANTIC ROUTING TEST RESULTS ===\n")
        
        for i, query in enumerate(test_queries):
            print(f"{i+1:2d}. Query: '{query}'")
            
            decision = router.route(query)
            metrics = router.get_routing_metrics(query)
            
            print(f"    → Agent: {decision.primary_agent.name if decision.primary_agent else 'NONE'}")
            print(f"    → Confidence: {decision.confidence:.3f}")
            print(f"    → Method: {decision.decision_method}")
            print(f"    → Reason: {decision.routing_reason}")
            
            if metrics["top_candidates"]:
                print("    → Top candidates:")
                for j, candidate in enumerate(metrics["top_candidates"][:3]):
                    print(f"       {j+1}. {candidate['agent']}: {candidate['similarity']:.3f} ({candidate['matched_via']})")
            
            print(f"    → Would use LLM fallback: {metrics['would_use_llm_fallback']}")
            print()
        
        print("=== ROUTING STATISTICS ===")
        
        # Analyze routing methods used
        decisions = [router.route(query) for query in test_queries]
        method_counts = {}
        for decision in decisions:
            method_counts[decision.decision_method] = method_counts.get(decision.decision_method, 0) + 1
        
        print(f"Total queries: {len(test_queries)}")
        for method, count in method_counts.items():
            print(f"{method}: {count} ({count/len(test_queries)*100:.1f}%)")
        
        avg_confidence = sum(d.confidence for d in decisions) / len(decisions)
        print(f"Average confidence: {avg_confidence:.3f}")
        
        successful_routes = sum(1 for d in decisions if d.primary_agent is not None)
        print(f"Successful routes: {successful_routes}/{len(test_queries)} ({successful_routes/len(test_queries)*100:.1f}%)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_routing_scenarios()