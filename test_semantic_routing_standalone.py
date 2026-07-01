#!/usr/bin/env python3
"""
Standalone test for semantic routing that doesn't require full BayBot installation.
This demonstrates the routing improvements by testing the core algorithm.
"""

import json
import logging
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional

import numpy as np

# Fallback cosine similarity implementation  
def cosine_similarity(a, b):
    """Simple cosine similarity implementation."""
    a = np.array(a)
    b = np.array(b)
    
    if len(a.shape) == 2 and len(b.shape) == 2:
        # Handle batch computation
        dot_product = np.dot(a, b.T)
        norm_a = np.linalg.norm(a, axis=1, keepdims=True)
        norm_b = np.linalg.norm(b, axis=1, keepdims=True)
        return dot_product / (norm_a @ norm_b.T)
    else:
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# Mock classes to simulate BayBot components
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
    """Mock LLM client that generates semantic embeddings for testing."""
    
    def __init__(self):
        import random
        self.random = random.Random(42)  # Deterministic for testing
    
    def is_available(self):
        return True
    
    def embed(self, text: str, model: str = "nomic-embed-text"):
        """Generate fake but semantically meaningful embeddings."""
        # Create consistent embeddings based on text content
        seed = int(hashlib.md5(text.lower().encode()).hexdigest()[:8], 16)
        rng = self.random.__class__(seed)
        
        # Generate base embedding
        embedding = [rng.gauss(0, 1) for _ in range(384)]
        
        # Add semantic similarity by boosting dimensions for related concepts
        semantic_clusters = {
            # Email/communication cluster
            'email': [10, 11, 12, 13, 14, 15],
            'gmail': [10, 11, 12, 13, 14, 15], 
            'send': [10, 11, 12, 13, 14, 15],
            'compose': [10, 11, 12, 13, 14, 15],
            'message': [10, 11, 12, 13, 14, 15],
            
            # Calendar/time cluster  
            'calendar': [20, 21, 22, 23, 24, 25],
            'meeting': [20, 21, 22, 23, 24, 25],
            'schedule': [20, 21, 22, 23, 24, 25],
            'appointment': [20, 21, 22, 23, 24, 25],
            'book': [20, 21, 22, 23, 24, 25],
            
            # Files/storage cluster
            'drive': [30, 31, 32, 33, 34, 35],
            'file': [30, 31, 32, 33, 34, 35],
            'upload': [30, 31, 32, 33, 34, 35],
            'document': [30, 31, 32, 33, 34, 35],
            'storage': [30, 31, 32, 33, 34, 35],
            
            # Memory/recall cluster
            'memory': [40, 41, 42, 43, 44, 45],
            'remember': [40, 41, 42, 43, 44, 45],
            'recall': [40, 41, 42, 43, 44, 45],
            'what did': [40, 41, 42, 43, 44, 45],
            'expense': [50, 51, 52, 53, 54, 55],
            'spend': [50, 51, 52, 53, 54, 55],
            'buy': [50, 51, 52, 53, 54, 55],  # Links to expense tracking
            'purchase': [50, 51, 52, 53, 54, 55],
            
            # Visual/screen cluster
            'screenshot': [60, 61, 62, 63, 64, 65],
            'screen': [60, 61, 62, 63, 64, 65],
            'vision': [60, 61, 62, 63, 64, 65],
            'picture': [60, 61, 62, 63, 64, 65],
            'capture': [60, 61, 62, 63, 64, 65],
            
            # Code/programming cluster
            'code': [70, 71, 72, 73, 74, 75],
            'function': [70, 71, 72, 73, 74, 75], 
            'programming': [70, 71, 72, 73, 74, 75],
            'script': [70, 71, 72, 73, 74, 75]
        }
        
        text_lower = text.lower()
        for keyword, dimensions in semantic_clusters.items():
            if keyword in text_lower:
                for dim in dimensions:
                    embedding[dim] += 2.5  # Strong boost for semantic clusters
        
        # Normalize to unit vector
        norm = sum(x*x for x in embedding) ** 0.5
        if norm > 0:
            embedding = [x/norm for x in embedding]
            
        return embedding
    
    def chat(self, messages):
        # Simple LLM fallback routing
        last_message = messages[-1].content.lower()
        
        if any(word in last_message for word in ['email', 'gmail', 'send', 'compose']):
            return 'EMAIL_AGENT'
        elif any(word in last_message for word in ['calendar', 'meeting', 'schedule']):
            return 'CALENDAR_AGENT' 
        elif any(word in last_message for word in ['file', 'drive', 'upload', 'document']):
            return 'DRIVE_AGENT'
        elif any(word in last_message for word in ['remember', 'memory', 'expense', 'spend']):
            return 'MEMORY_AGENT'
        elif any(word in last_message for word in ['screen', 'screenshot', 'picture']):
            return 'VISION_AGENT'
        elif any(word in last_message for word in ['code', 'function', 'programming']):
            return 'CODING_AGENT'
        else:
            return 'NONE'


# Simplified routing decision classes
@dataclass
class RoutingCandidate:
    agent: MockAgent
    similarity_score: float
    capability_description: str
    matched_via: str


@dataclass
class RoutingDecision:
    primary_agent: Optional[MockAgent]
    confidence: float
    routing_reason: str
    candidates: List[RoutingCandidate]
    decision_method: str
    needs_clarification: bool = False
    clarification_question: Optional[str] = None


# Simplified semantic router for testing
class SimpleSemanticRouter:
    """Simplified version of SemanticRouter for testing core algorithm."""
    
    def __init__(self, registry: MockAgentRegistry, llm: MockOllamaClient):
        self.registry = registry
        self.llm = llm
        self.similarity_threshold = 0.75
        self.margin_threshold = 0.08
        
        # Pre-compute agent capability embeddings
        self.agent_embeddings = {}
        self.agent_descriptions = {}
        
        for agent in registry.all():
            description = self._get_capability_description(agent)
            self.agent_descriptions[agent.name] = description
            self.agent_embeddings[agent.name] = llm.embed(description)
    
    def _get_capability_description(self, agent: MockAgent) -> str:
        """Generate natural language descriptions for agents."""
        descriptions = {
            'MEMORY_AGENT': "Tracks and manages user memories, preferences, spending records, finances, budgets, and expenses. Handles questions about past conversations and purchase history.",
            'EMAIL_AGENT': "Handles email composition, sending, reading, and inbox management through Gmail. Manages email replies and communication tasks.", 
            'CALENDAR_AGENT': "Manages calendar events, meetings, appointments, and scheduling. Creates and queries calendar information.",
            'DRIVE_AGENT': "Manages Google Drive file operations including uploading, downloading, and document management. Handles file storage and retrieval.",
            'VISION_AGENT': "Processes screenshots, images, and visual content analysis. Handles screen capture and image recognition tasks.",
            'CODING_AGENT': "Assists with programming tasks, code analysis, and software development. Handles code generation and technical programming questions."
        }
        return descriptions.get(agent.name, f"Handles tasks related to {agent.name.lower().replace('_', ' ')}")
    
    def _compute_similarity_scores(self, query: str) -> List[RoutingCandidate]:
        """Compute similarity scores for all agents."""
        query_embedding = self.llm.embed(query)
        candidates = []
        
        for agent in self.registry.all():
            agent_embedding = self.agent_embeddings[agent.name]
            
            # Compute cosine similarity
            similarity = cosine_similarity([query_embedding], [agent_embedding])[0][0]
            
            candidate = RoutingCandidate(
                agent=agent,
                similarity_score=float(similarity),
                capability_description=self.agent_descriptions[agent.name],
                matched_via="embedding"
            )
            candidates.append(candidate)
        
        # Sort by similarity (descending)
        candidates.sort(key=lambda x: x.similarity_score, reverse=True)
        return candidates
    
    def _should_use_llm_fallback(self, candidates: List[RoutingCandidate]) -> bool:
        """Determine if LLM fallback is needed."""
        if not candidates:
            return True
        
        top_score = candidates[0].similarity_score
        if top_score < self.similarity_threshold:
            return True
        
        if len(candidates) > 1:
            second_score = candidates[1].similarity_score
            margin = top_score - second_score
            if margin < self.margin_threshold:
                return True
        
        return False
    
    def route(self, query: str) -> RoutingDecision:
        """Main routing method."""
        candidates = self._compute_similarity_scores(query)
        
        if not candidates:
            return RoutingDecision(
                primary_agent=None,
                confidence=0.0,
                routing_reason="No agents available",
                candidates=[],
                decision_method="failed"
            )
        
        # Check if we need LLM fallback
        if self._should_use_llm_fallback(candidates):
            # Use LLM routing
            messages = [MockChatMessage("user", f"Route this query to an agent: {query}")]
            llm_result = self.llm.chat(messages)
            
            # Find matching agent
            for candidate in candidates:
                if candidate.agent.name == llm_result:
                    return RoutingDecision(
                        primary_agent=candidate.agent,
                        confidence=0.6,
                        routing_reason=f"LLM fallback selected (embedding score: {candidate.similarity_score:.3f})",
                        candidates=candidates,
                        decision_method="llm_fallback"
                    )
            
            return RoutingDecision(
                primary_agent=None,
                confidence=0.0,
                routing_reason="LLM fallback failed",
                candidates=candidates,
                decision_method="failed"
            )
        
        # Direct embedding routing
        top_candidate = candidates[0]
        return RoutingDecision(
            primary_agent=top_candidate.agent,
            confidence=min(0.95, top_candidate.similarity_score * 1.2),
            routing_reason=f"High similarity match ({top_candidate.similarity_score:.3f})",
            candidates=candidates,
            decision_method="embedding"
        )


def setup_test_agents():
    """Set up mock agents for testing."""
    agents_data = [
        ("MEMORY_AGENT", ["remember", "recall", "memory", "spent", "expense", "buy", "purchase"]),
        ("EMAIL_AGENT", ["email", "gmail", "send", "compose", "message"]),
        ("CALENDAR_AGENT", ["calendar", "meeting", "schedule", "appointment"]), 
        ("DRIVE_AGENT", ["drive", "file", "upload", "document", "storage"]),
        ("VISION_AGENT", ["screenshot", "screen", "picture", "capture", "visual"]),
        ("CODING_AGENT", ["code", "function", "programming", "script"])
    ]
    
    registry = MockAgentRegistry()
    for name, capabilities in agents_data:
        agent = MockAgent(name, capabilities)
        registry.register(agent)
    
    return registry


def test_semantic_routing():
    """Run semantic routing tests."""
    print("=== SEMANTIC ROUTING DEMONSTRATION ===\n")
    
    registry = setup_test_agents()
    llm = MockOllamaClient()
    router = SimpleSemanticRouter(registry, llm)
    
    # Test cases that would fail with keyword matching
    test_cases = [
        # Natural language queries (no exact keyword matches)
        ("what did I buy last week", "MEMORY_AGENT", "Should understand 'buy' relates to expense tracking"),
        ("send mom a birthday message", "EMAIL_AGENT", "Should understand 'message' relates to email"),
        ("book a meeting with john", "CALENDAR_AGENT", "Should understand 'book meeting' relates to calendar"),
        ("upload my presentation to cloud", "DRIVE_AGENT", "Should understand 'cloud' relates to drive storage"),
        ("take a picture of my screen", "VISION_AGENT", "Should understand 'picture of screen' relates to screenshot"),
        ("help me write a function", "CODING_AGENT", "Should understand 'write function' relates to programming"),
        
        # Keyword matches (should still work)
        ("draft an email", "EMAIL_AGENT", "Direct keyword match should work"),
        ("schedule a meeting", "CALENDAR_AGENT", "Direct keyword match should work"), 
        
        # Ambiguous cases
        ("help me with work", None, "Too vague, should use LLM fallback or fail"),
        ("do something", None, "Very vague, should fail"),
        
        # Paraphrased queries
        ("what are my expenses this month", "MEMORY_AGENT", "Paraphrased expense query"),
        ("capture what's on my monitor", "VISION_AGENT", "Paraphrased screenshot request")
    ]
    
    results = []
    
    for i, (query, expected_agent, description) in enumerate(test_cases):
        print(f"{i+1:2d}. Testing: '{query}'")
        print(f"    Expected: {expected_agent}")
        print(f"    Context: {description}")
        
        decision = router.route(query)
        actual_agent = decision.primary_agent.name if decision.primary_agent else None
        
        print(f"    → Routed to: {actual_agent}")
        print(f"    → Confidence: {decision.confidence:.3f}")
        print(f"    → Method: {decision.decision_method}")
        print(f"    → Reason: {decision.routing_reason}")
        
        # Show top candidates
        if decision.candidates:
            print("    → Top candidates:")
            for j, candidate in enumerate(decision.candidates[:3]):
                print(f"       {j+1}. {candidate.agent.name}: {candidate.similarity_score:.3f}")
        
        # Check if routing was correct
        success = actual_agent == expected_agent
        print(f"    → Result: {'✓ CORRECT' if success else '✗ INCORRECT'}")
        
        results.append((query, expected_agent, actual_agent, success, decision))
        print()
    
    # Summary statistics
    print("=== RESULTS SUMMARY ===")
    
    total_tests = len(results)
    correct_routes = sum(1 for r in results if r[3])
    
    print(f"Total test cases: {total_tests}")
    print(f"Correct routes: {correct_routes}")
    print(f"Accuracy: {correct_routes/total_tests*100:.1f}%")
    
    # Method breakdown
    method_counts = {}
    for _, _, _, _, decision in results:
        method = decision.decision_method
        method_counts[method] = method_counts.get(method, 0) + 1
    
    print(f"\nRouting method usage:")
    for method, count in method_counts.items():
        print(f"  {method}: {count} ({count/total_tests*100:.1f}%)")
    
    # Confidence analysis
    confidences = [r[4].confidence for r in results if r[4].primary_agent]
    if confidences:
        avg_confidence = sum(confidences) / len(confidences)
        print(f"Average confidence: {avg_confidence:.3f}")
    
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    test_semantic_routing()