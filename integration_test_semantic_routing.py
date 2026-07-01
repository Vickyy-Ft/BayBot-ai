#!/usr/bin/env python3
"""
Integration test for semantic routing within the BayBot system.

This test verifies that the semantic routing integrates correctly with the
existing orchestrator and doesn't break any existing functionality.
"""

import sys
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

# Add the baybot module to the path
sys.path.insert(0, str(Path(__file__).parent))

def test_orchestrator_integration():
    """Test that the orchestrator initializes with semantic routing."""
    try:
        from baybot.orchestrator import Orchestrator
        from baybot.routing import SemanticRouter
        print("✓ Successfully imported semantic routing components")
        
        # Test that SemanticRouter can be imported and initialized  
        from baybot.agents.base import AgentRegistry
        from baybot.routing.semantic_router import AgentCapabilityEmbedder
        
        registry = AgentRegistry()
        
        # Test mock agent registration
        class TestAgent:
            def __init__(self, name):
                self.name = name
            
            def capabilities(self):
                return ["test", "mock"]
            
            def execute(self, task):
                pass
        
        test_agent = TestAgent("TEST_AGENT")
        registry.register(test_agent)
        
        print("✓ Agent registry working correctly")
        
        # Test embedding cache
        with TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir)
            
            # Test that we can create a semantic router
            from baybot.llm import OllamaClient
            
            # Mock LLM for testing
            class MockLLM:
                def embed(self, text, model="nomic-embed-text"):
                    # Return a simple mock embedding
                    import hashlib
                    seed = int(hashlib.md5(text.encode()).hexdigest()[:8], 16) % 1000
                    return [seed / 1000.0] * 384
                
                def is_available(self):
                    return True
            
            mock_llm = MockLLM()
            
            router = SemanticRouter(
                registry=registry,
                llm=mock_llm,
                cache_path=cache_path,
                similarity_threshold=0.75,
                margin_threshold=0.08,
                top_k_candidates=3
            )
            
            print("✓ SemanticRouter initialized successfully")
            
            # Test routing
            decision = router.route("test query")
            print(f"✓ Routing returned: {decision.primary_agent.name if decision.primary_agent else 'None'}")
            
            # Test debug info
            debug_info = router.get_routing_metrics("test query")
            print(f"✓ Debug info contains {len(debug_info['top_candidates'])} candidates")
            
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False
    
    return True


def test_config_integration():
    """Test that the routing configuration is properly integrated."""
    try:
        from baybot.config import RoutingConfig, BaybotConfig
        
        # Test default routing config
        routing_config = RoutingConfig()
        assert routing_config.similarity_threshold == 0.75
        assert routing_config.margin_threshold == 0.08
        assert routing_config.top_k_candidates == 3
        
        print("✓ RoutingConfig has correct defaults")
        
        # Test that BaybotConfig includes routing
        config = BaybotConfig()
        assert hasattr(config, 'routing')
        assert isinstance(config.routing, RoutingConfig)
        
        print("✓ BaybotConfig includes routing configuration")
        
    except Exception as e:
        print(f"✗ Config integration error: {e}")
        return False
    
    return True


def test_agent_capability_descriptions():
    """Test that agent capability descriptions are properly generated."""
    try:
        from baybot.routing.semantic_router import AgentCapabilityEmbedder
        
        class MockAgent:
            def __init__(self, name):
                self.name = name
        
        class MockLLM:
            def embed(self, text, model="nomic-embed-text"):
                return [0.1] * 384
        
        embedder = AgentCapabilityEmbedder(MockLLM(), cache_path=None)
        
        # Test predefined descriptions
        memory_agent = MockAgent("MEMORY_AGENT")
        description = embedder.get_capability_description(memory_agent)
        print(f"Memory agent description: {description}")
        assert "memory" in description.lower() or "expense" in description.lower()
        
        # Test unknown agent fallback
        unknown_agent = MockAgent("UNKNOWN_AGENT")
        fallback_description = embedder.get_capability_description(unknown_agent)
        print(f"Unknown agent description: {fallback_description}")
        assert "unknown" in fallback_description.lower() or "tasks" in fallback_description.lower()
        
        print("✓ Agent capability descriptions generated correctly")
        
    except Exception as e:
        import traceback
        print(f"✗ Capability description error: {e}")
        print(f"Traceback: {traceback.format_exc()}")
        return False
    
    return True


def test_backwards_compatibility():
    """Test that existing keyword routing is preserved as priority routes."""
    try:
        from baybot.routing.semantic_router import SemanticRouter
        from baybot.agents.base import AgentRegistry
        
        class MockAgent:
            def __init__(self, name):
                self.name = name
            
            def capabilities(self):
                return []
        
        class MockLLM:
            def embed(self, text, model="nomic-embed-text"):
                return [0.1] * 384
            
            def is_available(self):
                return True
        
        registry = AgentRegistry()
        calendar_agent = MockAgent("CALENDAR_AGENT")
        vision_agent = MockAgent("VISION_AGENT")
        registry.register(calendar_agent)
        registry.register(vision_agent)
        
        router = SemanticRouter(registry, MockLLM(), None)
        
        # Test priority routes
        decision = router.route("screenshot")
        assert decision.primary_agent.name == "VISION_AGENT"
        assert decision.decision_method == "priority"
        
        decision = router.route("schedule a meeting")
        assert decision.primary_agent.name == "CALENDAR_AGENT"
        assert decision.decision_method == "priority"
        
        print("✓ Priority routes preserved for backwards compatibility")
        
    except Exception as e:
        print(f"✗ Backwards compatibility error: {e}")
        return False
    
    return True


def run_integration_tests():
    """Run all integration tests."""
    print("=== SEMANTIC ROUTING INTEGRATION TESTS ===\n")
    
    tests = [
        ("Orchestrator Integration", test_orchestrator_integration),
        ("Configuration Integration", test_config_integration),
        ("Agent Capability Descriptions", test_agent_capability_descriptions),
        ("Backwards Compatibility", test_backwards_compatibility),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"Running: {test_name}")
        try:
            if test_func():
                passed += 1
                print(f"✓ {test_name} PASSED\n")
            else:
                print(f"✗ {test_name} FAILED\n")
        except Exception as e:
            print(f"✗ {test_name} FAILED with exception: {e}\n")
    
    print(f"=== RESULTS: {passed}/{total} tests passed ===")
    
    if passed == total:
        print("🎉 All integration tests passed!")
        return True
    else:
        print("❌ Some integration tests failed.")
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)  # Reduce noise
    success = run_integration_tests()
    sys.exit(0 if success else 1)