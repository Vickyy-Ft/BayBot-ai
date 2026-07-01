import { useState, useEffect, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Send, Cpu, Shield, AlertTriangle, Check, X, Loader2, Zap, Home, Search, BookOpen, Database } from 'lucide-react'
import './App.css'

function cn(...classes) {
  return classes.filter(Boolean).join(' ')
}

const AGENT_DETAILS = {
  PLANNER: {
    name: "Planner Agent",
    desc: "Orchestrates multi-step workflows. Deconstructs complex user tasks into a sequence of agent assignments and verifies execution progress.",
    capabilities: ["proactive planning", "task decomposition", "workflow execution", "validation feedback"]
  },
  MEMORY: {
    name: "Memory Agent",
    desc: "Manages persistent contacts, semantic memories, preferences, and finance logs in local SQLite databases.",
    capabilities: ["add/list/delete contacts", "log/summarize expenses", "remember preferences", "recall semantic context"]
  },
  CODING: {
    name: "Coding Agent",
    desc: "Performs software engineering tasks, edits source code, inspects directory structures, and executes command scripts.",
    capabilities: ["write code", "search files", "run scripts", "debug terminal outputs"]
  },
  RESEARCH: {
    name: "Research Agent",
    desc: "Queries external search engines, retrieves markdown web content, and answers general knowledge questions.",
    capabilities: ["web search", "web page parsing", "general knowledge QA", "duckduckgo queries"]
  },
  EMAIL: {
    name: "Email Agent",
    desc: "Sends emails, manages drafts, and handles attachments via Google Workspace API, requiring high-risk action confirmation.",
    capabilities: ["send email", "create email drafts", "file attachments", "recipient resolution"]
  },
  CALENDAR: {
    name: "Calendar Agent",
    desc: "Manages Google Calendar appointments, schedules reminders, list events, and resolves conflict time zones.",
    capabilities: ["list calendar events", "create reminders", "schedule meetings", "time conversion"]
  },
  DRIVE: {
    name: "Google Drive Agent",
    desc: "Interacts with Google Drive, organizes cloud files into categories, moves files, uploads/downloads documents, and lists file structures.",
    capabilities: ["organize drive", "move file", "list drive files", "upload document", "download file"]
  },
  PC_CONTROL: {
    name: "PC Control Agent",
    desc: "Controls local OS, organizes desktop/downloads, manages files (move, rename, delete), launches apps, and runs shell commands.",
    capabilities: ["organize folder", "move/rename file", "launch app", "create file/folder", "take screenshot", "shell execution"]
  },
  VISION: {
    name: "Vision Agent",
    desc: "Analyzes screenshot images and UI mockups, detects visual defects, and extracts information from layouts.",
    capabilities: ["image classification", "optical character recognition", "UI visual inspection"]
  },
  AUTOMATION: {
    name: "Automation Agent",
    desc: "Performs cron tasks, triggers scheduled webhooks, and monitors system resources.",
    capabilities: ["cron jobs", "webhook triggers", "resource monitoring"]
  },
  HOME_ASSISTANT: {
    name: "Home Assistant Agent",
    desc: "Interacts with smart home networks, queries thermostat values, and controls local IoT smart devices.",
    capabilities: ["smart device control", "sensor readouts", "scene automation"]
  },
  STUDY_MODE: {
    name: "Study Mode Agent",
    desc: "Assists with educational tasks, formats study guides, schedules revision intervals, and monitors study sessions.",
    capabilities: ["study scheduling", "markdown guides", "revision reminders"]
  }
};

function App() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [status, setStatus] = useState(null)
  const [sessionId, setSessionId] = useState(null)
  const [activeTab, setActiveTab] = useState('home')
  const [ledgerEntries, setLedgerEntries] = useState([])
  const [searchQuery, setSearchQuery] = useState('')
  const [searchFilter, setSearchFilter] = useState('all')
  const [selectedItem, setSelectedItem] = useState(null)
  const messagesEndRef = useRef(null)

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }

  useEffect(() => {
    scrollToBottom()
  }, [messages, isLoading])

  useEffect(() => {
    fetchStatus()
    const interval = setInterval(fetchStatus, 30000)
    return () => clearInterval(interval)
  }, [])

  useEffect(() => {
    if (activeTab === 'search') {
      fetchLedger()
    }
  }, [activeTab])

  const fetchStatus = async () => {
    try {
      const res = await fetch('http://localhost:8000/api/status')
      if (res.ok) {
        const data = await res.json()
        setStatus(data)
      }
    } catch (e) {
      console.error('Failed to fetch status', e)
    }
  }

  const fetchLedger = async () => {
    try {
      const res = await fetch('http://localhost:8000/api/ledger')
      if (res.ok) {
        const data = await res.json()
        setLedgerEntries(data.ledger || [])
      }
    } catch (e) {
      console.error('Failed to fetch ledger', e)
    }
  }

  const sendMessage = async (text, isConfirmation = false) => {
    if (!text.trim()) return

    if (!isConfirmation) {
      setMessages(prev => [...prev, { role: 'user', content: text, id: Date.now() }])
      setInput('')
    }

    setIsLoading(true)

    try {
      const payload = { text }
      if (sessionId) {
        payload.session_id = sessionId
      }

      const res = await fetch('http://localhost:8000/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      })

      if (res.ok) {
        const data = await res.json()
        if (data.session_id && !sessionId) {
          setSessionId(data.session_id)
        }
        setMessages(prev => [...prev, {
          role: 'assistant',
          content: data.content,
          agent: data.agent,
          pending_action: data.pending_action,
          id: Date.now() + 1
        }])
      } else {
        setMessages(prev => [...prev, { role: 'assistant', content: 'Connection error with BayBot API.', id: Date.now() + 1 }])
      }
    } catch (e) {
      setMessages(prev => [...prev, { role: 'assistant', content: 'Failed to connect to BayBot.', id: Date.now() + 1 }])
    } finally {
      setIsLoading(false)
    }
  }

  const handleConfirm = (confirm) => {
    sendMessage(confirm ? 'yes' : 'no', true)
  }

  // Filter items for Search tab
  const filteredChat = messages.map((m, idx) => ({
    id: `chat-${idx}`,
    type: 'chat',
    title: m.role === 'user' ? 'User Message' : `Assistant (${m.agent ? m.agent.replace('_AGENT', '') : 'System'})`,
    content: m.content,
    date: new Date().toLocaleTimeString(),
    raw: m
  })).filter(item => 
    item.content.toLowerCase().includes(searchQuery.toLowerCase()) ||
    item.title.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const filteredLedger = ledgerEntries.map((entry, idx) => ({
    id: `ledger-${entry.id || idx}`,
    type: 'ledger',
    title: `Ledger: ${entry.type}`,
    content: entry.description,
    date: entry.timestamp || 'Recent',
    raw: entry
  })).filter(item =>
    item.content.toLowerCase().includes(searchQuery.toLowerCase()) ||
    item.title.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const allResults = [
    ...(searchFilter === 'all' || searchFilter === 'chat' ? filteredChat : []),
    ...(searchFilter === 'all' || searchFilter === 'ledger' ? filteredLedger : [])
  ];

  return (
    <div className="app-container">
      {/* Background glow effects */}
      <div className="bg-glow-1" />
      <div className="bg-glow-2" />

      {/* Sidebar / Header */}
      <aside className="sidebar">
        <div className="logo-container">
          <div className="logo-icon">
            <Zap />
          </div>
          <div className="logo-text">
            BayBot <span className="logo-badge">OS</span>
          </div>
        </div>

        {/* Navigation Menu */}
        <nav className="sidebar-nav">
          <button 
            className={cn("nav-item", activeTab === 'home' && "active")}
            onClick={() => setActiveTab('home')}
          >
            <Home className="nav-icon" />
            <span>Home</span>
          </button>
          <button 
            className={cn("nav-item", activeTab === 'search' && "active")}
            onClick={() => {
              setActiveTab('search');
              setSelectedItem(null);
            }}
          >
            <Search className="nav-icon" />
            <span>Search</span>
          </button>
          <button 
            className={cn("nav-item", activeTab === 'agents' && "active")}
            onClick={() => setActiveTab('agents')}
          >
            <BookOpen className="nav-icon" />
            <span>Directory</span>
          </button>
        </nav>

        {/* Mobile simple status */}
        {status && (
          <div className="mobile-status">
            <span className={cn("status-dot", status.ollama ? "online" : "offline")} />
            <span className="status-text">{status.ollama ? 'Online' : 'Offline'}</span>
          </div>
        )}

        {/* Desktop full status */}
        {status && (
          <div className="desktop-status-container">
            <div className="status-card">
              <h3 className="status-card-title">
                <Shield /> System Core
              </h3>
              <div className="status-row-list">
                <div className="status-row">
                  <span>Local LLM Engine</span>
                  <div className="status-row-value">
                    <span className={cn("status-dot", status.ollama ? "online" : "offline")} />
                    <span className="status-row-value-text">{status.ollama ? 'Online' : 'Offline'}</span>
                  </div>
                </div>
                <div className="status-row-divider" />
                <div className="status-row">
                  <span>Privacy Shield</span>
                  <div className="status-row-value">
                    <span className={cn("status-dot", status.privacy_mode ? "online" : "inactive")} />
                    <span className="status-row-value-text">{status.privacy_mode ? 'Active' : 'Disabled'}</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
      </aside>

      {/* Main Area */}
      <main className="main-content">
        {/* Header Component */}
        <header className="main-header">
          <h2 className="header-title">
            {activeTab === 'home' && 'BayBot Assistant'}
            {activeTab === 'search' && 'Search & Details Hub'}
            {activeTab === 'agents' && 'Agent Command Directory'}
          </h2>
          {status && (
            <div className="header-status-group">
              <div className="header-status-badge">
                <span className={cn("status-dot", status.ollama ? "online" : "offline")} />
                <span>Ollama {status.ollama ? 'Connected' : 'Offline'}</span>
              </div>
              <div className="header-status-badge">
                <span className={cn("status-dot", status.privacy_mode ? "online" : "inactive")} />
                <span>Privacy: {status.privacy_mode ? 'On' : 'Off'}</span>
              </div>
            </div>
          )}
        </header>

        {/* Home Tab (Chat) */}
        {activeTab === 'home' && (
          <div className="chat-area">
            <AnimatePresence initial={false}>
              {messages.length === 0 && (
                <motion.div
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="welcome-container"
                >
                  <div className="welcome-icon-wrapper">
                    <Cpu />
                  </div>
                  <h1 className="welcome-title">How can I help you?</h1>
                  <p className="welcome-subtitle">
                    I'm your local AI operating system. I can manage your files, schedule tasks, send emails, and control your PC.
                  </p>
                </motion.div>
              )}

              {messages.map((msg, i) => (
                <motion.div
                  key={msg.id || i}
                  initial={{ opacity: 0, y: 20, scale: 0.98 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  className={cn("message-wrapper", msg.role === 'user' ? "user" : "assistant")}
                >
                  {msg.role === 'assistant' && msg.agent && (
                    <div className="agent-label">
                      <Cpu />
                      {msg.agent.replace('_AGENT', '')}
                    </div>
                  )}

                  <div className="message-bubble">
                    <div>{msg.content}</div>
                  </div>

                  {msg.pending_action && (
                    <div className="pending-action-card">
                      <div className="pending-action-info">
                        <div className="pending-action-icon-wrapper">
                          <AlertTriangle />
                        </div>
                        <span className="pending-action-text">{msg.pending_action.description}</span>
                      </div>
                      <div className="action-buttons-group">
                        <button
                          className="action-btn action-btn-confirm"
                          onClick={() => handleConfirm(true)}
                        >
                          <Check /> Confirm
                        </button>
                        <button
                          className="action-btn action-btn-cancel"
                          onClick={() => handleConfirm(false)}
                        >
                          <X /> Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </motion.div>
              ))}
            </AnimatePresence>

            {isLoading && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="loading-indicator"
              >
                <Loader2 className="animate-spin" />
                <span>Processing request...</span>
              </motion.div>
            )}
            <div ref={messagesEndRef} style={{ height: '16px' }} />
          </div>
        )}

        {/* Search Tab */}
        {activeTab === 'search' && (
          <div className="search-area">
            <div className="search-main-panel">
              <div className="search-bar-container">
                <input
                  type="text"
                  className="search-input"
                  placeholder="Search chat or ledger description..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                />
              </div>

              <div className="search-filter-tabs">
                <button
                  className={cn("filter-tab", searchFilter === 'all' && "active")}
                  onClick={() => setSearchFilter('all')}
                >
                  All ({allResults.length})
                </button>
                <button
                  className={cn("filter-tab", searchFilter === 'chat' && "active")}
                  onClick={() => setSearchFilter('chat')}
                >
                  Chat ({filteredChat.length})
                </button>
                <button
                  className={cn("filter-tab", searchFilter === 'ledger' && "active")}
                  onClick={() => setSearchFilter('ledger')}
                >
                  Ledger ({filteredLedger.length})
                </button>
              </div>

              <div className="search-results-list">
                {allResults.length === 0 ? (
                  <div className="no-selection-placeholder">
                    <Search />
                    <p>No results found for "{searchQuery}"</p>
                  </div>
                ) : (
                  allResults.map((item) => (
                    <div
                      key={item.id}
                      className={cn("search-item-card", selectedItem?.id === item.id && "selected")}
                      onClick={() => setSelectedItem(item)}
                    >
                      <div className="search-item-header">
                        <span className="search-item-type">{item.type}</span>
                        <span className="search-item-date">{item.date}</span>
                      </div>
                      <div className="search-item-title">{item.title}</div>
                      <div className="search-item-preview">{item.content}</div>
                    </div>
                  ))
                )}
              </div>
            </div>

            <div className="detail-view-panel">
              {selectedItem ? (
                <div>
                  <div className="detail-header">
                    <h3 className="detail-title">{selectedItem.title}</h3>
                    <div className="detail-meta">
                      <span>Type: {selectedItem.type.toUpperCase()}</span>
                      <span>•</span>
                      <span>Time: {selectedItem.date}</span>
                    </div>
                  </div>
                  <div className="detail-body">
                    {selectedItem.type === 'ledger' ? (
                      <div>
                        <p><strong>Action Description:</strong> {selectedItem.content}</p>
                        <p><strong>Timestamp:</strong> {selectedItem.raw.timestamp}</p>
                        {selectedItem.raw.agent && <p><strong>Handling Agent:</strong> {selectedItem.raw.agent}</p>}
                        {selectedItem.raw.payload && (
                          <div>
                            <p><strong>Audit Payload:</strong></p>
                            <pre style={{
                              background: 'rgba(0,0,0,0.3)',
                              padding: '12px',
                              borderRadius: '8px',
                              overflowX: 'auto',
                              fontSize: '12px'
                            }}>
                              {JSON.stringify(selectedItem.raw.payload, null, 2)}
                            </pre>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div>
                        <p><strong>Message Content:</strong></p>
                        <div style={{
                          background: 'rgba(255,255,255,0.03)',
                          padding: '16px',
                          borderRadius: '12px',
                          border: '1px solid rgba(255,255,255,0.05)'
                        }}>
                          {selectedItem.content}
                        </div>
                        {selectedItem.raw.agent && (
                          <p style={{ marginTop: '16px' }}>
                            <strong>Agent:</strong> {selectedItem.raw.agent.replace('_AGENT', '')}
                          </p>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="no-selection-placeholder">
                  <Database />
                  <p>Select an item from the list to view its full details and metadata</p>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Directory Tab */}
        {activeTab === 'agents' && (
          <div className="agents-directory">
            <div className="agents-grid">
              {status?.agents.map((agentKey) => {
                const cleanKey = agentKey.replace('_AGENT', '');
                const details = AGENT_DETAILS[cleanKey] || {
                  name: `${cleanKey} Agent`,
                  desc: "Local agent registry component serving custom intent automations.",
                  capabilities: ["intent routing", "task handling"]
                };

                return (
                  <div key={agentKey} className="agent-detail-card">
                    <div className="agent-card-header">
                      <div className="agent-card-icon">
                        <Cpu />
                      </div>
                      <h3 className="agent-card-title">{details.name}</h3>
                    </div>
                    <p className="agent-card-desc">{details.desc}</p>
                    <div className="agent-capabilities-list">
                      {details.capabilities.map((cap) => (
                        <span key={cap} className="agent-capability-tag">
                          {cap}
                        </span>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Input Area (ONLY visible in home tab) */}
        {activeTab === 'home' && (
          <div className="input-container">
            <form
              className="input-form"
              onSubmit={(e) => {
                e.preventDefault();
                sendMessage(input);
              }}
            >
              <input
                type="text"
                className="chat-input-field"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask BayBot to do something..."
                disabled={isLoading}
              />
              <button
                type="submit"
                className="send-button"
                disabled={isLoading || !input.trim()}
              >
                <Send />
              </button>
            </form>
          </div>
        )}

        {/* Footer Component */}
        <footer className="main-footer">
          <span className="footer-left">BayBot OS v1.0.0 • Local-first Intelligent Assistant</span>
          <span className="footer-right">Connected via Localhost</span>
        </footer>
      </main>
    </div>
  )
}

export default App
