import React, { useState, useEffect } from 'react';
import axios from 'axios';
import {
  Search, Loader2, BookOpen, Zap, ShieldCheck,
  ChevronRight, Download, Settings, X, ArrowRight
} from 'lucide-react';
import ForceGraph2D from 'react-force-graph-2d';
import { motion, AnimatePresence } from 'framer-motion';
import './App.css';

const API_BASE = window.location.port === '5173'
  ? 'http://localhost:8000'
  : window.location.origin;

const SAMPLE_QUERIES = [
  "Which standard covers Ordinary Portland Cement?",
  "Setting up a solid concrete block manufacturing unit",
  "What IS standard applies to fly ash bricks?",
  "Requirements for reinforced concrete pipes for drainage",
];

const INTENT_MAP = {
  standard_lookup: {
    label: "Standard Lookup",
    desc: "Direct reference detected. Prioritizing exact keyword matches."
  },
  product_desc: {
    label: "Product Description",
    desc: "Natural language product description detected. Using semantic and lexical hybrid search."
  },
  compliance: {
    label: "Compliance Inquiry",
    desc: "Searching for regulatory requirements and governance standards."
  },
  material_inquiry: {
    label: "Material Inquiry",
    desc: "General inquiry about material specifications. Using balanced hybrid retrieval."
  }
};

// simple spring preset
const spring = { type: 'spring', stiffness: 320, damping: 28 };

const listVariants = {
  hidden: {},
  show: { transition: { staggerChildren: 0.08 } },
};
const itemVariants = {
  hidden: { opacity: 0, y: 18 },
  show: { opacity: 1, y: 0, transition: spring },
};

export default function App() {
  const [query, setQuery]     = useState('');
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [rationale, setRationale]     = useState(null);
  const [rationaleLoading, setRationaleLoading] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [apiKey, setApiKey]   = useState('');

  useEffect(() => {
    const saved = localStorage.getItem('groq_api_key');
    if (saved) setApiKey(saved);
  }, []);

  const saveKey = (k) => {
    setApiKey(k);
    localStorage.setItem('groq_api_key', k);
  };

  async function runSearch(q) {
    if (!q.trim()) return;
    setLoading(true);
    setResults(null);
    setRationale(null);

    try {
      const { data } = await axios.post(`${API_BASE}/api/search`, { query: q, top_k: 5 });
      setResults(data);
      loadRationale(q, data.primary);
    } catch {
      alert('Search failed. Make sure the backend is running on port 8000.');
    } finally {
      setLoading(false);
    }
  }

  async function loadRationale(q, primary) {
    setRationaleLoading(true);
    try {
      const { data } = await axios.post(`${API_BASE}/api/rationale`, {
        query: q,
        primary_results: primary,
      });
      setRationale(data);
    } catch {
      // silent — rationale is a nice-to-have, not critical
    } finally {
      setRationaleLoading(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    runSearch(query);
  }

  function buildGraphData() {
    if (!results) return { nodes: [], links: [] };
    const nodes = [], links = [], seen = new Set();

    function addNode(id, label, group, size) {
      if (!seen.has(id)) {
        nodes.push({ id, name: `${id}: ${label}`, group, val: size });
        seen.add(id);
      }
    }

    results.primary.forEach(s => {
      addNode(s.standard_id, s.title, 1, 10);
      (s.references || []).forEach(ref => {
        addNode(ref, 'Reference', 2, 4);
        links.push({ source: s.standard_id, target: ref });
      });
    });

    results.related.forEach(s => {
      addNode(s.standard_id, s.title, 3, 7);
      if (results.primary[0])
        links.push({ source: results.primary[0].standard_id, target: s.standard_id });
    });

    return { nodes, links };
  }

  function handleNodeClick(node) {
    if (!node.id.startsWith('IS')) return;
    const q = `Requirements for ${node.id}`;
    setQuery(q);
    runSearch(q);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function exportReport() {
    if (!results) return;
    let md = `# ManakSetu Compliance Report\n\n`;
    md += `**Query:** ${results.query}\n`;
    md += `**Confidence:** ${Math.round(results.confidence * 100)}%\n\n`;

    if (rationale?.rationale) {
      md += `## AI Analysis\n${rationale.rationale}\n\n`;
      if (rationale.checklist?.length) {
        md += `## Action Checklist\n`;
        rationale.checklist.forEach(i => { md += `- [ ] ${i}\n`; });
        md += '\n';
      }
    }

    md += `## Recommended Standards\n`;
    results.primary.forEach(s => {
      md += `### ${s.standard_id}: ${s.title}\n`;
      md += `**Rank:** #${s.rank} | **Authority Score:** ${s.authority}\n\n`;
      md += `${s.scope}\n\n`;
    });

    const blob = new Blob([md], { type: 'text/markdown' });
    const url  = URL.createObjectURL(blob);
    const a    = document.createElement('a');
    a.href     = url;
    a.download = `compliance_report_${Date.now()}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const hasResults = results && !loading;

  return (
    <div className="min-h-screen bg-[#F5F4F0]">
      {/* ── Navbar ─────────────────────────────────────── */}
      <header className="sticky top-0 z-20 bg-white border-b border-[#E2DDD5] shadow-sm">
        <div className="max-w-7xl mx-auto px-6 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <img src="/logo.png" alt="ManakSetu" className="h-9 w-9 object-contain" />
            <div>
              <h1 className="text-lg font-extrabold text-[#1A2E4A] leading-none tracking-tight">
                Manak<span className="text-[#E87722]">Setu</span>
              </h1>
              <p className="text-[10px] text-[#9B9080] font-medium tracking-widest uppercase">
                BIS Standards Navigator
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {hasResults && (
              <button onClick={exportReport} className="btn-ghost flex items-center gap-2 px-4 py-2">
                <Download className="w-4 h-4" />
                Export PDF
              </button>
            )}
            <button
              onClick={() => setShowSettings(s => !s)}
              className="btn-ghost p-2 rounded-xl"
              aria-label="Settings"
            >
              {showSettings ? <X className="w-5 h-5" /> : <Settings className="w-5 h-5" />}
            </button>
          </div>
        </div>
      </header>

      {/* ── Settings Dropdown ──────────────────────────── */}
      <AnimatePresence>
        {showSettings && (
          <motion.div
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            className="fixed top-16 right-6 z-30 bg-white border border-[#E2DDD5] rounded-2xl shadow-xl p-6 w-80"
          >
            <h3 className="text-sm font-bold text-[#1A2E4A] mb-3 uppercase tracking-wider">
              Configuration
            </h3>
            <label className="block text-xs text-[#9B9080] mb-1">
              Groq API Key — enables AI rationale
            </label>
            <input
              type="password"
              placeholder="gsk_..."
              value={apiKey}
              onChange={e => saveKey(e.target.value)}
              className="w-full border border-[#E2DDD5] rounded-xl px-3 py-2 text-sm text-[#1A2E4A]
                         focus:outline-none focus:border-[#E87722] mb-2"
            />
            <p className="text-[11px] text-[#9B9080]">
              Key is stored in your browser only. Set <code>GROQ_API_KEY</code> in backend env for production.
            </p>
          </motion.div>
        )}
      </AnimatePresence>

      <main className="max-w-7xl mx-auto px-6 pb-24">

        {/* ── Hero / Search Section ──────────────────────── */}
        <motion.div
          layout
          className={`w-full mx-auto transition-all duration-500 ${hasResults ? 'max-w-3xl pt-8 pb-10' : 'max-w-2xl pt-20 pb-6'}`}
        >
          <AnimatePresence>
            {!hasResults && !loading && (
              <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="text-center mb-8"
              >
                <div className="flex justify-center mb-4">
                  <img src="/logo.png" alt="" className="h-14 w-14 object-contain" />
                </div>
                <h2 className="text-4xl font-extrabold text-[#1A2E4A] mb-3 tracking-tight">
                  Find the Right BIS Standard.<br />
                  <span className="text-[#E87722]">In under 100ms.</span>
                </h2>
                <p className="text-[#9B9080] text-base max-w-lg mx-auto">
                  Describe your product or material in plain English. ManakSetu maps it to
                  the correct Indian Standard so you don't have to read 560 summaries.
                </p>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Search bar */}
          <form onSubmit={handleSubmit} className="relative">
            <Search className="absolute left-4 top-1/2 -translate-y-1/2 w-5 h-5 text-[#9B9080] pointer-events-none" />
            <input
              type="text"
              value={query}
              onChange={e => setQuery(e.target.value)}
              placeholder="e.g. Which standard covers fly ash bricks?"
              className="search-input pl-12 pr-36 py-4 text-base"
              required
            />
            <button
              type="submit"
              disabled={loading}
              className="btn-primary absolute right-2 top-1/2 -translate-y-1/2 px-5 py-2.5 flex items-center gap-2 text-sm"
            >
              {loading
                ? <Loader2 className="w-4 h-4 animate-spin" />
                : <><span>Search</span><ArrowRight className="w-4 h-4" /></>
              }
            </button>
          </form>

          {/* Sample queries */}
          <AnimatePresence>
            {!hasResults && !loading && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1, transition: { delay: 0.3 } }}
                exit={{ opacity: 0 }}
                className="flex flex-wrap gap-2 mt-4 justify-center"
              >
                {SAMPLE_QUERIES.map((q, i) => (
                  <button
                    key={i}
                    className="sample-chip"
                    onClick={() => { setQuery(q); runSearch(q); }}
                  >
                    {q}
                  </button>
                ))}
              </motion.div>
            )}
          </AnimatePresence>
        </motion.div>

        {/* ── Skeleton loader ───────────────────────────── */}
        {loading && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 mt-2">
            <div className="lg:col-span-7 space-y-4">
              <div className="card p-5">
                <div className="skeleton h-4 w-40 mb-3" />
                <div className="skeleton h-6 w-24" />
              </div>
              {[1, 2, 3].map(i => (
                <div key={i} className="card p-6 space-y-3">
                  <div className="skeleton h-5 w-28" />
                  <div className="skeleton h-6 w-64" />
                  <div className="skeleton h-4 w-full" />
                  <div className="skeleton h-4 w-5/6" />
                </div>
              ))}
            </div>
            <div className="lg:col-span-5 space-y-4">
              <div className="skeleton h-[380px] w-full rounded-2xl" />
              <div className="card p-5 space-y-3">
                <div className="skeleton h-5 w-40" />
                <div className="skeleton h-4 w-full" />
                <div className="skeleton h-4 w-5/6" />
              </div>
            </div>
          </div>
        )}

        {/* ── Results ──────────────────────────────────── */}
        {hasResults && (
          <motion.div
            variants={listVariants}
            initial="hidden"
            animate="show"
            className="grid grid-cols-1 lg:grid-cols-12 gap-6"
          >
            {/* Left: main results */}
            <div className="lg:col-span-7 space-y-5">

              {/* Confidence bar */}
              <motion.div variants={itemVariants} className="card p-5 flex items-center gap-4">
                <div className="p-2.5 bg-[#E87722]/10 rounded-xl">
                  <ShieldCheck className="w-5 h-5 text-[#E87722]" />
                </div>
                <div className="flex-1">
                  <p className="text-xs font-semibold text-[#9B9080] uppercase tracking-wider mb-1.5">
                    Retrieval Confidence
                  </p>
                  <div className="flex items-center gap-3">
                    <div className="flex-1 h-2 bg-[#E2DDD5] rounded-full overflow-hidden">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${results.confidence * 100}%` }}
                        transition={{ duration: 0.8, ease: 'easeOut' }}
                        className="h-full bg-[#E87722] rounded-full"
                      />
                    </div>
                    <span className="text-sm font-bold text-[#1A2E4A] w-10 text-right">
                      {Math.round(results.confidence * 100)}%
                    </span>
                  </div>
                </div>
                <div className="flex flex-col items-end gap-1">
                  <div className="badge-navy text-[10px] whitespace-nowrap">
                    {INTENT_MAP[results.intent]?.label || results.intent}
                  </div>
                  <p className="text-[9px] text-[#9B9080] text-right max-w-[120px] leading-tight italic">
                    {INTENT_MAP[results.intent]?.desc}
                  </p>
                </div>
              </motion.div>

              {/* AI rationale */}
              <AnimatePresence mode="wait">
                {rationaleLoading && (
                  <motion.div
                    key="rat-loading"
                    initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
                    className="card p-6 flex items-center gap-3 text-sm text-[#9B9080]"
                  >
                    <Loader2 className="w-4 h-4 animate-spin text-[#E87722]" />
                    Generating AI compliance analysis…
                  </motion.div>
                )}
                {!rationaleLoading && rationale && (
                  <motion.div
                    key="rat-result"
                    variants={itemVariants}
                    className="card p-6 border-l-4 border-l-[#E87722]"
                  >
                    <div className="flex items-center gap-2 mb-3">
                      <Zap className="w-5 h-5 text-[#E87722]" />
                      <h3 className="font-bold text-[#1A2E4A] text-base">AI Compliance Analysis</h3>
                    </div>
                    <p className="text-sm text-[#4A3C2E] leading-relaxed mb-4">
                      {rationale.rationale}
                    </p>
                    {rationale.checklist?.length > 0 && (
                      <div className="bg-[#F5F4F0] rounded-xl p-4">
                        <p className="text-xs font-bold text-[#9B9080] uppercase tracking-wider mb-3">
                          Action Checklist
                        </p>
                        <ul className="space-y-2">
                          {rationale.checklist.map((item, i) => (
                            <li key={i} className="flex items-start gap-2 text-sm text-[#1A2E4A]">
                              <ChevronRight className="w-4 h-4 text-[#E87722] flex-shrink-0 mt-0.5" />
                              {item}
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Standard cards */}
              <div className="space-y-3">
                <h2 className="font-bold text-[#1A2E4A] text-base px-1">
                  Top Recommended Standards
                </h2>
                {results.primary.map((s, i) => (
                  <motion.div key={s.standard_id} variants={itemVariants} className="result-card p-6">
                    <div className="flex items-start justify-between gap-3 mb-3">
                      <div className="flex flex-wrap gap-2">
                        <span className="badge-orange">#{s.rank} Match</span>
                        {s.authority > 0 && (
                          <span className="badge-green">
                            Authority {s.authority.toFixed(3)}
                          </span>
                        )}
                      </div>
                    </div>
                    <h3 className="text-lg font-extrabold text-[#1A2E4A] mb-1">
                      {s.standard_id}
                    </h3>
                    <p className="text-sm font-semibold text-[#4A3C2E] mb-3">{s.title}</p>
                    <p className="text-sm text-[#9B9080] leading-relaxed">{s.scope}</p>
                    {s.references?.length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-1.5">
                        {s.references.slice(0, 5).map(ref => (
                          <button
                            key={ref}
                            onClick={() => { const q = `Requirements for ${ref}`; setQuery(q); runSearch(q); }}
                            className="text-[10px] font-medium px-2.5 py-1 rounded-full bg-[#1A2E4A]/5
                                       text-[#1A2E4A]/60 hover:bg-[#E87722]/10 hover:text-[#E87722]
                                       border border-[#E2DDD5] transition-colors"
                          >
                            {ref}
                          </button>
                        ))}
                      </div>
                    )}
                  </motion.div>
                ))}
              </div>

            </div>

            {/* Right: graph + gaps */}
            <div className="lg:col-span-5 space-y-5">

              {/* Citation graph */}
              <motion.div variants={itemVariants} className="sidebar-panel">
                <div className="px-5 py-3 border-b border-[#E2DDD5] flex items-center justify-between">
                  <h3 className="text-sm font-bold text-[#1A2E4A]">Citation Network</h3>
                  <span className="text-[10px] bg-[#E87722]/10 text-[#E87722] border border-[#E87722]/20
                                   px-2 py-0.5 rounded-full font-semibold uppercase tracking-wider">
                    Click nodes to explore
                  </span>
                </div>
                <div className="h-[360px] bg-[#F9F8F5]">
                  <ForceGraph2D
                    graphData={buildGraphData()}
                    width={500}
                    height={360}
                    nodeLabel="name"
                    nodeColor={n => n.group === 1 ? '#E87722' : n.group === 3 ? '#1A2E4A' : '#B8B0A6'}
                    nodeRelSize={5}
                    linkColor={() => 'rgba(26,46,74,0.15)'}
                    backgroundColor="#F9F8F5"
                    onNodeClick={handleNodeClick}
                  />
                </div>
              </motion.div>

              {/* Compliance gaps */}
              {results.related?.length > 0 && (
                <motion.div variants={itemVariants} className="sidebar-panel">
                  <div className="px-5 py-3 border-b border-[#E2DDD5]">
                    <h3 className="text-sm font-bold text-[#1A2E4A]">Compliance Gaps Found</h3>
                    <p className="text-xs text-[#9B9080] mt-0.5">
                      Standards you may also need to comply with
                    </p>
                  </div>
                  <div className="p-4 space-y-3">
                    {results.related.map((rel, i) => (
                      <button
                        key={i}
                        onClick={() => { const q = `Requirements for ${rel.standard_id}`; setQuery(q); runSearch(q); }}
                        className="w-full text-left bg-[#F5F4F0] hover:bg-[#E87722]/5
                                   border border-[#E2DDD5] hover:border-[#E87722]/30
                                   rounded-xl p-4 transition-colors"
                      >
                        <div className="flex items-center justify-between mb-1">
                          <span className="text-sm font-bold text-[#1A2E4A]">{rel.standard_id}</span>
                          <ChevronRight className="w-4 h-4 text-[#9B9080]" />
                        </div>
                        <p className="text-xs text-[#4A3C2E] font-medium mb-1 line-clamp-2">
                          {rel.title}
                        </p>
                        <p className="text-[11px] text-[#9B9080] italic">{rel.reason}</p>
                      </button>
                    ))}
                  </div>
                </motion.div>
              )}

            </div>
          </motion.div>
        )}

      </main>

      {/* ── Footer ─────────────────────────────────────── */}
      <footer className="border-t border-[#E2DDD5] bg-white py-4 text-center">
        <p className="text-xs text-[#9B9080]">
          ManakSetu · BIS Hackathon 2026 · Built with hybrid BM25 + TF-IDF + Dense retrieval
        </p>
      </footer>
    </div>
  );
}
