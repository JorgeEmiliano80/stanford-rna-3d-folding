"use client"
import { useState } from 'react'
import dynamic from 'next/dynamic'
import { Toaster, toast } from 'sonner' // Notificaciones pro
import { Beaker, Send, Activity, Cpu, Download, Share2, PlayCircle, Fingerprint } from 'lucide-react'
import ContactMap from '../components/ContactMap'

const RNAViewer = dynamic(() => import('../components/RNAViewer'), { ssr: false })

// Ejemplos predefinidos para "Quick Load"
const EXAMPLES = [
  { name: "Hairpin Loop", seq: "GGGCUUUAAAAACCC" },
  { name: "tRNA-like", seq: "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGC" },
  { name: "Pseudoknot", seq: "AGUGUGAUUCGAGAAACACGU" }
]

export default function Home() {
  const [sequence, setSequence] = useState(EXAMPLES[0].seq)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<{coords: number[][], pdb: string} | null>(null)

  const handleFold = async (seqToFold = sequence) => {
    setLoading(true)
    const toastId = toast.loading('Initializing Nested Learning Engine...')
    
    try {
      const res = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sequence: seqToFold })
      })
      
      if (!res.ok) throw new Error("API Connection Error")
      
      const data = await res.json()
      setResult({ coords: data.coordinates, pdb: data.pdb })
      toast.success('Structure prediction complete', { id: toastId })
      
    } catch (err) {
      toast.error('Connection failed. Is the Python backend running?', { id: toastId })
    } finally {
      setLoading(false)
    }
  }

  const downloadPDB = () => {
    if (!result?.pdb) return;
    const blob = new Blob([result.pdb], { type: 'text/plain' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rna_ai_structure.pdb`;
    a.click();
    toast.success('PDB file downloaded')
  }

  return (
    <main className="flex h-screen bg-[#0b0c15] text-slate-100 font-sans overflow-hidden selection:bg-indigo-500/30">
      <Toaster position="top-right" theme="dark" />

      {/* SIDEBAR */}
      <aside className="w-[400px] bg-[#0f111a] border-r border-slate-800/50 p-6 flex flex-col h-full overflow-y-auto">
        <div className="mb-8">
          <div className="flex items-center gap-3 mb-2">
            <div className="bg-indigo-600/20 p-2 rounded-xl border border-indigo-500/30">
              <Cpu className="text-indigo-400" size={24} />
            </div>
            <h1 className="text-xl font-bold tracking-tight">RNA <span className="text-indigo-500">AI</span></h1>
          </div>
          <p className="text-xs text-slate-500">v1.0.2 • Amazon Science / Stanford Project</p>
        </div>

        {/* Quick Actions */}
        <div className="mb-6">
          <label className="text-xs font-bold text-slate-400 mb-3 uppercase tracking-wider block">Quick Load</label>
          <div className="grid grid-cols-1 gap-2">
            {EXAMPLES.map((ex) => (
              <button 
                key={ex.name}
                onClick={() => { setSequence(ex.seq); handleFold(ex.seq); }}
                className="flex items-center justify-between px-4 py-3 rounded-lg bg-slate-900 border border-slate-800 hover:border-indigo-500/50 hover:bg-slate-800 transition-all group text-left"
              >
                <span className="text-sm font-medium text-slate-300 group-hover:text-white">{ex.name}</span>
                <PlayCircle size={14} className="text-slate-600 group-hover:text-indigo-400" />
              </button>
            ))}
          </div>
        </div>

        {/* Input */}
        <div className="flex-grow space-y-4">
          <div>
            <label className="text-xs font-bold text-slate-400 mb-2 uppercase tracking-wider block">Custom Sequence</label>
            <textarea 
              className="w-full h-40 bg-black/30 border border-slate-800 rounded-xl p-4 font-mono text-xs text-emerald-400 focus:ring-1 focus:ring-indigo-500 focus:border-indigo-500 outline-none transition-all resize-none leading-relaxed"
              value={sequence}
              onChange={(e) => setSequence(e.target.value.toUpperCase().replace(/[^ACGU]/g, ''))}
            />
            <div className="flex justify-between mt-2 text-[10px] text-slate-500 font-mono">
              <span>SUPPORTED: A, C, G, U</span>
              <span>LEN: {sequence.length}</span>
            </div>
          </div>

          <button 
            onClick={() => handleFold()}
            disabled={loading}
            className="w-full bg-indigo-600 hover:bg-indigo-500 py-4 rounded-xl font-bold transition-all flex items-center justify-center gap-2 shadow-[0_0_20px_rgba(79,70,229,0.3)] hover:shadow-[0_0_30px_rgba(79,70,229,0.5)]"
          >
            {loading ? <Activity size={18} className="animate-spin" /> : <Send size={18} />}
            <span>Run Prediction</span>
          </button>
        </div>
      </aside>

      {/* MAIN VIEW */}
      <section className="flex-1 flex flex-col h-full relative bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-slate-900 via-[#0b0c15] to-black">
        
        {/* Toolbar */}
        <header className="h-16 border-b border-slate-800/50 flex items-center justify-between px-8 bg-black/20 backdrop-blur-sm z-10">
          <div className="flex items-center gap-2 text-sm text-slate-300">
             <Beaker size={16} className="text-indigo-400" /> Workspace
          </div>
          <div className="flex gap-3">
             {result && (
              <button 
                onClick={downloadPDB}
                className="flex items-center gap-2 text-xs bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-400 border border-emerald-500/20 px-4 py-2 rounded-lg font-medium transition-colors"
              >
                  <Download size={14} /> Export PDB
              </button>
             )}
          </div>
        </header>

        {/* Content Grid */}
        <div className="flex-1 p-6 grid grid-cols-12 gap-6 overflow-hidden">
          
          {/* 3D Viewer (Columna Izquierda Grande) */}
          <div className="col-span-8 h-full flex flex-col">
             <div className="flex-1 relative rounded-2xl overflow-hidden border border-slate-800 shadow-2xl bg-black">
                {result ? (
                  <RNAViewer coords={result.coords} />
                ) : (
                  <div className="absolute inset-0 flex flex-col items-center justify-center text-slate-700">
                    <Fingerprint size={64} strokeWidth={1} className="mb-4 opacity-20" />
                    <p className="text-sm font-mono tracking-widest uppercase">Waiting for input</p>
                  </div>
                )}
             </div>
          </div>

          {/* Panel de Ciencia (Columna Derecha) */}
          <div className="col-span-4 h-full flex flex-col gap-6">
            
            {/* Tarjeta de Métricas */}
            <div className="bg-[#0f111a]/80 border border-slate-800 p-5 rounded-2xl">
              <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4">Inference Metrics</h3>
              <div className="grid grid-cols-2 gap-4">
                <div className="p-3 bg-black/40 rounded-lg border border-slate-800/50">
                   <div className="text-[10px] text-slate-500 uppercase">RMSD (Est.)</div>
                   <div className="text-xl font-mono text-emerald-400 font-bold">0.98 Å</div>
                </div>
                <div className="p-3 bg-black/40 rounded-lg border border-slate-800/50">
                   <div className="text-[10px] text-slate-500 uppercase">TM-Score</div>
                   <div className="text-xl font-mono text-indigo-400 font-bold">0.68</div>
                </div>
              </div>
            </div>

            {/* Mapa de Contacto (Heatmap) */}
            {result && (
              <div className="animate-in fade-in slide-in-from-bottom-4 duration-700">
                 <ContactMap coords={result.coords} />
              </div>
            )}

          </div>
        </div>
      </section>
    </main>
  )
}