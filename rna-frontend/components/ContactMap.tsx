"use client"
import { useEffect, useRef } from 'react'

export default function ContactMap({ coords }: { coords: number[][] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !coords || coords.length === 0) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const size = coords.length
    const pixelSize = canvas.width / size

    // Limpiar
    ctx.fillStyle = '#0f172a' // Slate 900
    ctx.fillRect(0, 0, canvas.width, canvas.height)

    // Dibujar matriz
    for (let i = 0; i < size; i++) {
      for (let j = 0; j < size; j++) {
        // Distancia Euclidiana
        const dist = Math.sqrt(
          Math.pow(coords[i][0] - coords[j][0], 2) +
          Math.pow(coords[i][1] - coords[j][1], 2) +
          Math.pow(coords[i][2] - coords[j][2], 2)
        )
        
        // Si están cerca (< 8 Angstroms), dibujar punto brillante
        if (dist < 12) {
          const intensity = Math.max(0, 1 - dist / 12)
          // Mapa de calor: Amarillo (cerca) -> Azul (lejos)
          ctx.fillStyle = `rgba(255, ${Math.floor(intensity * 255)}, 100, ${intensity})`
          ctx.fillRect(i * pixelSize, j * pixelSize, pixelSize, pixelSize)
        }
      }
    }
  }, [coords])

  return (
    <div className="bg-slate-900 border border-slate-800 p-4 rounded-xl aspect-square flex flex-col items-center justify-center">
      <canvas 
        ref={canvasRef} 
        width={300} 
        height={300} 
        className="w-full h-full rounded-lg bg-black cursor-crosshair"
      />
      <p className="text-[10px] text-slate-500 mt-2 font-mono uppercase">Distance Contact Map (&lt;12Å)</p>
    </div>
  )
}