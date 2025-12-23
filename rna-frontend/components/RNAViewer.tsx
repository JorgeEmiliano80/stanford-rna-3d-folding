"use client"
import { useMemo } from 'react'
import { Canvas } from '@react-three/fiber'
import { OrbitControls, Stars, Stage, Float, GizmoHelper, GizmoViewport, Center } from '@react-three/drei'
import { EffectComposer, Bloom, Vignette } from '@react-three/postprocessing'
import * as THREE from 'three'

function BackboneTrace({ coords }: { coords: number[][] }) {
  const curve = useMemo(() => {
    if (coords.length === 0) return null
    const vectors = coords.map(c => new THREE.Vector3(c[0], c[1], c[2]))
    return new THREE.CatmullRomCurve3(vectors, false, 'catmullrom', 0.2)
  }, [coords])

  if (!curve) return null

  return (
    <mesh castShadow receiveShadow>
      <tubeGeometry args={[curve, coords.length * 8, 0.15, 8, false]} />
      <meshPhysicalMaterial 
        color="#e0e7ff"      
        emissive="#4f46e5"   
        emissiveIntensity={2} 
        roughness={0.2}
        metalness={0.8}
        clearcoat={1}
      />
    </mesh>
  )
}

export default function RNAViewer({ coords }: { coords: number[][] }) {
  const getColor = (index: number, total: number) => {
    const color = new THREE.Color();
    color.setHSL(0.65 - (index / total) * 0.65, 1.0, 0.5);
    return color;
  };

  return (
    <div className="h-[650px] w-full bg-[#020617] rounded-3xl border border-slate-800 shadow-2xl relative overflow-hidden group">
      
      <Canvas shadows camera={{ position: [0, 0, 50], fov: 45 }} gl={{ antialias: false }}>
        <color attach="background" args={['#050505']} />
        
        {/* CORRECCIÓN: Eliminamos disableNormalPass para evitar el error de tipos */}
        <EffectComposer>
          <Bloom luminanceThreshold={1} mipmapBlur intensity={1.5} radius={0.4} />
          <Vignette eskil={false} offset={0.1} darkness={1.1} />
        </EffectComposer>

        <Stars radius={100} depth={50} count={2000} factor={4} saturation={0} fade speed={1} />
        
        <ambientLight intensity={0.5} />
        <spotLight position={[20, 20, 20]} angle={0.2} penumbra={1} intensity={1.5} castShadow />
        <pointLight position={[-10, -10, -10]} color="#4f46e5" intensity={2} />

        <Center top>
            <group>
              <BackboneTrace coords={coords} />
              {coords.map((c, i) => (
                <mesh key={i} position={[c[0], c[1], c[2]]}>
                  <sphereGeometry args={[0.2, 16, 16]} />
                  <meshStandardMaterial 
                    color={getColor(i, coords.length)} 
                    roughness={0.2}
                    emissive={getColor(i, coords.length)}
                    emissiveIntensity={0.5}
                  />
                </mesh>
              ))}
            </group>
        </Center>

        <OrbitControls makeDefault minDistance={1} maxDistance={200} autoRotate autoRotateSpeed={0.5} />
        <GizmoHelper alignment="bottom-right" margin={[80, 80]}>
          <GizmoViewport axisColors={['#ef4444', '#22c55e', '#3b82f6']} labelColor="white" />
        </GizmoHelper>
      </Canvas>
    </div>
  )
}