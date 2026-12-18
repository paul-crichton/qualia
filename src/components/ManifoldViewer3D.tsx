import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ConvexGeometry } from 'three/examples/jsm/geometries/ConvexGeometry.js';
import {
  BoundaryAnalysis,
  DiffusionGeometryResult,
  SheafNetwork,
  SheafSpectralAnalysis,
} from '../engine';

const HULL_PALETTE = [
  0x22d3ee, // cyan
  0x34d399, // emerald
  0xfbbf24, // amber
  0xa78bfa, // violet
  0xfb7185, // rose
  0x60a5fa, // blue
];

interface ManifoldViewer3DProps {
  network: SheafNetwork;
  analysis: SheafSpectralAnalysis;
  boundaries: BoundaryAnalysis;
  geometry: DiffusionGeometryResult;
  diffusionTau: number;
}

/** Map normalized local frustration in [0, 1] to cyan -> amber -> crimson */
function frustrationToColor(t: number): THREE.Color {
  const c = new THREE.Color();
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.5) {
    // cyan (#22d3ee) -> amber (#f59e0b)
    c.setHex(0x22d3ee).lerp(new THREE.Color(0xf59e0b), clamped * 2);
  } else {
    // amber (#f59e0b) -> crimson (#f43f5e)
    c.setHex(0xf59e0b).lerp(new THREE.Color(0xf43f5e), (clamped - 0.5) * 2);
  }
  return c;
}

export const ManifoldViewer3D: React.FC<ManifoldViewer3DProps> = ({
  network,
  analysis,
  boundaries,
  geometry,
  diffusionTau,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const dynamicGroupRef = useRef<THREE.Group | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);

  // Initialize Three.js scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x06080d);
    scene.fog = new THREE.FogExp2(0x06080d, 0.045);

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 400;

    const camera = new THREE.PerspectiveCamera(44, width / height, 0.05, 100);
    camera.position.set(3.2, 2.4, 4.1);

    const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.minDistance = 1.2;
    controls.maxDistance = 18;

    // Subtle scientific lighting
    const ambient = new THREE.AmbientLight(0xdbeafe, 0.7);
    scene.add(ambient);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.1);
    keyLight.position.set(5, 8, 6);
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
    rimLight.position.set(-6, -4, -5);
    scene.add(rimLight);

    // Subtle reference floor grid & origin axes
    const grid = new THREE.GridHelper(8, 16, 0x1e293b, 0x0f172a);
    grid.position.y = -1.6;
    scene.add(grid);

    const dynamicGroup = new THREE.Group();
    scene.add(dynamicGroup);

    sceneRef.current = scene;
    dynamicGroupRef.current = dynamicGroup;
    rendererRef.current = renderer;
    cameraRef.current = camera;
    controlsRef.current = controls;

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const resizeObserver = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const w = Math.max(1, entry.contentRect.width);
        const h = Math.max(1, entry.contentRect.height);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      }
    });
    resizeObserver.observe(container);

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      controls.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Rebuild dynamic 3D manifold meshes whenever geometry / state / boundaries update
  useEffect(() => {
    const group = dynamicGroupRef.current;
    if (!group) return;

    // Dispose previous children cleanly
    while (group.children.length > 0) {
      const child = group.children[0];
      group.remove(child);
      if ((child as THREE.Mesh).geometry) {
        (child as THREE.Mesh).geometry.dispose();
      }
      const mat = (child as THREE.Mesh).material;
      if (Array.isArray(mat)) {
        mat.forEach((m) => m.dispose());
      } else if (mat) {
        mat.dispose();
      }
    }

    if (network.nodes.length === 0) return;

    // Normalize scale softly so manifold fills ~2.2 unit radius while preserving relative separation
    const rawRadius = geometry.boundingRadius;
    const scaleFactor = rawRadius > 1e-4 ? Math.min(3.5, Math.max(1.2, 2.1 / rawRadius)) : 1.8;

    const pos3D = new Map<string, THREE.Vector3>();
    for (const node of network.nodes) {
      const p = geometry.positions.get(node.id) ?? [0, 0, 0];
      pos3D.set(
        node.id,
        new THREE.Vector3(p[0] * scaleFactor, p[1] * scaleFactor, p[2] * scaleFactor)
      );
    }

    // 1. Render Edges as colored LineSegments
    const edgePositions: number[] = [];
    const edgeColors: number[] = [];
    let maxEdgeE = 0.001;
    for (const val of analysis.edgeEnergies.values()) {
      if (val > maxEdgeE) maxEdgeE = val;
    }

    for (const edge of network.edges) {
      if (edge.weight <= 1e-4) continue;
      const p1 = pos3D.get(edge.source);
      const p2 = pos3D.get(edge.target);
      if (!p1 || !p2) continue;

      edgePositions.push(p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
      const eEnergy = analysis.edgeEnergies.get(edge.id) ?? 0;
      const normE = Math.min(1, eEnergy / (maxEdgeE + 0.15));
      const col = edge.isBridge
        ? new THREE.Color(0xfbbf24)
        : frustrationToColor(normE * 0.85);
      // Dim very weak edges
      const brightness = Math.min(1, 0.35 + edge.weight * 0.55);
      col.multiplyScalar(brightness);
      edgeColors.push(col.r, col.g, col.b, col.r, col.g, col.b);
    }

    if (edgePositions.length > 0) {
      const lineGeo = new THREE.BufferGeometry();
      lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(edgePositions, 3));
      lineGeo.setAttribute('color', new THREE.Float32BufferAttribute(edgeColors, 3));
      const lineMat = new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.72,
      });
      group.add(new THREE.LineSegments(lineGeo, lineMat));
    }

    // 2. Render Nodes colored by local curvature/frustration with state wave pulsing
    const sphereGeo = new THREE.SphereGeometry(0.11, 20, 16);
    const metaRingGeo = new THREE.TorusGeometry(0.17, 0.014, 8, 24);
    const maxFrust = Math.max(0.2, geometry.maxFrustration);

    for (const node of network.nodes) {
      const p = pos3D.get(node.id);
      if (!p) continue;
      const frust = geometry.nodeFrustrations.get(node.id) ?? 0;
      const normF = Math.min(1, frust / maxFrust);
      const col = frustrationToColor(normF);

      // Wave pulsing from deterministic state x_v(t)
      const re0 = node.state[0]?.re ?? 1;
      const im0 = node.state[0]?.im ?? 0;
      const phase = Math.atan2(im0, re0);
      const amp = Math.hypot(re0, im0);
      const pulse = 0.88 + 0.24 * (0.5 + 0.5 * Math.cos(phase)) * Math.min(1.4, amp);

      const mat = new THREE.MeshStandardMaterial({
        color: col,
        emissive: col,
        emissiveIntensity: 0.25 + 0.45 * (0.5 + 0.5 * Math.sin(phase)),
        roughness: 0.3,
        metalness: 0.2,
      });
      const mesh = new THREE.Mesh(sphereGeo.clone(), mat);
      mesh.position.copy(p);
      mesh.scale.setScalar(pulse);
      group.add(mesh);

      if (node.isMeta) {
        const ringMat = new THREE.MeshBasicMaterial({
          color: 0xe879f9,
          transparent: true,
          opacity: 0.9,
        });
        const ring = new THREE.Mesh(metaRingGeo.clone(), ringMat);
        ring.position.copy(p);
        ring.rotation.x = Math.PI * 0.35 + phase * 0.2;
        ring.rotation.y = phase * 0.3;
        group.add(ring);
      }
    }
    sphereGeo.dispose();
    metaRingGeo.dispose();

    // 3. Render Translucent Convex Bounding Hulls around each Spectrally Isolated Manifold S*
    const padOffsets = [
      new THREE.Vector3(0.24, 0, 0),
      new THREE.Vector3(-0.24, 0, 0),
      new THREE.Vector3(0, 0.24, 0),
      new THREE.Vector3(0, -0.24, 0),
      new THREE.Vector3(0, 0, 0.24),
      new THREE.Vector3(0, 0, -0.24),
    ];

    boundaries.manifolds.forEach((manifold, mIdx) => {
      if (manifold.nodeIds.length < 2) return;

      const hullPoints: THREE.Vector3[] = [];
      for (const nid of manifold.nodeIds) {
        const base = pos3D.get(nid);
        if (!base) continue;
        for (const off of padOffsets) {
          hullPoints.push(base.clone().add(off));
        }
      }

      if (hullPoints.length < 4) return;

      try {
        const hullGeo = new ConvexGeometry(hullPoints);
        const hullColor = HULL_PALETTE[mIdx % HULL_PALETTE.length];

        const hullMat = new THREE.MeshPhongMaterial({
          color: hullColor,
          transparent: true,
          opacity: 0.13,
          side: THREE.DoubleSide,
          depthWrite: false,
          shininess: 60,
        });
        group.add(new THREE.Mesh(hullGeo, hullMat));

        const edgesGeo = new THREE.EdgesGeometry(hullGeo, 18);
        const edgesMat = new THREE.LineBasicMaterial({
          color: hullColor,
          transparent: true,
          opacity: 0.42,
        });
        group.add(new THREE.LineSegments(edgesGeo, edgesMat));
      } catch {
        // Fallback if degenerate hull
      }
    });
  }, [network, analysis, boundaries, geometry]);

  return (
    <div className="relative w-full h-full bg-[#06080d] border-b border-slate-800/90 overflow-hidden">
      <div ref={containerRef} className="w-full h-full" />

      {/* Top-Left HUD */}
      <div className="absolute top-2.5 left-3 pointer-events-none flex flex-col gap-1">
        <div className="flex items-center gap-2">
          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-200">
            3D Diffusion Manifold
          </span>
          <span className="text-[10px] font-mono-num px-1.5 py-0.5 rounded border border-cyan-500/40 bg-cyan-500/10 text-cyan-300">
            {boundaries.manifoldCount === 1
              ? '1 Unified Manifold'
              : `${boundaries.manifoldCount} Isolated Manifolds`}
          </span>
        </div>
        <div className="text-[10px] font-mono-num text-slate-400">
          τ = {diffusionTau.toFixed(2)} · λ₀ = {analysis.frustrationFloor.toFixed(4)} · Procrustes-Aligned MDS
        </div>
      </div>

      {/* Top-Right Frustration Colorbar */}
      <div className="absolute top-2.5 right-3 pointer-events-none bg-[#080a0f]/80 border border-slate-800/80 px-2.5 py-1.5 rounded backdrop-blur-sm">
        <div className="text-[9px] uppercase tracking-wider text-slate-400 mb-1">
          Local Frustration
        </div>
        <div className="w-24 h-1.5 rounded bg-gradient-to-r from-cyan-400 via-amber-500 to-rose-500" />
        <div className="flex justify-between text-[9px] font-mono-num text-slate-500 mt-0.5">
          <span>0.0</span>
          <span>{geometry.maxFrustration.toFixed(2)}</span>
        </div>
      </div>

      {/* Bottom-Right Controls Hint */}
      <div className="absolute bottom-2 right-3 text-[10px] font-mono-num text-slate-500 pointer-events-none">
        Drag: Orbit · Scroll: Zoom · Right-Drag: Pan
      </div>
    </div>
  );
};
