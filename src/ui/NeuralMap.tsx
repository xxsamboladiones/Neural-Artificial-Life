import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  GitBranchPlus,
  Maximize2,
  RefreshCw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

export interface MapNeuron {
  id: string;
  label: string;
  kind: string;
  bias: number;
  z: number;
  activation: number;
}

export interface MapSynapse {
  id: string;
  source_id: string;
  target_id: string;
  weight: number;
  gradient: number;
  uses: number;
}

interface Point {
  x: number;
  y: number;
}

interface NeuralMapProps {
  neurons: MapNeuron[];
  synapses: MapSynapse[];
  selectedNeuronId: string | null;
  selectedSynapseId: string | null;
  signalEdges: Set<string>;
  onSelectNeuron: (id: string) => void;
  onSelectSynapse: (id: string) => void;
  onConnectNeurons: (
    sourceId: string,
    targetId: string,
    weight: number
  ) => Promise<void>;
  onRefresh: () => void;
}

const STORAGE_KEY = "neural-brain-node-positions-v1";

function loadSavedPositions(): Record<string, Point> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Record<string, Point>) : {};
  } catch {
    return {};
  }
}

export function NeuralMap({
  neurons,
  synapses,
  selectedNeuronId,
  selectedSynapseId,
  signalEdges,
  onSelectNeuron,
  onSelectSynapse,
  onConnectNeurons,
  onRefresh,
}: NeuralMapProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);

  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState<Point>({ x: 0, y: 0 });
  const [customPositions, setCustomPositions] = useState<Record<string, Point>>(
    () => loadSavedPositions()
  );

  const [connectMode, setConnectMode] = useState(false);
  const [connectSourceId, setConnectSourceId] = useState<string | null>(null);
  const [connectWeight, setConnectWeight] = useState("0.25");

  const dragRef = useRef<{
    type: "node" | "pan";
    nodeId?: string;
    startClientX: number;
    startClientY: number;
    startPos: Point;
    moved: boolean;
  } | null>(null);

  // Gera posições iniciais em espiral para neurônios ainda sem posição salva
  const positions = useMemo(() => {
    const map = new Map<string, Point>();
    neurons.forEach((n, i) => {
      const saved = customPositions[n.id];
      if (saved && Number.isFinite(saved.x) && Number.isFinite(saved.y)) {
        map.set(n.id, saved);
        return;
      }
      const angle = i * 2.39996; // ângulo áureo para distribuir sem sobreposição
      const radius = 38 + Math.sqrt(i + 1) * 32;
      map.set(n.id, {
        x: 240 + Math.cos(angle) * radius,
        y: 185 + Math.sin(angle) * radius,
      });
    });
    return map;
  }, [neurons, customPositions]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(customPositions));
    } catch {
      // ignora erro de quota
    }
  }, [customPositions]);

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const onNativeWheel = (e: WheelEvent) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      setZoom((z) =>
        Math.min(4, Math.max(0.25, Number((z * factor).toFixed(3))))
      );
    };
    svg.addEventListener("wheel", onNativeWheel, { passive: false });
    return () => svg.removeEventListener("wheel", onNativeWheel);
  }, []);

  function clientToSvgScale(): number {
    const svg = svgRef.current;
    if (!svg) return 1;
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return 1;
    return 480 / rect.width;
  }

  function handleCanvasPointerDown(e: React.PointerEvent<SVGSVGElement>) {
    if (e.button !== 0) return;
    (e.currentTarget as Element).setPointerCapture(e.pointerId);
    dragRef.current = {
      type: "pan",
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPos: { ...pan },
      moved: false,
    };
  }

  function handleNodePointerDown(
    e: React.PointerEvent<SVGGElement>,
    nodeId: string
  ) {
    e.stopPropagation();
    if (connectMode) return;
    const pos = positions.get(nodeId) ?? { x: 240, y: 185 };
    svgRef.current?.setPointerCapture(e.pointerId);
    dragRef.current = {
      type: "node",
      nodeId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPos: { ...pos },
      moved: false,
    };
  }

  function handlePointerMove(e: React.PointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (!drag) return;
    const dxScreen = e.clientX - drag.startClientX;
    const dyScreen = e.clientY - drag.startClientY;
    if (Math.hypot(dxScreen, dyScreen) > 3) {
      drag.moved = true;
    }

    const svgScale = clientToSvgScale();
    if (drag.type === "pan") {
      setPan({
        x: drag.startPos.x + dxScreen * svgScale,
        y: drag.startPos.y + dyScreen * svgScale,
      });
    } else if (drag.type === "node" && drag.nodeId) {
      const worldDx = (dxScreen * svgScale) / zoom;
      const worldDy = (dyScreen * svgScale) / zoom;
      const nextPos = {
        x: drag.startPos.x + worldDx,
        y: drag.startPos.y + worldDy,
      };
      setCustomPositions((prev) => ({
        ...prev,
        [drag.nodeId!]: nextPos,
      }));
    }
  }

  function handlePointerUp(e: React.PointerEvent<SVGSVGElement>) {
    const drag = dragRef.current;
    if (drag?.type === "node" && drag.nodeId && !drag.moved && !connectMode) {
      onSelectNeuron(drag.nodeId);
    }
    dragRef.current = null;
    try {
      if (svgRef.current?.hasPointerCapture(e.pointerId)) {
        svgRef.current.releasePointerCapture(e.pointerId);
      }
    } catch {
      // ignora
    }
  }

  async function handleNodeClickInConnectMode(nodeId: string) {
    if (!connectMode) return;
    if (!connectSourceId) {
      setConnectSourceId(nodeId);
      return;
    }
    if (connectSourceId === nodeId) {
      setConnectSourceId(null);
      return;
    }
    const w = Number(connectWeight);
    await onConnectNeurons(
      connectSourceId,
      nodeId,
      Number.isFinite(w) ? w : 0.25
    );
    setConnectSourceId(null);
    setConnectMode(false);
  }

  function resetView() {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  function resetLayout() {
    setCustomPositions({});
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignora
    }
    resetView();
  }

  const sourceLabel = connectSourceId
    ? neurons.find((n) => n.id === connectSourceId)?.label ?? ""
    : "";

  return (
    <>
      <div className="panel-head">
        <div>
          <span className="eyebrow">VISUALIZAÇÃO NEURAL</span>
          <h2>
            Mapa de Conexões & Sinais ({neurons.length} neurônios ·{" "}
            {synapses.length} sinapses)
          </h2>
        </div>
        <div className="map-toolbar">
          <button
            className="icon-btn"
            onClick={() => setZoom((z) => Math.min(4, Number((z * 1.2).toFixed(2))))}
            title="Zoom In (+)"
          >
            <ZoomIn size={15} />
          </button>
          <span className="zoom-badge">{Math.round(zoom * 100)}%</span>
          <button
            className="icon-btn"
            onClick={() => setZoom((z) => Math.max(0.25, Number((z * 0.82).toFixed(2))))}
            title="Zoom Out (-)"
          >
            <ZoomOut size={15} />
          </button>
          <button
            className="icon-btn"
            onClick={resetView}
            title="Centralizar visualização"
          >
            <Maximize2 size={15} />
          </button>
          <button
            className={`btn-secondary ${connectMode ? "btn-active" : ""}`}
            onClick={() => {
              setConnectMode((v) => !v);
              setConnectSourceId(null);
            }}
            title="Criar sinapse manual entre dois neurônios"
          >
            <GitBranchPlus size={14} />
            {connectMode ? "Cancelar" : "Conectar"}
          </button>
          <button className="icon-btn" onClick={onRefresh} title="Atualizar">
            <RefreshCw size={15} />
          </button>
        </div>
      </div>

      {connectMode && (
        <div className="connect-banner">
          <span>
            {!connectSourceId
              ? "Modo conexão manual: clique no neurônio de ORIGEM."
              : `Origem: "${sourceLabel}" — clique no neurônio de DESTINO.`}
          </span>
          <label>
            Peso inicial:
            <input
              value={connectWeight}
              onChange={(e) => setConnectWeight(e.target.value)}
            />
          </label>
        </div>
      )}

      <div className="graph-wrap">
        <svg
          ref={svgRef}
          viewBox="0 0 480 370"
          role="img"
          aria-label="Visualização das conexões neurais"
          onPointerDown={handleCanvasPointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          style={{ cursor: connectMode ? "crosshair" : "grab" }}
        >
          <defs>
            <marker
              id="arrow"
              viewBox="0 0 10 10"
              refX="14"
              refY="5"
              markerWidth="5"
              markerHeight="5"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#42d6a4" />
            </marker>
            <marker
              id="arrow-dim"
              viewBox="0 0 10 10"
              refX="14"
              refY="5"
              markerWidth="4"
              markerHeight="4"
              orient="auto-start-reverse"
            >
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#4a5f7d" />
            </marker>
          </defs>

          <g
            transform={`translate(${240 + pan.x}, ${185 + pan.y}) scale(${zoom}) translate(-240, -185)`}
          >
            {synapses.map((s) => {
              const a = positions.get(s.source_id);
              const b = positions.get(s.target_id);
              if (!a || !b) return null;
              const isSignal = signalEdges.has(`${s.source_id}->${s.target_id}`);
              const stroke =
                s.id === selectedSynapseId
                  ? "#ffffff"
                  : s.weight < 0
                    ? "#e06c75"
                    : isSignal || s.weight > 0.35
                      ? "#42d6a4"
                      : "#42516b";
              return (
                <line
                  key={s.id}
                  style={{ cursor: "pointer" }}
                  onPointerDown={(e) => e.stopPropagation()}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectSynapse(s.id);
                  }}
                  x1={a.x}
                  y1={a.y}
                  x2={b.x}
                  y2={b.y}
                  stroke={stroke}
                  strokeWidth={
                    s.id === selectedSynapseId
                      ? 3
                      : Math.max(0.6, Math.abs(s.weight) * 2.4)
                  }
                  opacity={
                    isSignal
                      ? 0.92
                      : Math.min(0.88, 0.22 + Math.abs(s.weight) * 0.45)
                  }
                  markerEnd={
                    isSignal || s.weight > 0.35
                      ? "url(#arrow)"
                      : "url(#arrow-dim)"
                  }
                >
                  <title>
                    Peso: {s.weight.toFixed(4)} | Usos: {s.uses} | Grad:{" "}
                    {s.gradient.toFixed(5)}
                  </title>
                </line>
              );
            })}

            {neurons.map((n) => {
              const pos = positions.get(n.id);
              if (!pos) return null;
              const selected = n.id === selectedNeuronId;
              const isConnectSource = n.id === connectSourceId;
              const active = n.activation > 0.1;
              return (
                <g
                  key={n.id}
                  className="node-group"
                  onPointerDown={(e) => handleNodePointerDown(e, n.id)}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (connectMode) {
                      void handleNodeClickInConnectMode(n.id);
                    }
                  }}
                >
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r={6 + n.activation * 5}
                    fill={
                      isConnectSource
                        ? "#f0b464"
                        : active
                          ? "#54e0ae"
                          : "#6e8ab5"
                    }
                    stroke={
                      isConnectSource || selected ? "#ffffff" : "none"
                    }
                    strokeWidth={isConnectSource || selected ? 2 : 0}
                    opacity={0.92}
                  />
                  <circle
                    cx={pos.x}
                    cy={pos.y}
                    r={11 + n.activation * 6}
                    fill="none"
                    stroke={
                      isConnectSource
                        ? "#f0b464"
                        : active
                          ? "#54e0ae"
                          : "#6e8ab5"
                    }
                    opacity={active || isConnectSource ? 0.4 : 0.18}
                  />
                  <text
                    x={pos.x}
                    y={pos.y - 11 - n.activation * 4}
                    textAnchor="middle"
                    fill="#b9c8db"
                    fontSize="8"
                    style={{ userSelect: "none", pointerEvents: "none" }}
                  >
                    {n.label.slice(0, 16)}
                  </text>
                  <title>
                    {n.label} · z={n.z.toFixed(3)} · ativação=
                    {n.activation.toFixed(3)} · bias={n.bias.toFixed(3)}
                  </title>
                </g>
              );
            })}

            {!neurons.length && (
              <text
                x="240"
                y="185"
                textAnchor="middle"
                fill="#8190a8"
                fontSize="11"
              >
                Aguardando primeiras experiências...
              </text>
            )}
          </g>
        </svg>
      </div>

      <div className="legend">
        <span>
          <i className="dot active" /> Ativo
        </span>
        <span>
          <i className="dot idle" /> Inativo
        </span>
        <span>Scroll = zoom · Arraste fundo = mover · Arraste neurônio = posicionar</span>
        <button className="link-btn" onClick={resetLayout}>
          Reorganizar nós
        </button>
      </div>
    </>
  );
}
