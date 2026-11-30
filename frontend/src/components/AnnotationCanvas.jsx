import React, { useEffect, useRef, useState } from 'react'
import { Stage, Layer, Image as KImage, Rect, Line, Circle, Text, Transformer, Path, Group, Label, Tag } from 'react-konva'

// Drawing surface. All coordinates are ORIGINAL IMAGE PIXELS (pixel-edge
// convention: the image spans 0..W x 0..H). The stage is scaled and moved for
// zoom/pan, so getRelativePointerPosition() already returns image coordinates.
// Shapes are kept inside the image here; the server validates again.

const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi)
const MIN_POLY_AREA = 1

export function polygonArea(pts) {
  let s = 0
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i]
    const [x2, y2] = pts[(i + 1) % pts.length]
    s += x1 * y2 - x2 * y1
  }
  return Math.abs(s) / 2
}

function useHtmlImage(url) {
  const [img, setImg] = useState(null)
  useEffect(() => {
    if (!url) return undefined
    const im = new window.Image()
    im.onload = () => setImg(im)
    im.src = url
    return () => { im.onload = null }
  }, [url])
  return img
}

function dedupe(points, eps) {
  const out = []
  for (const p of points) {
    const last = out[out.length - 1]
    if (!last || Math.hypot(p[0] - last[0], p[1] - last[1]) > eps) out.push(p)
  }
  if (out.length > 1 && Math.hypot(out[0][0] - out[out.length - 1][0], out[0][1] - out[out.length - 1][1]) <= eps) out.pop()
  return out
}

export function contoursToPath(contours) {
  return contours.map((c) => 'M' + c.points.map(([x, y]) => `${x} ${y}`).join('L') + 'Z').join(' ')
}

export default function AnnotationCanvas({
  imageUrl, imgW, imgH, annotations, classById, selectedKey, tool, panning, disabled,
  fitSignal, showLabels, sam, detections = [], onSelect, onCreate, onChange, onEditStart, onEditEnd, onPointerDown,
  onSamPrompt, onInvalid, maskOpacity = 0.18, onViewChange, zoomSignal,
}) {
  const wrapRef = useRef(null)
  const stageRef = useRef(null)
  const trRef = useRef(null)
  const selRectRef = useRef(null)
  const [size, setSize] = useState({ w: 800, h: 600 })
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const [draft, setDraft] = useState(null)
  const img = useHtmlImage(imageUrl)

  useEffect(() => {
    const ro = new ResizeObserver(([entry]) => {
      const r = entry.contentRect
      setSize({ w: Math.max(100, r.width), h: Math.max(100, r.height) })
    })
    ro.observe(wrapRef.current)
    return () => ro.disconnect()
  }, [])

  useEffect(() => {
    if (!imgW || !imgH) return
    const s = Math.min(size.w / imgW, size.h / imgH) * 0.97
    setView({ scale: s, x: (size.w - imgW * s) / 2, y: (size.h - imgH * s) / 2 })
  }, [imgW, imgH, size.w, size.h, fitSignal])

  useEffect(() => { setDraft(null) }, [tool])
  useEffect(() => { onViewChange?.(view.scale) }, [view.scale])

  // zoom buttons in the status bar: zoomSignal = { factor, n }
  useEffect(() => {
    if (!zoomSignal) return
    setView((v) => {
      const next = clamp(v.scale * zoomSignal.factor, 0.05, 40)
      const cx = size.w / 2, cy = size.h / 2
      return { scale: next, x: cx - ((cx - v.x) / v.scale) * next, y: cy - ((cy - v.y) / v.scale) * next }
    })
  }, [zoomSignal])

  useEffect(() => {
    const tr = trRef.current
    if (!tr) return
    const sel = annotations.find((a) => a.key === selectedKey)
    tr.nodes(sel && sel.kind === 'bbox' && tool === 'select' && selRectRef.current ? [selRectRef.current] : [])
    tr.getLayer()?.batchDraw()
  }, [selectedKey, annotations, tool])

  const finishPolygon = (points) => {
    const pts = dedupe(points, 0.5 / view.scale)
    if (pts.length < 3 || polygonArea(pts) < MIN_POLY_AREA) {
      onInvalid?.('A polygon needs at least 3 distinct points and a visible area.')
      setDraft(null)
      return
    }
    onCreate({ kind: 'polygon', polygon: pts })
    setDraft(null)
  }

  useEffect(() => {
    if (!draft || draft.type !== 'polygon') return undefined
    const onKey = (e) => {
      if (e.key === 'Enter') { finishPolygon(draft.points); e.stopPropagation(); e.preventDefault() }
      else if (e.key === 'Escape') { setDraft(null); e.stopPropagation() }
      else if (e.key === 'Backspace') {
        const pts = draft.points.slice(0, -1)
        setDraft(pts.length ? { ...draft, points: pts } : null)
        e.stopPropagation(); e.preventDefault()
      }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [draft, view.scale])

  const pointer = () => {
    const p = stageRef.current.getRelativePointerPosition()
    return [clamp(p.x, 0, imgW), clamp(p.y, 0, imgH)]
  }

  const handleMouseDown = (e) => {
    if (disabled || panning) return
    const button = e.evt.button
    if (tool === 'sam') {
      if (button !== 0 && button !== 2) return
      onPointerDown?.()
      const [x, y] = pointer()
      // left = object, right / Shift / Alt = not object; dragging draws a box prompt
      const negative = button === 2 || e.evt.shiftKey || e.evt.altKey
      setDraft({ type: 'sam', x0: x, y0: y, x1: x, y1: y, negative })
      return
    }
    if (button !== 0) return
    onPointerDown?.()
    const [x, y] = pointer()
    if (tool === 'box') {
      setDraft({ type: 'bbox', x0: x, y0: y, x1: x, y1: y })
    } else if (tool === 'polygon') {
      if (draft?.type === 'polygon') {
        const [fx, fy] = draft.points[0]
        if (draft.points.length >= 3 && Math.hypot(x - fx, y - fy) < 10 / view.scale) finishPolygon(draft.points)
        else setDraft({ ...draft, points: [...draft.points, [x, y]] })
      } else {
        setDraft({ type: 'polygon', points: [[x, y]], cursor: [x, y] })
      }
    } else if (tool === 'select') {
      const t = e.target
      if (t === t.getStage() || t.name() === 'bg') onSelect(null)
    }
  }

  const handleMouseMove = () => {
    if (!draft) return
    const [x, y] = pointer()
    if (draft.type === 'polygon') setDraft({ ...draft, cursor: [x, y] })
    else setDraft({ ...draft, x1: x, y1: y })
  }

  const handleMouseUp = () => {
    if (!draft) return
    const x = Math.min(draft.x0, draft.x1), y = Math.min(draft.y0, draft.y1)
    const w = Math.abs(draft.x1 - draft.x0), h = Math.abs(draft.y1 - draft.y0)
    const bigEnough = w * view.scale >= 6 && h * view.scale >= 6
    if (draft.type === 'bbox') {
      if (bigEnough) onCreate({ kind: 'bbox', x, y, w, h })
      setDraft(null)
    } else if (draft.type === 'sam') {
      if (bigEnough && !draft.negative) {
        onSamPrompt({ box: [x, y, x + w, y + h] })
      } else {
        onSamPrompt({ point: [draft.x0, draft.y0], label: draft.negative ? 0 : 1 })
      }
      setDraft(null)
    }
  }

  const handleDblClick = () => {
    if (draft?.type !== 'polygon' || draft.points.length < 2) return
    const [a, b] = draft.points.slice(-2)
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) < 6 / view.scale) finishPolygon(draft.points)
  }

  // Ctrl/Cmd + wheel (and a touchpad pinch, which browsers send as ctrl+wheel) zooms at the pointer;
  // a plain wheel or two-finger swipe moves the image, so a touchpad never zooms by accident.
  const handleWheel = (e) => {
    e.evt.preventDefault()
    if (e.evt.ctrlKey || e.evt.metaKey) {
      const p = stageRef.current.getPointerPosition()
      const old = view.scale
      const anchor = { x: (p.x - view.x) / old, y: (p.y - view.y) / old }
      const factor = Math.exp(-clamp(e.evt.deltaY, -50, 50) * 0.01)
      const next = clamp(old * factor, 0.05, 40)
      setView({ scale: next, x: p.x - anchor.x * next, y: p.y - anchor.y * next })
      return
    }
    const dx = e.evt.shiftKey && !e.evt.deltaX ? e.evt.deltaY : e.evt.deltaX
    const dy = e.evt.shiftKey && !e.evt.deltaX ? 0 : e.evt.deltaY
    setView((v) => ({ ...v, x: v.x - dx, y: v.y - dy }))
  }

  // keep moved shapes inside the image
  const clampBoxMove = (a, nx, ny) => ({ x: clamp(nx, 0, imgW - a.w), y: clamp(ny, 0, imgH - a.h) })
  const clampPolyShift = (pts, dx, dy) => {
    const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1])
    const cdx = clamp(dx, -Math.min(...xs), imgW - Math.max(...xs))
    const cdy = clamp(dy, -Math.min(...ys), imgH - Math.max(...ys))
    return pts.map(([x, y]) => [x + cdx, y + cdy])
  }

  const sw = 2 / view.scale
  const listening = tool === 'select' && !disabled
  const cursor = disabled ? 'not-allowed' : panning ? 'grab' : tool === 'select' ? 'default' : 'crosshair'

  return (
    <div ref={wrapRef} className="canvas-wrap" style={{ cursor }} onContextMenu={(e) => e.preventDefault()}>
      <Stage
        ref={stageRef}
        width={size.w} height={size.h}
        scaleX={view.scale} scaleY={view.scale} x={view.x} y={view.y}
        draggable={panning}
        onDragEnd={(e) => {
          if (e.target === stageRef.current) setView((v) => ({ ...v, x: e.target.x(), y: e.target.y() }))
        }}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onDblClick={handleDblClick}
        onWheel={handleWheel}
      >
        <Layer>
          {img && <KImage name="bg" image={img} width={imgW} height={imgH} />}

          {annotations.map((a) => {
            const color = classById[a.class_id]?.color || '#ffffff'
            const sel = a.key === selectedKey
            // accepted objects: thin solid outline + light fill; the selected one is stronger
            const alpha = Math.round(clamp(sel ? maskOpacity * 1.8 + 0.08 : maskOpacity, 0, 0.9) * 255)
            const common = {
              stroke: color, strokeWidth: sel ? sw * 1.9 : sw * 0.8,
              fill: color + alpha.toString(16).padStart(2, '0'), listening,
              onMouseDown: (e) => {
                if (tool !== 'select') return
                e.cancelBubble = true
                onPointerDown?.()
                onSelect(a.key)
              },
            }
            if (a.kind === 'mask') {
              return <Path key={a.key} data={contoursToPath(a.contours || [])} fillRule="evenodd" {...common} />
            }
            if (a.kind === 'bbox') {
              return (
                <Rect
                  key={a.key} ref={sel ? selRectRef : undefined}
                  x={a.x} y={a.y} width={a.w} height={a.h} {...common}
                  draggable={sel && listening}
                  onDragStart={() => onEditStart(a.key)}
                  onDragEnd={(e) => {
                    const p = clampBoxMove(a, e.target.x(), e.target.y())
                    e.target.position(p)
                    onChange(a.key, p)
                    onEditEnd(a.key, 'move')
                  }}
                  onTransformStart={() => onEditStart(a.key)}
                  onTransformEnd={(e) => {
                    const n = e.target
                    const x0 = clamp(n.x(), 0, imgW), y0 = clamp(n.y(), 0, imgH)
                    const x1 = clamp(n.x() + n.width() * n.scaleX(), 0, imgW)
                    const y1 = clamp(n.y() + n.height() * n.scaleY(), 0, imgH)
                    n.scaleX(1); n.scaleY(1)
                    if (x1 - x0 < 1 || y1 - y0 < 1) {
                      n.position({ x: a.x, y: a.y }); n.width(a.w); n.height(a.h)
                      onInvalid?.('A box must keep a visible width and height inside the image.')
                      return
                    }
                    n.position({ x: x0, y: y0 }); n.width(x1 - x0); n.height(y1 - y0)
                    onChange(a.key, { x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
                    onEditEnd(a.key, 'resize')
                  }}
                />
              )
            }
            return (
              <React.Fragment key={a.key}>
                <Line
                  points={a.polygon.flat()} closed {...common}
                  draggable={sel && listening}
                  onDragStart={() => onEditStart(a.key)}
                  onDragEnd={(e) => {
                    const dx = e.target.x(), dy = e.target.y()
                    e.target.position({ x: 0, y: 0 })
                    onChange(a.key, { polygon: clampPolyShift(a.polygon, dx, dy) })
                    onEditEnd(a.key, 'move')
                  }}
                />
                {sel && listening && a.polygon.map((p, i) => (
                  <Circle
                    key={i} x={p[0]} y={p[1]} radius={5 / view.scale}
                    fill="#ffffff" stroke={color} strokeWidth={sw} draggable
                    onMouseDown={(e) => { e.cancelBubble = true; onPointerDown?.() }}
                    onDragStart={() => onEditStart(a.key)}
                    onDragMove={(e) => {
                      const pts = a.polygon.slice()
                      const nx = clamp(e.target.x(), 0, imgW), ny = clamp(e.target.y(), 0, imgH)
                      e.target.position({ x: nx, y: ny })
                      pts[i] = [nx, ny]
                      onChange(a.key, { polygon: pts })
                    }}
                    onDragEnd={() => onEditEnd(a.key, 'vertex')}
                    onDblClick={(e) => {
                      e.cancelBubble = true
                      const pts = a.polygon.filter((_, j) => j !== i)
                      if (pts.length < 3 || polygonArea(pts) < MIN_POLY_AREA) {
                        onInvalid?.('A polygon needs at least 3 points.')
                        return
                      }
                      onEditStart(a.key)
                      onChange(a.key, { polygon: pts })
                      onEditEnd(a.key, 'vertex_delete')
                    }}
                  />
                ))}
              </React.Fragment>
            )
          })}

          {/* label tags: the selected object always, all objects when "show all labels" is on */}
          {annotations.filter((a) => showLabels || a.key === selectedKey).map((a) => (
            <Label key={'t' + a.key} x={a.x} y={Math.max(0, a.y - 18 / view.scale)} listening={false}>
              <Tag fill="rgba(25, 28, 27, 0.82)" cornerRadius={3 / view.scale}
                   stroke={classById[a.class_id]?.color || '#fff'} strokeWidth={1 / view.scale} />
              <Text text={classById[a.class_id]?.name || '?'} fontSize={12 / view.scale} padding={3 / view.scale}
                    fill="#ffffff" fontStyle={a.key === selectedKey ? 'bold' : 'normal'} />
            </Label>
          ))}

          {/* boxes proposed by the object finder, not yet outlined (not editable, not saved) */}
          {detections.map((d) => {
            const color = classById[d.class_id]?.color || '#ffffff'
            return (
              <Group key={'det' + d.uid} listening={false}>
                <Rect x={d.box[0]} y={d.box[1]} width={d.box[2]} height={d.box[3]} stroke={color}
                      strokeWidth={sw * 0.9} dash={[6 / view.scale, 4 / view.scale]} />
                {showLabels && <Label x={d.box[0]} y={d.box[1]}>
                  <Tag fill="rgba(25, 28, 27, 0.72)" />
                  <Text text={`${classById[d.class_id]?.name || d.query} ${d.score.toFixed(2)} · suggestion`}
                        fontSize={11 / view.scale} padding={2 / view.scale} fill="#ffffff" />
                </Label>}
              </Group>
            )
          })}

          {/* SAM suggestion and its prompt */}
          {sam?.suggestion && (
            <Path data={contoursToPath(sam.suggestion.contours)} fillRule="evenodd" fill="#36cfc966"
                  stroke="#36cfc9" strokeWidth={sw * 1.4} dash={[8 / view.scale, 4 / view.scale]} listening={false} />
          )}
          {sam?.box && (
            <Rect x={sam.box[0]} y={sam.box[1]} width={sam.box[2] - sam.box[0]} height={sam.box[3] - sam.box[1]}
                  stroke="#36cfc9" strokeWidth={sw} dash={[4 / view.scale, 4 / view.scale]} listening={false} />
          )}
          {sam?.points?.map((p, i) => (
            <Circle key={'sp' + i} x={p[0]} y={p[1]} radius={6 / view.scale}
                    fill={sam.labels[i] ? '#52c41a' : '#ff4d4f'} stroke="#ffffff" strokeWidth={sw} listening={false} />
          ))}

          {(draft?.type === 'bbox' || draft?.type === 'sam') && (
            <Rect x={Math.min(draft.x0, draft.x1)} y={Math.min(draft.y0, draft.y1)}
                  width={Math.abs(draft.x1 - draft.x0)} height={Math.abs(draft.y1 - draft.y0)}
                  stroke={draft.type === 'sam' ? '#36cfc9' : '#ffffff'} strokeWidth={sw}
                  dash={[6 / view.scale, 4 / view.scale]} listening={false} />
          )}
          {draft?.type === 'polygon' && (
            <>
              <Line points={[...draft.points.flat(), ...draft.cursor]} stroke="#ffffff"
                    strokeWidth={sw} dash={[6 / view.scale, 4 / view.scale]} listening={false} />
              {draft.points.map((p, i) => {
                // the first point grows when a click there would close the polygon
                const closes = i === 0 && draft.points.length >= 3 && draft.cursor
                  && Math.hypot(draft.cursor[0] - p[0], draft.cursor[1] - p[1]) < 10 / view.scale
                return (
                  <Circle key={i} x={p[0]} y={p[1]} radius={(closes ? 10 : i === 0 ? 6 : 4) / view.scale}
                          fill={i === 0 ? '#36cfc9' : '#ffffff'} stroke={closes ? '#ffffff' : undefined}
                          strokeWidth={closes ? 2 / view.scale : 0} listening={false} />
                )
              })}
            </>
          )}

          <Transformer
            ref={trRef} rotateEnabled={false} keepRatio={false} flipEnabled={false} ignoreStroke
            anchorSize={8} borderStroke="#ffffff"
            boundBoxFunc={(oldBox, newBox) => (newBox.width < 4 || newBox.height < 4 ? oldBox : newBox)}
          />
        </Layer>
      </Stage>
    </div>
  )
}
