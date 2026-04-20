/**
 * drawing_viewer.js
 * -----------------
 * Client-side drawing overlay manager for the Leaflet map.
 *
 * Handles three overlay strategies:
 *   A. Simple imageOverlay  — when only approximate bounds known
 *   B. Distortable image    — when ≥4 GCPs known; draggable corners
 *   C. Tile layer           — when transform finalised; best quality
 *
 * Also manages the split-view panel: drawing image on the left,
 * satellite map on the right, for side-by-side GCP picking.
 *
 * Dependencies: Leaflet, Leaflet.distortableImage (optional)
 */

class DrawingViewer {
  constructor(map, projectId) {
    this.map       = map;
    this.projectId = projectId;
    this.overlay   = null;       // current Leaflet overlay layer
    this.strategy  = 'none';
    this.opacity   = 0.6;

    // Split-view panel (drawing image for GCP clicking)
    this.splitPanel     = null;
    this.splitCanvas    = null;
    this.drawingNatW    = 0;
    this.drawingNatH    = 0;
    this.splitScale     = 1.0;
    this.pendingGCPDraw = null;  // {x, y} in drawing pixels, awaiting map click
  }

  // ─────────────────────────────────────────────────────────
  // Overlay management
  // ─────────────────────────────────────────────────────────

  async loadOverlay() {
    const boundsResp = await fetch(`/api/projects/${this.projectId}/drawing-bounds`);
    if (!boundsResp.ok) return;
    const bounds = await boundsResp.json();

    if (bounds.method === 'none' || !bounds.sw) {
      console.log('No transform yet; cannot show overlay.');
      return;
    }

    this._removeCurrentOverlay();

    const imgUrl = `/api/projects/${this.projectId}/drawing-image?t=${Date.now()}`;

    if (bounds.corners && typeof L.distortableImage !== 'undefined') {
      // Strategy B: distortable image with 4 corner handles
      this.overlay = L.distortableImageOverlay(imgUrl, {
        corners: [
          L.latLng(bounds.corners[0][0], bounds.corners[0][1]),  // NW
          L.latLng(bounds.corners[1][0], bounds.corners[1][1]),  // NE
          L.latLng(bounds.corners[3][0], bounds.corners[3][1]),  // SW
          L.latLng(bounds.corners[2][0], bounds.corners[2][1]),  // SE
        ],
        opacity:  this.opacity,
        mode:    'lock',
      }).addTo(this.map);
      this.strategy = 'distortable';

    } else {
      // Strategy A: simple image overlay
      const sw = L.latLng(bounds.sw[0], bounds.sw[1]);
      const ne = L.latLng(bounds.ne[0], bounds.ne[1]);
      this.overlay = L.imageOverlay(imgUrl, L.latLngBounds(sw, ne), {
        opacity:     this.opacity,
        interactive: false,
        className:   'drawing-overlay',
      }).addTo(this.map);
      this.strategy = 'image';
    }

    console.log(`Drawing overlay loaded (strategy: ${this.strategy})`);
  }

  loadTileOverlay() {
    this._removeCurrentOverlay();
    this.overlay = L.tileLayer(
      `/api/projects/${this.projectId}/drawing-tile/{z}/{x}/{y}.png`,
      { opacity: this.opacity, tms: false, maxZoom: 21 }
    ).addTo(this.map);
    this.strategy = 'tiles';
  }

  setOpacity(val) {
    this.opacity = val;
    if (!this.overlay) return;
    if (this.overlay.setOpacity) this.overlay.setOpacity(val);
    else if (this.overlay.getElement)
      this.overlay.getElement().style.opacity = val;
  }

  _removeCurrentOverlay() {
    if (this.overlay) {
      this.map.removeLayer(this.overlay);
      this.overlay = null;
    }
  }

  // ─────────────────────────────────────────────────────────
  // Split-view panel for GCP picking
  // ─────────────────────────────────────────────────────────

  openSplitPanel(onDrawingClick) {
    if (this.splitPanel) return;

    // Create left panel
    const panel = document.createElement('div');
    panel.id = 'split-panel';
    panel.style.cssText = `
      position: fixed; left: 320px; top: 48px;
      width: 45vw; height: calc(100vh - 48px);
      background: #0d1117; border-right: 2px solid #00e5c3;
      z-index: 2000; display: flex; flex-direction: column;
      box-shadow: 4px 0 20px rgba(0,229,195,0.15);
    `;

    const header = document.createElement('div');
    header.style.cssText = `
      background: #161b22; padding: 8px 12px; font-size: 11px;
      color: #00e5c3; font-weight: 700; letter-spacing: 0.1em;
      border-bottom: 1px solid #30363d; display: flex;
      align-items: center; gap: 10px; flex-shrink: 0;
    `;
    header.innerHTML = `
      <span>📐 DRAWING — CLICK A REFERENCE POINT</span>
      <button onclick="window._drawingViewer.closeSplitPanel()"
        style="margin-left:auto; background:#e05252; border:none; color:white;
               padding:3px 10px; border-radius:3px; cursor:pointer; font-size:11px;">
        ✕ CLOSE
      </button>
    `;

    const canvas = document.createElement('canvas');
    canvas.style.cssText = 'flex:1; cursor:crosshair; display:block;';

    panel.appendChild(header);
    panel.appendChild(canvas);
    document.body.appendChild(panel);

    this.splitPanel  = panel;
    this.splitCanvas = canvas;
    this._onDrawingClick = onDrawingClick;

    this._loadDrawingIntoCanvas();
    canvas.addEventListener('click', (e) => this._handleCanvasClick(e));
    canvas.addEventListener('mousemove', (e) => this._handleCanvasHover(e));

    window._drawingViewer = this;
  }

  closeSplitPanel() {
    if (this.splitPanel) {
      this.splitPanel.remove();
      this.splitPanel  = null;
      this.splitCanvas = null;
    }
  }

  async _loadDrawingIntoCanvas() {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = `/api/projects/${this.projectId}/drawing-image?max_width=3000&t=${Date.now()}`;

    img.onload = () => {
      const canvas = this.splitCanvas;
      if (!canvas) return;

      this.drawingNatW = img.naturalWidth;
      this.drawingNatH = img.naturalHeight;

      const rect = canvas.getBoundingClientRect();
      const cw = rect.width  || canvas.parentElement.clientWidth;
      const ch = rect.height || canvas.parentElement.clientHeight - 36;

      this.splitScale = Math.min(cw / img.naturalWidth, ch / img.naturalHeight);
      canvas.width  = Math.round(img.naturalWidth  * this.splitScale);
      canvas.height = Math.round(img.naturalHeight * this.splitScale);

      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      this._drawingImage = img;
      this._ctx = ctx;
    };
  }

  _handleCanvasClick(e) {
    if (!this.splitCanvas) return;
    const rect = this.splitCanvas.getBoundingClientRect();
    const cx = e.clientX - rect.left;
    const cy = e.clientY - rect.top;

    // Convert canvas coords → original image pixel coords
    const imgX = cx / this.splitScale;
    const imgY = cy / this.splitScale;

    // Draw crosshair on canvas
    const ctx = this._ctx;
    ctx.strokeStyle = '#00e5c3';
    ctx.lineWidth   = 2;
    ctx.beginPath();
    ctx.moveTo(cx - 12, cy);  ctx.lineTo(cx + 12, cy);
    ctx.moveTo(cx, cy - 12);  ctx.lineTo(cx, cy + 12);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, 6, 0, 2*Math.PI);
    ctx.strokeStyle = '#00e5c3';
    ctx.stroke();

    console.log(`Drawing click: pixel (${Math.round(imgX)}, ${Math.round(imgY)})`);
    this._onDrawingClick(Math.round(imgX), Math.round(imgY));
  }

  _handleCanvasHover(e) {
    if (!this.splitCanvas) return;
    const rect = this.splitCanvas.getBoundingClientRect();
    const imgX = Math.round((e.clientX - rect.left)  / this.splitScale);
    const imgY = Math.round((e.clientY - rect.top) / this.splitScale);

    const coordEl = document.getElementById('cursor-coords');
    if (coordEl) coordEl.textContent = `Drawing: (${imgX}, ${imgY})`;
  }

  // Re-draw known GCPs on the canvas
  redrawGCPs(gcps) {
    if (!this._ctx || !this._drawingImage) return;
    const ctx  = this._ctx;
    const cvs  = this.splitCanvas;
    const sc   = this.splitScale;

    // Redraw base image
    ctx.drawImage(this._drawingImage, 0, 0, cvs.width, cvs.height);

    gcps.forEach((g, i) => {
      const cx = g.image_x * sc;
      const cy = g.image_y * sc;
      const col = g.residual_m === null  ? '#ffff00'
                : g.residual_m < 2       ? '#3fb950'
                : g.residual_m < 8       ? '#f0a500'
                :                          '#e05252';
      ctx.strokeStyle = col;
      ctx.fillStyle   = col;
      ctx.lineWidth   = 2;
      ctx.beginPath();
      ctx.moveTo(cx-12,cy); ctx.lineTo(cx+12,cy);
      ctx.moveTo(cx,cy-12); ctx.lineTo(cx,cy+12);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, 2*Math.PI);
      ctx.fill();
      ctx.fillStyle = col;
      ctx.font      = 'bold 11px monospace';
      ctx.fillText(`GCP${i+1}`, cx+10, cy-8);
    });
  }
}

// ─────────────────────────────────────────────────────────
// Borehole marker styles
// ─────────────────────────────────────────────────────────

function makeBHMarker(lat, lon, bh_id, depth_m, confidence) {
  const colors = {
    HIGH:   { stroke: '#3fb950', fill: '#0d2b0d' },
    MEDIUM: { stroke: '#f0a500', fill: '#2a1e00' },
    LOW:    { stroke: '#e05252', fill: '#2a0a0a' },
    FAILED: { stroke: '#888',    fill: '#111'    },
  };
  const c = colors[confidence] || colors.FAILED;

  const icon = L.divIcon({
    className: '',
    iconSize:  [24, 24],
    iconAnchor:[12, 12],
    html: `<svg width="24" height="24" viewBox="0 0 24 24">
      <circle cx="12" cy="12" r="10"
        stroke="${c.stroke}" stroke-width="2.5" fill="${c.fill}"/>
      <circle cx="12" cy="12" r="4" fill="${c.stroke}"/>
    </svg>`,
  });

  const marker = L.marker([lat, lon], { icon });
  const depthStr = depth_m ? `${depth_m} m` : '—';
  marker.bindPopup(`
    <div style="font-family:monospace; font-size:12px; min-width:140px;">
      <b style="color:${c.stroke}; font-size:14px;">${bh_id}</b><br>
      <span style="color:#888">Lat:</span> ${lat.toFixed(7)}<br>
      <span style="color:#888">Lon:</span> ${lon.toFixed(7)}<br>
      <span style="color:#888">Depth:</span> ${depthStr}<br>
      <span style="color:#888">Conf:</span>
        <span style="color:${c.stroke}">${confidence}</span>
    </div>
  `, { maxWidth: 200 });

  return marker;
}

// ─────────────────────────────────────────────────────────
// GCP pair workflow (integrated with server)
// ─────────────────────────────────────────────────────────

class GCPWorkflow {
  constructor(map, projectId, viewer, onUpdate) {
    this.map       = map;
    this.projectId = projectId;
    this.viewer    = viewer;
    this.onUpdate  = onUpdate;
    this.step      = 'idle';  // idle | awaiting_map_click
    this.pendingDrawPt = null;
    this.mapMarkers = [];
  }

  startPicking() {
    // Open drawing panel; on drawing click → await map click
    this.viewer.openSplitPanel((imgX, imgY) => {
      this.pendingDrawPt = { image_x: imgX, image_y: imgY };
      this.step = 'awaiting_map_click';
      document.getElementById('mode-display').textContent = 'GCP — CLICK ON MAP';
      document.getElementById('gcp-instr').textContent =
        `STEP 2: Click the same point on the MAP  (drawing: ${imgX}, ${imgY})`;
      document.getElementById('gcp-instr').classList.add('active');
    });
    document.getElementById('mode-display').textContent = 'GCP — CLICK ON DRAWING';
  }

  async handleMapClick(latlng) {
    if (this.step !== 'awaiting_map_click' || !this.pendingDrawPt) return false;

    const gcp = {
      ...this.pendingDrawPt,
      lon: latlng.lng,
      lat: latlng.lat,
    };

    this.step = 'idle';
    document.getElementById('gcp-instr').classList.remove('active');
    document.getElementById('mode-display').textContent = 'VIEW';

    // Add map marker
    const m = L.circleMarker(latlng, {
      radius: 7, color: '#00e5c3', fillColor: '#001a15',
      fillOpacity: 0.9, weight: 2,
    }).addTo(this.map);
    this.mapMarkers.push(m);

    // Send to server
    const resp = await fetch(`/api/projects/${this.projectId}/gcp`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(gcp),
    }).then(r => r.json()).catch(err => {
      console.error('GCP add failed:', err); return null;
    });

    if (resp) {
      this.viewer.redrawGCPs(resp.gcps);
      this.onUpdate(resp);
    }
    return true;
  }

  clearAll() {
    this.mapMarkers.forEach(m => this.map.removeLayer(m));
    this.mapMarkers = [];
    this.step = 'idle';
    this.pendingDrawPt = null;
  }
}
