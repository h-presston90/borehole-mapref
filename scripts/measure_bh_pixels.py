#!/usr/bin/env python3
"""
scripts/measure_bh_pixels.py
-----------------------------
Interactive OpenCV tool to record borehole pixel coordinates
from a scanned site plan drawing.

Usage:
  python scripts/measure_bh_pixels.py drawings/040904.jpg
  python scripts/measure_bh_pixels.py drawings/040904.jpg \
      --labels BH-1,BH-2,BH-3,BH-4,BH-5,BH-6,BH-7,BH-8,BH-9,BH-10,BH-11,BH-12

Controls:
  Left-click    : place borehole point
  Right-click   : undo last point
  Scroll        : zoom in/out around cursor
  Middle-drag   : pan
  +/-           : zoom keyboard
  S             : save JSON and exit
  Z             : undo last point
  R             : reset all points
  Q / Escape    : quit without saving

Output JSON (pipeline-compatible):
  [{"bh_id":"BH-1","x":796.0,"y":230.0,"depth_m":53.0}, ...]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np


class State:
    WIN_W, WIN_H = 1400, 900

    def __init__(self, img, labels):
        self.orig      = img.copy()
        self.points    = []
        self.labels    = labels
        self.lbl_idx   = 0
        self.zoom      = 1.0
        self.pan_x     = 0.0
        self.pan_y     = 0.0
        self.dragging  = False
        self.drag_start= (0,0)
        self.pan_start = (0.0,0.0)

    @property
    def next_label(self):
        if self.labels and self.lbl_idx < len(self.labels):
            return self.labels[self.lbl_idx]
        return f"BH-{len(self.points)+1}"

    def add(self, ix, iy, label, depth=None):
        self.points.append({"bh_id":label,"x":round(ix,1),"y":round(iy,1),"depth_m":depth})
        self.lbl_idx += 1

    def undo(self):
        if self.points:
            self.points.pop(); self.lbl_idx=max(0,self.lbl_idx-1)

    def s2i(self, sx, sy):
        return (sx-self.pan_x)/self.zoom, (sy-self.pan_y)/self.zoom

    def i2s(self, ix, iy):
        return int(ix*self.zoom+self.pan_x), int(iy*self.zoom+self.pan_y)

    def render(self):
        M = np.float32([[self.zoom,0,self.pan_x],[0,self.zoom,self.pan_y]])
        canvas = cv2.warpAffine(self.orig, M, (self.WIN_W,self.WIN_H),
                                borderValue=(30,30,30))
        for i,pt in enumerate(self.points):
            sx,sy = self.i2s(pt["x"],pt["y"])
            c=(0,210,130)
            cv2.circle(canvas,(sx,sy),9,c,2)
            cv2.circle(canvas,(sx,sy),3,c,-1)
            lbl = pt["bh_id"]+(f" {pt['depth_m']}m" if pt.get("depth_m") else "")
            cv2.putText(canvas,lbl,(sx+12,sy-8),cv2.FONT_HERSHEY_SIMPLEX,0.45,c,1,cv2.LINE_AA)
        for i,line in enumerate([
            f"Points:{len(self.points)}  Next:{self.next_label}  Zoom:{self.zoom:.1f}x",
            "[S]=Save  [Z]=Undo  [R]=Reset  [Q]=Quit  Scroll=Zoom  MidDrag=Pan"
        ]):
            cv2.putText(canvas,line,(10,22+i*19),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,210,180),1,cv2.LINE_AA)
        return canvas


def make_cb(state, auto):
    def cb(event,sx,sy,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:
            ix,iy=state.s2i(sx,sy)
            lbl=state.next_label
            if not auto:
                inp=input(f"\n  {lbl} at ({ix:.0f},{iy:.0f}) — Label [{lbl}]: ").strip()
                if inp: lbl=inp
                d=input("  Depth(m) [blank=skip]: ").strip()
                depth=float(d) if d else None
            else:
                depth=None; print(f"  {lbl}: ({ix:.0f},{iy:.0f})")
            state.add(ix,iy,lbl,depth)
        elif event==cv2.EVENT_RBUTTONDOWN:
            state.undo(); print("  Undo")
        elif event==cv2.EVENT_MBUTTONDOWN:
            state.dragging=True; state.drag_start=(sx,sy)
            state.pan_start=(state.pan_x,state.pan_y)
        elif event==cv2.EVENT_MBUTTONUP:
            state.dragging=False
        elif event==cv2.EVENT_MOUSEMOVE and state.dragging:
            state.pan_x=state.pan_start[0]+(sx-state.drag_start[0])
            state.pan_y=state.pan_start[1]+(sy-state.drag_start[1])
        elif event==cv2.EVENT_MOUSEWHEEL:
            f=1.15 if flags>0 else 1/1.15
            ix,iy=state.s2i(sx,sy)
            state.zoom=max(0.1,min(state.zoom*f,20.0))
            state.pan_x=sx-ix*state.zoom; state.pan_y=sy-iy*state.zoom
    return cb


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("drawing")
    ap.add_argument("--output","-o",default="")
    ap.add_argument("--labels","-l",default="")
    ap.add_argument("--zoom","-z",type=float,default=1.0)
    args=ap.parse_args()

    path=Path(args.drawing)
    if not path.exists(): print(f"Not found: {path}"); sys.exit(1)
    out=Path(args.output) if args.output else path.with_name(path.stem+"_bh_coords.json")
    labels=[x.strip() for x in args.labels.split(",") if x.strip()]
    auto=bool(labels)

    img=cv2.imread(str(path))
    if img is None: print(f"Cannot load {path}"); sys.exit(1)
    h,w=img.shape[:2]
    print(f"Loaded: {path.name} ({w}×{h}px)")

    st=State(img,labels)
    st.zoom=min(st.WIN_W/w,st.WIN_H/h)*args.zoom
    st.pan_x=(st.WIN_W-w*st.zoom)/2; st.pan_y=(st.WIN_H-h*st.zoom)/2

    if auto: print(f"Auto-label: {labels}\nLeft-click BH symbols in order. Right-click=undo.")
    else:    print("Left-click each BH. You will be prompted for label & depth.")
    print("[S]=Save [Z]=Undo [R]=Reset [Q]=Quit | Scroll=Zoom MidDrag=Pan\n")

    WIN="Borehole Picker | S=Save Z=Undo Q=Quit"
    cv2.namedWindow(WIN,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN,st.WIN_W,st.WIN_H)
    cv2.setMouseCallback(WIN,make_cb(st,auto))

    while True:
        cv2.imshow(WIN,st.render())
        key=cv2.waitKey(30)&0xFF
        if key in (ord('q'),27): print("Quit."); break
        elif key==ord('s'):
            clean=[{k:v for k,v in p.items() if v is not None} for p in st.points]
            out.write_text(json.dumps(clean,indent=2))
            print(f"\nSaved {len(clean)} BHs → {out}")
            for p in clean:
                d=f"  depth={p.get('depth_m')}m" if 'depth_m' in p else ""
                print(f"  {p['bh_id']:8s} x={p['x']:7.1f} y={p['y']:7.1f}{d}")
            break
        elif key==ord('z'): st.undo()
        elif key==ord('r'): st.points.clear(); st.lbl_idx=0; print("Reset.")
        elif key in (ord('+'),ord('='),ord('a')):
            cx,cy=st.WIN_W//2,st.WIN_H//2; ix,iy=st.s2i(cx,cy)
            st.zoom=min(st.zoom*1.2,20); st.pan_x=cx-ix*st.zoom; st.pan_y=cy-iy*st.zoom
        elif key==ord('-'):
            cx,cy=st.WIN_W//2,st.WIN_H//2; ix,iy=st.s2i(cx,cy)
            st.zoom=max(st.zoom/1.2,0.1); st.pan_x=cx-ix*st.zoom; st.pan_y=cy-iy*st.zoom
    cv2.destroyAllWindows()

if __name__=="__main__": main()
