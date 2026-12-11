"""Color cube detection, calibration, and tracking extracted from v11."""
from __future__ import annotations

# ---- geometry ----
from dataclasses import dataclass

import numpy as np
try:
    import open3d as o3d
except Exception:  # DLL/wheel problems: fall back to NumPy/SciPy implementations
    o3d = None

@dataclass
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float

    def deproject(self, u, v, z):
        """Pixels + depth (mm) -> camera-frame points (mm), shape (...,3)."""
        u = np.asarray(u, np.float64)
        v = np.asarray(v, np.float64)
        z = np.asarray(z, np.float64)
        return np.stack([(u - self.ppx) * z / self.fx, (v - self.ppy) * z / self.fy, z], axis=-1)

    def project(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        z = np.maximum(pts[:, 2], 1e-6)
        return np.stack([pts[:, 0] * self.fx / z + self.ppx, pts[:, 1] * self.fy / z + self.ppy], axis=1)

    def to_dict(self):
        return dict(width=self.width, height=self.height, fx=self.fx, fy=self.fy, ppx=self.ppx, ppy=self.ppy)

@dataclass
class Plane:
    """Plane n.p + d = 0 in the camera frame (mm). n points UP (toward the camera) and d > 0,
    so height(p) = n.p + d is the signed height above the table."""
    n: np.ndarray
    d: float

    def height(self, pts):
        return np.asarray(pts, np.float64) @ self.n + self.d

def fit_workspace_plane(depth_frames, roi, intr):
    """Estimate dominant empty-workspace plane from independent raw depth frames (mm).
    Broad RANSAC gate discovers the plane; robust refinement and spatial coverage
    checks guard against fitting an isolated patch or a different surface.
    """
    stack = np.asarray(depth_frames, dtype=np.float32).copy()
    valid = np.isfinite(stack) & (stack > 150) & (stack < 4000)
    support = valid.sum(axis=0)
    stack[~valid] = np.nan
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stack, axis=0)
    inside = roi > 0
    if not inside.any():
        raise ValueError("Empty workspace ROI")
    core = cv2.erode(inside.astype(np.uint8), np.ones((7,7),np.uint8)) > 0
    if core.sum() < 500:
        raise ValueError("Workspace too small; draw a larger rectangle")
    good = core & (support >= max(2, int(np.ceil(len(stack)*0.4)))) & np.isfinite(med)
    coverage = good.sum()/core.sum()
    if coverage < 0.15:
        raise ValueError(f"Only {coverage:.0%} stable depth; check depth view, range and IR projector")
    ys,xs = np.nonzero(good)
    if len(xs) < 300:
        raise ValueError(f"Only {len(xs)} valid depth pixels; enlarge workspace")
    rng = np.random.default_rng(42)
    if len(xs)>8000:
        idx=rng.choice(len(xs),8000,replace=False); xs,ys=xs[idx],ys[idx]
    pts=intr.deproject(xs,ys,med[ys,xs])
    sample=pts[rng.choice(len(pts),min(2200,len(pts)),replace=False)]
    best_n=None; best_d=None; best_score=-1
    for _ in range(450):
        a,b,c=sample[rng.choice(len(sample),3,replace=False)]
        n=np.cross(b-a,c-a); norm=np.linalg.norm(n)
        if norm<1e-6: continue
        n/=norm; d=-float(n@a)
        r=np.abs(np.einsum('ij,j->i',sample,n)+d)
        score=np.maximum(0,1-(r/12.0)**2).sum()
        if score>best_score: best_n,best_d,best_score=n,d,score
    if best_n is None: raise ValueError("Degenerate depth geometry")
    n,d=best_n,best_d
    for _ in range(5):
        residual=np.einsum('ij,j->i',pts,n)+d
        sel=np.abs(residual)<12
        if sel.sum()<100: raise ValueError("No dominant plane within 12 mm")
        a=pts[sel]; center=np.median(a,axis=0)
        rr=residual[sel]; sigma=max(1.0,1.4826*np.median(np.abs(rr-np.median(rr))))
        weights=np.minimum(1, 2.5*sigma/np.maximum(np.abs(rr),1e-6))
        center=np.average(a,axis=0,weights=weights)
        cov=((a-center)*weights[:,None]).T@(a-center)/weights.sum()
        _,vectors=np.linalg.eigh(cov); n=vectors[:,0]; d=-float(n@center)
    if d<0: n,d=-n,-d
    residual=np.abs(np.einsum('ij,j->i',pts,n)+d)
    inl=residual<=12; frac=float(inl.mean()); median=float(np.median(residual))
    p90=float(np.percentile(residual[inl],90)) if inl.any() else float('inf')
    # Require broad support across the workspace rather than a small flat object.
    yy,xx=np.nonzero(core); mx=(xx.min()+xx.max())/2; my=(yy.min()+yy.max())/2
    quadrants=0
    for a in (False,True):
        for b in (False,True):
            q=((xs>=mx)==a)&((ys>=my)==b)
            if q.sum()>=25 and inl[q].mean()>=0.45: quadrants+=1
    # Convex-hull coverage measures whether valid inliers span the selected surface.
    hull=cv2.convexHull(np.column_stack((xs[inl],ys[inl])).astype(np.float32)) if inl.sum()>=3 else None
    span=cv2.contourArea(hull)/core.sum() if hull is not None else 0
    report=(f"depth {coverage:.0%}, inliers {frac:.0%} (12 mm), median {median:.1f} mm, "
            f"P90 inliers {p90:.1f} mm, spread {span:.0%}, regions {quadrants}/4")
    if frac<0.55 or median>6 or p90>10 or quadrants<3 or span<0.45:
        raise ValueError("Unreliable plane: "+report)
    return Plane(n,d), report

def remove_outliers(pts: np.ndarray, k: int = 16, std_ratio: float = 2.0) -> np.ndarray:
    """Statistical outlier removal (Open3D if available, else SciPy KD-tree)."""
    if len(pts) < 40:
        return pts
    if o3d is not None:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=k, std_ratio=std_ratio)
        return np.asarray(pcd.points)
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(pts).query(pts, k=k + 1)
    m = dist[:, 1:].mean(1)
    return pts[m < m.mean() + std_ratio * m.std()]

def workspace_frame(plane: Plane, intr: Intrinsics, origin_px, xdir_px=None) -> np.ndarray:
    """4x4 T_cam_ws. Origin = table point under pixel origin_px, z = plane normal (up).
    x = direction from origin_px to xdir_px on the table (e.g. along the workspace bottom edge);
    if xdir_px is None, x = image-right projected on the table. y = z cross x."""
    n = plane.n

    def hit(px):
        ray = np.array([(px[0] - intr.ppx) / intr.fx, (px[1] - intr.ppy) / intr.fy, 1.0])
        denom=float(n @ ray)
        if abs(denom)<1e-6: raise ValueError("Workspace corner ray parallel to plane")
        z=-plane.d/denom
        if z<=0 or not np.isfinite(z): raise ValueError("Workspace corner behind camera")
        return ray*z

    o = hit(origin_px)
    ex = (hit(xdir_px) - o) if xdir_px is not None else np.array([1.0, 0.0, 0.0])
    ex = ex - (ex @ n) * n
    if np.linalg.norm(ex)<1e-6: raise ValueError("Degenerate workspace X axis")
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([ex, ey, n])
    T[:3, 3] = o
    return T

def rigid_transform(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Kabsch: 4x4 T such that B ~= T @ A (Nx3 point sets)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = cb - R @ ca
    return T

def rotz(rad: float) -> np.ndarray:
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def wrap90(deg: float) -> float:
    """Cube yaw has 4-fold symmetry: wrap to [-45, 45)."""
    return (deg + 45.0) % 90.0 - 45.0

_SIGNS = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)]) * 2.0 - 1.0
BOX_LINES = np.array([[a, b] for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1])

def box_corners(center, R, extent) -> np.ndarray:
    """8 corners of an oriented box (centre, rotation R, full extents) in the frame of `center`."""
    return np.asarray(center) + (_SIGNS * (np.asarray(extent) / 2.0)) @ np.asarray(R).T

# ---- calibration ----
import json
import threading
from dataclasses import dataclass, asdict

import cv2
import numpy as np
cv2.setNumThreads(1)

COLOR_NAMES = ["Blue", "Yellow", "Green", "Red", "Grey"]
COLOR_BGR = {"Blue": (255, 110, 20), "Yellow": (0, 215, 255), "Green": (60, 190, 40),
             "Red": (40, 40, 255), "Grey": (130, 130, 130)}

@dataclass
class HSVRange:
    h_lo: int = 0
    h_hi: int = 179
    s_lo: int = 0
    s_hi: int = 255
    v_lo: int = 0
    v_hi: int = 255
    calibrated: bool = False

    def mask(self, hsv):
        if self.h_lo <= self.h_hi:
            return cv2.inRange(hsv, (self.h_lo, self.s_lo, self.v_lo), (self.h_hi, self.s_hi, self.v_hi))
        # hue wrap-around (red): [h_lo..179] U [0..h_hi]
        a = cv2.inRange(hsv, (self.h_lo, self.s_lo, self.v_lo), (179, self.s_hi, self.v_hi))
        b = cv2.inRange(hsv, (0, self.s_lo, self.v_lo), (self.h_hi, self.s_hi, self.v_hi))
        return cv2.bitwise_or(a, b)

DEFAULTS = {
    "Blue": HSVRange(100, 130, 90, 255, 40, 255),
    "Yellow": HSVRange(20, 35, 90, 255, 90, 255),
    "Green": HSVRange(40, 85, 70, 255, 40, 255),
    "Red": HSVRange(170, 8, 110, 255, 50, 255),
    "Grey": HSVRange(0, 179, 0, 55, 70, 170),
}

def estimate_range(patch_hsv: np.ndarray, grey: bool = False) -> HSVRange:
    """patch_hsv: Nx3 uint8 samples. Median/percentile statistics with circular hue handling."""
    H, S, V = (patch_hsv[:, i].astype(np.float64) for i in range(3))
    s5, s95 = np.percentile(S, [5, 95])
    v5, v95 = np.percentile(V, [5, 95])
    if grey:  # hue is meaningless at low saturation
        return HSVRange(0, 179, 0, int(min(100, s95 + 18)), int(max(0, v5 - 25)), int(min(255, v95 + 25)), True)
    ang = H * 2 * np.pi / 180.0
    mean_h = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    shift = 90 - mean_h  # centre the hue cluster so red does not wrap during statistics
    hs = (H + shift) % 180
    lo, hi = np.percentile(hs, [5, 95])
    margin = min(12, 5 + 0.3 * (hi - lo))
    lo, hi = lo - margin, hi + margin
    if hi - lo >= 178:
        h_lo, h_hi = 0, 179
    else:
        h_lo, h_hi = int(round((lo - shift) % 180)), int(round((hi - shift) % 180))
    return HSVRange(h_lo, h_hi, int(max(30, s5 - 30)), 255, int(max(25, v5 - 35)), 255, True)

def to_quad(w):
    """Accept None, a rect (x0,y0,x1,y1) or 4 points; return a tuple of 4 (x,y) int points (tl,tr,br,bl order)."""
    if w is None:
        return None
    a = np.asarray(w, float).reshape(-1)
    if len(a) == 4:
        x0, y0, x1, y1 = a
        a = np.array([x0, y0, x1, y0, x1, y1, x0, y1])
    return tuple((int(round(a[i])), int(round(a[i + 1]))) for i in range(0, 8, 2))

class Calibration:
    def __init__(self):
        self.lock = threading.RLock()
        self.colors = {k: HSVRange(**asdict(v)) for k, v in DEFAULTS.items()}
        self.workspace = None          # quadrilateral: 4 (x,y) pixel corners (tl,tr,br,bl)
        self.plane = None              # Plane (camera frame, mm)
        self.T_cam_ws = None           # 4x4, workspace -> camera
        self.T_robot_cam = None        # 4x4, camera -> robot (mm)
        self.cube_mm = 50.0
        self.intrinsics = None
        self.samples = {n: [] for n in COLOR_NAMES}
        self.exposure = None
        self.white_balance_locked = False

    # ---- setters (GUI thread) ----
    def set_color(self, name, rng):
        with self.lock:
            self.colors[name] = rng

    def set_workspace(self, rect):
        with self.lock:
            self.workspace = to_quad(rect)
            self.plane = self.T_cam_ws = self.T_robot_cam = None

    def set_plane(self, plane, T_cam_ws):
        with self.lock:
            self.plane, self.T_cam_ws = plane, T_cam_ws

    def set_robot_T(self, T):
        with self.lock:
            self.T_robot_cam = None if T is None else np.array(T, float)

    def workspace_or_full(self, shape):
        """Bounding box (x0,y0,x1,y1) of the workspace quadrilateral (or the full image)."""
        h, w = shape[:2]
        if self.workspace is None:
            return 0, 0, w, h
        xs = [p[0] for p in self.workspace]; ys = [p[1] for p in self.workspace]
        return max(0, min(xs)), max(0, min(ys)), min(w, max(xs)), min(h, max(ys))

    def workspace_mask(self, shape):
        m = np.zeros(shape[:2], np.uint8)
        if self.workspace is None:
            m[:] = 255
        else:
            cv2.fillPoly(m, [np.array(self.workspace, np.int32)], 255)
        return m

    def snapshot(self):
        with self.lock:
            c = Calibration()
            c.colors = {k: HSVRange(**asdict(v)) for k, v in self.colors.items()}
            c.workspace = self.workspace
            c.plane = None if self.plane is None else Plane(self.plane.n.copy(), float(self.plane.d))
            c.T_cam_ws = None if self.T_cam_ws is None else self.T_cam_ws.copy()
            c.T_robot_cam = None if self.T_robot_cam is None else self.T_robot_cam.copy()
            c.cube_mm = self.cube_mm
            c.intrinsics = self.intrinsics
            c.samples = {n:list(a) for n,a in self.samples.items()}
            c.white_balance_locked=self.white_balance_locked
            return c

    # ---- persistence ----
    def save(self, path):
        with self.lock:
            data = dict(
                cube_mm=self.cube_mm,
                workspace=[list(p) for p in self.workspace] if self.workspace else None,
                colors={k: asdict(v) for k, v in self.colors.items()},
                plane=None if self.plane is None else dict(n=self.plane.n.tolist(), d=self.plane.d),
                T_cam_ws=None if self.T_cam_ws is None else self.T_cam_ws.tolist(),
                T_robot_cam=None if self.T_robot_cam is None else self.T_robot_cam.tolist(),
                intrinsics=self.intrinsics,
                samples={k: [a.tolist() for a in v] for k,v in self.samples.items()},
                exposure=self.exposure,
                white_balance_locked=self.white_balance_locked,
                notes="Units: mm. T_cam_ws maps workspace coords -> camera coords; T_robot_cam maps camera -> robot base.",
            )
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def load(self, path):
        with open(path) as f:
            d = json.load(f)
        with self.lock:
            self.cube_mm = d.get("cube_mm", 50.0)
            self.workspace = to_quad(d["workspace"]) if d.get("workspace") else None
            for k, v in d.get("colors", {}).items():
                if k in self.colors:
                    self.colors[k] = HSVRange(**v)
            p = d.get("plane")
            self.plane = Plane(np.array(p["n"]), float(p["d"])) if p else None
            self.T_cam_ws = np.array(d["T_cam_ws"]) if d.get("T_cam_ws") else None
            self.T_robot_cam = np.array(d["T_robot_cam"]) if d.get("T_robot_cam") else None
            self.intrinsics = d.get("intrinsics")
            self.samples = {k:[np.array(a,dtype=np.uint8).reshape(-1,3) for a in d.get("samples",{}).get(k,[])] for k in COLOR_NAMES}
            self.exposure = d.get("exposure")
            self.white_balance_locked=bool(d.get("white_balance_locked",False))

# ---- V5 fixed cube model, adaptive masks and permanent tracks ----
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from itertools import permutations, product
from dataclasses import replace
import time

HALF = 25.0
# Per-frame fitting budget: measured data is never re-timestamped to hide delay.
FIT_BUDGET = .20
class FitDeadline(Exception): pass
MAX_AGE = .45  # seconds, provisional experimental gate; not safety-rated
SYM = []
for perm in permutations(range(3)):
    for signs in product((-1.,1.), repeat=3):
        m=np.eye(3)[:,perm]*signs
        if np.linalg.det(m)>0: SYM.append(m)
SYM=np.asarray(SYM)

def equivalent_rotation(R, reference):
    choices=R@SYM
    return choices[np.argmax(np.einsum('nij,ij->n',choices,reference))]

def rotation_error(R, Q):
    return float(np.degrees(Rotation.from_matrix(equivalent_rotation(R,Q)@Q.T).magnitude()))

def ray_box(rays, center, R):
    """Camera rays [x/z,y/z,1], return first visible depth and signed miss distance.
    A positive miss means slab intervals do not intersect. Units mm (ray z parameter)."""
    v=rays@R; origin=-center@R
    parallel=np.abs(v)<1e-8
    safe=np.where(parallel,1.,v)
    a=(-HALF-origin)/safe; b=(HALF-origin)/safe
    near=np.minimum(a,b); far=np.maximum(a,b)
    outside=parallel & (np.abs(origin)>HALF)
    near=np.where(parallel,-1e6,near); far=np.where(parallel,1e6,far)
    t0=np.max(near,axis=1); t1=np.min(far,axis=1)
    miss=np.maximum(t0-t1, np.where(outside.any(1),100.,-1e6))
    return t0, (miss<=0)&(t0>0), miss

def hull_dist(uv, corners):
    """Signed distance proxy to convex silhouette, positive outside."""
    hull=cv2.convexHull(np.asarray(corners,np.float32),clockwise=False).reshape(-1,2).astype(float)
    edge=np.roll(hull,-1,axis=0)-hull
    delta=uv[:,None,:]-hull[None,:,:]
    cross=edge[None,:,0]*delta[:,:,1]-edge[None,:,1]*delta[:,:,0]
    return np.max(-cross/np.maximum(np.linalg.norm(edge,axis=1),1e-6),axis=1)

def face_seeds(points, intr, contour, plane, prior=None, fast=False):
    """Fit visible planar patches; rectangle in the face plane supplies edge yaw."""
    seeds=[]
    if prior is not None: seeds.append((prior[0],prior[1],None))
    rng=np.random.default_rng(8); remaining=points.copy()
    for _ in range(3):
        if len(remaining)<12: break
        best=None; bestn=0
        for j in range(12 if fast else 24):
            a,b,c=remaining[rng.choice(len(remaining),3,replace=False)]
            n=np.cross(b-a,c-a); norm=np.linalg.norm(n)
            if norm<1e-5: continue
            n/=norm; inl=np.abs((remaining-a)@n)<5
            if inl.sum()>bestn: best,bestn=inl,int(inl.sum())
        if bestn<12: break
        p=remaining[best]; remaining=remaining[~best]
        c=np.median(p,axis=0); _,_,vt=np.linalg.svd(p-c,full_matrices=False)
        n=vt[-1]; n*=1 if n@c<0 else -1
        ex=vt[0]; ey=np.cross(n,ex); B=np.column_stack((ex,ey,n))
        xy=((p-c)@B)[:,:2]
        (u,v),_,angle=cv2.minAreaRect(xy.astype(np.float32))
        R=B@rotz(np.radians(angle)); center=c+B@np.array([u,v,-HALF])
        seeds.append((center,R,None))
    # Hypothesize horizontal top planes, including table and higher layers.
    # A layer is not established by height alone; support is classified separately.
    if plane is not None:
        h=float(np.median(plane.height(points))); level=int(round(h/50))
        if 1<=level<=5 and abs(h-50*level)<19:
            pix=contour.reshape(-1,2); rays=intr.deproject(pix[:,0],pix[:,1],np.ones(len(pix)))
            den=rays@plane.n
            if np.all(den<-.001):
                xyz=rays*((50*level-plane.d)/den)[:,None]
                ex=np.array([1.,0,0]); ex-=plane.n*(ex@plane.n); ex/=np.linalg.norm(ex)
                B=np.column_stack((ex,np.cross(plane.n,ex),plane.n)); xy=xyz@B
                (u,v),_,angle=cv2.minAreaRect(xy[:,:2].astype(np.float32))
                center=B@np.array([u,v,50*level-plane.d-HALF]); R=B@rotz(np.radians(angle))
                seeds.append((center,R,level))
    return seeds

@dataclass
class Detection:
    color: str
    center_cam: np.ndarray
    R_cam: np.ndarray
    center_ws: np.ndarray
    R_ws: np.ndarray
    box_px: np.ndarray
    corners_px: np.ndarray
    score: float
    visibility: float
    depth_fraction: float
    residual_mm: float
    position_std_mm: np.ndarray
    orientation_std_deg: float
    verified: bool
    ambiguous: bool
    height_mm: float
    mode: str
    n_points: int
    size_mm: tuple=(50.,50.,50.)
    @property
    def yaw_deg(self): return wrap90(np.degrees(np.arctan2(self.R_ws[1,0],self.R_ws[0,0])))

def refine_supported_edges(d, rgb, depth, mask, calib, intr):
    """Bounded subpixel silhouette refinement of an existing tabletop hypothesis.
    Never changes depth, support status, confidence or observability gates.
    Returns original pose on weak/ambiguous image evidence.
    """
    if d.mode != 'TABLE_HYPOTHESIS' or d.visibility < .72 or rgb is None:
        return d
    T=calib.T_cam_ws; B=T[:3,:3]; o=T[:3,3]
    c=d.center_cam; R=d.R_cam
    corners=box_corners(c,R,(50,)*3); uv=intr.project(corners)
    ids=cv2.convexHull(uv.astype(np.float32),returnPoints=False).ravel()
    pts=[]; normals=[]; sides=[]
    for j,a in enumerate(ids):
        b=ids[(j+1)%len(ids)]; edge=uv[b]-uv[a]; length=np.linalg.norm(edge)
        if length<7: continue
        n=np.array([edge[1],-edge[0]])/length
        for f in np.linspace(.2,.8,5):
            pts.append((1-f)*corners[a]+f*corners[b]); normals.append(n); sides.append(j)
    if len(pts)<15: return d
    pts=np.array(pts); normals=np.array(normals); sides=np.array(sides); pix=intr.project(pts)
    x0=max(0,int(pix[:,0].min())-6); x1=min(rgb.shape[1],int(pix[:,0].max())+7)
    y0=max(0,int(pix[:,1].min())-6); y1=min(rgb.shape[0],int(pix[:,1].max())+7)
    if x1-x0<8 or y1-y0<8: return d
    lab=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_BGR2LAB).astype(np.float32)
    lab=cv2.GaussianBlur(lab,(3,3),.55)
    offsets=np.arange(-2.5,2.51,.25,dtype=np.float32)
    xy=pix[:,None,:]+normals[:,None,:]*offsets[None,:,None]-[x0,y0]
    vals=cv2.remap(lab,xy[:,:,0].astype(np.float32),xy[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    grad=np.linalg.norm(vals[:,2:]-vals[:,:-2],axis=2); k=grad.argmax(axis=1); peak=grad[np.arange(len(k)),k]
    shift=offsets[k+1]; good=(peak>=4)&(k>0)&(k<grad.shape[1]-1)
    # Check color mask transition in the expected neighborhood, rejecting unrelated edges.
    inner=pix+normals*(shift-1.5)[:,None]; outer=pix+normals*(shift+1.5)[:,None]
    def sample(m, p):
        return cv2.remap(m,p[:,0].astype(np.float32).reshape(-1,1),p[:,1].astype(np.float32).reshape(-1,1),cv2.INTER_NEAREST).ravel()>0
    good &= sample(mask,inner)&~sample(mask,outer)
    if good.sum()<12 or len(np.unique(sides[good]))<3: return d
    # Jacobian for workspace XY and yaw (degrees); use 3D model edge points.
    q=pts-c; axis=B[:,2]; J=[]
    for dc in (B[:,0],B[:,1],np.cross(axis,q)*np.pi/180):
        J.append(np.sum((intr.project(pts+dc)-pix)*normals,axis=1))
    A=np.column_stack(J)[good]; y=shift[good].astype(float)
    if np.linalg.matrix_rank(A)<3 or np.linalg.cond(A)>30: return d
    sol=least_squares(lambda v:A@v-y,np.zeros(3),bounds=([-5,-5,-5],[5,5,5]),loss='soft_l1',f_scale=.6,max_nfev=8).x
    if np.median(abs(A@sol-y))>=np.median(abs(y))-.12 or np.linalg.norm(sol[:2])>5 or abs(sol[2])>=4.95: return d
    nc=c+B[:,:2]@sol[:2]; nr=Rotation.from_rotvec(axis*np.radians(sol[2])).as_matrix()@R
    # Recheck depth support before accepting even a small image-driven adjustment.
    yy,xx=np.nonzero(mask[y0:y1,x0:x1]); xx=xx+x0; yy=yy+y0
    z=depth[yy,xx]; valid=(z>150)&(z<4000)&np.isfinite(z)
    if valid.sum()<20: return d
    rays=intr.deproject(xx[valid],yy[valid],np.ones(valid.sum()))
    z=z[valid]; old,oh,_=ray_box(rays,c,R); new,nh,_=ray_box(rays,nc,nr)
    if nh.mean()<oh.mean()-.05 or not nh.any() or not oh.any(): return d
    if np.median(abs(new[nh]-z[nh]))>np.median(abs(old[oh]-z[oh]))+1.5: return d
    newcorners=intr.project(box_corners(nc,nr,(50,)*3))
    return replace(d,center_cam=nc,R_cam=nr,center_ws=(nc-o)@B,R_ws=B.T@nr,corners_px=newcorners,box_px=cv2.boxPoints(cv2.minAreaRect(newcorners.astype(np.float32))))

class CubeDetector:
    def __init__(self,intr,cube_mm=50.):
        if abs(cube_mm-50)>1e-6: raise ValueError('V5 assumes 50 mm cubes')
        self.intr=intr; self.rejects=[]; self.previews=[]; self.n_blobs=0
        self.k3=np.ones((3,3),np.uint8); self.priors={}; self.full_view=False
        self.strong={}; self.costs={}; self.roi=None; self.turn=0; self.skipped=0; self.deadline=float("inf"); self.fit_ms=0.; self.seg_ms=0.; self.fast=True; self.table_support=True; self._lab_cache={}; self._ray_cache={}; self.prior_good=set(); self.pending_age={n:0 for n in COLOR_NAMES}; self.refinement_cache={}
    def segment(self,bgr,calib,depth=None):
        self._rgb_for_refinement=bgr
        if self.fast: return self._segment_sparse(bgr,calib,depth)
        start=time.monotonic()
        self.roi=np.full(bgr.shape[:2],255,np.uint8) if self.full_view else calib.workspace_mask(bgr.shape)
        x0,y0,x1,y1=(0,0,bgr.shape[1],bgr.shape[0]) if self.full_view else cv2.boundingRect(self.roi)
        if not self.full_view: x1,y1=x0+x1,y0+y1
        sl=np.s_[y0:y1,x0:x1]; roi=self.roi[sl]
        if not roi.size: return {n:np.zeros(bgr.shape[:2],np.uint8) for n in COLOR_NAMES}
        hsv=cv2.cvtColor(bgr[sl],cv2.COLOR_BGR2HSV); lab=cv2.cvtColor(bgr[sl],cv2.COLOR_BGR2LAB)
        L,A,B=cv2.split(lab); L=L.astype(np.float32); A=A.astype(np.float32); B=B.astype(np.float32)
        H,S,V=(a.astype(np.float32) for a in cv2.split(hsv))
        depth=depth[sl] if depth is not None else None
        fg=np.ones(H.shape,bool); height=None
        if depth is not None and calib.plane is not None:
            n=calib.plane.n; i=self.intr
            ray_height=n[0]*(np.arange(x0,x1,dtype=np.float32)[None,:]-i.ppx)/i.fx+n[1]*(np.arange(y0,y1,dtype=np.float32)[:,None]-i.ppy)/i.fy+n[2]
            height=depth*ray_height+calib.plane.d
            # Invalid depth may complete a nearby cube but cannot seed a background region.
            raised=(depth>0)&(height>12)&(height<850)
            near_raised=cv2.dilate(raised.astype(np.uint8),np.ones((5,5),np.uint8))>0
            fg=raised|((depth<=0)&near_raised)
        weak=[]; strong=[]; costs=[]
        for name in COLOR_NAMES:
            r=calib.colors[name]; s=(r.mask(hsv)>0)&(roi>0)&fg if r.calibrated else np.zeros(H.shape,bool)
            samples=calib.samples.get(name,[])
            if not r.calibrated or (not s.any() and name not in self.priors):
                strong.append(s); weak.append(s); costs.append(np.full(H.shape,np.inf,np.float32)); continue
            span=(r.h_hi-r.h_lo)%180; hc=(r.h_lo+span/2)%180
            hd=np.abs(H-hc); hd=np.minimum(hd,180-hd)
            hcost=hd/max(7,span/2+5)
            if name=='Grey':
                broad=(S<=min(110,r.s_hi+18))&(V>=max(15,r.v_lo-30))&(V<=min(245,r.v_hi+25))
                hcost=np.zeros_like(H)
            else:
                broad=(hd<=min(35,span/2+8))&(S>=max(30,r.s_lo-35))&(S<=min(255,r.s_hi+20))&(V>=max(15,r.v_lo-40))&(V<=min(255,r.v_hi+35))
            colorcost=hcost**2+.15*((S-(r.s_lo+r.s_hi)/2)/max(30,(r.s_hi-r.s_lo)/2))**2
            if samples:
                hs=np.vstack(samples).astype(np.uint8).reshape(-1,1,3)
                key=hs.tobytes(); cached=self._lab_cache.get(name)
                if cached is None or cached[0]!=key:
                    ls=cv2.cvtColor(cv2.cvtColor(hs,cv2.COLOR_HSV2BGR),cv2.COLOR_BGR2LAB).reshape(-1,3).astype(float)
                    med=np.median(ls,axis=0).astype(np.float32); spread=np.maximum(12,1.4826*np.median(np.abs(ls-med),axis=0)).astype(np.float32)
                    self._lab_cache[name]=(key,med,spread)
                else: _,med,spread=cached
                dc=((A-med[1])/spread[1])**2+((B-med[2])/spread[2])**2
                if name=='Grey': dc+=((L-med[0])/max(20,spread[0]))**2
                broad &= dc<8; colorcost+=.35*dc
            # Expand only near a strong seed or previous projected cube, not arbitrary weak pixels.
            near=cv2.dilate(s.astype(np.uint8),np.ones((9,9),np.uint8))>0
            if name in self.priors:
                c,R=self.priors[name]; poly=cv2.convexHull(self.intr.project(box_corners(c,R,(50,)*3)).astype(np.float32)).astype(np.int32)
                pm=np.zeros(H.shape,np.uint8); cv2.fillConvexPoly(pm,poly-np.array([x0,y0],np.int32),1)
                near |= cv2.dilate(pm,np.ones((7,7),np.uint8))>0
            w=s | (broad&near&(roi>0)&fg&r.calibrated)
            strong.append(s); weak.append(w); costs.append(np.where(w,colorcost+np.float32(.4)*(~s),np.float32(np.inf)))
        win=np.zeros(H.shape,np.uint8); best=costs[0].copy()
        for j in range(1,len(costs)):
            better=costs[j]<best; win[better]=j; best[better]=costs[j][better]
        masks={}
        for j,name in enumerate(COLOR_NAMES):
            m=(weak[j]&(win==j)).astype(np.uint8)*255
            # Closing small gaps only. No large erosions of tiny distant cubes.
            m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,self.k3)
            m[(win!=j)|~weak[j]]=0
            full=np.zeros(bgr.shape[:2],np.uint8); full[sl]=m; masks[name]=full
            self.strong[name]=strong[j]&(win==j)
        self.seg_ms=(time.monotonic()-start)*1000
        return masks
    def _segment_sparse(self,bgr,calib,depth):
        """Same HSV/LAB competition as full mode, evaluated only around eligible seeds.
        All pixels retain original RGB/depth coordinates. No image downsampling.
        """
        start=time.monotonic(); shape=bgr.shape[:2]
        self.roi=np.full(shape,255,np.uint8) if self.full_view else calib.workspace_mask(bgr.shape)
        x,y,w,h=cv2.boundingRect(self.roi)
        if w==0 or h==0: return {n:np.zeros(shape,np.uint8) for n in COLOR_NAMES}
        sl=np.s_[y:y+h,x:x+w]; roi=self.roi[sl]>0
        hsv=cv2.cvtColor(bgr[sl],cv2.COLOR_BGR2HSV)
        lab=cv2.cvtColor(bgr[sl],cv2.COLOR_BGR2LAB) if any(calib.samples.values()) else None
        fg=roi.copy()
        if depth is not None and calib.plane is not None:
            i=self.intr; n=calib.plane.n
            key=(x,y,w,h,tuple(n),i.fx,i.fy,i.ppx,i.ppy)
            if key not in self._ray_cache:
                self._ray_cache={key:(n[0]*(np.arange(x,x+w,dtype=np.float32)[None,:]-i.ppx)/i.fx+n[1]*(np.arange(y,y+h,dtype=np.float32)[:,None]-i.ppy)/i.fy+n[2]).astype(np.float32)}
            dep=depth[sl]; height=dep*self._ray_cache[key]+calib.plane.d
            raised=(dep>0)&(height>12)&(height<850)
            fg &= raised|((dep<=0)&(cv2.dilate(raised.astype(np.uint8),np.ones((5,5),np.uint8))>0))
        best=np.full((h,w),np.inf,np.float32); win=np.full((h,w),255,np.uint8)
        for j,name in enumerate(COLOR_NAMES):
            r=calib.colors[name]
            if not r.calibrated: continue
            seed=(r.mask(hsv)>0)&fg
            if not seed.any() and name not in self.priors: continue
            near=cv2.dilate(seed.astype(np.uint8),np.ones((9,9),np.uint8))>0
            if name in self.priors:
                c,R=self.priors[name]; poly=cv2.convexHull(self.intr.project(box_corners(c,R,(50,)*3)).astype(np.float32)).astype(np.int32)
                pm=np.zeros((h,w),np.uint8); cv2.fillConvexPoly(pm,poly-np.array([x,y],np.int32),1)
                near |= cv2.dilate(pm,np.ones((7,7),np.uint8))>0
            yy,xx=np.nonzero(near&fg)
            if not len(yy): continue
            H,S,V=hsv[yy,xx].astype(np.float32).T; strong=seed[yy,xx]
            span=(r.h_hi-r.h_lo)%180; hc=(r.h_lo+span/2)%180
            hd=np.abs(H-hc); hd=np.minimum(hd,180-hd)
            hcost=hd/max(7,span/2+5)
            if name=='Grey':
                broad=(S<=min(110,r.s_hi+18))&(V>=max(15,r.v_lo-30))&(V<=min(245,r.v_hi+25)); hcost=np.zeros_like(H)
            else:
                broad=(hd<=min(35,span/2+8))&(S>=max(30,r.s_lo-35))&(S<=min(255,r.s_hi+20))&(V>=max(15,r.v_lo-40))&(V<=min(255,r.v_hi+35))
            cost=hcost**2+.15*((S-(r.s_lo+r.s_hi)/2)/max(30,(r.s_hi-r.s_lo)/2))**2
            samples=calib.samples.get(name,[])
            if samples:
                hs=np.vstack(samples).astype(np.uint8).reshape(-1,1,3); key=hs.tobytes(); cached=self._lab_cache.get(name)
                if cached is None or cached[0]!=key:
                    ls=cv2.cvtColor(cv2.cvtColor(hs,cv2.COLOR_HSV2BGR),cv2.COLOR_BGR2LAB).reshape(-1,3).astype(float)
                    med=np.median(ls,axis=0).astype(np.float32); spread=np.maximum(12,1.4826*np.median(np.abs(ls-med),axis=0)).astype(np.float32); self._lab_cache[name]=(key,med,spread)
                else: _,med,spread=cached
                L,A,B=lab[yy,xx].astype(np.float32).T
                dc=((A-med[1])/spread[1])**2+((B-med[2])/spread[2])**2
                if name=='Grey': dc+=((L-med[0])/max(20,spread[0]))**2
                broad &= dc<8; cost+=.35*dc
            cost+=.4*(~strong); good=(strong|broad)&(cost<best[yy,xx])
            yy,xx=yy[good],xx[good]; best[yy,xx]=cost[good]; win[yy,xx]=j
        masks={}
        for j,name in enumerate(COLOR_NAMES):
            full=np.zeros(shape,np.uint8); full[sl]=(win==j).astype(np.uint8)*255; masks[name]=full
        self.seg_ms=(time.monotonic()-start)*1000
        return masks
    def detect(self,depth_mm,masks,calib,frame_time=None):
        self.rejects=[]; self.previews=[]; self.n_blobs=0
        if calib.T_cam_ws is None or calib.plane is None: return []
        start=time.monotonic(); self.skipped=0
        self.deadline=min(start+FIT_BUDGET, frame_time+MAX_AGE-.045) if frame_time is not None else float('inf')
        all_d=[]; pending=[]; quick_count=0; full_count=0
        names=list(masks); shift=self.turn%len(names); self.turn+=1
        for name in names[shift:]+names[:shift]:
            m=masks[name]
            grouped=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
            cs,_=cv2.findContours(grouped,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            def rank(contour):
                x,y,w,h=cv2.boundingRect(contour)
                if min(w,h)<4 or cv2.contourArea(contour)<18: return -1e6
                patch=depth_mm[y:y+h:2,x:x+w:2]; good=patch[np.isfinite(patch)&(patch>150)&(patch<4000)]
                if not len(good): return -1e6
                scale=float(np.median(good))/((self.intr.fx+self.intr.fy)/2)
                if max(w,h)*scale>115 or min(w,h)*scale<7: return -1e6
                area=cv2.contourArea(contour)*scale**2
                return -abs(np.log(max(area,1)/2500))
            contours=[c for v,c in sorted(((rank(c),c) for c in cs),key=lambda pair:pair[0],reverse=True)[:2] if v>=-10]
            self.n_blobs+=len(contours)
            quick=[]
            if self.fast:
                for contour in contours:
                    if time.monotonic()>=self.deadline: break
                    d=self._table_fit(contour,m,name,depth_mm,calib) if self.table_support else None
                    if d is None: d=self._quick_fit(contour,m,name,depth_mm,calib)
                    if d is not None: quick.append(d)
            quick.sort(key=lambda d:(d.verified,d.score),reverse=True)
            if quick:
                best=quick[0]; quick_count+=1
                if len(quick)>1 and best.score-quick[1].score<.08 and np.linalg.norm(best.center_cam-quick[1].center_cam)>30:
                    best=replace(best,verified=False,ambiguous=True)
                all_d.append(best)
                if not best.verified: pending.append((name,m,contours))
                else: self.pending_age[name]=0
            elif contours: pending.append((name,m,contours))
        for name,_,_ in pending: self.pending_age[name]+=1
        pending.sort(key=lambda q: -self.pending_age[q[0]])
        # Difficult/tilted cubes: bounded nonlinear fallback, rotated order.
        # Fast mode tries at most one expensive color per frame, so it cannot
        # consume the time needed to update all easy cubes.
        for j,(name,m,contours) in enumerate(pending):
            if (self.fast and j>=1) or time.monotonic()>=self.deadline:
                self.skipped+=1; continue
            full_count+=1; candidates=[]; self.pending_age[name]=0
            for contour in contours[:1 if self.fast else 2]:
                if time.monotonic()>=self.deadline: break
                try: d=self._fit(contour,m,name,depth_mm,calib)
                except FitDeadline: self.skipped+=1; break
                if d is not None: candidates.append(d)
            if candidates:
                candidates.sort(key=lambda d:(d.verified,d.score),reverse=True)
                all_d=[d for d in all_d if d.color!=name]; all_d.append(candidates[0])
        self.quick_count=quick_count; self.full_count=full_count
        keep=[]
        for d in sorted(all_d,key=lambda d:(d.verified,d.score),reverse=True):
            if any(np.linalg.norm(d.center_cam-k.center_cam)<32 for k in keep): continue
            keep.append(d)
        # Support is a geometric hypothesis only. Require a lower visible model for stacking.
        for d in keep:
            upright=np.max(np.abs(d.R_ws[2]))>.98
            bottom=d.center_ws[2]-25
            if d.mode=='TABLE_HYPOTHESIS' and self.table_support and upright and abs(bottom)<12 and self._in_workspace(d.center_cam,calib): pass
            elif upright and any(k is not d and k.verified and np.max(np.abs(k.R_ws[2]))>.98 and abs(d.center_ws[2]-k.center_ws[2]-50)<12 and np.linalg.norm(d.center_ws[:2]-k.center_ws[:2])<25 for k in keep):
                d.mode='STACK_HYPOTHESIS'; d.ambiguous=True; d.position_std_mm=np.maximum(d.position_std_mm,8.)
            else: d.mode='FREE'
        refined=[]
        for d in keep:
            # Stagger optional edge optimization; all base poses still come from current RGB-D.
            if d.verified and time.monotonic()<self.deadline and (not self.fast or (self.turn+COLOR_NAMES.index(d.color))%2==0):
                d=refine_supported_edges(d,getattr(self,"_rgb_for_refinement",None),depth_mm,masks[d.color],calib,self.intr)
            refined.append(d)
        keep=refined
        self.previews=[d for d in keep if not d.verified]
        self.fit_ms=(time.monotonic()-start)*1000
        return [d for d in keep if d.verified]
    def _in_workspace(self, center, calib):
        if calib.workspace is None: return False
        uv=self.intr.project(np.asarray(center).reshape(1,3))[0]
        return cv2.pointPolygonTest(np.asarray(calib.workspace,np.float32),tuple(map(float,uv)),False)>=0

    def _table_fit(self, contour, mask, name, depth, calib):
        """Fast support hypothesis, fitted to the full RGB silhouette. Depth
        validates foreground; biased top readings remain explicit uncertainty.
        The 25 mm height is conditional on contact, not a depth measurement.
        """
        i=self.intr; plane=calib.plane; T=calib.T_cam_ws; B=T[:3,:3]; o=T[:3,3]
        x,y,w,h=cv2.boundingRect(contour)
        if min(w,h)<5 or (calib.workspace is not None and cv2.pointPolygonTest(np.asarray(calib.workspace,np.float32),(float(x+w/2),float(y+h/2)),False)<0): return None
        local=np.zeros((h,w),np.uint8); cv2.drawContours(local,[contour],-1,1,-1,offset=(-x,-y)); local &= (mask[y:y+h,x:x+w]>0).astype(np.uint8)
        yy,xx=np.nonzero(local); uv=np.column_stack((xx+x,yy+y)); z=depth[yy+y,xx+x]
        ok=np.isfinite(z)&(z>150)&(z<4000)
        if ok.sum()<20: return None
        p=i.deproject(uv[ok,0],uv[ok,1],z[ok]); hg=plane.height(p)
        core=cv2.erode(local,self.k3); inner=core[yy[ok],xx[ok]]>0
        hc=hg[inner] if inner.sum()>=15 else hg
        top=float(np.median(hc)); raised=(hg>18)&(hg<85)
        if not (26<=top<=62 and raised.mean()>=.72 and raised.sum()/len(uv)>=.45): return None
        if np.percentile(hc,90)-np.percentile(hc,10)>30 or np.percentile(hg,95)>78: return None
        # Reject substantially sloping visible faces, allowing noisy low-resolution depth.
        pp=p[inner] if inner.sum()>=15 else p
        _,sv,vt=np.linalg.svd(pp-pp.mean(0),full_matrices=False)
        if sv[1]<12 or abs(vt[-1]@plane.n)<.72: return None
        normal_agreement=float(abs(vt[-1]@plane.n))
        hull=cv2.convexHull(contour.astype(np.float32)); cp=hull.reshape(-1,2)
        rays=i.deproject(cp[:,0],cp[:,1],np.ones(len(cp))); den=rays@plane.n
        if np.any(den>=-.001): return None
        xy=((rays*((50-plane.d)/den)[:,None]-o)@B)[:,:2]
        (u,v),(a,b),ang=cv2.minAreaRect(xy.astype(np.float32))
        if min(a,b)<32 or max(a,b)>85: return None
        fill=len(uv)/max(1,cv2.contourArea(hull))
        if fill<.63: return None
        # Fit projected whole-cube silhouette; sides shift the image midpoint.
        target=(cp.min(0)+cp.max(0))/2; pad=14
        xa=max(0,x-pad); ya=max(0,y-pad); xb=min(depth.shape[1],x+w+pad); yb=min(depth.shape[0],y+h+pad)
        actual=np.zeros((yb-ya,xb-xa),np.uint8); actual[y-ya:y-ya+h,x-xa:x-xa+w]=local
        offset=np.array([xa,ya])
        best=None
        for angle in (ang,ang-7,ang+7,ang-14,ang+14):
            R=B@rotz(np.radians(angle)); cw=np.array([u,v,25.]); c=o+B@cw
            # Correct projected silhouette center on the support-constrained plane.
            corners=i.project(box_corners(c,R,(50,)*3)); mid=(corners.min(0)+corners.max(0))/2
            r=i.deproject(np.array([target[0],mid[0]]),np.array([target[1],mid[1]]),np.ones(2)); rr=r*((25-plane.d)/(r@plane.n))[:,None]
            c+=rr[0]-rr[1]; corners=i.project(box_corners(c,R,(50,)*3)); poly=cv2.convexHull(corners.astype(np.float32)).reshape(-1,2)
            pm=np.zeros_like(actual); cv2.fillConvexPoly(pm,np.round(poly-offset).astype(np.int32),1)
            overlap=int(np.count_nonzero(pm&actual)); vis=overlap/max(1,int(pm.sum())); prec=overlap/max(1,len(uv)); iou=overlap/max(1,int(np.count_nonzero(pm|actual)))
            if best is None or iou>best[0]: best=(iou,c,R,corners,poly,vis,prec)
        if best is None: return None
        iou,c,R,corners,poly,vis,prec=best
        fr,hit,_=ray_box(p[raised]/p[raised,2,None],c,R); dif=np.abs(fr-p[raised,2]); support=float(np.mean(hit&(dif<23))); residual=float(np.median(dif[hit])) if hit.any() else 100.
        if iou<.48 or vis<.57 or prec<.72 or support<.55 or residual>23: return None
        if top<32 and (iou<.62 or vis<.73 or prec<.82): return None
        # Check alternative orientations/support using the full solver when
        # evidence is ambiguous. Do not present support assumption as exact.
        ambiguous=bool(normal_agreement<.98 or abs(top-50)>6 or residual>7 or vis<.8 or prec<.85 or abs(a-b)>15)
        if name in self.priors: R=equivalent_rotation(R,self.priors[name][1])
        cw=(c-o)@B; std=np.array([max(4.,(1-iou)*15),max(4.,(1-iou)*15),max(5.,abs(top-50),residual)])
        if ambiguous: std=np.maximum(std,9.)
        score=float(.45*iou+.25*support+.2*vis+.1*np.exp(-residual/15))
        return Detection(name,c,R,cw,B.T@R,cv2.boxPoints(cv2.minAreaRect(poly)),corners,score,float(vis),float(raised.sum()/len(uv)),residual,std,15. if ambiguous else 9.,True,ambiguous,top,'TABLE_HYPOTHESIS',int(raised.sum()))

    def _quick_fit(self, contour, mask, name, depth, calib):
        """Cheap near-horizontal face model. No nonlinear optimization.
        Only accepted with current RGB footprint and foreground depth evidence.
        Model height is measured, or explicitly inferred from a table hypothesis.
        """
        i=self.intr; plane=calib.plane; T=calib.T_cam_ws
        x,y,w,h=cv2.boundingRect(contour)
        if min(w,h)<5: return None
        local=np.zeros((h,w),np.uint8)
        cv2.drawContours(local,[contour],-1,255,-1,offset=(-x,-y))
        local &= mask[y:y+h,x:x+w]
        yy,xx=np.nonzero(local)
        if len(xx)<24: return None
        dep=depth[yy+y,xx+x]; uv=np.column_stack((xx+x,yy+y))
        ok=np.isfinite(dep)&(dep>150)&(dep<4000)
        if ok.sum()<20: return None
        pts=i.deproject(uv[ok,0],uv[ok,1],dep[ok]); heights=plane.height(pts)
        good=(heights>15)&(heights<850)
        if good.sum()<20 or good.sum()/len(uv)<.35: return None
        pts=pts[good]; heights=heights[good]
        # Top face is the upper, approximately planar depth band. A hand-held
        # tilted face that does not meet this criterion goes to the full solver.
        top=float(np.percentile(heights,65)); band=np.abs(heights-top)<9
        if band.sum()<20 or band.mean()<.55: return None
        q=pts[band]; top=float(np.median(heights[band]))
        if top<30: return None
        # Estimate whether an approximately horizontal face is observable.
        _,sing,vt=np.linalg.svd(q-q.mean(0),full_matrices=False)
        if sing[1]<20 or abs(vt[-1]@plane.n)<.98: return None
        # A narrow horizontal slice of a tilted face can appear flat. Check
        # the entire observed point distribution as well, not only that slice.
        _,_,all_vt=np.linalg.svd(pts-pts.mean(0),full_matrices=False)
        if abs(all_vt[-1]@plane.n)<.96 or np.percentile(heights,90)-np.percentile(heights,10)>24: return None
        B=T[:3,:3]; o=T[:3,3]
        # Intersect RGB silhouette rays with the candidate top plane, using
        # subpixel rectangle fitting in metric workspace coordinates.
        cp=contour.reshape(-1,2).astype(float)
        rays=i.deproject(cp[:,0],cp[:,1],np.ones(len(cp)))
        den=rays@plane.n
        if np.any(den>=-.001): return None
        xy=((rays*((top-plane.d)/den)[:,None]-o)@B)[:,:2]
        (u,v),(a,b),ang=cv2.minAreaRect(xy.astype(np.float32))
        if min(a,b)<32 or max(a,b)>77: return None
        R=B@rotz(np.radians(ang)); candidates=[]
        # At table height, optionally test a 25 mm center. Never infer a stack
        # from height alone. Preserve a flag when depth disagrees with support.
        choices=[(top-25,'FREE_HORIZONTAL')]
        if self.table_support and 35<=top<=62 and (calib.workspace is None or cv2.pointPolygonTest(np.asarray(calib.workspace,np.float32),(float(x+w/2),float(y+h/2)),False)>=0): choices.append((25.,'TABLE_HYPOTHESIS'))
        p_rays=pts/pts[:,2,None]; z=pts[:,2]
        for zc,mode in choices:
            c=o+B@np.array([u,v,zc]); corners=i.project(box_corners(c,R,(50,)*3))
            if np.min(plane.height(box_corners(c,R,(50,)*3)))<-8: continue
            hull=cv2.convexHull(corners.astype(np.float32)).astype(np.int32)
            xa=max(0,min(x,int(hull[:,0,0].min()))); xb=min(depth.shape[1],max(x+w,int(hull[:,0,0].max())+1))
            ya=max(0,min(y,int(hull[:,0,1].min()))); yb=min(depth.shape[0],max(y+h,int(hull[:,0,1].max())+1))
            pm=np.zeros((yb-ya,xb-xa),np.uint8); cv2.fillConvexPoly(pm,hull-np.array([xa,ya],np.int32),1)
            actual=np.zeros_like(pm); actual[y-ya:y-ya+h,x-xa:x-xa+w]=local>0
            overlap=np.count_nonzero(pm&actual); vis=overlap/max(1,np.count_nonzero(pm)); prec=overlap/max(1,np.count_nonzero(actual))
            fr,hit,_=ray_box(p_rays,c,R); dif=np.abs(fr-z); sup=float(np.mean(hit&(dif<15)))
            residual=float(np.median(dif[hit])) if hit.any() else 100.
            if vis<.58 or prec<.70 or sup<.40 or residual>16: continue
            verified=sup>=.58 and residual<=12
            # Conservative uncertainty proxies: not calibrated error bounds.
            # Near-table models with a depth/height discrepancy cannot lock.
            ambiguous=vis<.78 or prec<.85 or residual>7 or min(a,b)<40 or max(a,b)>65 or (zc<24 or (mode=='TABLE_HYPOTHESIS' and abs(top-50)>7))
            score=float(.35*vis+.25*prec+.25*sup+.15*np.exp(-residual/10))
            cw=(c-o)@B; std=np.array([max(4.,(50-min(a,b))/2),max(4.,(50-min(a,b))/2),max(5.,residual)])
            if ambiguous: std=np.maximum(std,9.)
            d=Detection(name,c,R,cw,B.T@R,cv2.boxPoints(cv2.minAreaRect(hull.astype(np.float32))),corners,score,vis,good.sum()/len(uv),residual,std,15. if ambiguous else 10.,verified,ambiguous or not verified,top,mode,len(pts))
            candidates.append(d)
        if not candidates: return None
        # Prefer the support-constrained model only when depth and shape also
        # support it; otherwise keep the measured free-space solution.
        candidates.sort(key=lambda d:(d.verified,d.score),reverse=True)
        d=candidates[0]
        if len(candidates)>1 and abs(candidates[0].center_ws[2]-candidates[1].center_ws[2])>4 and abs(candidates[0].score-candidates[1].score)<.07:
            d=replace(d,ambiguous=True,position_std_mm=np.maximum(d.position_std_mm,9.))
        if name in self.priors:
            R=equivalent_rotation(d.R_cam,self.priors[name][1]); d=replace(d,R_cam=R,R_ws=B.T@R)
        return d

    def _fit(self,contour,mask,name,depth,calib):
        x,y,w,h=cv2.boundingRect(contour); i=self.intr
        def reject(why): self.rejects.append((name,x,y,why)); return None
        if min(w,h)<4: return reject('tiny')
        local=np.zeros((h,w),np.uint8); cv2.drawContours(local,[contour],-1,255,-1,offset=(-x,-y)); local &= mask[y:y+h,x:x+w]
        yy,xx=np.nonzero(local); uv=np.column_stack((xx+x,yy+y)).astype(float)
        dep=depth[yy+y,xx+x]; ok=np.isfinite(dep)&(dep>150)&(dep<4000)
        if ok.sum()<12: return reject('insufficient depth')
        zmed=np.median(dep[ok]); scale=zmed/((i.fx+i.fy)/2)
        if max(w,h)*scale>115 or min(w,h)*scale<7: return reject('size')
        # Exclude large depth discontinuities and table points, but retain visible side faces.
        points=i.deproject(uv[ok,0],uv[ok,1],dep[ok]); heights=calib.plane.height(points)
        good=(heights>12)&(heights<850)&(np.abs(dep[ok]-zmed)<85)
        if good.sum()<12: return reject('flat/background')
        points=points[good]; valid_fraction=len(points)/len(uv)
        rng=np.random.default_rng(11)
        np_limit=80 if self.fast else 128; uv_limit=64 if self.fast else 112
        if len(points)>np_limit: points=points[rng.choice(len(points),np_limit,replace=False)]
        if len(uv)>uv_limit: obs=uv[rng.choice(len(uv),uv_limit,replace=False)]
        else: obs=uv
        # Surrounding non-color samples: a predicted surface may be missing only if a nearer occluder exists.
        pad=max(5,int(30/scale)); xa=max(0,x-pad); xb=min(depth.shape[1],x+w+pad); ya=max(0,y-pad); yb=min(depth.shape[0],y+h+pad)
        sy,sx=np.mgrid[ya:yb:2,xa:xb:2]; bg=(mask[sy,sx]==0)&(self.roi[sy,sx]>0)
        buv=np.column_stack((sx[bg],sy[bg])).astype(float); bz=depth[sy[bg],sx[bg]]
        if len(buv)>uv_limit:
            ids=rng.choice(len(buv),uv_limit,replace=False); buv,bz=buv[ids],bz[ids]
        br=i.deproject(buv[:,0],buv[:,1],np.ones(len(buv)))
        p_rays=points/points[:,2,None]
        z0=points[:,2]
        prior=self.priors.get(name)
        # 6D least squares: visible surface distance, front-depth consistency and silhouette evidence.
        def residual(q,base,level):
            c=q[:3]; R=Rotation.from_rotvec(q[3:]/50).as_matrix()@base
            localp=(points-c)@R; a=np.abs(localp)-HALF
            sdf=np.linalg.norm(np.maximum(a,0),axis=1)+np.minimum(np.max(a,axis=1),0)
            front,hit,_=ray_box(p_rays,c,R)
            fd=np.where(hit,np.clip(front-z0,-35,35),0.)
            corners=i.project(box_corners(c,R,(50,)*3))
            outside=np.maximum(hull_dist(obs,corners)-.5,0)*scale
            if len(buv):
                bfront,bhit,_=ray_box(br,c,R)
                # Depth in front of model explains an occlusion. Invalid depth is unknown, not free space.
                free=(bz>150)&(bz<4000)&((bz>bfront+12)|~bhit)
                inside=np.maximum(-hull_dist(buv,corners)-.7,0)*scale
                bgerr=np.where(free,inside,0.)
            else: bgerr=np.empty(0)
            parts=[sdf, .45*fd, 1.5*outside, .8*bgerr]
            if level is not None:
                parts += [np.array([(calib.plane.height(c)-(50*level-25))*12]), 350*np.cross(R[:,2],calib.plane.n)]
            # A model cannot penetrate the calibrated table appreciably.
            parts += [np.maximum(-calib.plane.height(box_corners(c,R,(50,)*3))-5,0)]
            return np.concatenate(parts)
        solutions=[]
        # Score seeds cheaply, then refine only the most promising two distinct poses.
        # Preserve an alternative when supported/free-space hypotheses differ.
        ranked=[]
        def robust_loss(r): return float(np.mean(18*(np.sqrt(1+(r/3)**2)-1)))
        # A cheap local fit is allowed only with a recent, previously unambiguous
        # pose and strong agreement with CURRENT depth and silhouette. Stagger full
        # hypothesis search across colors; reacquisition always uses full seeds.
        shortcut=False
        if self.fast and prior is not None and name in self.prior_good and (self.turn+COLOR_NAMES.index(name))%5!=0:
            pc,pr=prior
            if np.linalg.norm(pc-np.median(points,axis=0))<45 and valid_fraction>=.5:
                prloss=robust_loss(residual(np.r_[pc,np.zeros(3)],pr,None))
                shortcut=prloss<3.5
        seeds=[(prior[0],prior[1],None)] if shortcut else face_seeds(points,i,contour,calib.plane if self.table_support else None,prior,self.fast)
        if not seeds: return reject('no pose seed')
        for c,R,level in seeds:
            if not np.isfinite(c).all() or c[2]<150 or np.linalg.norm(c-np.median(points,axis=0))>95: continue
            q=np.r_[c,np.zeros(3)]; ranked.append((robust_loss(residual(q,R,None)),c,R,level))
        ranked.sort(key=lambda v:v[0]); selected=[]
        for item in ranked:
            seed_loss,c,R,level=item
            if any(np.linalg.norm(c-v[1])<5 and rotation_error(R,v[2])<9 for v in selected): continue
            # A very good seed needs less multi-start search; widely different
            # low-cost alternatives remain explicit hypotheses.
            if selected and selected[0][0]<5 and seed_loss>selected[0][0]+9: continue
            selected.append(item)
            if len(selected)>=2: break
        incomplete=False
        for _,c,R,level in selected:
            if time.monotonic()>=self.deadline: incomplete=True; break
            if not np.isfinite(c).all() or c[2]<150 or np.linalg.norm(c-np.median(points,axis=0))>95: continue
            q0=np.r_[c,np.zeros(3)]
            # Fit free-space hypotheses, with separate soft support constraint only for a level seed.
            # Keep the best evaluated iterate if the optimizer reaches its budget.
            # The full geometric validation below still applies to that iterate.
            best=[float('inf'),q0.copy(),None,None]
            def checked(q,base,lv):
                if time.monotonic()>=self.deadline: raise FitDeadline()
                rr=residual(q,base,lv); value=robust_loss(rr)
                if value<best[0]: best[:]=[value,q.copy(),None,None]
                return rr
            def jac(q,base,lv):
                r0=checked(q,base,lv)
                J=np.column_stack([(residual(q+e,base,lv)-r0)/.15 for e in np.eye(6)*.15])
                if np.array_equal(q,best[1]): best[2]=J.copy(); best[3]=r0.copy()
                return J
            try:
                if self.fast:
                    from types import SimpleNamespace
                    q=q0.copy()
                    # Two bounded IRLS Gauss-Newton steps instead of a generic iterative solver.
                    # Re-evaluate against current frame, including visible faces and free space.
                    for _ in range(1 if shortcut else 2):
                        rr=checked(q,R,level); J=jac(q,R,level)
                        wt=1/np.sqrt(1+(rr/3)**2)
                        step=np.linalg.solve(J.T@(wt[:,None]*J)+np.eye(6)*.8,-J.T@(wt*rr))
                        step=np.clip(step,-8.,8.)
                        if np.linalg.norm(step)<.3: break
                        trial=q+step
                        if robust_loss(checked(trial,R,level))<robust_loss(rr): q=trial
                        else:
                            trial=q+.5*step
                            if robust_loss(checked(trial,R,level))<robust_loss(rr): q=trial
                            else: break
                    q=best[1]; J=best[2] if best[2] is not None else jac(q,R,level)
                    opt=SimpleNamespace(x=q,jac=J)
                else:
                    opt=least_squares(checked,q0,args=(R,level),jac=jac,loss='soft_l1',f_scale=3.,max_nfev=7,ftol=.005,xtol=.005,bounds=(q0-np.array([65,65,min(65,c[2]-100),100,100,100]),q0+np.array([65,65,65,100,100,100])))
            except FitDeadline:
                incomplete=True
                if not np.isfinite(best[0]): break
                from types import SimpleNamespace
                q=best[1]; J=best[2]
                if J is None:
                    r0=residual(q,R,level); J=np.column_stack([(residual(q+e,R,level)-r0)/.15 for e in np.eye(6)*.15])
                opt=SimpleNamespace(x=q,jac=J)
            except (ValueError, np.linalg.LinAlgError, cv2.error): continue
            cc=opt.x[:3]; RR=Rotation.from_rotvec(opt.x[3:]/50).as_matrix()@R
            if cc[2]<150 or np.linalg.norm(cc-np.median(points,axis=0))>65: continue
            # Compare hypotheses on the same unconstrained objective.
            rr=residual(opt.x,R,None); loss=float(np.mean(2*9*(np.sqrt(1+(rr/3)**2)-1)))
            solutions.append((loss,cc,RR,opt,level))
            if len(solutions)==1 and len(selected)>1:
                alt=selected[1]
                if loss<5 and np.linalg.norm(alt[1]-cc)<6 and rotation_error(alt[2],RR)<10: break
        if not solutions: return reject('model fit failed')
        solutions.sort(key=lambda a:a[0]); loss,c,R,opt,level=solutions[0]
        # Near-table depth bias is not corrected by inventing a height. A supported
        # hypothesis is retained as an alternative; uncertainty includes disagreement.
        if prior is not None: R=equivalent_rotation(R,prior[1])
        # Evaluate visible mask coverage from actual projected model, not rectangle area.
        corners=i.project(box_corners(c,R,(50,)*3)); hull=cv2.convexHull(corners.astype(np.float32)).astype(np.int32)
        pm=np.zeros(depth.shape,np.uint8); cv2.fillConvexPoly(pm,hull,1)
        actual=np.zeros(depth.shape,np.uint8); actual[y:y+h,x:x+w]=local>0
        overlap=int(np.count_nonzero((actual>0)&(pm>0))); area=max(1,int(pm.sum()))
        visibility=overlap/area; precision=overlap/max(1,int(actual.sum()))
        fr,hit,_=ray_box(p_rays,c,R); dif=np.abs(fr-z0); support=float(np.mean(hit&(dif<13)))
        residual_mm=float(np.median(dif[hit])) if hit.any() else 100.
        # Local fit uncertainty proxy, not a calibrated absolute error bound.
        try:
            J=opt.jac; singular=np.linalg.svd(J,compute_uv=False)
            cov=np.linalg.pinv(J.T@J)*max(4.,loss)
            std=np.sqrt(np.maximum(0,np.diag(cov)[:3])); ostd=float(np.degrees(np.sqrt(max(0,np.max(np.diag(cov)[3:])))/50))
            degenerate=singular[-1]<.03*singular[0]
        except np.linalg.LinAlgError: std=np.full(3,100.); ostd=180.; degenerate=True
        if degenerate: std=np.maximum(std,10.); ostd=max(ostd,25.)
        ambiguous=incomplete or degenerate or (shortcut and (visibility<.70 or support<.75 or residual_mm>7)) or any(s[0]<loss+1.0 and (np.linalg.norm(s[1]-c)>8 or rotation_error(s[2],R)>12) for s in solutions[1:])
        # Reject unsupported geometry; ambiguous candidates remain visible but cannot lock.
        verified=(visibility>=.30 and precision>=.70 and valid_fraction>=.35 and support>=.55 and residual_mm<12 and loss<55 and np.min(calib.plane.height(box_corners(c,R,(50,)*3)))>-15)
        if visibility<.18 or precision<.45 or support<.25: return reject('inconsistent model')
        score=float(np.clip(.3*visibility+.25*precision+.25*support+.2*np.exp(-residual_mm/10),0,1))
        T=calib.T_cam_ws; cw=(c-T[:3,3])@T[:3,:3]; Rw=T[:3,:3].T@R
        return Detection(name,c,R,cw,Rw,cv2.boxPoints(cv2.minAreaRect(hull.astype(np.float32))),corners,score,visibility,valid_fraction,residual_mm,std,ostd,verified,ambiguous,float(np.median(heights)), 'FREE',len(points))

@dataclass
class TrackedCube:
    id: int
    color: str
    center_cam: np.ndarray
    R_cam: np.ndarray
    center_ws: np.ndarray
    R_ws: np.ndarray
    det: Detection
    state: str
    measured_at: float
    measured_unix: float
    velocity: np.ndarray
    std: np.ndarray
    center_px: tuple
    @property
    def yaw_deg(self): return wrap90(np.degrees(np.arctan2(self.R_ws[1,0],self.R_ws[0,0])))
    @property
    def center_robot(self): return None
    @property
    def pose_locked(self): return self.state=='POSE_LOCKED' and 0<=time.monotonic()-self.measured_at<=MAX_AGE
    def to_dict(self):
        age=time.monotonic()-self.measured_at; fresh=0<=age<=MAX_AGE
        state=self.state if fresh else 'STALE'
        return dict(id=self.id,color=self.color,state=state,source='stale' if not fresh else 'predicted' if self.state=='OCCLUDED' else 'support_hypothesis' if self.det.mode in ('TABLE_HYPOTHESIS','STACK_HYPOTHESIS') else 'filtered_measurement',timestamp_unix=self.measured_unix,timestamp_basis='host_frame_receipt',pose_age_ms=round(age*1000,1),fresh=fresh,
          center_camera_mm=self.center_cam.tolist(),center_workspace_mm=self.center_ws.tolist(),quaternion_camera_xyzw=Rotation.from_matrix(self.R_cam).as_quat().tolist(),quaternion_workspace_xyzw=Rotation.from_matrix(self.R_ws).as_quat().tolist(),size_mm=[50]*3,frame_camera='color optical: +X right, +Y down, +Z forward',orientation_symmetry='24 proper cube rotations',orientation_ambiguous=bool(self.det.ambiguous),pose_quality='provisional' if self.det.ambiguous else 'geometrically_consistent',measured_top_height_mm=float(self.det.height_mm),visibility=self.det.visibility,depth_valid_fraction=self.det.depth_fraction,fit_residual_mm=self.det.residual_mm,position_std_proxy_mm=self.std.tolist(),orientation_std_proxy_deg=self.det.orientation_std_deg,velocity_camera_mm_s=self.velocity.tolist(),support=self.det.mode,confidence=self.det.score,pose_locked=bool(self.pose_locked),robot_ready=False,robot_ready_reason='External ground truth and robot safety validation required')

class Tracker:
    """Fixed identity slots, timestamp-aware constant velocity Kalman filter."""
    def __init__(self): self.reset()
    def reset(self): self.slots={n:None for n in COLOR_NAMES}
    def priors(self,t):
        return {n:(s['x'][:3]+s['x'][3:]*min(.4,max(0,t-s['t'])),s['R']) for n,s in self.slots.items() if s is not None and t-s['seen']<.8}
    def update(self,dets,t,unix=None):
        if unix is None: unix=time.time()
        by={d.color:d for d in dets if d.verified}
        H=np.c_[np.eye(3),np.zeros((3,3))]
        for name in COLOR_NAMES:
            d=by.get(name); s=self.slots[name]
            if s is not None:
                dt=max(.001,min(1.,t-s['t'])); F=np.eye(6); F[:3,3:]=np.eye(3)*dt
                G=np.vstack((np.eye(3)*dt**2/2,np.eye(3)*dt)); s['x']=F@s['x']; s['P']=F@s['P']@F.T+G@G.T*(35 if s.get('quiet',0)>=3 else 180)**2; s['t']=t
            if d is None:
                if s is not None: s['stable']=0; s['observed']=False; s['hits']=0; s['quiet']=0
                continue
            if s is None or t-s['seen']>.8 or np.linalg.norm(d.center_cam-s['x'][:3])>75:
                # Reacquisition resets motion but never identity. Requires new lock evidence.
                self.slots[name]=dict(x=np.r_[d.center_cam,np.zeros(3)],P=np.diag([25.]*3+[2500.]*3),R=d.R_cam.copy(),t=t,seen=t,unix=unix,stable=0,hits=1,observed=True,d=d,last=d.center_cam.copy(),raw_R=d.R_cam.copy(),quiet=0); continue
            dt=max(.001,t-s['seen']); delta=np.linalg.norm(d.center_cam-s['last']); ang=rotation_error(d.R_cam,s.get('raw_R',s['R']))
            quiet=delta<4 and ang<8
            s['quiet']=s.get('quiet',0)+1 if quiet else 0
            if not quiet: s['P'][:3,:3]+=np.eye(3)*min(900.,delta**2)
            M=np.diag(np.maximum(3.,d.position_std_mm)**2); K=s['P']@H.T@np.linalg.inv(H@s['P']@H.T+M)
            s['x']+=K@(d.center_cam-H@s['x']); A=np.eye(6)-K@H; s['P']=A@s['P']@A.T+K@M@K.T
            R=equivalent_rotation(d.R_cam,s['R']); dr=Rotation.from_matrix(R@s['R'].T).as_rotvec(); s['R']=Rotation.from_rotvec((.22 if s['quiet']>=3 else .8)*dr).as_matrix()@s['R']
            stable=(delta<3.5 and ang<5 and np.linalg.norm(s['x'][3:])<12 and d.visibility>=.70 and d.residual_mm<=7 and not d.ambiguous and np.max(d.position_std_mm)<=8 and d.orientation_std_deg<=12 and dt<=.5)
            s['stable']=s['stable']+1 if stable else 0; s['hits']+=1; s.update(seen=t,unix=unix,observed=True,d=d,last=d.center_cam.copy(),raw_R=d.R_cam.copy())
    def snapshot(self,calib,intr,t=None):
        if t is None: t=time.monotonic()
        out=[]; T=calib.T_cam_ws
        if T is None: return out
        for j,n in enumerate(COLOR_NAMES,1):
            s=self.slots[n]
            if s is None or t-s['seen']>1.0: continue
            d=s['d']; c=s['x'][:3].copy(); R=s['R']; age=t-s['seen']
            state='OCCLUDED' if not s['observed'] else ('POSE_LOCKED' if s['stable']>=4 else ('MOVING' if np.linalg.norm(s['x'][3:])>12 else ('SUPPORT_ESTIMATE' if d.mode=='TABLE_HYPOTHESIS' and d.ambiguous else 'TRACKING')))
            if age>MAX_AGE: state='STALE'
            out.append(TrackedCube(j,n,c,R.copy(),(c-T[:3,3])@T[:3,:3],T[:3,:3].T@R,d,state,s['seen'],s['unix'],s['x'][3:].copy(),np.maximum(np.sqrt(np.maximum(0,np.diag(s['P'])[:3])),d.position_std_mm),tuple(intr.project(c)[0])))
        return out

