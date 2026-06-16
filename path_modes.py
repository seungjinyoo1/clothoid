"""
path_modes.py - 3가지 경로 모드 고수준 API

clothoid_core.py의 저수준 함수를 모드별로 래핑.
GUI는 이 모듈의 클래스만 직접 호출함.
"""

import numpy as np
from clothoid_core import (
    PathData,
    PathState,
    ConvergenceError,
    compute_clothoid_segment,
    compute_s_curve,
    solve_g2_path,
)


class SingleClothoidMode:
    """단일 클로소이드 세그먼트 모드."""

    # 파라미터 정의: (이름, 최솟값, 최댓값, 기본값, 표시 이름, 단위)
    PARAMS = [
        ("A",         0.5,   15.0,   3.0,  "A (클로소이드)",  ""),
        ("L",         1.0,   60.0,  20.0,  "L (길이)",        "m"),
        ("x0",      -50.0,   50.0,   0.0,  "X₀ (시작 X)",    "m"),
        ("y0",      -50.0,   50.0,   0.0,  "Y₀ (시작 Y)",    "m"),
        ("theta0_deg", -180.0, 180.0, 0.0, "θ₀ (헤딩)",       "°"),
        ("kappa0",   -1.0,    1.0,   0.0,  "κ₀ (초기 곡률)", "1/m"),
    ]

    def compute(
        self,
        A: float,
        L: float,
        x0: float,
        y0: float,
        theta0_deg: float,
        kappa0: float,
    ) -> PathData:
        theta0 = np.radians(theta0_deg)
        return compute_clothoid_segment(
            A=A, L=L, x0=x0, y0=y0,
            theta0=theta0, kappa0=kappa0,
            kappa_sign=1.0,
        )


class SCurveMode:
    """S-curve (Clothoid Pair) 모드."""

    PARAMS = [
        ("A1",        0.5,  15.0,   3.0,  "A₁ (세그먼트 1)", ""),
        ("A2",        0.5,  15.0,   3.0,  "A₂ (세그먼트 2)", ""),
        ("L1",        1.0,  40.0,  15.0,  "L₁ (길이 1)",     "m"),
        ("L2",        1.0,  40.0,  15.0,  "L₂ (길이 2)",     "m"),
        ("x0",      -50.0,  50.0,   0.0,  "X₀ (시작 X)",     "m"),
        ("y0",      -50.0,  50.0,   0.0,  "Y₀ (시작 Y)",     "m"),
        ("theta0_deg", -180.0, 180.0, 0.0, "θ₀ (헤딩)",      "°"),
    ]

    def compute(
        self,
        A1: float, A2: float,
        L1: float, L2: float,
        x0: float, y0: float,
        theta0_deg: float,
    ) -> PathData:
        theta0 = np.radians(theta0_deg)
        return compute_s_curve(A1, A2, L1, L2, x0, y0, theta0)


class G2PlannerMode:
    """G2 연속 경로 계획 모드."""

    PARAMS = [
        ("start_x",         -100.0, 100.0,  -20.0, "시작 X",     "m"),
        ("start_y",         -100.0, 100.0,  -10.0, "시작 Y",     "m"),
        ("start_theta_deg", -180.0, 180.0,    0.0, "시작 헤딩",  "°"),
        ("start_kappa",       -1.0,   1.0,    0.0, "시작 곡률", "1/m"),
        ("end_x",           -100.0, 100.0,   30.0, "끝 X",       "m"),
        ("end_y",           -100.0, 100.0,   20.0, "끝 Y",       "m"),
        ("end_theta_deg",   -180.0, 180.0,   45.0, "끝 헤딩",    "°"),
        ("end_kappa",         -1.0,   1.0,    0.0, "끝 곡률",   "1/m"),
    ]

    def compute(
        self,
        start_x: float, start_y: float,
        start_theta_deg: float, start_kappa: float,
        end_x: float, end_y: float,
        end_theta_deg: float, end_kappa: float,
    ) -> PathData:
        start = PathState(
            x=start_x, y=start_y,
            theta=np.radians(start_theta_deg),
            kappa=start_kappa,
        )
        end = PathState(
            x=end_x, y=end_y,
            theta=np.radians(end_theta_deg),
            kappa=end_kappa,
        )
        # ConvergenceError는 호출자(GUI)에서 처리
        return solve_g2_path(start, end)


# 모드 레지스트리 (gui_app.py에서 사용)
MODES = {
    "single":  SingleClothoidMode(),
    "scurve":  SCurveMode(),
    "g2":      G2PlannerMode(),
}

MODE_LABELS = {
    "single": "Single Clothoid",
    "scurve": "S-Curve",
    "g2":     "G2 계획",
}
