"""
clothoid_core.py - 클로소이드 경로 핵심 수학 엔진

수학적 기반:
  κ(s) = κ₀ + s / A²
  θ(s) = θ₀ + κ₀·s + s² / (2·A²)
  x(s) = x₀ + ∫₀ˢ cos(θ(t)) dt
  y(s) = y₀ + ∫₀ˢ sin(θ(t)) dt

GUI/matplotlib 의존성 없음 - 순수 수치 계산 레이어
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import fresnel
from scipy.optimize import least_squares
from dataclasses import dataclass
from typing import Optional


@dataclass
class PathState:
    """경로 상태 (위치 + 자세 + 곡률)"""
    x: float
    y: float
    theta: float   # 라디안
    kappa: float   # 1/m


@dataclass
class PathData:
    """경로 계산 결과"""
    s: np.ndarray       # 호길이 배열
    x: np.ndarray       # X 좌표
    y: np.ndarray       # Y 좌표
    theta: np.ndarray   # 헤딩 (라디안)
    kappa: np.ndarray   # 곡률 (1/m)

    def start_state(self) -> "PathState":
        return PathState(self.x[0], self.y[0], self.theta[0], self.kappa[0])

    def end_state(self) -> "PathState":
        return PathState(self.x[-1], self.y[-1], self.theta[-1], self.kappa[-1])

    def concatenate(self, other: "PathData") -> "PathData":
        """두 PathData를 호길이 기준으로 이어붙임"""
        s_offset = self.s[-1]
        return PathData(
            s=np.concatenate([self.s, other.s[1:] + s_offset]),
            x=np.concatenate([self.x, other.x[1:]]),
            y=np.concatenate([self.y, other.y[1:]]),
            theta=np.concatenate([self.theta, other.theta[1:]]),
            kappa=np.concatenate([self.kappa, other.kappa[1:]]),
        )


class ConvergenceError(Exception):
    """G2 최적화 수렴 실패"""
    pass


def compute_clothoid_segment(
    A: float,
    L: float,
    x0: float = 0.0,
    y0: float = 0.0,
    theta0: float = 0.0,
    kappa0: float = 0.0,
    kappa_sign: float = 1.0,
    n_points: int = 500,
) -> PathData:
    """
    일반화 클로소이드 세그먼트 수치 계산.

    Parameters
    ----------
    A          : 클로소이드 파라미터 (양수, 곡률 변화율 = 1/A²)
    L          : 세그먼트 길이 (m)
    x0, y0     : 시작 위치
    theta0     : 시작 헤딩 (라디안)
    kappa0     : 시작 곡률 (1/m)
    kappa_sign : +1.0 (곡률 증가) 또는 -1.0 (곡률 감소, S-curve 2번째 세그먼트)
    n_points   : 수치 적분 샘플 수
    """
    A = max(abs(A), 1e-6)
    L = max(abs(L), 1e-6)

    s = np.linspace(0.0, L, n_points)

    # κ(s) = κ₀ + sign * s / A²
    kappa = kappa0 + kappa_sign * s / (A ** 2)

    # θ(s) = θ₀ + κ₀·s + sign * s²/(2·A²)
    theta = theta0 + kappa0 * s + kappa_sign * s ** 2 / (2.0 * A ** 2)

    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    x_rel = np.concatenate([[0.0], cumulative_trapezoid(cos_t, s)])
    y_rel = np.concatenate([[0.0], cumulative_trapezoid(sin_t, s)])

    return PathData(
        s=s,
        x=x0 + x_rel,
        y=y0 + y_rel,
        theta=theta,
        kappa=kappa,
    )


def validate_pure_clothoid(A: float = 3.0, L: float = 20.0) -> dict:
    """
    순수 클로소이드(κ₀=0, θ₀=0)에서 수치 적분과 Fresnel 닫힌 형태를 비교.

    Fresnel 표준형:
      x = A*sqrt(pi) * C(s / (A*sqrt(pi)))
      y = A*sqrt(pi) * S(s / (A*sqrt(pi)))
    scipy.special.fresnel(t) → (S(t), C(t)) 순서로 반환됨에 주의.
    """
    scale = A * np.sqrt(np.pi)
    numerical = compute_clothoid_segment(A, L, kappa0=0.0, theta0=0.0, n_points=1000)

    t = numerical.s / scale
    S_f, C_f = fresnel(t)

    x_fresnel = scale * C_f
    y_fresnel = scale * S_f

    err_x = np.max(np.abs(numerical.x - x_fresnel))
    err_y = np.max(np.abs(numerical.y - y_fresnel))

    return {
        "max_error_x": err_x,
        "max_error_y": err_y,
        "passed": (err_x < 1e-4 and err_y < 1e-4),
        "x_numerical": numerical.x,
        "y_numerical": numerical.y,
        "x_fresnel": x_fresnel,
        "y_fresnel": y_fresnel,
    }


def compute_s_curve(
    A1: float, A2: float,
    L1: float, L2: float,
    x0: float = 0.0,
    y0: float = 0.0,
    theta0: float = 0.0,
) -> PathData:
    """
    S-curve (Clothoid Pair): 두 클로소이드를 반전 연결.

    세그먼트 1: κ₀=0에서 κ_peak로 증가 (kappa_sign=+1)
    세그먼트 2: κ_peak에서 역방향 감소  (kappa_sign=-1)
    """
    seg1 = compute_clothoid_segment(A1, L1, x0, y0, theta0, kappa0=0.0, kappa_sign=1.0)
    end1 = seg1.end_state()
    seg2 = compute_clothoid_segment(
        A2, L2,
        x0=end1.x, y0=end1.y,
        theta0=end1.theta,
        kappa0=end1.kappa,
        kappa_sign=-1.0,
    )
    return seg1.concatenate(seg2)


def _integrate_chain(p: np.ndarray, start: PathState, n_points: int = 200) -> PathState:
    """3-세그먼트 체인을 적분하여 최종 상태 반환."""
    A1, L1, A2, L2, A3, L3 = p
    signs = [1.0, -1.0, 1.0]
    state = start
    for A, L, sign in zip([A1, A2, A3], [L1, L2, L3], signs):
        seg = compute_clothoid_segment(
            A, L, state.x, state.y, state.theta, state.kappa,
            kappa_sign=sign, n_points=n_points
        )
        state = seg.end_state()
    return state


def _g2_residual(p: np.ndarray, start: PathState, end: PathState) -> np.ndarray:
    """G2 잔차: [Δx, Δy, Δθ, Δκ]"""
    try:
        actual = _integrate_chain(np.abs(p), start)
        return np.array([
            actual.x - end.x,
            actual.y - end.y,
            actual.theta - end.theta,
            actual.kappa - end.kappa,
        ])
    except Exception:
        return np.ones(4) * 1e6


def _make_initial_guess(start: PathState, end: PathState) -> np.ndarray:
    """시작-끝 거리 기반 초기 추정값 생성."""
    dist = max(np.hypot(end.x - start.x, end.y - start.y), 1.0)
    L_each = dist / 3.0
    kappa_diff = abs(end.kappa - start.kappa) + 1e-6
    A_each = np.clip(np.sqrt(dist / kappa_diff), 0.5, 50.0)
    return np.array([A_each, L_each, A_each, L_each, A_each, L_each])


def solve_g2_path(start: PathState, end: PathState, n_points: int = 300) -> PathData:
    """
    G2 연속 경로 계획 (시작/끝 위치+헤딩+곡률 지정).

    자유 파라미터: A1,L1,A2,L2,A3,L3 = 6개
    경계조건: x,y,θ,κ at end = 4개
    """
    p0 = _make_initial_guess(start, end)
    seeds = [
        p0,
        p0 * 1.5,
        p0 * 0.7,
        p0 * np.array([1.2, 0.8, 0.9, 1.1, 1.1, 0.9]),
    ]

    best_result = None
    best_cost = np.inf

    for seed in seeds:
        try:
            result = least_squares(
                _g2_residual,
                seed,
                args=(start, end),
                bounds=([0.05] * 6, [200.0] * 6),
                method="trf",
                ftol=1e-8,
                xtol=1e-8,
                gtol=1e-8,
                max_nfev=2000,
            )
            cost = np.max(np.abs(result.fun))
            if cost < best_cost:
                best_cost = cost
                best_result = result
        except Exception:
            continue

    if best_result is None or best_cost > 0.5:
        raise ConvergenceError(
            f"G2 경로 수렴 실패 (최대 잔차: {best_cost:.4f})\n"
            "시작/끝 조건을 완화하거나 초기 위치를 조정해 보세요."
        )

    p_opt = np.abs(best_result.x)
    A1, L1, A2, L2, A3, L3 = p_opt
    signs = [1.0, -1.0, 1.0]
    state = start
    segments = []
    for A, L, sign in zip([A1, A2, A3], [L1, L2, L3], signs):
        seg = compute_clothoid_segment(
            A, L, state.x, state.y, state.theta, state.kappa,
            kappa_sign=sign, n_points=n_points
        )
        segments.append(seg)
        state = seg.end_state()

    result_path = segments[0]
    for seg in segments[1:]:
        result_path = result_path.concatenate(seg)
    return result_path


if __name__ == "__main__":
    print("=== clothoid_core.py 자체 검증 ===")

    val = validate_pure_clothoid(A=3.0, L=20.0)
    status = "PASS" if val["passed"] else "FAIL"
    print(f"[{status}] Fresnel 검증 - max_err_x={val['max_error_x']:.2e}, max_err_y={val['max_error_y']:.2e}")

    seg = compute_clothoid_segment(A=3.0, L=20.0, theta0=0.0, kappa0=0.0)
    print(f"[OK] Single clothoid - 종점: ({seg.x[-1]:.3f}, {seg.y[-1]:.3f})")

    scurve = compute_s_curve(A1=3.0, A2=3.0, L1=15.0, L2=15.0)
    print(f"[OK] S-curve - 총 길이: {scurve.s[-1]:.1f}m, 종점: ({scurve.x[-1]:.3f}, {scurve.y[-1]:.3f})")

    start = PathState(x=0, y=0, theta=0.0, kappa=0.0)
    end   = PathState(x=30, y=20, theta=np.radians(45), kappa=0.0)
    try:
        g2 = solve_g2_path(start, end)
        end_actual = g2.end_state()
        err_pos = np.hypot(end_actual.x - end.x, end_actual.y - end.y)
        print(f"[OK] G2 경로 - 종점 위치 오차: {err_pos:.4f}m")
    except ConvergenceError as e:
        print(f"[WARN] G2: {e}")

    print("=== 검증 완료 ===")

