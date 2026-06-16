"""
animation_controller.py - 차량 애니메이션 컨트롤러

FuncAnimation 기반 차량(삼각형) 이동 애니메이션.
중요: self.anim을 반드시 인스턴스 변수로 유지해야 GC 방지됨.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon as MplPolygon
from clothoid_core import PathData


class AnimationController:
    """
    matplotlib Axes 위에 차량 삼각형이 경로를 따라 이동하는 애니메이션.

    Parameters
    ----------
    ax     : 애니메이션을 그릴 matplotlib Axes (ax_anim)
    canvas : FigureCanvasTkAgg 인스턴스
    """

    VEHICLE_SIZE = 1.2    # 삼각형 크기 (m)
    DEFAULT_INTERVAL = 50 # 프레임 간격 (ms)

    def __init__(self, ax, canvas):
        self.ax = ax
        self.canvas = canvas
        self.anim = None          # 반드시 인스턴스 변수로 유지 (GC 방지)
        self.is_playing = False
        self.path_data: PathData | None = None
        self._frame_count = 0

        # 경로 배경선
        self.line_path, = ax.plot([], [], "b-", linewidth=1.5, alpha=0.4, zorder=1)

        # 차량 삼각형 패치
        self.vehicle_patch = MplPolygon(
            np.zeros((3, 2)),
            closed=True,
            color="red",
            zorder=5,
            alpha=0.9,
        )
        ax.add_patch(self.vehicle_patch)

        # 헤딩 화살표
        self.arrow = ax.annotate(
            "",
            xy=(0, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="darkred", lw=2),
            zorder=6,
        )

        # 현재 위치 마커
        self.pos_dot, = ax.plot([], [], "ro", markersize=4, zorder=7)

        ax.set_aspect("equal")
        ax.set_title("차량 애니메이션", fontsize=10)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.grid(True, alpha=0.3)

    # ------------------------------------------------------------------
    # 경로 설정
    # ------------------------------------------------------------------

    def set_path(self, path_data: PathData) -> None:
        """새 경로 데이터 설정 및 배경선 갱신."""
        self.path_data = path_data
        self._frame_count = len(path_data.x)

        # 경로 배경선 갱신
        self.line_path.set_data(path_data.x, path_data.y)

        # 축 범위 재계산
        self.ax.relim()
        self.ax.autoscale_view()

        # 현재 프레임을 첫 위치로 초기화
        self._update_vehicle(0)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # 차량 모양 계산
    # ------------------------------------------------------------------

    def _make_triangle(self, x: float, y: float, theta: float) -> np.ndarray:
        """헤딩 방향으로 향하는 삼각형 정점 (3×2 배열)."""
        s = self.VEHICLE_SIZE
        # 앞쪽 꼭짓점
        front = np.array([np.cos(theta),  np.sin(theta)]) * s
        # 뒤쪽 좌/우 꼭짓점
        left  = np.array([-np.sin(theta),  np.cos(theta)]) * s * 0.5
        right = np.array([ np.sin(theta), -np.cos(theta)]) * s * 0.5
        return np.array([
            [x + front[0],  y + front[1]],
            [x + right[0],  y + right[1]],
            [x + left[0],   y + left[1]],
        ])

    def _update_vehicle(self, idx: int) -> None:
        """인덱스에 해당하는 프레임으로 차량 상태 갱신."""
        if self.path_data is None:
            return
        idx = int(idx) % self._frame_count
        x     = self.path_data.x[idx]
        y     = self.path_data.y[idx]
        theta = self.path_data.theta[idx]

        # 삼각형 갱신
        verts = self._make_triangle(x, y, theta)
        self.vehicle_patch.set_xy(verts)

        # 화살표 갱신 (차량 앞방향)
        s = self.VEHICLE_SIZE
        arrow_end = (x + np.cos(theta) * s * 1.8, y + np.sin(theta) * s * 1.8)
        self.arrow.set_position((x, y))
        self.arrow.xy = arrow_end

        # 위치 점
        self.pos_dot.set_data([x], [y])

    # ------------------------------------------------------------------
    # 애니메이션 콜백
    # ------------------------------------------------------------------

    def _animate_frame(self, frame: int):
        """FuncAnimation 콜백."""
        self._update_vehicle(frame)
        return self.vehicle_patch, self.pos_dot

    # ------------------------------------------------------------------
    # 재생 / 정지 제어
    # ------------------------------------------------------------------

    def play(self, interval_ms: int = DEFAULT_INTERVAL) -> None:
        """애니메이션 재생 (이미 실행 중이면 재시작)."""
        if self.path_data is None:
            return

        # 기존 애니메이션 정지
        if self.anim is not None:
            try:
                self.anim.event_source.stop()
            except Exception:
                pass

        n = self._frame_count
        self.anim = FuncAnimation(
            self.canvas.figure,
            self._animate_frame,
            frames=n,
            interval=interval_ms,
            blit=True,
            repeat=True,
            cache_frame_data=False,
        )
        self.is_playing = True
        self.canvas.draw()

    def pause(self) -> None:
        """애니메이션 일시정지."""
        if self.anim is not None:
            try:
                self.anim.event_source.stop()
            except Exception:
                pass
        self.is_playing = False

    def resume(self) -> None:
        """일시정지 후 재개."""
        if self.anim is not None:
            try:
                self.anim.event_source.start()
            except Exception:
                self.play()
        self.is_playing = True

    def toggle_play_pause(self) -> bool:
        """재생/일시정지 토글. 현재 재생 상태 반환."""
        if self.is_playing:
            self.pause()
        else:
            if self.anim is None:
                self.play()
            else:
                self.resume()
        return self.is_playing

    def set_speed(self, speed_factor: float) -> None:
        """
        재생 속도 조절 (1.0 = 기본속도).
        speed_factor > 1 → 빠름, < 1 → 느림.
        """
        interval_ms = max(10, int(self.DEFAULT_INTERVAL / max(speed_factor, 0.1)))
        if self.is_playing:
            self.play(interval_ms=interval_ms)
