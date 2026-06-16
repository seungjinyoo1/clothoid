"""
gui_app.py - Clothoid 경로 계획 인터랙티브 GUI

레이아웃:
  왼쪽: matplotlib 2x2 서브플롯 (경로, 곡률, 헤딩, 차량 애니메이션)
  오른쪽: tkinter 컨트롤 패널 (모드 전환, 파라미터 슬라이더, 애니메이션)

성능 규칙:
  - 슬라이더 콜백에서 ax.clear() 금지 → set_data() + draw_idle()
  - FuncAnimation은 AnimationController.anim 인스턴스 변수로 유지
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from clothoid_core import ConvergenceError, PathData
from path_modes import MODES, MODE_LABELS
from animation_controller import AnimationController

# 한글 폰트 설정 (Windows)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


class ClothoidApp:
    """메인 애플리케이션 클래스."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Clothoid Path Planner  |  자율주행 경로 계획")
        self.root.geometry("1440x860")
        self.root.minsize(1100, 700)

        self._current_mode = "single"
        self._sliders: dict[str, tk.Scale] = {}
        self._slider_vars: dict[str, tk.DoubleVar] = {}
        self._slider_labels: dict[str, tk.Label] = {}
        self._path_data: PathData | None = None
        self._computing_g2 = False   # G2 계산 중 플래그

        self._build_layout()
        self._build_control_panel()
        self._build_plots()

        # 초기 경로 계산
        self._update_path()

    # ==================================================================
    # 레이아웃 구성
    # ==================================================================

    def _build_layout(self):
        """좌(matplotlib) + 우(컨트롤) 분할."""
        self.fig_frame = tk.Frame(self.root, bg="#f0f0f0")
        self.fig_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 오른쪽 컨트롤 패널 (고정 너비, 스크롤 가능)
        ctrl_outer = tk.Frame(self.root, width=340, bg="#e8e8e8",
                              relief=tk.RIDGE, bd=2)
        ctrl_outer.pack(side=tk.RIGHT, fill=tk.Y)
        ctrl_outer.pack_propagate(False)

        ctrl_canvas = tk.Canvas(ctrl_outer, bg="#e8e8e8", highlightthickness=0)
        scrollbar = ttk.Scrollbar(ctrl_outer, orient=tk.VERTICAL,
                                   command=ctrl_canvas.yview)
        self.ctrl_frame = tk.Frame(ctrl_canvas, bg="#e8e8e8", padx=10, pady=6)

        self.ctrl_frame.bind(
            "<Configure>",
            lambda e: ctrl_canvas.configure(
                scrollregion=ctrl_canvas.bbox("all")
            ),
        )
        ctrl_canvas.create_window((0, 0), window=self.ctrl_frame, anchor="nw")
        ctrl_canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        ctrl_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 마우스 휠 스크롤
        def _on_mousewheel(event):
            ctrl_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        ctrl_canvas.bind_all("<MouseWheel>", _on_mousewheel)

    # ==================================================================
    # matplotlib Figure 및 서브플롯
    # ==================================================================

    def _build_plots(self):
        """2x2 서브플롯 생성 및 초기 artist 등록."""
        self.fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        self.fig.subplots_adjust(hspace=0.38, wspace=0.35)
        self.fig.patch.set_facecolor("#f0f0f0")

        self.ax_path  = axes[0, 0]
        self.ax_kappa = axes[0, 1]
        self.ax_theta = axes[1, 0]
        self.ax_anim  = axes[1, 1]

        # 서브플롯 제목/라벨
        self.ax_path.set_title("경로 (X-Y)", fontsize=10, fontweight="bold")
        self.ax_path.set_xlabel("X (m)"); self.ax_path.set_ylabel("Y (m)")
        self.ax_path.set_aspect("equal"); self.ax_path.grid(True, alpha=0.3)

        self.ax_kappa.set_title("곡률 κ vs 호길이 s", fontsize=10, fontweight="bold")
        self.ax_kappa.set_xlabel("s (m)"); self.ax_kappa.set_ylabel("κ (1/m)")
        self.ax_kappa.grid(True, alpha=0.3)
        self.ax_kappa.axhline(0, color="gray", linewidth=0.8, linestyle="--")

        self.ax_theta.set_title("헤딩 θ vs 호길이 s", fontsize=10, fontweight="bold")
        self.ax_theta.set_xlabel("s (m)"); self.ax_theta.set_ylabel("θ (°)")
        self.ax_theta.grid(True, alpha=0.3)

        # 시작/끝점 마커 (G2 모드)
        self.start_dot, = self.ax_path.plot([], [], "go", markersize=8,
                                             label="시작", zorder=6)
        self.end_dot,   = self.ax_path.plot([], [], "rs", markersize=8,
                                             label="끝",   zorder=6)
        self.ax_path.legend(fontsize=8, loc="upper left")

        # 메인 경로 라인 (set_data로만 갱신)
        self.line_path,  = self.ax_path.plot([], [], "b-", linewidth=2.0, zorder=3)
        self.line_kappa, = self.ax_kappa.plot([], [], "r-", linewidth=1.8)
        self.line_theta, = self.ax_theta.plot([], [], "g-", linewidth=1.8)

        # FigureCanvas 임베딩
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.fig_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 차량 애니메이션 컨트롤러
        self.anim_ctrl = AnimationController(self.ax_anim, self.canvas)

    # ==================================================================
    # 컨트롤 패널
    # ==================================================================

    def _build_control_panel(self):
        """오른쪽 컨트롤 패널 전체 구성."""
        cf = self.ctrl_frame

        # ── 타이틀
        tk.Label(cf, text="Clothoid Planner", font=("Arial", 13, "bold"),
                 bg="#e8e8e8", fg="#1a1a2e").pack(pady=(8, 4))
        ttk.Separator(cf, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        # ── 모드 전환 버튼
        tk.Label(cf, text="경로 모드", font=("Arial", 9, "bold"),
                 bg="#e8e8e8").pack(anchor=tk.W)

        mode_frame = tk.Frame(cf, bg="#e8e8e8")
        mode_frame.pack(fill=tk.X, pady=(2, 6))

        self._mode_buttons: dict[str, tk.Button] = {}
        btn_colors = {"single": "#4a90d9", "scurve": "#e67e22", "g2": "#27ae60"}
        for key, label in MODE_LABELS.items():
            btn = tk.Button(
                mode_frame, text=label,
                font=("Arial", 8, "bold"),
                bg=btn_colors[key], fg="white",
                activebackground="#2c3e50", activeforeground="white",
                relief=tk.FLAT, padx=6, pady=4,
                command=lambda k=key: self._switch_mode(k),
            )
            btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            self._mode_buttons[key] = btn

        ttk.Separator(cf, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=4)

        # ── 파라미터 슬라이더 영역 (동적으로 생성)
        self.param_label = tk.Label(cf, text="파라미터", font=("Arial", 9, "bold"),
                                     bg="#e8e8e8")
        self.param_label.pack(anchor=tk.W)

        self.slider_frame = tk.Frame(cf, bg="#e8e8e8")
        self.slider_frame.pack(fill=tk.X)

        ttk.Separator(cf, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # ── 애니메이션 컨트롤
        tk.Label(cf, text="애니메이션", font=("Arial", 9, "bold"),
                 bg="#e8e8e8").pack(anchor=tk.W)

        anim_frame = tk.Frame(cf, bg="#e8e8e8")
        anim_frame.pack(fill=tk.X, pady=(2, 4))

        self.play_btn = tk.Button(
            anim_frame, text="▶ 재생",
            font=("Arial", 9, "bold"),
            bg="#2ecc71", fg="white",
            relief=tk.FLAT, padx=8, pady=5,
            command=self._toggle_animation,
        )
        self.play_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        tk.Button(
            anim_frame, text="⏮ 처음",
            font=("Arial", 9),
            bg="#95a5a6", fg="white",
            relief=tk.FLAT, padx=8, pady=5,
            command=self._reset_animation,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        # 속도 슬라이더
        speed_frame = tk.Frame(cf, bg="#e8e8e8")
        speed_frame.pack(fill=tk.X, pady=(0, 4))
        tk.Label(speed_frame, text="속도", bg="#e8e8e8",
                 font=("Arial", 8)).pack(side=tk.LEFT)
        self._speed_var = tk.DoubleVar(value=1.0)
        spd = tk.Scale(
            speed_frame, variable=self._speed_var,
            from_=0.2, to=5.0, resolution=0.1, orient=tk.HORIZONTAL,
            bg="#e8e8e8", highlightthickness=0, length=180,
            command=self._on_speed_change,
        )
        spd.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Separator(cf, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=6)

        # ── 상태 표시
        tk.Label(cf, text="상태", font=("Arial", 9, "bold"),
                 bg="#e8e8e8").pack(anchor=tk.W)
        self.status_var = tk.StringVar(value="준비")
        self.status_label = tk.Label(
            cf, textvariable=self.status_var,
            font=("Arial", 8), bg="#e8e8e8",
            fg="#2c3e50", wraplength=300, justify=tk.LEFT,
        )
        self.status_label.pack(anchor=tk.W, pady=(2, 8))

        # 초기 슬라이더 생성
        self._rebuild_sliders("single")
        self._highlight_mode_button("single")

    # ==================================================================
    # 슬라이더 관리
    # ==================================================================

    def _rebuild_sliders(self, mode_key: str):
        """모드 전환 시 슬라이더를 재구성."""
        # 기존 슬라이더 제거
        for w in self.slider_frame.winfo_children():
            w.destroy()
        self._sliders.clear()
        self._slider_vars.clear()
        self._slider_labels.clear()

        mode = MODES[mode_key]
        for param_def in mode.PARAMS:
            name, vmin, vmax, vdefault, label_text, unit = param_def
            self._add_slider(name, vmin, vmax, vdefault, label_text, unit)

    def _add_slider(
        self,
        name: str,
        vmin: float, vmax: float, vdefault: float,
        label_text: str, unit: str,
    ):
        """개별 슬라이더 + 값 표시 라벨 추가."""
        row = tk.Frame(self.slider_frame, bg="#e8e8e8")
        row.pack(fill=tk.X, pady=1)

        # 파라미터 이름
        lbl = tk.Label(row, text=label_text, bg="#e8e8e8",
                       font=("Arial", 8), width=14, anchor=tk.W)
        lbl.pack(side=tk.LEFT)

        var = tk.DoubleVar(value=vdefault)
        resolution = (vmax - vmin) / 200.0

        slider = tk.Scale(
            row, variable=var,
            from_=vmin, to=vmax,
            resolution=resolution,
            orient=tk.HORIZONTAL,
            bg="#e8e8e8", highlightthickness=0,
            length=140, showvalue=False,
            command=lambda v, n=name: self._on_slider_change(n, v),
        )
        slider.pack(side=tk.LEFT)

        # 값 표시 라벨
        val_lbl = tk.Label(row, bg="#e8e8e8", font=("Consolas", 8),
                            width=8, anchor=tk.E)
        val_lbl.config(text=f"{vdefault:.2f}{unit}")
        val_lbl.pack(side=tk.LEFT, padx=(2, 0))

        self._sliders[name] = slider
        self._slider_vars[name] = var
        self._slider_labels[name] = (val_lbl, unit)

    def _get_params(self) -> dict:
        """현재 슬라이더 값을 dict로 반환."""
        return {name: var.get() for name, var in self._slider_vars.items()}

    # ==================================================================
    # 이벤트 핸들러
    # ==================================================================

    def _switch_mode(self, mode_key: str):
        """모드 전환."""
        self._current_mode = mode_key
        self._rebuild_sliders(mode_key)
        self._highlight_mode_button(mode_key)

        # G2 모드는 백그라운드 계산 (시간이 걸릴 수 있음)
        self._update_path()

    def _highlight_mode_button(self, active_key: str):
        """활성 모드 버튼 강조."""
        btn_colors = {"single": "#4a90d9", "scurve": "#e67e22", "g2": "#27ae60"}
        for key, btn in self._mode_buttons.items():
            if key == active_key:
                btn.config(relief=tk.SUNKEN, bd=2)
            else:
                btn.config(relief=tk.FLAT, bd=0, bg=btn_colors[key])

    def _on_slider_change(self, name: str, value: str):
        """슬라이더 변경 콜백 - 값 표시 갱신 + 경로 재계산."""
        try:
            v = float(value)
        except ValueError:
            return

        if name in self._slider_labels:
            lbl, unit = self._slider_labels[name]
            lbl.config(text=f"{v:.2f}{unit}")

        # G2 모드는 계산 비용이 높으므로 딜레이 후 실행
        if self._current_mode == "g2":
            if hasattr(self, "_g2_after_id"):
                self.root.after_cancel(self._g2_after_id)
            self._g2_after_id = self.root.after(400, self._update_path)
        else:
            self._update_path()

    def _on_speed_change(self, value):
        """애니메이션 속도 변경."""
        speed = float(value)
        self.anim_ctrl.set_speed(speed)

    def _toggle_animation(self):
        """재생/정지 토글."""
        if self._path_data is None:
            return
        playing = self.anim_ctrl.toggle_play_pause()
        if playing:
            self.play_btn.config(text="⏸ 정지", bg="#e74c3c")
        else:
            self.play_btn.config(text="▶ 재생", bg="#2ecc71")

    def _reset_animation(self):
        """애니메이션 처음으로."""
        self.anim_ctrl.pause()
        self.play_btn.config(text="▶ 재생", bg="#2ecc71")
        if self._path_data is not None:
            self.anim_ctrl.set_path(self._path_data)

    # ==================================================================
    # 경로 계산 및 플롯 갱신
    # ==================================================================

    def _update_path(self):
        """파라미터로 경로를 계산하고 모든 서브플롯을 갱신."""
        if self._computing_g2:
            return

        params = self._get_params()
        mode_key = self._current_mode
        mode = MODES[mode_key]

        if mode_key == "g2":
            self._compute_g2_async(params, mode)
        else:
            try:
                path = mode.compute(**params)
                self._apply_path(path)
                self._set_status(f"경로 계산 완료 | 총 길이: {path.s[-1]:.1f} m", "ok")
            except Exception as e:
                self._set_status(f"오류: {e}", "error")

    def _compute_g2_async(self, params, mode):
        """G2 계산을 별도 스레드에서 실행 (UI 블로킹 방지)."""
        self._computing_g2 = True
        self._set_status("G2 경로 계산 중...", "computing")

        def worker():
            try:
                path = mode.compute(**params)
                self.root.after(0, lambda: self._on_g2_done(path))
            except ConvergenceError as e:
                self.root.after(0, lambda: self._on_g2_error(str(e)))
            except Exception as e:
                self.root.after(0, lambda: self._on_g2_error(f"예외: {e}"))

        t = threading.Thread(target=worker, daemon=True)
        t.start()

    def _on_g2_done(self, path: PathData):
        self._computing_g2 = False
        self._apply_path(path)
        self._set_status(
            f"G2 경로 계산 완료 | 총 길이: {path.s[-1]:.1f} m\n"
            f"종점: ({path.x[-1]:.2f}, {path.y[-1]:.2f})",
            "ok"
        )

    def _on_g2_error(self, msg: str):
        self._computing_g2 = False
        self._set_status(f"G2 수렴 실패:\n{msg}", "error")

    def _apply_path(self, path: PathData):
        """PathData를 받아 3개 서브플롯과 애니메이션을 일괄 갱신."""
        self._path_data = path

        # ── 경로 플롯 (set_data만 사용, ax.clear() 금지)
        self.line_path.set_data(path.x, path.y)

        # 시작/끝 마커
        self.start_dot.set_data([path.x[0]], [path.y[0]])
        self.end_dot.set_data([path.x[-1]], [path.y[-1]])

        self.ax_path.relim()
        self.ax_path.autoscale_view()

        # ── 곡률 플롯
        self.line_kappa.set_data(path.s, path.kappa)
        self.ax_kappa.relim()
        self.ax_kappa.autoscale_view()

        # ── 헤딩 플롯 (라디안 → 도 변환)
        theta_deg = np.degrees(path.theta)
        self.line_theta.set_data(path.s, theta_deg)
        self.ax_theta.relim()
        self.ax_theta.autoscale_view()

        # ── 차량 애니메이션 경로 갱신
        self.anim_ctrl.set_path(path)

        # 캔버스 갱신 (draw_idle = 덜 공격적, 이벤트 루프에서 일괄 처리)
        self.canvas.draw_idle()

    def _set_status(self, msg: str, level: str = "ok"):
        """상태 표시줄 갱신."""
        colors = {"ok": "#27ae60", "error": "#e74c3c", "computing": "#e67e22"}
        self.status_var.set(msg)
        self.status_label.config(fg=colors.get(level, "#2c3e50"))


def main():
    root = tk.Tk()
    app = ClothoidApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
