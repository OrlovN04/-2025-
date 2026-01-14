"""
services.py - Сервисы (реализация методов и построение)

Содержит:
- RungeKuttaIntegrator: численное интегрирование методом Рунге-Кутты
- StreamlineCalculator: вычисление линий тока
- Visualizer: визуализация результатов
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, List, Tuple, Optional

from models import (
    ButcherTableau,
    VelocityField,
    MaterialPoint,
    Rectangle
)


# =============================================================================
# ИНТЕГРАТОР РУНГЕ-КУТТЫ
# =============================================================================

class RungeKuttaIntegrator:
    """
    Численный интегратор на основе метода Рунге-Кутты.
    
    Использует таблицу Бутчера для определения коэффициентов метода.
    Решает систему ОДУ вида: dx/dt = f(x, t)
    """
    
    def __init__(self, tableau: ButcherTableau):
        """
        Инициализация интегратора.
        
        Args:
            tableau: таблица Бутчера с коэффициентами метода
        """
        self.tableau = tableau
    
    def step(self, f: Callable[[np.ndarray, float], np.ndarray],
             x: np.ndarray, t: float, dt: float) -> np.ndarray:
        """
        Выполнение одного шага интегрирования.
        
        Общая формула явного метода Рунге-Кутты:
            k_i = f(x + dt * sum(A[i,j] * k_j), t + c_i * dt)
            x_new = x + dt * sum(b_i * k_i)
        
        Args:
            f: правая часть ОДУ dx/dt = f(x, t)
            x: текущее состояние (вектор)
            t: текущее время
            dt: шаг по времени
            
        Returns:
            Новое состояние после шага dt
        """
        s = self.tableau.stages
        k = np.zeros((s, len(x)))
        
        # Вычисление промежуточных значений k_i
        for i in range(s):
            t_i = t + self.tableau.c[i] * dt
            x_i = x.copy()
            for j in range(i):
                x_i = x_i + dt * self.tableau.A[i, j] * k[j]
            k[i] = f(x_i, t_i)
        
        # Вычисление нового состояния
        x_new = x.copy()
        for i in range(s):
            x_new = x_new + dt * self.tableau.b[i] * k[i]
        
        return x_new
    
    def integrate(self, f: Callable[[np.ndarray, float], np.ndarray],
                  x0: np.ndarray, t_span: Tuple[float, float],
                  n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Интегрирование системы ОДУ на заданном интервале.
        
        Args:
            f: правая часть ОДУ
            x0: начальное состояние
            t_span: временной интервал (t_start, t_end)
            n_steps: количество шагов
            
        Returns:
            t_values: массив значений времени
            x_values: массив состояний (n_steps+1 x dim)
        """
        t_start, t_end = t_span
        dt = (t_end - t_start) / n_steps
        
        t_values = np.linspace(t_start, t_end, n_steps + 1)
        x_values = np.zeros((n_steps + 1, len(x0)))
        x_values[0] = x0
        
        x = x0.copy()
        for i in range(n_steps):
            x = self.step(f, x, t_values[i], dt)
            x_values[i + 1] = x
        
        return t_values, x_values


# =============================================================================
# СЕРВИС ВЫЧИСЛЕНИЯ ТРАЕКТОРИЙ
# =============================================================================

class TrajectoryService:
    """
    Сервис для вычисления траекторий материальных точек и тел.
    """
    
    def __init__(self, field: VelocityField, integrator: RungeKuttaIntegrator):
        """
        Args:
            field: поле скоростей
            integrator: интегратор Рунге-Кутты
        """
        self.field = field
        self.integrator = integrator
    
    def _create_rhs(self) -> Callable[[np.ndarray, float], np.ndarray]:
        """Создание правой части системы ОДУ."""
        def rhs(x: np.ndarray, t: float) -> np.ndarray:
            v1, v2 = self.field.velocity(x[0], x[1], t)
            return np.array([v1, v2])
        return rhs
    
    def compute_point_trajectory(self, point: MaterialPoint,
                                  t_span: Tuple[float, float],
                                  n_steps: int = 1000) -> None:
        """
        Вычисление траектории одной материальной точки.
        
        Args:
            point: материальная точка
            t_span: временной интервал
            n_steps: количество шагов интегрирования
        """
        rhs = self._create_rhs()
        t_values, trajectory = self.integrator.integrate(
            rhs, point.initial_position, t_span, n_steps
        )
        point.set_trajectory(t_values, trajectory)
    
    def compute_body_trajectories(self, body: Rectangle,
                                   t_span: Tuple[float, float],
                                   n_steps: int = 1000) -> None:
        """
        Вычисление траекторий всех точек материального тела.
        
        Args:
            body: материальное тело (прямоугольник)
            t_span: временной интервал
            n_steps: количество шагов интегрирования
        """
        for point in body.get_all_points():
            self.compute_point_trajectory(point, t_span, n_steps)


# =============================================================================
# ВЫЧИСЛИТЕЛЬ ЛИНИЙ ТОКА
# =============================================================================

class StreamlineCalculator:
    """
    Вычислитель линий тока для поля скоростей.
    
    Линии тока — это кривые, касательные к которым в каждой точке
    совпадают с вектором скорости в фиксированный момент времени.
    
    Уравнения линий тока:
        dx1/ds = v1(x1, x2, t_fixed)
        dx2/ds = v2(x1, x2, t_fixed)
    где s — параметр вдоль линии тока.
    """
    
    def __init__(self, field: VelocityField, integrator: RungeKuttaIntegrator):
        """
        Args:
            field: поле скоростей
            integrator: интегратор Рунге-Кутты
        """
        self.field = field
        self.integrator = integrator
    
    def compute_streamline(self, x0: Tuple[float, float], t_fixed: float,
                           s_span: Tuple[float, float] = (0, 5),
                           n_steps: int = 500) -> np.ndarray:
        """
        Вычисление линии тока, проходящей через точку x0.
        
        Args:
            x0: начальная точка (x1, x2)
            t_fixed: фиксированный момент времени
            s_span: диапазон параметра s
            n_steps: количество шагов
            
        Returns:
            Массив точек линии тока (N x 2)
        """
        def rhs(x: np.ndarray, s: float) -> np.ndarray:
            v1, v2 = self.field.velocity(x[0], x[1], t_fixed)
            return np.array([v1, v2])
        
        _, streamline = self.integrator.integrate(
            rhs, np.array(x0), s_span, n_steps
        )
        return streamline
    
    def compute_streamlines_grid(self, t_fixed: float,
                                  xlim: Tuple[float, float],
                                  ylim: Tuple[float, float],
                                  n_lines: int = 10) -> List[np.ndarray]:
        """
        Вычисление сетки линий тока.
        
        Args:
            t_fixed: фиксированный момент времени
            xlim, ylim: границы области
            n_lines: количество линий по каждому направлению
            
        Returns:
            Список массивов точек линий тока
        """
        streamlines = []
        
        x_starts = np.linspace(xlim[0], xlim[1], n_lines)
        y_starts = np.linspace(ylim[0], ylim[1], n_lines)
        
        # Линии от границ области
        start_points = []
        for x0 in x_starts:
            start_points.append((x0, ylim[0]))
            start_points.append((x0, ylim[1]))
        for y0 in y_starts:
            start_points.append((xlim[0], y0))
            start_points.append((xlim[1], y0))
        
        for x0, y0 in start_points:
            try:
                streamline = self.compute_streamline((x0, y0), t_fixed)
                # Фильтрация точек в пределах области
                mask = ((streamline[:, 0] >= xlim[0]) & 
                        (streamline[:, 0] <= xlim[1]) &
                        (streamline[:, 1] >= ylim[0]) & 
                        (streamline[:, 1] <= ylim[1]))
                if np.any(mask):
                    streamlines.append(streamline[mask])
            except Exception:
                pass
        
        return streamlines


# =============================================================================
# ВИЗУАЛИЗАТОР
# =============================================================================

class Visualizer:
    """
    Класс для визуализации результатов моделирования.
    
    Обеспечивает построение:
    - Полей скоростей (векторных полей)
    - Линий тока
    - Траекторий движения материального тела
    - Сравнительных графиков
    """
    
    def __init__(self, field: VelocityField):
        """
        Args:
            field: поле скоростей для визуализации
        """
        self.field = field
    
    def plot_velocity_field(self, ax: plt.Axes, t: float,
                            xlim: Tuple[float, float],
                            ylim: Tuple[float, float],
                            n_grid: int = 20) -> None:
        """
        Построение векторного поля скоростей.
        
        Args:
            ax: оси matplotlib
            t: момент времени
            xlim, ylim: границы области
            n_grid: размер сетки
        """
        x1 = np.linspace(xlim[0], xlim[1], n_grid)
        x2 = np.linspace(ylim[0], ylim[1], n_grid)
        X1, X2 = np.meshgrid(x1, x2)
        
        V1 = np.zeros_like(X1)
        V2 = np.zeros_like(X2)
        
        for i in range(n_grid):
            for j in range(n_grid):
                V1[i, j], V2[i, j] = self.field.velocity(X1[i, j], X2[i, j], t)
        
        # Нормировка для визуализации
        magnitude = np.sqrt(V1**2 + V2**2)
        magnitude = np.where(magnitude > 0, magnitude, 1)
        
        ax.quiver(X1, X2, V1 / magnitude, V2 / magnitude, magnitude,
                  cmap='viridis', alpha=0.7, scale=25)
    
    def plot_streamlines(self, ax: plt.Axes,
                         streamlines: List[np.ndarray],
                         color: str = 'blue',
                         alpha: float = 0.5,
                         linewidth: float = 0.8) -> None:
        """
        Построение линий тока.
        
        Args:
            ax: оси matplotlib
            streamlines: список линий тока
            color: цвет линий
            alpha: прозрачность
            linewidth: толщина линий
        """
        for streamline in streamlines:
            ax.plot(streamline[:, 0], streamline[:, 1],
                    color=color, alpha=alpha, linewidth=linewidth)
    
    def plot_body_at_time(self, ax: plt.Axes, body: Rectangle, t: float,
                          color: str = 'red', alpha: float = 0.5,
                          edgecolor: str = 'darkred', linewidth: float = 2) -> None:
        """
        Построение тела в заданный момент времени.
        
        Args:
            ax: оси matplotlib
            body: материальное тело
            t: момент времени
            color: цвет заливки
            alpha: прозрачность
            edgecolor: цвет границы
            linewidth: толщина границы
        """
        boundary = body.get_boundary_at_time(t)
        if len(boundary) > 0:
            boundary_closed = np.vstack([boundary, boundary[0]])
            ax.fill(boundary_closed[:, 0], boundary_closed[:, 1],
                    color=color, alpha=alpha,
                    edgecolor=edgecolor, linewidth=linewidth)
    
    def plot_body_evolution(self, ax: plt.Axes, body: Rectangle,
                            t_values: List[float]) -> None:
        """
        Построение эволюции тела во времени.
        
        Args:
            ax: оси matplotlib
            body: материальное тело
            t_values: список моментов времени
        """
        colors = plt.cm.plasma(np.linspace(0, 1, len(t_values)))
        
        for i, t in enumerate(t_values):
            boundary = body.get_boundary_at_time(t)
            if len(boundary) > 0:
                boundary_closed = np.vstack([boundary, boundary[0]])
                ax.plot(boundary_closed[:, 0], boundary_closed[:, 1],
                        color=colors[i], linewidth=2, label=f't = {t:.2f}')
                ax.fill(boundary_closed[:, 0], boundary_closed[:, 1],
                        color=colors[i], alpha=0.2)
        
        # Траектории угловых точек
        for point in body.corner_points:
            if point.trajectory is not None:
                ax.plot(point.trajectory[:, 0], point.trajectory[:, 1],
                        'k--', alpha=0.3, linewidth=0.5)
    
    def setup_axes(self, ax: plt.Axes,
                   xlim: Tuple[float, float],
                   ylim: Tuple[float, float],
                   title: str = '',
                   xlabel: str = '$x_1$',
                   ylabel: str = '$x_2$') -> None:
        """
        Настройка осей графика.
        
        Args:
            ax: оси matplotlib
            xlim, ylim: границы области
            title: заголовок
            xlabel, ylabel: подписи осей
        """
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=12)
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
