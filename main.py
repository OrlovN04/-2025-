"""
main.py - Главный файл программы

Поле скоростей: v1 = -A(t)·x1, v2 = B(t)·x2
где A(t) = ln(t), B(t) = sh(t)

Материальное тело: прямоугольник 4x2 во 2-й четверти
Метод интегрирования: Рунге-Кутты (3 стадии по таблице Бутчера)
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple

# Импорт моделей
from models import (
    ButcherTableau,
    ParametricVelocityField,
    Rectangle
)

# Импорт сервисов
from services import (
    RungeKuttaIntegrator,
    TrajectoryService,
    StreamlineCalculator,
    Visualizer
)


# =============================================================================
# ОПРЕДЕЛЕНИЕ ФУНКЦИЙ A(t) И B(t)
# =============================================================================

def A(t: float) -> float:
    """A(t) = ln(t)"""
    return np.log(t)


def B(t: float) -> float:
    """B(t) = sh(t) = sinh(t)"""
    return np.sinh(t)


# =============================================================================
# ГЛАВНЫЙ КЛАСС СИМУЛЯЦИИ
# =============================================================================

class Simulation:
    """
    Главный класс симуляции, объединяющий все компоненты.
    """
    
    def __init__(self):
        """Инициализация симуляции."""
        # Создание таблицы Бутчера
        self.tableau = ButcherTableau.create_custom_3stage()
        
        # Создание поля скоростей
        self.field = ParametricVelocityField(A, B)
        
        # Создание интегратора
        self.integrator = RungeKuttaIntegrator(self.tableau)
        
        # Создание сервисов
        self.trajectory_service = TrajectoryService(self.field, self.integrator)
        self.streamline_calc = StreamlineCalculator(self.field, self.integrator)
        self.visualizer = Visualizer(self.field)
        
        # Материальное тело (будет создано позже)
        self.body = None
    
    def create_body(self, center: Tuple[float, float],
                    width: float, height: float) -> Rectangle:
        """
        Создание прямоугольного материального тела.
        
        Args:
            center: центр прямоугольника (x1, x2)
            width: ширина
            height: высота
            
        Returns:
            Созданный прямоугольник
        """
        self.body = Rectangle(center, width, height)
        return self.body
    
    def run(self, t_span: Tuple[float, float], n_steps: int = 2000) -> None:
        """
        Запуск симуляции.
        
        Args:
            t_span: временной интервал (t_start, t_end)
            n_steps: количество шагов интегрирования
        """
        if self.body is None:
            raise ValueError("Сначала создайте материальное тело методом create_body()!")
        
        print("=" * 60)
        print("ЗАПУСК СИМУЛЯЦИИ")
        print("=" * 60)
        print(f"Временной интервал: [{t_span[0]:.2f}, {t_span[1]:.2f}]")
        print(f"Количество шагов: {n_steps}")
        print(f"Размер тела: {self.body.width} x {self.body.height}")
        print(f"Центр тела: {self.body.center}")
        print("-" * 60)
        
        # Вычисление траекторий
        print("Вычисление траекторий...")
        self.trajectory_service.compute_body_trajectories(self.body, t_span, n_steps)
        print("Траектории вычислены!")
        
        # Вывод таблицы Бутчера
        self.tableau.print_tableau()
    
    def plot_comprehensive(self, t_values: List[float],
                           xlim: Tuple[float, float],
                           ylim: Tuple[float, float],
                           save_path: str = None) -> plt.Figure:
        """
        Комплексный график: поле скоростей + линии тока для разных t.
        
        Args:
            t_values: моменты времени
            xlim, ylim: границы области
            save_path: путь для сохранения (опционально)
            
        Returns:
            Figure matplotlib
        """
        n = len(t_values)
        fig, axes = plt.subplots(2, n, figsize=(5 * n, 10))
        
        if n == 1:
            axes = axes.reshape(2, 1)
        
        for i, t in enumerate(t_values):
            # Верхний ряд: поле скоростей
            ax_top = axes[0, i]
            self.visualizer.plot_velocity_field(ax_top, t, xlim, ylim, 15)
            self.visualizer.plot_body_at_time(ax_top, self.body, t)
            self.visualizer.setup_axes(ax_top, xlim, ylim,
                                        title=f'Поле скоростей, t = {t:.2f}')
            
            # Нижний ряд: линии тока
            ax_bot = axes[1, i]
            streamlines = self.streamline_calc.compute_streamlines_grid(t, xlim, ylim, 10)
            self.visualizer.plot_streamlines(ax_bot, streamlines)
            self.visualizer.plot_body_at_time(ax_bot, self.body, t)
            self.visualizer.setup_axes(ax_bot, xlim, ylim,
                                        title=f'Линии тока, t = {t:.2f}')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Сохранено: {save_path}")
        
        return fig
    
    def plot_trajectory_evolution(self, t_values: List[float],
                                   xlim: Tuple[float, float],
                                   ylim: Tuple[float, float],
                                   save_path: str = None) -> plt.Figure:
        """
        График эволюции траектории тела во времени.
        
        Args:
            t_values: моменты времени
            xlim, ylim: границы области
            save_path: путь для сохранения (опционально)
            
        Returns:
            Figure matplotlib
        """
        fig, ax = plt.subplots(figsize=(12, 10))
        
        self.visualizer.plot_body_evolution(ax, self.body, t_values)
        self.visualizer.setup_axes(ax, xlim, ylim,
                                    title='Эволюция траектории материального тела\n'
                                          r'$v_1 = -\ln(t) \cdot x_1$, $v_2 = \sinh(t) \cdot x_2$')
        ax.legend(loc='upper right', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Сохранено: {save_path}")
        
        return fig
    
    def plot_comparison(self, t_fixed: float,
                        xlim: Tuple[float, float],
                        ylim: Tuple[float, float],
                        save_path: str = None) -> plt.Figure:
        """
        Сравнение траекторий и линий тока.
        
        Args:
            t_fixed: момент времени для линий тока
            xlim, ylim: границы области
            save_path: путь для сохранения (опционально)
            
        Returns:
            Figure matplotlib
        """
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Линии тока
        streamlines = self.streamline_calc.compute_streamlines_grid(t_fixed, xlim, ylim, 12)
        self.visualizer.plot_streamlines(ax, streamlines, color='blue', alpha=0.5)
        
        # Траектории угловых точек
        for point in self.body.corner_points:
            if point.trajectory is not None:
                ax.plot(point.trajectory[:, 0], point.trajectory[:, 1],
                        'r-', linewidth=2, alpha=0.8)
        
        # Начальное положение тела
        t_init = self.body.corner_points[0].time_values[0]
        boundary_init = self.body.get_boundary_at_time(t_init)
        if len(boundary_init) > 0:
            boundary_closed = np.vstack([boundary_init, boundary_init[0]])
            ax.fill(boundary_closed[:, 0], boundary_closed[:, 1],
                    'green', alpha=0.3, edgecolor='darkgreen',
                    linewidth=2, label='Начальное положение')
        
        self.visualizer.setup_axes(ax, xlim, ylim,
                                    title=f'Сравнение траекторий (красные) и '
                                          f'линий тока (синие) при t = {t_fixed:.2f}')
        ax.legend(loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Сохранено: {save_path}")
        
        return fig


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

def main():
    """Главная функция программы."""
    
    # Создание симуляции
    sim = Simulation()
    
    # Создание прямоугольника 4x2 во 2-й четверти
    # 2-я четверть: x1 < 0, x2 > 0
    # Центр выбираем так, чтобы прямоугольник не касался осей
    center = (-4, 3)
    width = 4
    height = 2
    sim.create_body(center, width, height)
    
    # Временной интервал
    # t > 1, чтобы ln(t) было определено и положительно
    t_start = 1.1
    t_end = 2.0
    
    # Запуск симуляции
    sim.run((t_start, t_end), n_steps=2000)
    
    # Область визуализации
    xlim = (-12, 2)
    ylim = (-2, 15)
    
    # Моменты времени для визуализации
    t_values = [1.1, 1.3, 1.5, 1.7, 2.0]
    
    # Построение графиков
    print("=" * 60)
    print("ПОСТРОЕНИЕ ГРАФИКОВ")
    print("=" * 60)
    
    # 1. Комплексный график
    sim.plot_comprehensive(
        [1.2, 1.5, 1.8], xlim, ylim,
        save_path='comprehensive_plot.png'
    )
    
    # 2. Эволюция траектории
    sim.plot_trajectory_evolution(
        t_values, xlim, ylim,
        save_path='trajectory_evolution.png'
    )
    
    # 3. Сравнение траекторий и линий тока
    sim.plot_comparison(
        1.5, xlim, ylim,
        save_path='comparison_plot.png'
    )
    
    print("=" * 60)
    print("ГОТОВО!")
    print("=" * 60)
    
    # Показать графики
    plt.show()
    
    return sim


if __name__ == "__main__":
    sim = main()
