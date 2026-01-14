"""
models.py - Модели данных (классы ООП)

Содержит:
- ButcherTableau: таблица Бутчера для метода Рунге-Кутты
- VelocityField: абстрактный класс поля скоростей
- ParametricVelocityField: конкретная реализация поля v1=-A(t)x1, v2=B(t)x2
- MaterialPoint: материальная точка
- Rectangle: прямоугольное материальное тело
"""

import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional


# =============================================================================
# ТАБЛИЦА БУТЧЕРА
# =============================================================================

@dataclass
class ButcherTableau:
    """
    Таблица Бутчера для явного метода Рунге-Кутты.

    Структура таблицы:
        c | A
        -----
          | b^T

    Атрибуты:
        c: узлы (коэффициенты времени)
        A: матрица коэффициентов (нижнетреугольная для явных методов)
        b: весовые коэффициенты
        name: название метода
    """
    c: np.ndarray
    A: np.ndarray
    b: np.ndarray
    name: str = "Custom RK"

    @property
    def stages(self) -> int:
        """Количество стадий метода."""
        return len(self.c)

    @classmethod
    def create_custom_3stage(cls) -> 'ButcherTableau':
        """
        Создание 3-стадийного метода по заданной таблице Бутчера:

        0   | 0
        2/3 | 2/3   0
        2/3 | -1/3  1    0
        ----|----------------
            | 1/4   2/4  1/4
        """
        c = np.array([0.0, 2 / 3, 2 / 3])
        A = np.array([
            [0.0, 0.0, 0.0],
            [2 / 3, 0.0, 0.0],
            [-1 / 3, 1.0, 0.0]
        ])
        b = np.array([1 / 4, 1 / 2, 1 / 4])
        return cls(c=c, A=A, b=b, name="3-stage Custom RK")

    def print_tableau(self) -> None:
        """Вывод таблицы Бутчера в консоль."""
        print(f"\nТаблица Бутчера: {self.name}")
        print("=" * 40)
        print("c     | A")
        print("-" * 40)
        for i in range(self.stages):
            row = f"{self.c[i]:6.4f} | "
            row += "  ".join([f"{self.A[i, j]:7.4f}" for j in range(self.stages)])
            print(row)
        print("-" * 40)
        print("       | " + "  ".join([f"{b:7.4f}" for b in self.b]))


# =============================================================================
# ПОЛЕ СКОРОСТЕЙ (АБСТРАКТНЫЙ КЛАСС)
# =============================================================================

class VelocityField(ABC):
    """
    Абстрактный базовый класс для поля скоростей.
    
    Определяет интерфейс для вычисления компонент скорости
    в зависимости от положения (x1, x2) и времени t.
    """
    
    @abstractmethod
    def v1(self, x1: float, x2: float, t: float) -> float:
        """Первая компонента скорости v1(x1, x2, t)."""
        pass
    
    @abstractmethod
    def v2(self, x1: float, x2: float, t: float) -> float:
        """Вторая компонента скорости v2(x1, x2, t)."""
        pass
    
    def velocity(self, x1: float, x2: float, t: float) -> Tuple[float, float]:
        """Вектор скорости (v1, v2) в точке (x1, x2) в момент времени t."""
        return self.v1(x1, x2, t), self.v2(x1, x2, t)
    
    def velocity_magnitude(self, x1: float, x2: float, t: float) -> float:
        """Модуль скорости |v| в точке (x1, x2) в момент времени t."""
        vx, vy = self.velocity(x1, x2, t)
        return np.sqrt(vx**2 + vy**2)


# =============================================================================
# ПАРАМЕТРИЧЕСКОЕ ПОЛЕ СКОРОСТЕЙ
# =============================================================================

class ParametricVelocityField(VelocityField):
    """
    Параметрическое поле скоростей вида:
        v1 = -A(t) · x1
        v2 =  B(t) · x2
    
    Атрибуты:
        A_func: функция A(t)
        B_func: функция B(t)
    """
    
    def __init__(self, A_func: Callable[[float], float], 
                 B_func: Callable[[float], float]):
        """
        Инициализация поля скоростей.
        
        Args:
            A_func: функция A(t) для первой компоненты
            B_func: функция B(t) для второй компоненты
        """
        self.A_func = A_func
        self.B_func = B_func
    
    def v1(self, x1: float, x2: float, t: float) -> float:
        """v1 = -A(t) · x1"""
        return -self.A_func(t) * x1
    
    def v2(self, x1: float, x2: float, t: float) -> float:
        """v2 = B(t) · x2"""
        return self.B_func(t) * x2
    
    def A(self, t: float) -> float:
        """Значение функции A(t)."""
        return self.A_func(t)
    
    def B(self, t: float) -> float:
        """Значение функции B(t)."""
        return self.B_func(t)


# =============================================================================
# МАТЕРИАЛЬНАЯ ТОЧКА
# =============================================================================

class MaterialPoint:
    """
    Материальная точка, движущаяся в поле скоростей.
    
    Атрибуты:
        initial_position: начальное положение (x1, x2)
        trajectory: траектория движения (массив точек)
        time_values: соответствующие моменты времени
    """
    
    def __init__(self, x1_0: float, x2_0: float):
        """
        Инициализация материальной точки.
        
        Args:
            x1_0: начальная координата x1
            x2_0: начальная координата x2
        """
        self.initial_position = np.array([x1_0, x2_0])
        self.trajectory: Optional[np.ndarray] = None
        self.time_values: Optional[np.ndarray] = None
    
    def set_trajectory(self, time_values: np.ndarray, trajectory: np.ndarray) -> None:
        """
        Установка вычисленной траектории.
        
        Args:
            time_values: массив моментов времени
            trajectory: массив положений (N x 2)
        """
        self.time_values = time_values
        self.trajectory = trajectory
    
    def get_position_at_time(self, t: float) -> Optional[np.ndarray]:
        """
        Получение положения точки в момент времени t (линейная интерполяция).
        
        Args:
            t: момент времени
            
        Returns:
            Координаты точки или None, если траектория не вычислена
        """
        if self.trajectory is None or self.time_values is None:
            return None
        
        idx = np.searchsorted(self.time_values, t)
        if idx == 0:
            return self.trajectory[0]
        if idx >= len(self.time_values):
            return self.trajectory[-1]
        
        # Линейная интерполяция
        t0, t1 = self.time_values[idx - 1], self.time_values[idx]
        x0, x1 = self.trajectory[idx - 1], self.trajectory[idx]
        alpha = (t - t0) / (t1 - t0)
        return x0 + alpha * (x1 - x0)


# =============================================================================
# ПРЯМОУГОЛЬНОЕ МАТЕРИАЛЬНОЕ ТЕЛО
# =============================================================================

class Rectangle:
    """
    Прямоугольное материальное тело, состоящее из множества материальных точек.
    
    Прямоугольник представлен точками на его границе,
    что позволяет отслеживать деформацию тела при движении.
    
    Атрибуты:
        center: центр прямоугольника
        width: ширина (по оси x1)
        height: высота (по оси x2)
        boundary_points: точки на границе
        corner_points: угловые точки
    """
    
    def __init__(self, center: Tuple[float, float], width: float, height: float,
                 n_boundary: int = 50):
        """
        Инициализация прямоугольника.
        
        Args:
            center: центр прямоугольника (x1, x2)
            width: ширина (по оси x1)
            height: высота (по оси x2)
            n_boundary: количество точек на границе
        """
        self.center = center
        self.width = width
        self.height = height
        
        self.boundary_points: List[MaterialPoint] = []
        self.corner_points: List[MaterialPoint] = []
        
        self._create_boundary_points(n_boundary)
        self._create_corner_points()
    
    def _create_boundary_points(self, n: int) -> None:
        """Создание точек на границе прямоугольника."""
        cx, cy = self.center
        w, h = self.width / 2, self.height / 2
        
        n_side = n // 4
        
        # Нижняя сторона
        for x in np.linspace(cx - w, cx + w, n_side):
            self.boundary_points.append(MaterialPoint(x, cy - h))
        
        # Правая сторона
        for y in np.linspace(cy - h, cy + h, n_side):
            self.boundary_points.append(MaterialPoint(cx + w, y))
        
        # Верхняя сторона
        for x in np.linspace(cx + w, cx - w, n_side):
            self.boundary_points.append(MaterialPoint(x, cy + h))
        
        # Левая сторона
        for y in np.linspace(cy + h, cy - h, n_side):
            self.boundary_points.append(MaterialPoint(cx - w, y))
    
    def _create_corner_points(self) -> None:
        """Создание угловых точек прямоугольника."""
        cx, cy = self.center
        w, h = self.width / 2, self.height / 2
        
        corners = [
            (cx - w, cy - h),  # Левый нижний
            (cx + w, cy - h),  # Правый нижний
            (cx + w, cy + h),  # Правый верхний
            (cx - w, cy + h),  # Левый верхний
        ]
        
        for x, y in corners:
            self.corner_points.append(MaterialPoint(x, y))
    
    def get_all_points(self) -> List[MaterialPoint]:
        """Получение всех точек тела."""
        return self.boundary_points + self.corner_points
    
    def get_boundary_at_time(self, t: float) -> np.ndarray:
        """Получение координат границы тела в момент времени t."""
        positions = []
        for point in self.boundary_points:
            pos = point.get_position_at_time(t)
            if pos is not None:
                positions.append(pos)
        return np.array(positions) if positions else np.array([])
    
    def get_corners_at_time(self, t: float) -> np.ndarray:
        """Получение координат углов в момент времени t."""
        positions = []
        for point in self.corner_points:
            pos = point.get_position_at_time(t)
            if pos is not None:
                positions.append(pos)
        return np.array(positions) if positions else np.array([])
