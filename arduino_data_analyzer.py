"""
Приложение для сбора, сохранения и анализа данных с Arduino
Автор: AI Assistant
Версия: 1.0

Кроссплатформенное решение для Windows/Linux
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import json
import random
import time
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict

# Попытка импорта необходимых библиотек
try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("pyserial не установлен. Работает только режим эмуляции.")

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("numpy не установлен. Используются стандартные средства Python.")

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt


@dataclass
class Experiment:
    """Класс для хранения данных одного эксперимента"""
    name: str
    data: List[float] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict:
        """Преобразование в словарь для сериализации"""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'Experiment':
        """Создание экземпляра из словаря"""
        return cls(**data)


class DataProcessor:
    """Класс для математической обработки данных"""
    
    @staticmethod
    def median_filter(data: List[float], window_size: int = 3) -> List[float]:
        """
        Медианный фильтр для удаления выбросов
        
        Args:
            data: Исходные данные
            window_size: Размер окна фильтра (должен быть нечетным)
        
        Returns:
            Отфильтрованные данные
        """
        if len(data) < window_size:
            return data.copy()
        
        # Убеждаемся, что размер окна нечетный
        if window_size % 2 == 0:
            window_size += 1
        
        half_window = window_size // 2
        result = []
        
        for i in range(len(data)):
            # Определяем границы окна
            start = max(0, i - half_window)
            end = min(len(data), i + half_window + 1)
            window = data[start:end]
            
            # Вычисляем медиану
            sorted_window = sorted(window)
            median_idx = len(sorted_window) // 2
            result.append(sorted_window[median_idx])
        
        return result
    
    @staticmethod
    def moving_average(data: List[float], window_size: int = 5) -> List[float]:
        """
        Скользящее среднее для сглаживания данных
        
        Args:
            data: Исходные данные
            window_size: Размер окна усреднения
        
        Returns:
            Сглаженные данные
        """
        if len(data) < window_size:
            return data.copy()
        
        if NUMPY_AVAILABLE:
            # Используем numpy для эффективности
            kernel = np.ones(window_size) / window_size
            # Используем mode='same' для сохранения длины
            smoothed = np.convolve(data, kernel, mode='same')
            return smoothed.tolist()
        else:
            # Реализация на чистом Python
            result = []
            half_window = window_size // 2
            
            for i in range(len(data)):
                start = max(0, i - half_window)
                end = min(len(data), i + half_window + 1)
                window = data[start:end]
                result.append(sum(window) / len(window))
            
            return result
    
    @staticmethod
    def detect_outliers_iqr(data: List[float], k: float = 1.5) -> List[int]:
        """
        Обнаружение выбросов методом межквартильного размаха (IQR)
        
        Args:
            data: Исходные данные
            k: Коэффициент для определения границ (обычно 1.5)
        
        Returns:
            Индексы выбросов
        """
        if len(data) < 4:
            return []
        
        sorted_data = sorted(data)
        n = len(sorted_data)
        
        q1_idx = n // 4
        q3_idx = 3 * n // 4
        
        q1 = sorted_data[q1_idx]
        q3 = sorted_data[q3_idx]
        iqr = q3 - q1
        
        lower_bound = q1 - k * iqr
        upper_bound = q3 + k * iqr
        
        outliers = []
        for i, value in enumerate(data):
            if value < lower_bound or value > upper_bound:
                outliers.append(i)
        
        return outliers


class ArduinoReader:
    """Класс для чтения данных с Arduino или эмуляции"""
    
    def __init__(self, port: str, baudrate: int, emulation_mode: bool = False):
        self.port = port
        self.baudrate = baudrate
        self.emulation_mode = emulation_mode
        self.serial_connection: Optional[serial.Serial] = None
        self.is_running = False
        self._emulation_value = 50.0  # Начальное значение для эмуляции
        self._emulation_step = 0
        
    def connect(self) -> bool:
        """Подключение к Arduino"""
        if self.emulation_mode:
            return True
        
        if not SERIAL_AVAILABLE:
            raise RuntimeError("pyserial не установлен")
        
        try:
            self.serial_connection = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=1
            )
            time.sleep(2)  # Ждем инициализации Arduino
            return True
        except serial.SerialException as e:
            raise RuntimeError(f"Ошибка подключения к {self.port}: {e}")
    
    def disconnect(self):
        """Отключение от Arduino"""
        if self.serial_connection and self.serial_connection.is_open:
            self.serial_connection.close()
        self.serial_connection = None
    
    def read_value(self) -> Optional[float]:
        """Чтение одного значения"""
        if self.emulation_mode:
            return self._generate_emulated_value()
        
        if not self.serial_connection or not self.serial_connection.is_open:
            return None
        
        try:
            line = self.serial_connection.readline().decode('utf-8').strip()
            if line:
                return float(line)
        except (ValueError, UnicodeDecodeError):
            pass
        except serial.SerialException:
            pass
        
        return None
    
    def _generate_emulated_value(self) -> float:
        """Генерация эмулированных данных с шумом и выбросами"""
        self._emulation_step += 1
        
        # Базовый сигнал: синусоида с трендом
        base = 50 + 20 * (self._emulation_step / 100)  # Линейный тренд
        
        # Упрощенная синусоида через приближение
        import math
        sine_component = 15 * math.sin(self._emulation_step * 0.1)
        
        # Добавляем нормальный шум
        noise = random.gauss(0, 3)
        
        # Редкие выбросы (примерно 5% данных)
        outlier = 0
        if random.random() < 0.05:
            outlier = random.choice([-1, 1]) * random.uniform(30, 50)
        
        value = base + sine_component + noise + outlier
        
        # Небольшая задержка для имитации реального чтения
        time.sleep(0.1)
        
        return round(value, 2)
    
    @staticmethod
    def get_available_ports() -> List[str]:
        """Получение списка доступных портов"""
        if not SERIAL_AVAILABLE:
            return ["Эмуляция"]
        
        ports = serial.tools.list_ports.comports()
        return [port.device for port in ports] + ["Эмуляция"]


class AnalysisWindow(tk.Toplevel):
    """Окно анализа данных"""
    
    def __init__(self, parent, experiments: List[Experiment]):
        super().__init__(parent)
        self.title("Анализ данных")
        self.geometry("1000x700")
        self.minsize(800, 600)
        
        self.experiments = experiments
        self.selected_experiments: Dict[str, tk.BooleanVar] = {}
        self.processor = DataProcessor()
        
        # Переменные для настроек обработки
        self.median_window = tk.IntVar(value=3)
        self.ma_window = tk.IntVar(value=5)
        self.apply_median = tk.BooleanVar(value=True)
        self.apply_ma = tk.BooleanVar(value=True)
        self.show_original = tk.BooleanVar(value=True)
        
        # Аннотация для tooltip
        self.annotation = None
        self.plot_data = {}  # ИСПРАВЛЕНИЕ: Инициализация для избежания ошибки
        
        self._create_widgets()
        
    def _create_widgets(self):
        """Создание виджетов окна анализа"""
        # Основной контейнер
        main_frame = ttk.Frame(self)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Левая панель - настройки
        left_panel = ttk.LabelFrame(main_frame, text="Настройки", padding=10)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # Выбор экспериментов
        exp_frame = ttk.LabelFrame(left_panel, text="Эксперименты", padding=5)
        exp_frame.pack(fill=tk.X, pady=(0, 10))
        
        if not self.experiments:
            ttk.Label(exp_frame, text="Нет данных").pack()
        else:
            for exp in self.experiments:
                var = tk.BooleanVar(value=True)
                self.selected_experiments[exp.name] = var
                cb = ttk.Checkbutton(
                    exp_frame, 
                    text=f"{exp.name} ({len(exp.data)} точек)",
                    variable=var
                )
                cb.pack(anchor=tk.W)
        
        # Настройки фильтрации
        filter_frame = ttk.LabelFrame(left_panel, text="Фильтрация выбросов", padding=5)
        filter_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Checkbutton(
            filter_frame,
            text="Применить медианный фильтр",
            variable=self.apply_median
        ).pack(anchor=tk.W)
        
        median_settings = ttk.Frame(filter_frame)
        median_settings.pack(fill=tk.X, pady=5)
        ttk.Label(median_settings, text="Размер окна:").pack(side=tk.LEFT)
        ttk.Spinbox(
            median_settings,
            from_=3, to=15, increment=2,
            textvariable=self.median_window,
            width=5
        ).pack(side=tk.LEFT, padx=5)
        
        # Настройки сглаживания
        smooth_frame = ttk.LabelFrame(left_panel, text="Сглаживание", padding=5)
        smooth_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Checkbutton(
            smooth_frame,
            text="Применить скользящее среднее",
            variable=self.apply_ma
        ).pack(anchor=tk.W)
        
        ma_settings = ttk.Frame(smooth_frame)
        ma_settings.pack(fill=tk.X, pady=5)
        ttk.Label(ma_settings, text="Размер окна:").pack(side=tk.LEFT)
        ttk.Spinbox(
            ma_settings,
            from_=3, to=50, increment=1,
            textvariable=self.ma_window,
            width=5
        ).pack(side=tk.LEFT, padx=5)
        
        # Настройки отображения
        display_frame = ttk.LabelFrame(left_panel, text="Отображение", padding=5)
        display_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Checkbutton(
            display_frame,
            text="Показать исходные данные",
            variable=self.show_original
        ).pack(anchor=tk.W)
        
        # Кнопка построения графика
        ttk.Button(
            left_panel,
            text="Построить график",
            command=self._build_plot
        ).pack(fill=tk.X, pady=10)
        
        # Статистика
        self.stats_frame = ttk.LabelFrame(left_panel, text="Статистика", padding=5)
        self.stats_frame.pack(fill=tk.X)
        self.stats_label = ttk.Label(self.stats_frame, text="Выберите данные\nи постройте график")
        self.stats_label.pack()
        
        # Правая панель - график
        right_panel = ttk.Frame(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Создаем figure и canvas для matplotlib
        self.figure = Figure(figsize=(8, 6), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("Номер отсчета")
        self.ax.set_ylabel("Значение")
        self.ax.set_title("График данных")
        self.ax.grid(True, linestyle='--', alpha=0.7)
        
        self.canvas = FigureCanvasTkAgg(self.figure, right_panel)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Панель инструментов matplotlib
        toolbar = NavigationToolbar2Tk(self.canvas, right_panel)
        toolbar.update()
        
        # Подключаем обработчик движения мыши для tooltip
        self.canvas.mpl_connect('motion_notify_event', self._on_mouse_move)
        
    def _build_plot(self):
        """Построение графика с обработанными данными"""
        self.ax.clear()
        self.ax.set_xlabel("Номер отсчета")
        self.ax.set_ylabel("Значение")
        self.ax.set_title("График данных")
        self.ax.grid(True, linestyle='--', alpha=0.7)
        
        # Сохраняем данные для tooltip
        self.plot_data = {}
        
        all_processed_data = []
        colors = plt.cm.tab10.colors
        color_idx = 0
        
        for exp in self.experiments:
            if exp.name not in self.selected_experiments:
                continue
            if not self.selected_experiments[exp.name].get():
                continue
            if not exp.data:
                continue
            
            x = list(range(len(exp.data)))
            original_data = exp.data.copy()
            processed_data = exp.data.copy()
            
            # Применяем медианный фильтр
            if self.apply_median.get():
                processed_data = self.processor.median_filter(
                    processed_data, 
                    self.median_window.get()
                )
            
            # Применяем скользящее среднее
            if self.apply_ma.get():
                processed_data = self.processor.moving_average(
                    processed_data,
                    self.ma_window.get()
                )
            
            color = colors[color_idx % len(colors)]
            
            # Отображаем исходные данные (полупрозрачные)
            if self.show_original.get():
                self.ax.plot(
                    x, original_data,
                    color=color, alpha=0.3,
                    linewidth=1,
                    label=f"{exp.name} (исходные)"
                )
            
            # Отображаем обработанные данные
            line, = self.ax.plot(
                x, processed_data,
                color=color, alpha=1.0,
                linewidth=2,
                label=f"{exp.name} (обработанные)",
                marker='', markersize=3
            )
            
            # Сохраняем данные для tooltip
            self.plot_data[exp.name] = {
                'x': x,
                'y': processed_data,
                'line': line
            }
            
            all_processed_data.extend(processed_data)
            color_idx += 1
        
        if all_processed_data:
            self.ax.legend(loc='upper left', fontsize=8)
            self._update_statistics(all_processed_data)
        
        self.canvas.draw()
    
    def _update_statistics(self, data: List[float]):
        """Обновление статистики"""
        if not data:
            self.stats_label.config(text="Нет данных")
            return
        
        if NUMPY_AVAILABLE:
            mean_val = np.mean(data)
            std_val = np.std(data)
            min_val = np.min(data)
            max_val = np.max(data)
        else:
            mean_val = sum(data) / len(data)
            variance = sum((x - mean_val) ** 2 for x in data) / len(data)
            std_val = variance ** 0.5
            min_val = min(data)
            max_val = max(data)
        
        stats_text = (
            f"Количество точек: {len(data)}\n"
            f"Среднее: {mean_val:.2f}\n"
            f"Ст. отклонение: {std_val:.2f}\n"
            f"Минимум: {min_val:.2f}\n"
            f"Максимум: {max_val:.2f}"
        )
        self.stats_label.config(text=stats_text)
    
    def _on_mouse_move(self, event):
        """Обработчик движения мыши для отображения tooltip"""
        if event.inaxes != self.ax:
            if self.annotation:
                self.annotation.set_visible(False)
                self.canvas.draw_idle()
            return
        
        # Проверка на пустой plot_data
        if not self.plot_data:
            return
        
        # Ищем ближайшую точку на графике
        min_distance = float('inf')
        closest_point = None
        closest_exp = None
        
        for exp_name, data in self.plot_data.items():
            x_data = data['x']
            y_data = data['y']
            
            for i, (x, y) in enumerate(zip(x_data, y_data)):
                # Преобразуем координаты данных в координаты экрана
                bbox = self.ax.get_window_extent()
                if bbox.contains(event.x, event.y):
                    distance = ((event.xdata - x) ** 2 + 
                               ((event.ydata - y) / 
                                (self.ax.get_ylim()[1] - self.ax.get_ylim()[0]) * 
                                (self.ax.get_xlim()[1] - self.ax.get_xlim()[0])) ** 2) ** 0.5
                    
                    if distance < min_distance:
                        min_distance = distance
                        closest_point = (x, y)
                        closest_exp = exp_name
        
        # Порог расстояния для отображения tooltip
        threshold = (self.ax.get_xlim()[1] - self.ax.get_xlim()[0]) * 0.05
        
        if closest_point and min_distance < threshold:
            if self.annotation is None:
                self.annotation = self.ax.annotate(
                    "",
                    xy=(0, 0),
                    xytext=(20, 20),
                    textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.5", facecolor="yellow", alpha=0.8),
                    arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0")
                )
            
            x, y = closest_point
            self.annotation.xy = (x, y)
            self.annotation.set_text(f"{closest_exp}\nX: {x}\nY: {y:.2f}")
            self.annotation.set_visible(True)
        else:
            if self.annotation:
                self.annotation.set_visible(False)
        
        self.canvas.draw_idle()


class App(tk.Tk):
    """Главное окно приложения"""
    
    def __init__(self):
        super().__init__()
        
        self.title("Arduino Data Analyzer")
        self.geometry("600x500")
        self.minsize(500, 400)
        
        # Данные
        self.experiments: List[Experiment] = []
        self.current_experiment: Optional[Experiment] = None
        self.experiment_counter = 0
        
        # Чтение данных
        self.reader: Optional[ArduinoReader] = None
        self.reading_thread: Optional[threading.Thread] = None
        self.is_reading = False
        
        # Переменные для GUI
        self.port_var = tk.StringVar(value="Эмуляция")
        self.baudrate_var = tk.StringVar(value="9600")
        self.current_value_var = tk.StringVar(value="---")
        self.status_var = tk.StringVar(value="Готов к работе")
        self.points_count_var = tk.StringVar(value="Точек: 0")
        
        self._create_widgets()
        self._update_port_list()
        
        # Обработка закрытия окна
        self.protocol("WM_DELETE_WINDOW", self._on_closing)
        
    def _create_widgets(self):
        """Создание виджетов главного окна"""
        # Главный контейнер
        main_frame = ttk.Frame(self, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # === Секция подключения ===
        connection_frame = ttk.LabelFrame(main_frame, text="Подключение", padding=10)
        connection_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Порт
        port_frame = ttk.Frame(connection_frame)
        port_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(port_frame, text="Порт:", width=12).pack(side=tk.LEFT)
        self.port_combo = ttk.Combobox(
            port_frame, 
            textvariable=self.port_var,
            width=20
        )
        self.port_combo.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            port_frame,
            text="Обновить",
            command=self._update_port_list,
            width=10
        ).pack(side=tk.LEFT)
        
        # Скорость
        baudrate_frame = ttk.Frame(connection_frame)
        baudrate_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(baudrate_frame, text="Скорость:", width=12).pack(side=tk.LEFT)
        baudrate_combo = ttk.Combobox(
            baudrate_frame,
            textvariable=self.baudrate_var,
            values=["9600", "19200", "38400", "57600", "115200"],
            width=20
        )
        baudrate_combo.pack(side=tk.LEFT, padx=5)
        
        # === Секция управления ===
        control_frame = ttk.LabelFrame(main_frame, text="Управление", padding=10)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Кнопки управления записью
        buttons_frame1 = ttk.Frame(control_frame)
        buttons_frame1.pack(fill=tk.X, pady=5)
        
        self.start_btn = ttk.Button(
            buttons_frame1,
            text="▶ Начать",
            command=self._start_reading,
            width=15
        )
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        self.stop_btn = ttk.Button(
            buttons_frame1,
            text="⏹ Закончить",
            command=self._stop_reading,
            width=15,
            state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=5)
        
        # Текущее значение
        value_frame = ttk.Frame(control_frame)
        value_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(value_frame, text="Текущее значение:").pack(side=tk.LEFT)
        value_label = ttk.Label(
            value_frame,
            textvariable=self.current_value_var,
            font=("Consolas", 16, "bold"),
            foreground="blue"
        )
        value_label.pack(side=tk.LEFT, padx=10)
        
        ttk.Label(value_frame, textvariable=self.points_count_var).pack(side=tk.RIGHT)
        
        # === Секция файлов ===
        file_frame = ttk.LabelFrame(main_frame, text="Файлы", padding=10)
        file_frame.pack(fill=tk.X, pady=(0, 10))
        
        buttons_frame2 = ttk.Frame(file_frame)
        buttons_frame2.pack(fill=tk.X)
        
        ttk.Button(
            buttons_frame2,
            text="💾 Сохранить",
            command=self._save_data,
            width=15
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            buttons_frame2,
            text="📂 Открыть",
            command=self._load_data,
            width=15
        ).pack(side=tk.LEFT, padx=5)
        
        # === Секция экспериментов ===
        experiments_frame = ttk.LabelFrame(main_frame, text="Эксперименты", padding=10)
        experiments_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Список экспериментов с прокруткой
        list_frame = ttk.Frame(experiments_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.experiments_listbox = tk.Listbox(
            list_frame,
            yscrollcommand=scrollbar.set,
            font=("Consolas", 10),
            selectmode=tk.EXTENDED
        )
        self.experiments_listbox.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.experiments_listbox.yview)
        
        # Кнопки работы со списком
        list_buttons = ttk.Frame(experiments_frame)
        list_buttons.pack(fill=tk.X, pady=(5, 0))
        
        ttk.Button(
            list_buttons,
            text="Удалить выбранные",
            command=self._delete_selected
        ).pack(side=tk.LEFT)
        
        ttk.Button(
            list_buttons,
            text="Очистить все",
            command=self._clear_all
        ).pack(side=tk.LEFT, padx=5)
        
        # === Нижняя панель ===
        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.pack(fill=tk.X)
        
        ttk.Button(
            bottom_frame,
            text="📊 Анализировать",
            command=self._open_analysis,
            width=20
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            bottom_frame,
            text="✖ Закрыть",
            command=self._on_closing,
            width=15
        ).pack(side=tk.RIGHT, padx=5)
        
        # Статус-бар
        status_bar = ttk.Label(
            self,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=5
        )
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
    
    def _update_port_list(self):
        """Обновление списка доступных портов"""
        ports = ArduinoReader.get_available_ports()
        self.port_combo['values'] = ports
        if ports:
            self.port_var.set(ports[0])
        self.status_var.set(f"Найдено портов: {len(ports)}")
    
    def _start_reading(self):
        """Запуск чтения данных"""
        port = self.port_var.get()
        try:
            baudrate = int(self.baudrate_var.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Некорректная скорость порта")
            return
        
        # Определяем режим эмуляции
        emulation_mode = (port == "Эмуляция" or not SERIAL_AVAILABLE)
        
        try:
            self.reader = ArduinoReader(port, baudrate, emulation_mode)
            self.reader.connect()
        except RuntimeError as e:
            messagebox.showerror("Ошибка подключения", str(e))
            return
        
        # Создаем новый эксперимент
        self.experiment_counter += 1
        self.current_experiment = Experiment(
            name=f"Эксперимент {self.experiment_counter}"
        )
        
        # Запускаем поток чтения
        self.is_reading = True
        self.reading_thread = threading.Thread(target=self._reading_loop, daemon=True)
        self.reading_thread.start()
        
        # Обновляем UI
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        
        mode_str = "эмуляция" if emulation_mode else port
        self.status_var.set(f"Запись... ({mode_str})")
    
    def _reading_loop(self):
        """Цикл чтения данных в отдельном потоке"""
        while self.is_reading and self.reader:
            value = self.reader.read_value()
            
            if value is not None and self.current_experiment:
                self.current_experiment.data.append(value)
                
                # Обновляем UI в основном потоке
                self.after(0, self._update_display, value)
        
        # Отключаемся после завершения
        if self.reader:
            self.reader.disconnect()
    
    def _update_display(self, value: float):
        """Обновление отображаемых значений (вызывается в основном потоке)"""
        self.current_value_var.set(f"{value:.2f}")
        if self.current_experiment:
            self.points_count_var.set(f"Точек: {len(self.current_experiment.data)}")
    
    def _stop_reading(self):
        """Остановка чтения данных"""
        self.is_reading = False
        
        # Ждем завершения потока
        if self.reading_thread and self.reading_thread.is_alive():
            self.reading_thread.join(timeout=2)
        
        # Сохраняем эксперимент
        if self.current_experiment and self.current_experiment.data:
            self.experiments.append(self.current_experiment)
            self._update_experiments_list()
            self.status_var.set(
                f"Записано: {self.current_experiment.name} "
                f"({len(self.current_experiment.data)} точек)"
            )
        else:
            self.status_var.set("Нет данных для сохранения")
        
        self.current_experiment = None
        
        # Обновляем UI
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.current_value_var.set("---")
    
    def _update_experiments_list(self):
        """Обновление списка экспериментов в интерфейсе"""
        self.experiments_listbox.delete(0, tk.END)
        for exp in self.experiments:
            info = f"{exp.name} | {len(exp.data)} точек | {exp.timestamp[:19]}"
            self.experiments_listbox.insert(tk.END, info)
    
    def _delete_selected(self):
        """Удаление выбранных экспериментов"""
        selection = self.experiments_listbox.curselection()
        if not selection:
            return
        
        # Удаляем в обратном порядке, чтобы индексы не сбивались
        for idx in reversed(selection):
            del self.experiments[idx]
        
        self._update_experiments_list()
        self.status_var.set(f"Удалено экспериментов: {len(selection)}")
    
    def _clear_all(self):
        """Очистка всех экспериментов"""
        if not self.experiments:
            return
        
        if messagebox.askyesno("Подтверждение", "Удалить все эксперименты?"):
            self.experiments.clear()
            self._update_experiments_list()
            self.status_var.set("Все эксперименты удалены")
    
    def _save_data(self):
        """Сохранение данных в файл"""
        if not self.experiments:
            messagebox.showwarning("Предупреждение", "Нет данных для сохранения")
            return
        
        filetypes = [
            ("JSON файлы", "*.json"),
            ("CSV файлы", "*.csv"),
            ("Все файлы", "*.*")
        ]
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=filetypes,
            title="Сохранить данные"
        )
        
        if not filename:
            return
        
        try:
            if filename.endswith('.json'):
                self._save_json(filename)
            elif filename.endswith('.csv'):
                self._save_csv(filename)
            else:
                self._save_json(filename)
            
            self.status_var.set(f"Сохранено: {filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка сохранения", str(e))
    
    def _save_json(self, filename: str):
        """Сохранение в JSON формате"""
        data = {
            "version": "1.0",
            "experiments": [exp.to_dict() for exp in self.experiments]
        }
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _save_csv(self, filename: str):
        """Сохранение в CSV формате"""
        with open(filename, 'w', encoding='utf-8') as f:
            # Заголовок
            max_len = max(len(exp.data) for exp in self.experiments) if self.experiments else 0
            headers = [exp.name for exp in self.experiments]
            f.write(",".join(headers) + "\n")
            
            # Данные
            for i in range(max_len):
                row = []
                for exp in self.experiments:
                    if i < len(exp.data):
                        row.append(str(exp.data[i]))
                    else:
                        row.append("")
                f.write(",".join(row) + "\n")
    
    def _load_data(self):
        """Загрузка данных из файла"""
        filetypes = [
            ("JSON файлы", "*.json"),
            ("CSV файлы", "*.csv"),
            ("Все файлы", "*.*")
        ]
        
        filename = filedialog.askopenfilename(
            filetypes=filetypes,
            title="Открыть данные"
        )
        
        if not filename:
            return
        
        try:
            if filename.endswith('.json'):
                self._load_json(filename)
            elif filename.endswith('.csv'):
                self._load_csv(filename)
            else:
                # Пробуем JSON по умолчанию
                self._load_json(filename)
            
            self._update_experiments_list()
            self.status_var.set(f"Загружено: {filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка загрузки", str(e))
    
    def _load_json(self, filename: str):
        """Загрузка из JSON формата"""
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if "experiments" in data:
            for exp_data in data["experiments"]:
                exp = Experiment.from_dict(exp_data)
                self.experiments.append(exp)
                self.experiment_counter = max(
                    self.experiment_counter,
                    int(exp.name.split()[-1]) if exp.name.startswith("Эксперимент") else 0
                )
    
    def _load_csv(self, filename: str):
        """Загрузка из CSV формата"""
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        if not lines:
            return
        
        # Первая строка - заголовки (названия экспериментов)
        headers = lines[0].strip().split(',')
        
        # Создаем эксперименты
        experiments_data = {name: [] for name in headers}
        
        for line in lines[1:]:
            values = line.strip().split(',')
            for i, value in enumerate(values):
                if i < len(headers) and value:
                    try:
                        experiments_data[headers[i]].append(float(value))
                    except ValueError:
                        pass
        
        for name, data in experiments_data.items():
            if data:
                self.experiments.append(Experiment(name=name, data=data))
    
    def _open_analysis(self):
        """Открытие окна анализа"""
        if not self.experiments:
            messagebox.showwarning(
                "Предупреждение",
                "Нет данных для анализа.\n"
                "Запишите или загрузите эксперименты."
            )
            return
        
        AnalysisWindow(self, self.experiments)
    
    def _on_closing(self):
        """Обработка закрытия приложения"""
        # Останавливаем чтение, если оно активно
        if self.is_reading:
            self.is_reading = False
            if self.reading_thread and self.reading_thread.is_alive():
                self.reading_thread.join(timeout=2)
        
        # Проверяем, есть ли несохраненные данные
        if self.experiments:
            if messagebox.askyesno(
                "Выход",
                "Есть несохраненные эксперименты.\nСохранить перед выходом?"
            ):
                self._save_data()
        
        self.destroy()


def main():
    """Точка входа в приложение"""
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
