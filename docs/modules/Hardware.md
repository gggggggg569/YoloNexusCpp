# Мониторинг процесса

CollectSystemInfo получает сведения об оборудовании до старта. Во время работы Sample использует дельты времени CPU, PDH и PSAPI. GPU — максимум процесса среди движков, RAM — working set. Пустой или первый отсчёт может быть нулевым. Состояние мониторов принадлежит runtime-потоку.

## Файлы

- [src/core/hardware/CpuMonitor.cpp](../../src/core/hardware/CpuMonitor.cpp) — Загрузка CPU.
- [src/core/hardware/CpuMonitor.hpp](../../src/core/hardware/CpuMonitor.hpp) — Загрузка CPU.
- [src/core/hardware/GpuMonitor.cpp](../../src/core/hardware/GpuMonitor.cpp) — Загрузка GPU.
- [src/core/hardware/GpuMonitor.hpp](../../src/core/hardware/GpuMonitor.hpp) — Загрузка GPU.
- [src/core/hardware/MemoryMonitor.cpp](../../src/core/hardware/MemoryMonitor.cpp) — Память процесса.
- [src/core/hardware/MemoryMonitor.hpp](../../src/core/hardware/MemoryMonitor.hpp) — Память процесса.
- [src/core/hardware/SystemInfo.cpp](../../src/core/hardware/SystemInfo.cpp) — Параметры оборудования.
- [src/core/hardware/SystemInfo.hpp](../../src/core/hardware/SystemInfo.hpp) — Параметры оборудования.

## Пример вызова

Фрагмент в пространстве yolo_nexus. Входные переменные передаёт вызывающий код.

```cpp
CpuMonitor cpu;
const auto initial = cpu.Sample();
```

[Общий жизненный цикл](../Architecture.md) · [Справочник](../README.md)
