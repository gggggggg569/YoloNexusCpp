# Внешние контракты

- Основной EXE использует wmain без параметров. Вход — [config.txt](../Configuration.md) рядом с исполняемым файлом и номер источника в stdin, начиная с 1. При непустой переменной YOLONEXUS_FIRST_MONITOR выбор первого монитора автоматический. Сбросить в PowerShell можно командой `Remove-Item Env:YOLONEXUS_FIRST_MONITOR`.
- Выход — интерактивное окно, панель stdout и сообщения stderr. Код 0 при штатном завершении, 1 при обработанной ошибке. Консоль не предоставляет стабильный машинный протокол.
- ONNX — один вход, batch 1, три канала, FP32 NCHW до оптимизации. Статические измерения должны совпадать с конфигурацией. task и names обязательны, names — словарь целочисленных ID и строк. Рекомендуются последовательные ID с нуля. Дополнительные поля yolo_version, parameter_count, output_format, end2end, kpt_shape влияют на интерпретацию выходов. Проверяйте [совместимость](../Models.md) отдельной утилитой.
- layout выходов зависит от задачи. Классификация принимает [1,C], глубина [1,H,W] или [1,1,H,W], семантика [1,H,W] с uint8/int64 или [1,C,H,W] с float. Для пространственных выходов используются обе ориентации матрицы признаков с batch=1. Маски используют прототипы NCHW.
- [Зависимости и ABI](../Dependencies.md). Папка runtimes/directml обязательна и для CPU fallback.

## Утилиты

```text
inference_benchmark model.onnx width height [runs] [image] [stretch|letterbox]
yolo_model_compatibility_tests [--image image.jpg] [--output-dir directory] model.onnx [...]
capture_rate_tests model.onnx draw_fps window|monitor target_fps input_size full
onnxruntime_loader_tests directml [model.onnx]
```

Benchmark без изображения генерирует BGRA 1920×1080 с фиксированным seed. Печатает backend, размеры, прогрев, среднее, медиану, p95 и FPS. Утилита совместимости проверяет DirectML, --output-dir требует --image. Примеры запуска — в [Build](../Build.md).
