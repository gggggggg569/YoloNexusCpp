# зависимости сборки и runtime

```mermaid
flowchart LR
    EXE --> yolo_nexus_lib
    Tests --> yolo_nexus_lib
    yolo_nexus_lib --> OpenCV
    yolo_nexus_lib --> Win32
    yolo_nexus_lib --> DXGI
    yolo_nexus_lib --> WGC
    yolo_nexus_lib --> D3D11
    yolo_nexus_lib -. LoadLibraryW .-> ORT
    ORT --> DirectML
    ORT --> CPU
```

[Контекст и ограничения](../Architecture.md)
