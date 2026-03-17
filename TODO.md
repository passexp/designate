# Architecture Cohesion TODOs

## 6. Document service thread-safety contracts

`AssignmentService` uses a `threading.Lock()` internally, `AsyncOrchestrator` uses `asyncio.Lock()` externally, and `MonitorService`/`ModelUpdateService` rely on the caller for concurrency control. The concurrency contract is implicit — someone instantiating services outside the orchestrator wouldn't know which are thread-safe. Document thread-safety guarantees per service class, or make all services explicitly non-thread-safe with the orchestrator owning all locking.
