
## Что происходит на префилле (prompt processing)

```mermaid
sequenceDiagram
    autonumber
    participant SRV as сервер (слот)
    participant Q as очередь ubatch
    participant CTX as llama_context
    participant GPU as 2×3060
    participant RAM as RAM / mmap

    SRV->>Q: промпт N токенов, n_batch=2048
    loop пока есть токены
        Q->>CTX: ubatch до 1024 токенов
        CTX->>GPU: граф префилла (чанковый GDN, dense attention по новым ключам)
        Note over GPU,RAM: MoE: в ubatch попадают ВСЕ 512 экспертов слоя<br/>→ либо все веса в VRAM, либо полное чтение из RAM
        GPU-->>CTX: логиты последнего токена ubatch
    end
    CTX->>SRV: первый сгенерированный токен (TTFT)
```

## Что происходит на декоде

```mermaid
sequenceDiagram
    autonumber
    participant CTX as llama_context (CUDA graph)
    participant MEM as hybrid memory
    participant GPU as VRAM
    participant RAM as RAM (mmap)

    CTX->>MEM: записать K/V нового токена (12 QSA-слоёв)<br/>+ состояние индексера
    CTX->>MEM: обновить conv/ssm-состояние (36 GDN-слоёв)
    loop 48 слоёв
        CTX->>GPU: плотные matmul (attn, HC, shared expert) — из VRAM
        CTX->>RAM: выборка 10 экспертов из 512 — при -cmoe
        alt MoE-кэш попал
            GPU-->>CTX: веса уже в VRAM
        else промах
            RAM->>GPU: копия среза ~2,3 МиБ через PCIe
        end
    end
    CTX->>GPU: gather 16 строк PLE из таблицы 26,8 ГиБ (mmap)
    CTX->>GPU: output matmul → логиты [248320]
```
