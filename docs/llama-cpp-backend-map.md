# ggml backend abstraction — reference map (llama.cpp b12383, commit c56be86)

Repo: `C:/Users/user/NeuroWare/.references/llama.cpp` (read-only reference).
All paths below are relative to that root unless absolute. Every claim has `file:line`.

## 0. Scope corrections / caveats

- `ggml/include/ggml-backend-reg.h` **does not exist**. The reg/device lookup API is declared in
  `ggml/include/ggml-backend.h:244-277`. Verified by listing `ggml/include/`.
- `ggml_backend_tensor_op` **does not exist anywhere in this tree** (grep over the whole repo → 0 hits).
  The op-routing entry points are `ggml_backend_supports_op`, `ggml_backend_supports_buft`,
  `ggml_backend_offload_op` (backend level) and `ggml_backend_dev_supports_op`,
  `ggml_backend_dev_supports_buft`, `ggml_backend_dev_offload_op` (device level).
- `ggml_backend_dev_by_name` exists (`ggml-backend.h:260`, impl `ggml-backend-reg.cpp:345-353`) even
  though it was not in the requested list.
- The requested `ggml-backend-reg.h` / `ggml_backend_register` split is: `ggml_backend_register` is
  declared at `ggml-backend.h:248` and defined at `ggml-backend-reg.cpp:298-300`.
- The registry is a process-global singleton (`ggml-backend-reg.cpp:292-295`), lazily constructed;
  compile-time backends self-register in the constructor (`ggml-backend-reg.cpp:119-174`).

---

## 1. `struct ggml_backend` — every function pointer

Declaration: `ggml/src/ggml-backend-impl.h:167-172`

```c
struct ggml_backend {
    ggml_guid_t              guid;
    struct ggml_backend_i    iface;
    ggml_backend_dev_t       device;   // struct ggml_backend_device *
    void *                   context;
};
```

`struct ggml_backend_i` — `ggml-backend-impl.h:130-165`. All pointers in declaration order:

| # | member | exact signature | line | required? |
|---|--------|-----------------|------|-----------|
| 1 | `get_name` | `const char * (*)(ggml_backend_t backend)` | 131 | **required** (called unconditionally) |
| 2 | `free` | `void (*)(ggml_backend_t backend)` | 133 | **required** (called unconditionally) |
| 3 | `set_tensor_async` | `void (*)(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size)` | 136 | optional (NULL → sync fallback) |
| 4 | `get_tensor_async` | `void (*)(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size)` | 137 | optional |
| 5 | `set_tensor_2d_async` | `void (*)(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data)` | 138 | optional |
| 6 | `get_tensor_2d_async` | `void (*)(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data)` | 139 | optional |
| 7 | `cpy_tensor_async` | `bool (*)(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst)` | 140 | optional; return false = "not supported, do sync copy" |
| 8 | `synchronize` | `void (*)(ggml_backend_t backend)` | 143 | optional (NULL = already synchronous) |
| 9 | `graph_plan_create` | `ggml_backend_graph_plan_t (*)(ggml_backend_t backend, const struct ggml_cgraph * cgraph)` | 147 | optional but **asserted** if the public plan API is used (`ggml-backend.cpp:780`) |
| 10 | `graph_plan_free` | `void (*)(ggml_backend_t backend, ggml_backend_graph_plan_t plan)` | 148 | optional; asserted at `ggml-backend.cpp:787` |
| 11 | `graph_plan_update` | `void (*)(ggml_backend_t backend, ggml_backend_graph_plan_t plan, const struct ggml_cgraph * cgraph)` | 150 | optional, **never called** by core (grep: only declared) |
| 12 | `graph_plan_compute` | `enum ggml_status (*)(ggml_backend_t backend, ggml_backend_graph_plan_t plan)` | 152 | optional; asserted at `ggml-backend.cpp:794` |
| 13 | `graph_compute` | `enum ggml_status (*)(ggml_backend_t backend, struct ggml_cgraph * cgraph)` | 155 | **required** (asserted at `ggml-backend.cpp:807`) |
| 14 | `event_record` | `void (*)(ggml_backend_t backend, ggml_backend_event_t event)` | 159 | optional; asserted at `ggml-backend.cpp:948` if an event exists |
| 15 | `event_wait` | `void (*)(ggml_backend_t backend, ggml_backend_event_t event)` | 161 | optional; asserted at `ggml-backend.cpp:962` |
| 16 | `graph_optimize` | `void (*)(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params)` | 164 | optional, NULL-safe (`ggml-backend.cpp:969`) |

Supporting types:

- `ggml_backend_graph_plan_t` is `void *` (`ggml-backend.h:28`).
- `struct ggml_backend_graph_optimize_params` — `ggml-backend-impl.h:123-128`:
  `void (*add_alloc_dep)(void * user_data, struct ggml_tensor * tensor, struct ggml_tensor * until);`
  plus `void * user_data`.
- `struct ggml_backend_event` — `ggml-backend-impl.h:174-177`: `{ struct ggml_backend_device * device; void * context; }`.
- `enum ggml_status` — `ggml/include/ggml.h:185-190` (`GGML_STATUS_SUCCESS`, `GGML_STATUS_ABORTED`, `GGML_STATUS_ALLOC_FAILED`, `GGML_STATUS_FAILED`).

Public backend API (`ggml/include/ggml-backend.h:80-133`) and its dispatch:

| public symbol | impl line | notes |
|---|---|---|
| `ggml_backend_guid(ggml_backend_t) -> ggml_guid_t` | 80 / `ggml-backend.cpp:366-371` | NULL-safe |
| `ggml_backend_name(ggml_backend_t) -> const char *` | 81 / `ggml-backend.cpp:373-378` | NULL → `"NULL"`; else `iface.get_name` |
| `ggml_backend_free(ggml_backend_t)` | 82 / `ggml-backend.cpp:380-386` | NULL-safe; calls `iface.free` |
| `ggml_backend_get_default_buffer_type(ggml_backend_t) -> ggml_backend_buffer_type_t` | 84 / `ggml-backend.cpp:388-391` | → `ggml_backend_dev_buffer_type(backend->device)` |
| `ggml_backend_alloc_buffer(ggml_backend_t, size_t) -> ggml_backend_buffer_t` | 85 / `ggml-backend.cpp:393-395` | via default buft |
| `ggml_backend_get_alignment(ggml_backend_t) -> size_t` | 86 / `ggml-backend.cpp:397-399` | via default buft |
| `ggml_backend_get_max_size(ggml_backend_t) -> size_t` | 87 / `ggml-backend.cpp:401-403` | via default buft |
| `ggml_backend_tensor_set_async(...)` | 89 / `ggml-backend.cpp:461-473` | NULL `set_tensor_async` → synchronize + sync set |
| `ggml_backend_tensor_get_async(...)` | 90 / `ggml-backend.cpp:475-487` | same pattern |
| `ggml_backend_tensor_set_2d_async(...)` | 91 / `ggml-backend.cpp:489-508` | `n_copies<=1` or NULL → per-copy loop |
| `ggml_backend_tensor_get_2d_async(...)` | 92 / `ggml-backend.cpp:510-529` | same |
| `ggml_backend_tensor_set(...)` | 95 / `ggml-backend.cpp:531-544` | resolves buffer via `view_src`, then `buf->iface.set_tensor` |
| `ggml_backend_tensor_get(...)` | 96 / `ggml-backend.cpp:546-559` | `buf->iface.get_tensor` |
| `ggml_backend_tensor_set_2d(...)` | 97 / `ggml-backend.cpp:561-581` | NULL 2d → loop |
| `ggml_backend_tensor_get_2d(...)` | 98 / `ggml-backend.cpp:583-603` | loop |
| `ggml_backend_tensor_set_n(...)` | 99 / `ggml-backend.cpp:605-677` | groups by buft, uses `buf->iface.set_tensor_n` if present |
| `ggml_backend_tensor_get_n(...)` | 100 / `ggml-backend.cpp:679-751` | `buf->iface.get_tensor_n` |
| `ggml_backend_tensor_memset(...)` | 101 / `ggml-backend.cpp:753-767` | **asserts** `iface.memset_tensor != NULL` |
| `ggml_backend_synchronize(ggml_backend_t)` | 103 / `ggml-backend.cpp:769-776` | NULL `synchronize` → no-op |
| `ggml_backend_graph_plan_create(...)` | 105 / `ggml-backend.cpp:778-783` | asserts iface non-NULL |
| `ggml_backend_graph_plan_free(...)` | 106 / `ggml-backend.cpp:785-790` | asserts |
| `ggml_backend_graph_plan_compute(...)` | 108 / `ggml-backend.cpp:792-797` | asserts |
| `ggml_backend_graph_compute(backend, cgraph) -> enum ggml_status` | 109 / `ggml-backend.cpp:799-803` | `graph_compute_async` then `synchronize` |
| `ggml_backend_graph_compute_async(backend, cgraph) -> enum ggml_status` | 110 / `ggml-backend.cpp:805-808` | direct `iface.graph_compute` |
| `ggml_backend_supports_op(...)` | 113 / `ggml-backend.cpp:810-813` | → `ggml_backend_dev_supports_op(backend->device, op)` |
| `ggml_backend_supports_buft(...)` | 114 / `ggml-backend.cpp:815-818` | → `ggml_backend_dev_supports_buft` |
| `ggml_backend_offload_op(...)` | 115 / `ggml-backend.cpp:820-823` | → `ggml_backend_dev_offload_op` |
| `ggml_backend_tensor_copy(src, dst)` | 73 / `ggml-backend.cpp:832-853` | host src → `tensor_set`; host dst → `tensor_get`; else `buffer_copy_tensor`, else malloc bounce |
| `ggml_backend_tensor_copy_n(...)` | 74 / `ggml-backend.cpp:855-906` | uses `iface.cpy_tensor_n` per buft group |
| `ggml_backend_tensor_copy_async(backend_src, backend_dst, src, dst)` | 121 / `ggml-backend.cpp:908-927` | `backend_dst->iface.cpy_tensor_async`; false → sync both + blocking copy |
| `ggml_backend_get_device(backend) -> ggml_backend_dev_t` | 123 / `ggml-backend.cpp:825-828` | direct field |
| events: `ggml_backend_event_new/free/record/synchronize/wait` | 129-133 / `ggml-backend.cpp:931-965` | new is NULL-device/NULL-iface tolerant; free/record/wait assert |

### Buffer type interface (`ggml_backend_buffer_type_i`, `ggml-backend-impl.h:17-33`)

| member | signature | line | required? |
|---|---|---|---|
| `get_name` | `const char * (*)(ggml_backend_buffer_type_t buft)` | 18 | **required** |
| `alloc_buffer` | `ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t buft, size_t size)` | 20 | **required** |
| `alloc_buffer_n` | `ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors)` | 22 | optional (default linear allocator, `ggml-backend.cpp:93-160`) |
| `get_alignment` | `size_t (*)(ggml_backend_buffer_type_t buft)` | 24 | **required** |
| `get_max_size` | `size_t (*)(ggml_backend_buffer_type_t buft)` | 26 | optional → `SIZE_MAX` (`ggml-backend.cpp:185-192`) |
| `get_alloc_size` | `size_t (*)(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor)` | 28 | optional → `ggml_nbytes` (`ggml-backend.cpp:194-211`) |
| `get_alloc_size_n` | `size_t (*)(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors)` | 30 | optional (`ggml-backend.cpp:213-219`) |
| `is_host` | `bool (*)(ggml_backend_buffer_type_t buft)` | 32 | optional → false (`ggml-backend.cpp:221-227`) |

`struct ggml_backend_buffer_type` — `ggml-backend-impl.h:35-39`: `{ iface; ggml_backend_dev_t device; void * context; }`.
Public wrappers: `ggml_backend_buft_name/alloc_buffer/alloc_buffer_n/get_alignment/get_max_size/get_alloc_size/get_alloc_size_n/is_host/get_device`
(`ggml-backend.h:37-45`, impl `ggml-backend.cpp:34-232`).

### Buffer interface (`ggml_backend_buffer_i`, `ggml-backend-impl.h:53-79`)

| member | signature | line | required? |
|---|---|---|---|
| `free_buffer` | `void (*)(ggml_backend_buffer_t buffer)` | 55 | optional (`ggml-backend.cpp:261`) |
| `get_base` | `void * (*)(ggml_backend_buffer_t buffer)` | 57 | optional for zero-sized / meta (`ggml-backend.cpp:272-290`); asserted non-NULL if called |
| `init_tensor` | `enum ggml_status (*)(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor)` | 59 | optional → `GGML_STATUS_SUCCESS` (`ggml-backend.cpp:292-299`) |
| `memset_tensor` | `void (*)(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size)` | 61 | **required** if `ggml_backend_tensor_memset` will be used (asserted `ggml-backend.cpp:764`) |
| `set_tensor` | `void (*)(..., const void * data, size_t offset, size_t size)` | 62 | **required** (`ggml-backend.cpp:543`) |
| `get_tensor` | `void (*)(..., void * data, size_t offset, size_t size)` | 63 | **required** (`ggml-backend.cpp:558`) |
| `set_tensor_2d` | `void (*)(..., size_t n_copies, size_t stride_tensor, size_t stride_data)` | 65 | optional (loop fallback) |
| `get_tensor_2d` | same shape | 66 | optional |
| `cpy_tensor` | `bool (*)(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst)` | 69 | optional; dst in this buffer, src anywhere; false = unsupported |
| `clear` | `void (*)(ggml_backend_buffer_t buffer, uint8_t value)` | 71 | **required** unless buffer size 0 (`ggml-backend.cpp:301-309`) |
| `reset` | `void (*)(ggml_backend_buffer_t buffer)` | 73 | optional |
| `set_tensor_n` | `void (*)(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors)` | 75 | optional |
| `get_tensor_n` | `void (*)(..., void * const * data, ...)` | 76 | optional |
| `cpy_tensor_n` | `bool (*)(..., struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors)` | 78 | optional; false = no copies performed |

`struct ggml_backend_buffer` — `ggml-backend-impl.h:81-87`: `{ iface; ggml_backend_buffer_type_t buft; void * context; size_t size; enum ggml_backend_buffer_usage usage; }`.
Constructor: `ggml_backend_buffer_init(buft, iface, context, size)` (`ggml-backend-impl.h:89-93`, impl `ggml-backend.cpp:236-250`) — sets `usage = GGML_BACKEND_BUFFER_USAGE_ANY`.

---

## 2. `ggml_backend_dev` and `ggml_backend_reg` — registration and lookup

### 2.1 Reg struct

`ggml-backend-impl.h:239-255`:

```c
struct ggml_backend_reg_i {
    const char *       (*get_name)        (ggml_backend_reg_t reg);      // :240
    size_t             (*get_device_count)(ggml_backend_reg_t reg);      // :243
    ggml_backend_dev_t (*get_device)      (ggml_backend_reg_t reg, size_t index); // :244
    void *             (*get_proc_address)(ggml_backend_reg_t reg, const char * name); // :248 (optional)
};
struct ggml_backend_reg {
    int                  api_version;  // must == GGML_BACKEND_API_VERSION (:252, :11 → 3)
    struct ggml_backend_reg_i iface;
    void *               context;
};
```

### 2.2 Device struct

`ggml-backend-impl.h:185-233`:

```c
struct ggml_backend_device_i {
    const char *                  (*get_name)            (ggml_backend_dev_t dev);   // :187
    const char *                  (*get_description)     (ggml_backend_dev_t dev);   // :190
    void                          (*get_memory)           (ggml_backend_dev_t dev, size_t * free, size_t * total); // :193
    enum ggml_backend_dev_type    (*get_type)            (ggml_backend_dev_t dev);   // :196
    void                          (*get_props)           (ggml_backend_dev_t dev, struct ggml_backend_dev_props * props); // :199
    ggml_backend_t                (*init_backend)        (ggml_backend_dev_t dev, const char * params); // :202
    ggml_backend_buffer_type_t    (*get_buffer_type)     (ggml_backend_dev_t dev);   // :205
    ggml_backend_buffer_type_t    (*get_host_buffer_type) (ggml_backend_dev_t dev);  // :208 (optional)
    ggml_backend_buffer_t         (*buffer_from_host_ptr) (ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size); // :211 (optional)
    bool                          (*supports_op)         (ggml_backend_dev_t dev, const struct ggml_tensor * op); // :214
    bool                          (*supports_buft)       (ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft); // :217
    bool                          (*offload_op)          (ggml_backend_dev_t dev, const struct ggml_tensor * op); // :221 (optional)
    ggml_backend_event_t          (*event_new)           (ggml_backend_dev_t dev);   // :224 (optional)
    void                          (*event_free)          (ggml_backend_dev_t dev, ggml_backend_event_t event); // :225 (optional)
    void                          (*event_synchronize)   (ggml_backend_dev_t dev, ggml_backend_event_t event); // :226 (optional)
};
struct ggml_backend_device {
    struct ggml_backend_device_i iface;
    ggml_backend_reg_t           reg;      // :231 — set by the reg's get_device, not by the backend
    void *                       context;
};
```

`enum ggml_backend_dev_type` — `ggml-backend.h:139-150`: `CPU`, `GPU`, `IGPU`, `ACCEL`, `META`.
`struct ggml_backend_dev_caps` — `ggml-backend.h:153-164`: `async, host_buffer, buffer_from_host_ptr, events, mmap_support`.
`struct ggml_backend_dev_props` — `ggml-backend.h:167-184`: `name, description, memory_free, memory_total, type, device_id, caps`.

Note `ggml_backend_dev_get_props` zeroes the struct before calling the iface (`ggml-backend.cpp:996-1000`),
so a backend may fill only the fields it knows.

### 2.3 Registration API

| symbol | decl | impl | semantics |
|---|---|---|---|
| `void ggml_backend_register(ggml_backend_reg_t reg)` | `ggml-backend.h:248` | `ggml-backend-reg.cpp:298-300` | forwards to `ggml_backend_registry::register_backend` (`:186-205`); dedupes by pointer (`:191-195`); registers all devices from `ggml_backend_reg_dev_count`/`get_device` (`:202-204`) |
| `void ggml_backend_device_register(ggml_backend_dev_t device)` | `ggml-backend.h:250` | `ggml-backend-reg.cpp:302-304` | registers a single device (`:207-218`) |
| `ggml_backend_reg_t ggml_backend_load(const char * path)` | `ggml-backend.h:272` | `ggml-backend-reg.cpp:393-395` | dlopen-style load + `ggml_backend_init` + api_version check + register |
| `void ggml_backend_unload(ggml_backend_reg_t reg)` | `ggml-backend.h:274` | `ggml-backend-reg.cpp:397-399` | removes devices then the reg (`:266-289`) |
| `void ggml_backend_load_all(void)` | `ggml-backend.h:276` | `ggml-backend-reg.cpp:567-569` | → `ggml_backend_load_all_from_path(nullptr)` |
| `void ggml_backend_load_all_from_path(const char * dir_path)` | `ggml-backend.h:277` | `ggml-backend-reg.cpp:571-599` | probes a fixed list of names (`:578-593`) + `$GGML_BACKEND_PATH` (`:595-598`) |

Dynamic-loading ABI (the only cross-library contract):

- `typedef ggml_backend_reg_t (*ggml_backend_init_t)(void);` — `ggml-backend-impl.h:260`
- `typedef int (*ggml_backend_score_t)(void);` — `ggml-backend-impl.h:263` (higher = preferred, 0 = unsupported)
- `GGML_BACKEND_DL_IMPL(reg_fn)` — `ggml-backend-impl.h:267-273` (C++) / `:282-286` (C): defines exported
  `ggml_backend_reg_t ggml_backend_init(void) { return reg_fn(); }`
- `GGML_BACKEND_DL_SCORE_IMPL(score_fn)` — `:274-280` / `:287-291`: defines exported `int ggml_backend_score(void)`
- Both macros expand to nothing unless `GGML_BACKEND_DL` is defined (`:265`, `:293-296`).
- `GGML_BACKEND_API` is `__declspec(dllexport) extern` when `GGML_BACKEND_BUILD` on Windows, else dllimport
  (`ggml-backend.h:6-18`). Build sets `GGML_BACKEND_DL` + `GGML_BACKEND_BUILD` for the features target
  (`ggml-cpu/CMakeLists.txt:10`).

`ggml_backend_score` is called **before** `ggml_backend_init` and a 0 score skips the library
(`ggml-backend-reg.cpp:229-235`). `api_version` must equal `GGML_BACKEND_API_VERSION` (== 3) or load fails
(`:246-257`). No `ggml_backend_score` symbol → error "failed to find ggml_backend_score" (`:533-537`).

### 2.4 Lookup / enumeration API

All in `ggml-backend-reg.cpp`; all are **case-insensitive** (`striequals`, `:307-314`).

| symbol | decl | impl | behavior |
|---|---|---|---|
| `size_t ggml_backend_reg_count(void)` | `ggml-backend.h:253` | `:316-318` | `backends.size()` |
| `ggml_backend_reg_t ggml_backend_reg_get(size_t index)` | `:254` | `:320-323` | asserts in-range |
| `ggml_backend_reg_t ggml_backend_reg_by_name(const char * name)` | `:255` | `:325-333` | first case-insensitive match, else NULL |
| `size_t ggml_backend_dev_count(void)` | `:258` | `:336-338` | `devices.size()` |
| `ggml_backend_dev_t ggml_backend_dev_get(size_t index)` | `:259` | `:340-343` | asserts in-range |
| `ggml_backend_dev_t ggml_backend_dev_by_name(const char * name)` | `:260` | `:345-353` | case-insensitive |
| `ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type)` | `:261` | `:355-363` | first matching type |
| `ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params)` | `:265` | `:366-372` | = `dev_init(dev_by_name(name), params)` |
| `ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params)` | `:267` | `:374-380` | = `dev_init(dev_by_type(type), params)` |
| `ggml_backend_t ggml_backend_init_best(void)` | `:269` | `:382-390` | GPU → IGPU → CPU → NULL |

Per-object reg accessors: `ggml_backend_reg_name/dev_count/dev_get/get_proc_address`
(`ggml-backend.h:205-208`, impl `ggml-backend.cpp:1052-1073`); device accessors
`ggml_backend_dev_name/description/memory/type/get_props/backend_reg/init/buffer_type/host_buffer_type/buffer_from_host_ptr/supports_op/supports_buft/offload_op`
(`ggml-backend.h:186-199`, impl `ggml-backend.cpp:976-1048`).

`ggml_backend_reg_get_proc_address` is the extension hook (NULL-safe, `ggml-backend.cpp:1067-1073`).
Standard names documented at `ggml-backend.h:210-242`; the CPU backend resolves: `ggml_backend_set_n_threads`,
`ggml_backend_dev_get_extra_bufts`, `ggml_backend_get_features`, `ggml_backend_set_abort_callback`,
`ggml_backend_cpu_numa_init`, `ggml_backend_cpu_is_numa`, `ggml_backend_cpu_set_use_ref`,
`ggml_threadpool_new`, `ggml_threadpool_free`, `ggml_backend_cpu_set_threadpool`
(`ggml-cpu/ggml-cpu.cpp:659-698`).

---

## 3. Op routing

There is no single "route this op" call. Routing is a **scheduler-side search** over
`ggml_backend_supports_op` / `ggml_backend_supports_buft` / `ggml_backend_offload_op`, plus graph splitting.

### 3.1 The three predicates (all device-level in practice)

- `ggml_backend_supports_op(backend, op)` → `ggml_backend_dev_supports_op(backend->device, op)`
  (`ggml-backend.cpp:810-813`) → `device->iface.supports_op` (`:1031-1034`).
  Meaning: "can this device compute this op at all (type/shape/layout permitting)".
- `ggml_backend_supports_buft(backend, buft)` → `device->iface.supports_buft` (`:815-818`, `:1036-1039`).
  Meaning: "can this device read tensors allocated in this buffer type".
- `ggml_backend_offload_op(backend, op)` → `device->iface.offload_op` if non-NULL, else **false**
  (`:820-823`, `:1041-1048`). Meaning: "this backend wants the op even though its weights live in an
  incompatible buffer" (comment at `ggml-backend-impl.h:219-221`).

### 3.2 Scheduler algorithm (`ggml_backend_sched_split_graph`, `ggml-backend.cpp:1483-1830+`)

1. **Pass 1** (`:1505-1539`): for every leaf then node, if unassigned call
   `ggml_backend_sched_backend_id_from_cur` (`:1338-1402`):
   - pre-allocated tensor (`tensor->buffer`, or `view_src->buffer`) →
     `ggml_backend_sched_backend_from_buffer` (`:1305-1325`): first (highest-priority) backend with
     `supports_buft(buffer->buft) && supports_op(op)`.
   - graph input (`GGML_TENSOR_FLAG_INPUT`, `:1362-1366`) → **last** backend (`n_backends-1`, assumed CPU).
   - op with a weight source (`buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS`, `:1384-1397`) →
     the weight's backend, with an offload exception: if `sched->op_offload` and the weight is on the
     last (host) backend, scan higher-priority backends for `supports_op && offload_op` (`:1387-1394`).
   - `GGML_OP_ROPE` and `GGML_OP_FLASH_ATTN_EXT` are excluded from weight-based assignment (`:1373-1376`).
   - a pre-allocated tensor whose buffer cannot run the op is a hard `GGML_ABORT` (`:1355-1359`).
2. **Pass 2** (`:1547-1619`): four expansion sweeps (GPU-down, GPU-up, rest-down, rest-up) assigning the
   current non-CPU backend to adjacent unassigned nodes if `ggml_backend_supports_op`
   (`ggml_backend_sched_set_if_supported`, `:1475-1480`). The last backend (CPU) is never used as a
   seed; CPU gets nodes only via inputs/weights/fallback.
3. **Pass 3** (`:1629-1680`): still-unassigned nodes → backend with the most supported inputs
   (`:1636-1655`); already-assigned nodes → upgrade to a higher-priority backend **only if its buft is
   the same** (`:1660`) and all sources are buffer-supported (`ggml_backend_sched_buffer_supported`,
   `:1454-1473`).
4. **Pass 4** (`:1683-1712`): propagate assignments to `view_src` and sources; any node still unassigned
   goes to the first backend that supports it (`:1708-1710`); assert non -1 (`:1711`).
5. **Pass 5** (`:1714-1826`): build splits. A new split starts when the backend id changes or when a
   weight source is on an incompatible backend (`:1753-1759`). Cross-backend sources get a duplicated
   tensor in the destination backend (`:1795-1821`) which is later copied in
   (`ggml_backend_sched_copy_input`, `:2100-2150`).
6. **Pass 6** (`:1832+`): collect all `GGML_TENSOR_FLAG_INPUT` leafs (needed for stable allocation).

Compute path: `ggml_backend_sched_graph_compute_async` (`:2475-2488`) → `ggml_backend_sched_alloc_graph`
(`:2450-2467`) → `ggml_backend_sched_alloc_splits` (`:2032-2092`, gallocr) →
`ggml_backend_sched_compute_splits` (`:2213-2300`), which per split calls
`ggml_backend_graph_compute_async(split_backend, &split->graph)` (`:2253`, or per-node-range view at
`:2275`) and records an event (`:2293`).

### 3.3 Constraints a new backend must respect

- The **last** backend in the scheduler list must be a CPU device
  (`ggml_backend_sched_new` assert, `:2311`). Priority = index order, lower is higher (`:1295-1303`).
- The buft the scheduler will use is `bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b])`
  (`:2357`), and the scheduler asserts `ggml_backend_supports_buft(backends[b], bufts[b])` (`:2358`).
  → A device's `get_buffer_type` result must satisfy its own `supports_buft`.
- For `parallel=true` the scheduler calls `ggml_backend_event_new(backends[b]->device)`
  (`:2360-2363`); NULL is fine, then it uses `ggml_backend_synchronize`.
- All nodes must be assignable or the scheduler aborts (`:1711`, `:1740`, `:1358`).

---

## 4. Minimal set of symbols a NEW backend must implement

Derived from (a) what `ggml_backend_sched` calls, (b) what `ggml_backend.cpp` calls unconditionally,
(c) what the CPU backend fills in.

### 4.1 Must be exported / callable

**Reg layer** (needed for dynamic load; for static linking `ggml_backend_register` alone suffices):
- `ggml_backend_reg_t ggml_backend_<name>_reg(void)` — returns a `static struct ggml_backend_reg`
  with `api_version = GGML_BACKEND_API_VERSION`. Template: `ggml-cpu/ggml-cpu.cpp:707-718`.
- `GGML_BACKEND_DL_IMPL(ggml_backend_<name>_reg)` — `ggml-cpu.cpp:720`; requires `GGML_BACKEND_DL`.
- `GGML_BACKEND_DL_SCORE_IMPL(<score_fn>)` — optional but required in practice for the
  "load best" path; `ggml_backend_score` returning 0 rejects the lib (`ggml-backend-reg.cpp:229-235`).

**Reg iface (all 4 required for enumeration; `get_proc_address` optional):**
`get_name`, `get_device_count`, `get_device`, `get_proc_address`
(`ggml-backend-impl.h:240,243,244,248`).

**Device iface required:** `get_name` (:187), `get_description` (:190), `get_memory` (:193),
`get_type` (:196), `get_props` (:199), `init_backend` (:202), `get_buffer_type` (:205),
`supports_op` (:214), `supports_buft` (:217).
Optional: `get_host_buffer_type` (:208), `buffer_from_host_ptr` (:211), `offload_op` (:221),
`event_new/free/synchronize` (:224-226).
`offload_op == NULL` is explicitly handled → returns false (`ggml-backend.cpp:1043-1047`).

**Buffer type iface required:** `get_name`, `alloc_buffer`, `get_alignment`.
Optional: `alloc_buffer_n`, `get_max_size`, `get_alloc_size`, `get_alloc_size_n`, `is_host`
(`ggml-backend-impl.h:18-32`; defaults at `ggml-backend.cpp:185-227`).

**Buffer iface required:** `set_tensor`, `get_tensor`, `memset_tensor` (asserted), `clear`
(unless size 0). `get_base` required if the buffer has a base pointer.
Optional: `free_buffer`, `init_tensor`, `set_tensor_2d`, `get_tensor_2d`, `cpy_tensor`, `reset`,
`set_tensor_n`, `get_tensor_n`, `cpy_tensor_n`.

**Backend (stream) iface required:** `get_name`, `free`, `graph_compute`.
Optional: `set_tensor_async`, `get_tensor_async`, `set_tensor_2d_async`, `get_tensor_2d_async`,
`cpy_tensor_async`, `synchronize`, `graph_plan_create/free/compute`, `event_record`, `event_wait`,
`graph_optimize`.
If you implement any `*_async`, you must implement `synchronize` (`ggml-backend-impl.h:142-143`
comment; `ggml_backend_graph_compute` always calls it, `:799-803`).

### 4.2 Minimal concrete checklist

```
ggml_backend_reg_t ggml_backend_X_reg(void)
  -> struct ggml_backend_reg { api_version=GGML_BACKEND_API_VERSION, iface, context }
  iface:
    get_name        -> "X"
    get_device_count-> >=1
    get_device(0)   -> struct ggml_backend_device { iface, reg, context }
                       NOTE: `reg` must be set to the same reg pointer (CPU does this,
                             ggml-cpu.cpp:531-535; ggml_backend_dev_backend_reg reads it,
                             ggml-backend.cpp:1002-1005)
      device iface:
        get_name, get_description, get_memory, get_type, get_props
        init_backend     -> ggml_backend_t  (alloc struct ggml_backend{guid, iface, device, context})
        get_buffer_type  -> ggml_backend_buffer_type_t
        supports_op      -> bool   (this is the op-routing decision)
        supports_buft    -> bool
        [get_host_buffer_type], [buffer_from_host_ptr], [offload_op], [event_*]
      buffer-type iface: get_name, alloc_buffer, get_alignment, [is_host], [get_alloc_size]
      buffer iface (from alloc_buffer via ggml_backend_buffer_init):
        set_tensor, get_tensor, memset_tensor, clear, get_base, [free_buffer], [cpy_tensor]
    get_proc_address -> optional (NULL-safe)
GGML_BACKEND_DL_IMPL(ggml_backend_X_reg)
GGML_BACKEND_DL_SCORE_IMPL(X_score)
```
`backend->device` must point at a device returned by your reg (CPU: `ggml-cpu.cpp:237`). The scheduler
uses `backend->device` for `ggml_backend_get_default_buffer_type` (`ggml-backend.cpp:388-391`) and
`ggml_backend_dev_type` (`:2311`).

### 4.3 Registration for a static build

Call `ggml_backend_register(ggml_backend_X_reg())` once. Examples of external registration:
`common/arg.cpp:1199`, `tools/llama-bench/llama-bench.cpp:194`. The registry dedupes by reg pointer
(`ggml-backend-reg.cpp:191-195`) — re-registering the same static reg is a no-op, but registering a
freshly-allocated reg each call will accumulate duplicate devices.

---

## 5. CPU backend as the template; per-arch dispatch

### 5.1 CPU backend structure (`ggml/src/ggml-cpu/ggml-cpu.cpp`)

- `struct ggml_backend_cpu_context` — `:99-110`: `n_threads`, `threadpool`, `work_data`, `work_size`,
  `abort_callback`, `abort_callback_data`, `use_ref`.
- backend iface table — `:193-210`. Note: `set/get_tensor_async = NULL`, `synchronize = NULL`,
  `graph_plan_update = NULL`, `event_record/wait = NULL`, `graph_optimize = NULL`; implements
  `graph_plan_create/free/compute` and `graph_compute`.
- `ggml_backend_cpu_init` — `:217-247`: calls `ggml_cpu_init()` first (`:219`), allocates ctx and
  `struct ggml_backend` with a static guid (`:212-215`, `:250-251`).
- `graph_compute` — `:170-191`: `ggml_graph_plan(cgraph, n_threads, threadpool)` (`ggml-cpu.c:2821`)
  then `ggml_graph_compute(cgraph, &cplan)` (`ggml-cpu.c:3400`), with a persistent work buffer.
- device iface table — `:495-511`; `get_props` sets caps
  `async=false, host_buffer=false, buffer_from_host_ptr=true, events=false, mmap_support=true` (`:395-401`).
- `ggml_backend_cpu_device_supports_op` — `:424-488`: view ops true; extra buffer types delegated
  (`:432-440`); `default: return true` (`:485-486`) — i.e. CPU claims every op not explicitly rejected.
- `ggml_backend_cpu_device_supports_buft` — `:490-493`: `ggml_backend_buft_is_host(buft) || is_extra_buffer_type(buft)`.
- reg iface table — `:700-705`; `ggml_backend_cpu_reg` — `:707-718`; `GGML_BACKEND_DL_IMPL` — `:720`.
- CPU buffer type / buffer are defined in **`ggml-backend.cpp`**, not the CPU backend, so all backends
  can use them: `ggml_backend_cpu_buffer_type()` (`:2947-2964`, declared `ggml-backend.h:474`),
  `ggml_backend_cpu_buffer_from_ptr` (`:2991-2993`, declared `ggml-backend.h:473`), buffer iface
  `:2880-2895`, from-ptr iface `:2897-2912`, buft iface `:2948-2958`. `TENSOR_ALIGNMENT` is the buft
  alignment (`:2935-2939`).

### 5.2 Per-arch dispatch (`ggml-cpu-<arch>.dll`)

Build side:
- `ggml_add_backend_library` — `ggml/src/CMakeLists.txt:381-426`. With `GGML_BACKEND_DL` it creates a
  `MODULE` library (a plugin, not linked into `ggml`) and defines `GGML_BACKEND_DL` (`:383-386`).
- `ggml_add_cpu_backend_variant(tag)` — `ggml/src/CMakeLists.txt:441-485`; sets `GGML_<FEAT>` flags and
  calls `ggml_add_cpu_backend_variant_impl` (`ggml-cpu/CMakeLists.txt:20-731`), which names the target
  `ggml-cpu-<tag>` (`:22-25`).
- The variant list is `ggml/src/CMakeLists.txt:489-597`; x86 tags at `:496-520`
  (`x64`, `sse42`, `sandybridge` = `SSE42 AVX`, `haswell`, `skylakex`, `cannonlake`, `cascadelake`,
  `icelake`, `alderlake`, `sapphirerapids`, …). `GGML_CPU_ALL_VARIANTS` requires `GGML_BACKEND_DL`
  (`:490-491`).
- The "feats" object library `ggml_add_cpu_backend_features` (`ggml-cpu/CMakeLists.txt:1-18`) compiles
  `ggml-cpu/arch/<arch>/cpu-feats.cpp` **without** the arch flags so the score function runs on any
  CPU, and with `-fno-lto` to stop LTO from inlining ISA code into the score function (`:12-16`).
  It is linked into the variant (`:17`).
- `GGML_NATIVE` is incompatible with `GGML_BACKEND_DL` (`ggml-cpu/CMakeLists.txt:412-418`).

Runtime selection:
- x86 score function `ggml_backend_cpu_x86_score` — `ggml-cpu/arch/x86/cpu-feats.cpp:263-323`:
  starts at 1 and adds a bit per compile-time-enabled ISA (`GGML_AVX` → `1<<4`, `GGML_AVX2` → `1<<5`,
  AVX512 → `1<<7`, AVX512_VBMI `1<<8`, AVX512_BF16 `1<<9`, AVX512_VNNI `1<<10`, AMX_INT8 `1<<11`),
  returning 0 immediately if a required ISA is absent (`:269-320`). Exported via
  `GGML_BACKEND_DL_SCORE_IMPL` (`:325`).
- `ggml_backend_load_best` scans `[lib]ggml-<name>-*.<ext>` (`ggml-backend-reg.cpp:464-478`, `:480-546`),
  picks the highest `ggml_backend_score`, and only falls back to the unsuffixed `ggml-<name>.<ext>`
  when no variant scores > 0 (`:548-562`).
- Search paths: `$GGML_BACKEND_DIR` (compile-time define, `ggml/src/CMakeLists.txt:366-373`), the
  executable directory, then CWD (`ggml-backend-reg.cpp:486-502`).
- All the CPU variants share the **same** reg name `"CPU"` (`ggml-cpu.cpp:515-519`), so
  `ggml_backend_reg_by_name("CPU")` returns whichever one is registered; `ggml_backend_load_all_from_path`
  probes `"cpu"` last (`:593`). Only one CPU variant ends up registered in a normal run.
- MSVC variant-name wiring: `ggml/CMakeLists.txt:441-460` (`ggml-cpu-sandybridge` at `:444`).
- Other arches use the same mechanism with their own score files:
  `arch/arm/cpu-feats.cpp:39`, `arch/riscv/cpu-feats.cpp:36`, `arch/powerpc/cpu-feats.cpp:80`,
  `arch/s390/cpu-feats.cpp:48`.

---

## 6. Ambiguities / things I could not verify

- I did not build or run anything; this is a static read of the source at c56be86.
- `graph_plan_update` is declared (`ggml-backend-impl.h:150`) but I found no caller in `ggml-backend.cpp`
  or the CPU backend; I did not grep the entire tree for it. Treat it as effectively unused.
- The exact behaviour of the gallocr (`ggml-alloc.c`) w.r.t. `get_alloc_size_n` / `alloc_buffer_n` is
  referenced but not read here; it is a consumer of the buffer-type iface, not part of the backend contract.
- `ggml_backend_dev_get_extra_bufts` / extra buffer types (AMX, repack, KleidiAI) are a CPU-specific
  extension; see `ggml-cpu.cpp:42-95` and `ggml-cpu/ggml-cpu-impl.h`. Not needed for a minimal backend.
- The meta/TP backend (`ggml-backend-meta.cpp`) wraps other backends and is a separate registration
  path (`ggml_backend_meta_device`, `ggml-backend.h:445-446`); not covered in detail here.
